# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a trained gear insertion policy against a zero-action baseline.

Runs one episode in every environment for the trained policy and then for a policy that always outputs 0
(no yaw), with the same random starting yaws, and prints for each:

- success rate (episodes ended by the ``inserted`` termination),
- mean / median time to insert (successful episodes only),
- mean and max peak contact force,
- mean deepest insertion reached (1.0 = fully inserted).

A policy has learned the task only if its success rate is clearly higher than the baseline's.

Usage (same arguments as ``isaaclab play``; more environments = more episodes)::

    uv run python scripts/evaluate_insertion.py --task Forgis-Ring-Gear-Insertion --num_envs 256 \\
        --checkpoint latest --headless
    uv run python scripts/evaluate_insertion.py --task Forgis-Sun-Gear-Insertion --num_envs 256 \\
        --checkpoint logs/rsl_rl/forgis_sun_gear_insertion/<run>/model_499.pt --headless --output eval.json

Extra options (removed before the ``isaaclab play`` argument parser sees the rest):

- ``--skip_baseline``: only evaluate the trained policy.
- ``--output PATH``: also write the results as JSON.
- ``--seed_eval N``: seed for the starting yaws (default 0), identical for both runs.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys

import torch

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
from isaaclab_rl.entrypoints.backends import play_rsl_rl as play
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

import forgis.tasks  # noqa: F401  (registers the Forgis tasks)

logger = logging.getLogger(__name__)

ACTION_NAME = "gear"
SUCCESS_TERM = "inserted"


class ZeroPolicy:
    """Baseline that never turns the gear (the scripted descent still runs)."""

    def __init__(self, num_envs: int, num_actions: int, device: str):
        self._zeros = torch.zeros(num_envs, num_actions, device=device)

    def __call__(self, obs):
        return self._zeros

    def reset(self, dones):
        pass


def _pop_flag(argv: list[str], name: str) -> bool:
    if name in argv:
        argv.remove(name)
        return True
    return False


def _pop_value(argv: list[str], name: str, default: str | None) -> str | None:
    for i, arg in enumerate(argv):
        if arg == name and i + 1 < len(argv):
            value = argv[i + 1]
            del argv[i : i + 2]
            return value
        if arg.startswith(name + "="):
            del argv[i]
            return arg.split("=", 1)[1]
    return default


@torch.inference_mode()
def evaluate(env, policy, seed: int) -> dict:
    """Score the first episode of every environment. Returns aggregate metrics."""
    task = env.unwrapped
    term = task.action_manager.get_term(ACTION_NAME)
    torch.manual_seed(seed)
    obs, _ = env.reset()

    n, dev = task.num_envs, task.device
    running = torch.ones(n, dtype=torch.bool, device=dev)
    success = torch.zeros(n, dtype=torch.bool, device=dev)
    seconds = torch.zeros(n, device=dev)
    peak_force = torch.zeros(n, device=dev)
    max_depth = torch.zeros(n, device=dev)

    for _ in range(task.max_episode_length):
        obs, _, dones, _ = env.step(policy(obs))
        policy.reset(dones)
        ended = running & dones.bool()
        # Contact force is from the last physics step of this env step (also for envs that just ended).
        peak_force = torch.where(running, torch.maximum(peak_force, term.contact_force_w().norm(dim=-1)), peak_force)
        # After an episode ends the term is already reset, so only read the depth of envs still going.
        still = running & ~ended
        max_depth = torch.where(still, torch.maximum(max_depth, term.insertion_depth), max_depth)
        seconds += task.step_dt * running
        if ended.any():
            inserted = ended & task.termination_manager.get_term(SUCCESS_TERM)
            success |= inserted
            max_depth = torch.where(inserted, torch.ones_like(max_depth), max_depth)
            running &= ~ended
        if not running.any():
            break

    done = ~running
    count = int(done.sum())
    if count == 0:
        raise RuntimeError("No episode finished within the episode limit.")
    t_success = seconds[success]
    return {
        "episodes": count,
        "success_rate": float(success.sum()) / count,
        "time_to_insert_mean_s": float(t_success.mean()) if t_success.numel() else None,
        "time_to_insert_median_s": float(t_success.median()) if t_success.numel() else None,
        "peak_force_mean_N": float(peak_force[done].mean()),
        "peak_force_max_N": float(peak_force[done].max()),
        "deepest_insertion_mean": float(max_depth[done].mean()),
    }


def _print_table(results: dict[str, dict]) -> None:
    rows = [
        ("episodes", "{:.0f}"),
        ("success_rate", "{:.1%}"),
        ("time_to_insert_mean_s", "{:.2f}"),
        ("time_to_insert_median_s", "{:.2f}"),
        ("peak_force_mean_N", "{:.1f}"),
        ("peak_force_max_N", "{:.1f}"),
        ("deepest_insertion_mean", "{:.2f}"),
    ]
    names = list(results)
    print("\n" + f"{'metric':<26}" + "".join(f"{n:>16}" for n in names))
    for key, fmt in rows:
        cells = []
        for n in names:
            v = results[n].get(key)
            cells.append(f"{'-' if v is None else fmt.format(v):>16}")
        print(f"{key:<26}" + "".join(cells))
    if "baseline (no yaw)" in results:
        gain = results["trained policy"]["success_rate"] - results["baseline (no yaw)"]["success_rate"]
        print(f"\nSuccess-rate gain over baseline: {gain:+.1%}")
    print()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    skip_baseline = _pop_flag(argv, "--skip_baseline")
    output = _pop_value(argv, "--output", None)
    seed = int(_pop_value(argv, "--seed_eval", "0"))

    args_cli = play._parse_args(argv)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=not args_cli.train_env_cfg)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed

        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        resume_path = play._resolve_checkpoint(args_cli, agent_cfg, env_cfg, log_root_path)
        if resume_path is None:
            print(f"No checkpoint found under {log_root_path}")
            return 1
        env_cfg.log_dir = os.path.dirname(resume_path)

        configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli)
        cleanup.callback(lambda: close_env(env))
        env = wrap_rsl_rl_env(env, agent_cfg)

        runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
        runner.load(resume_path, map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        print(f"Task: {args_cli.task}\nCheckpoint: {resume_path}\nEnvironments (episodes): {env.num_envs}")
        results = {"trained policy": evaluate(env, policy, seed)}
        if not skip_baseline:
            baseline = ZeroPolicy(env.num_envs, env.num_actions, env.unwrapped.device)
            results["baseline (no yaw)"] = evaluate(env, baseline, seed)

        _print_table(results)
        if output:
            with open(output, "w", encoding="utf-8") as f:
                json.dump({"task": args_cli.task, "checkpoint": resume_path, "results": results}, f, indent=2)
            print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
