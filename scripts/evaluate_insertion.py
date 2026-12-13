# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a trained gear insertion policy against a simple scripted baseline.

Runs one episode in every environment for the trained policy and then for a baseline, with the same random
start states, and prints for each:

- success rate (episodes ended by the ``inserted`` termination) and the fraction of every other ending
  (e.g. ``carrier_displaced``, ``time_out``),
- mean / median time to insert (successful episodes only),
- mean and max peak contact force,
- mean deepest insertion reached (1.0 = fully inserted; relative to the carrier for the ring task).

Baselines:

- Sun gear task (1-D yaw action, descent scripted): ``zero`` = never turn.
- Ring gear task (6-D TCP velocity): ``down`` = always move straight down at full speed (the contact-force limit
  still makes it retreat), i.e. a naive insertion with no tilting, turning or centering.

A policy has learned the task only if its success rate is clearly higher than the baseline's.

Usage (same arguments as ``isaaclab play``; more environments = more episodes)::

    uv run python scripts/evaluate_insertion.py --task Forgis-Ring-Gear-Insertion --num_envs 256 \\
        --checkpoint latest --headless
    uv run python scripts/evaluate_insertion.py --task Forgis-Sun-Gear-Insertion --num_envs 256 \\
        --checkpoint logs/rsl_rl/forgis_sun_gear_insertion/<run>/model_499.pt --headless --output eval.json

Extra options (removed before the ``isaaclab play`` argument parser sees the rest):

- ``--baseline {auto,zero,down,none}``: baseline policy (default ``auto``: ``zero`` for 1-D actions, ``down``
  for the 6-D ring action); ``none`` skips it.
- ``--output PATH``: also write the results as JSON.
- ``--seed_eval N``: seed for the random start states (default 0), identical for both runs.
"""

from __future__ import annotations

import contextlib
import json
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
from forgis.tasks.gear_rotation.mdp.ring_insertion import ring_carrier_state

SUCCESS_TERM = "inserted"


class ConstantPolicy:
    """Baseline that outputs the same action every step."""

    def __init__(self, action: torch.Tensor):
        self._action = action

    def __call__(self, obs):
        return self._action

    def reset(self, dones):
        pass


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


def _insertion_term(task):
    """The task's single action term (``gear`` for the sun task, ``ring`` for the ring task)."""
    names = task.action_manager.active_terms
    if len(names) != 1:
        raise RuntimeError(f"Expected one action term, found {names}.")
    return task.action_manager.get_term(names[0])


def _depth(task, term) -> torch.Tensor:
    if hasattr(term, "insertion_depth"):
        return term.insertion_depth
    return ring_carrier_state(task)["depth"]


def _make_baseline(kind: str, env) -> ConstantPolicy | None:
    n, dim, dev = env.num_envs, env.num_actions, env.unwrapped.device
    if kind == "auto":
        kind = "down" if dim == 6 else "zero"
    if kind == "none":
        return None
    action = torch.zeros(n, dim, device=dev)
    if kind == "down":
        if dim != 6:
            raise ValueError("The 'down' baseline needs the 6-D ring action.")
        action[:, 2] = -1.0
    elif kind != "zero":
        raise ValueError(f"Unknown baseline '{kind}'.")
    return ConstantPolicy(action)


@torch.inference_mode()
def evaluate(env, policy, seed: int) -> dict:
    """Score the first episode of every environment. Returns aggregate metrics."""
    task = env.unwrapped
    term = _insertion_term(task)
    torch.manual_seed(seed)
    obs, _ = env.reset()

    n, dev = task.num_envs, task.device
    running = torch.ones(n, dtype=torch.bool, device=dev)
    success = torch.zeros(n, dtype=torch.bool, device=dev)
    seconds = torch.zeros(n, device=dev)
    peak_force = torch.zeros(n, device=dev)
    max_depth = torch.zeros(n, device=dev)
    endings = dict.fromkeys(task.termination_manager.active_terms, 0)

    for _ in range(task.max_episode_length):
        obs, _, dones, _ = env.step(policy(obs))
        policy.reset(dones)
        ended = running & dones.bool()
        peak_force = torch.where(running, torch.maximum(peak_force, term.contact_force_w().norm(dim=-1)), peak_force)
        # After an episode ends its state is already reset, so only read the depth of envs still going.
        still = running & ~ended
        max_depth = torch.where(still, torch.maximum(max_depth, _depth(task, term)), max_depth)
        seconds += task.step_dt * running
        if ended.any():
            for name in endings:
                endings[name] += int((ended & task.termination_manager.get_term(name)).sum())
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
    result = {
        "episodes": count,
        "success_rate": float(success.sum()) / count,
        "time_to_insert_mean_s": float(t_success.mean()) if t_success.numel() else None,
        "time_to_insert_median_s": float(t_success.median()) if t_success.numel() else None,
        "peak_force_mean_N": float(peak_force[done].mean()),
        "peak_force_max_N": float(peak_force[done].max()),
        "deepest_insertion_mean": float(max_depth[done].mean()),
    }
    for name, c in endings.items():
        result[f"ended_{name}"] = c / count
    return result


def _print_table(results: dict[str, dict]) -> None:
    names = list(results)
    keys = list(dict.fromkeys(k for r in results.values() for k in r))
    print("\n" + f"{'metric':<30}" + "".join(f"{n:>18}" for n in names))
    for key in keys:
        cells = []
        for n in names:
            v = results[n].get(key)
            if v is None:
                s = "-"
            elif key == "episodes":
                s = f"{v:.0f}"
            elif key == "success_rate" or key.startswith("ended_"):
                s = f"{v:.1%}"
            else:
                s = f"{v:.2f}"
            cells.append(f"{s:>18}")
        print(f"{key:<30}" + "".join(cells))
    if len(names) == 2:
        gain = results[names[0]]["success_rate"] - results[names[1]]["success_rate"]
        print(f"\nSuccess-rate gain over baseline: {gain:+.1%}")
    print()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    baseline_kind = _pop_value(argv, "--baseline", "auto")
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
        baseline = _make_baseline(baseline_kind, env)
        if baseline is not None:
            label = "baseline (down)" if env.num_actions == 6 and baseline_kind != "zero" else "baseline (zero)"
            results[label] = evaluate(env, baseline, seed)

        _print_table(results)
        if output:
            with open(output, "w", encoding="utf-8") as f:
                json.dump({"task": args_cli.task, "checkpoint": resume_path, "results": results}, f, indent=2)
            print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
