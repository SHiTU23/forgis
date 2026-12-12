# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation, reward and termination terms for sun gear insertion.

All terms read the state kept by :class:`~.actions.SunGearInsertionAction` (registered under ``action_name``)
and the contact sensor on the sun gear.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

    from .actions import SunGearInsertionAction


def _term(env: ManagerBasedEnv, action_name: str) -> SunGearInsertionAction:
    return env.action_manager.get_term(action_name)  # type: ignore[return-value]


def _wrench(env: ManagerBasedEnv, action_name: str, planet_names: tuple[str, ...]) -> torch.Tensor:
    """Force on the gear [N] and torque about the insertion axis [N m], as a wrist F/T sensor would see them.

    The torque is estimated from the per-planet contact forces of the sensor's filtered force matrix, applied at
    the pitch point between the sun and each planet. Returns ``(N, 4)``: ``Fx, Fy, Fz, Tz``.
    """
    term = _term(env, action_name)
    force = term.contact_force_w()
    torque_z = torch.zeros_like(force[:, 0])
    matrix = term._sensor.data.force_matrix_w
    if matrix is not None and planet_names:
        per_planet = matrix.torch[:, 0, :, :]  # (N, num_filters, 3), filters ordered PlanetGear0..3
        sun_pos = term._asset.data.root_pos_w.torch
        for i, name in enumerate(planet_names[: per_planet.shape[1]]):
            planet_pos = env.scene[name].data.root_pos_w.torch
            lever = 0.5 * (planet_pos - sun_pos)  # sun center -> pitch point (equal-size gears)
            f = per_planet[:, i, :]
            torque_z = torque_z + lever[:, 0] * f[:, 1] - lever[:, 1] * f[:, 0]
    return torch.cat([force, torque_z.unsqueeze(-1)], dim=-1)


# ---------------------------------------------------------------------------- observations


def wrist_wrench(
    env: ManagerBasedEnv,
    action_name: str = "gear",
    planet_names: tuple[str, ...] = ("planet_gear_0", "planet_gear_1", "planet_gear_2", "planet_gear_3"),
    force_scale: float = 10.0,
    torque_scale: float = 0.2,
) -> torch.Tensor:
    """Scaled contact wrench ``(Fx, Fy, Fz, Tz)``, clipped to ``[-5, 5]``. Shape ``(N, 4)``."""
    w = _wrench(env, action_name, planet_names)
    scale = torch.tensor([force_scale, force_scale, force_scale, torque_scale], device=w.device)
    return (w / scale).clamp(-5.0, 5.0)


def insertion_depth(env: ManagerBasedEnv, action_name: str = "gear") -> torch.Tensor:
    """Normalized insertion progress (0 = start, 1 = inserted). Shape ``(N, 1)``."""
    return _term(env, action_name).insertion_depth.unsqueeze(-1)


def yaw_travel(env: ManagerBasedEnv, action_name: str = "gear") -> torch.Tensor:
    """Yaw turned since the episode start, in tooth pitches. Shape ``(N, 1)``."""
    term = _term(env, action_name)
    pitch = 2.0 * torch.pi / term.cfg.num_teeth
    return (term.yaw_travel / pitch).unsqueeze(-1)


def yaw_alignment_error(env: ManagerBasedEnv, action_name: str = "gear") -> torch.Tensor:
    """Privileged (critic only): yaw error to the nearest meshing yaw, in tooth pitches. Shape ``(N, 1)``."""
    term = _term(env, action_name)
    pitch = 2.0 * torch.pi / term.cfg.num_teeth
    return (term.yaw_alignment_error / pitch).unsqueeze(-1)


# ---------------------------------------------------------------------------- rewards


def insertion_progress(env: ManagerBasedRLEnv, action_name: str = "gear") -> torch.Tensor:
    """Normalized depth gained during this step (sums to the total depth over an episode, so stalling pays 0)."""
    return _term(env, action_name).depth_progress


def gear_inserted(env: ManagerBasedRLEnv, action_name: str = "gear", threshold: float = 0.97) -> torch.Tensor:
    """1 when the gear is (almost) fully inserted, else 0."""
    return (_term(env, action_name).insertion_depth >= threshold).float()


def excess_contact_force(env: ManagerBasedRLEnv, action_name: str = "gear", force_ok: float = 10.0) -> torch.Tensor:
    """Contact force magnitude above ``force_ok``, normalized by ``force_ok``."""
    force = _term(env, action_name).contact_force_w().norm(dim=-1)
    return torch.relu(force - force_ok) / force_ok


# ---------------------------------------------------------------------------- terminations


def gear_inserted_termination(
    env: ManagerBasedRLEnv, action_name: str = "gear", threshold: float = 0.97
) -> torch.Tensor:
    """Terminate (success) once the gear is (almost) fully inserted."""
    return _term(env, action_name).insertion_depth >= threshold
