# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Action term for sun gear insertion: the policy commands only the yaw rate of the end effector.

The sun gear is a kinematic body that stands in for the end effector of a stiff, position-controlled robot
(the gear is rigidly held, so its pose *is* the tool pose). Every physics step this term:

- keeps the gear upright and centered on the insertion axis (scripted),
- moves it down at a constant speed while the measured contact force is low, holds it while the force is
  moderate and backs it off while the force exceeds a limit (scripted force-limited descent, like a robot's
  force mode),
- integrates the policy's yaw-rate command about the vertical (insertion) axis.

On the real UR12e the same policy output maps to a tool-yaw velocity command, with the descent handled by the
robot's force mode and the force read from its built-in wrist force/torque sensor.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTermCfg
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.sensors import ContactSensor


class SunGearInsertionAction(ActionTerm):
    """Yaw-rate action with a scripted, force-limited descent of a kinematic gear."""

    cfg: SunGearInsertionActionCfg
    _asset: RigidObject

    def __init__(self, cfg: SunGearInsertionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._sensor: ContactSensor = env.scene[cfg.contact_sensor_name]
        n, dev = env.num_envs, env.device
        self._num = n
        self._dev = dev
        self._raw_actions = torch.zeros(n, 1, device=dev)
        self._processed_actions = torch.zeros(n, 1, device=dev)
        self._yaw = torch.zeros(n, device=dev)
        self._yaw_start = torch.zeros(n, device=dev)
        self._z = torch.full((n,), cfg.start_z, device=dev)
        self._xy = torch.tensor(cfg.target_xy, device=dev).repeat(n, 1)
        self._xy_offset = torch.zeros(n, 2, device=dev)
        self._depth_at_step_start = torch.zeros(n, device=dev)
        self._all_ids = torch.arange(n, device=dev)

    # ------------------------------------------------------------------ properties

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def insertion_depth(self) -> torch.Tensor:
        """Normalized insertion progress in ``[0, 1]`` (0 = start height, 1 = fully inserted). Shape ``(N,)``."""
        travel = self.cfg.start_z - self.cfg.inserted_z
        return ((self.cfg.start_z - self._z) / travel).clamp(0.0, 1.0)

    @property
    def depth_progress(self) -> torch.Tensor:
        """Change of :attr:`insertion_depth` during the current environment step. Shape ``(N,)``."""
        return self.insertion_depth - self._depth_at_step_start

    @property
    def yaw_travel(self) -> torch.Tensor:
        """Yaw turned since the start of the episode [rad]. Known on the real robot. Shape ``(N,)``."""
        return self._yaw - self._yaw_start

    @property
    def yaw_alignment_error(self) -> torch.Tensor:
        """Signed yaw error to the nearest meshing yaw, in ``[-pitch/2, pitch/2)`` [rad] (privileged)."""
        pitch = 2.0 * math.pi / self.cfg.num_teeth
        err = self._yaw - math.radians(self.cfg.aligned_yaw_deg)
        return torch.remainder(err + 0.5 * pitch, pitch) - 0.5 * pitch

    def contact_force_w(self) -> torch.Tensor:
        """Net contact force on the gear in the world frame [N]. Shape ``(N, 3)``."""
        return self._sensor.data.net_forces_w.torch[:, 0, :]

    # ------------------------------------------------------------------ operations

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        self._processed_actions[:] = actions.clamp(-1.0, 1.0) * math.radians(self.cfg.max_yaw_rate_deg)
        self._depth_at_step_start[:] = self.insertion_depth

    def apply_actions(self):
        cfg = self.cfg
        dt = self._env.physics_dt
        # Upward reaction force from the planets (contact force on the gear, +Z).
        force_z = self.contact_force_w()[:, 2]
        dz = torch.full_like(self._z, -cfg.descent_speed)
        dz = torch.where(force_z > cfg.force_hold, torch.zeros_like(dz), dz)
        dz = torch.where(force_z > cfg.force_limit, torch.full_like(dz, cfg.backoff_speed), dz)
        self._z = (self._z + dz * dt).clamp(cfg.inserted_z, cfg.start_z)
        self._yaw = self._yaw + self._processed_actions[:, 0] * dt
        self._write_pose(self._all_ids)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        ids = self._resolve_ids(env_ids)
        if ids.numel() == 0:
            return
        cfg = self.cfg
        k = ids.numel()
        half = math.radians(cfg.yaw_offset_range_deg)
        self._yaw[ids] = math.radians(cfg.aligned_yaw_deg) + (torch.rand(k, device=self._dev) * 2.0 - 1.0) * half
        self._yaw_start[ids] = self._yaw[ids]
        self._xy_offset[ids] = (torch.rand(k, 2, device=self._dev) * 2.0 - 1.0) * cfg.xy_noise
        self._z[ids] = cfg.start_z
        self._raw_actions[ids] = 0.0
        self._processed_actions[ids] = 0.0
        self._depth_at_step_start[ids] = 0.0
        self._write_pose(ids)

    # ------------------------------------------------------------------ helpers

    def _resolve_ids(self, env_ids) -> torch.Tensor:
        if env_ids is None or isinstance(env_ids, slice):
            return self._all_ids[env_ids if isinstance(env_ids, slice) else slice(None)]
        return torch.as_tensor(env_ids, device=self._dev, dtype=torch.long)

    def _write_pose(self, ids: torch.Tensor) -> None:
        origins = self._env.scene.env_origins[ids]
        pos = torch.cat([self._xy[ids] + self._xy_offset[ids], self._z[ids].unsqueeze(-1)], dim=-1) + origins
        half_yaw = 0.5 * self._yaw[ids]
        zeros = torch.zeros_like(half_yaw)
        quat_xyzw = torch.stack([zeros, zeros, torch.sin(half_yaw), torch.cos(half_yaw)], dim=-1)
        self._asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat_xyzw], dim=-1), env_ids=ids)


@configclass
class SunGearInsertionActionCfg(ActionTermCfg):
    """Configuration of :class:`SunGearInsertionAction`. Heights are the gear's bottom face, per-env frame [m]."""

    class_type: type[ActionTerm] = SunGearInsertionAction

    contact_sensor_name: str = "sun_gear_contact"
    """Scene name of the contact sensor attached to the gear."""
    target_xy: tuple[float, float] = (0.0, 0.0)
    """Insertion axis position in the per-environment frame."""
    start_z: float = 0.0
    """Gear height at the start of the episode."""
    inserted_z: float = 0.0
    """Gear height when fully inserted (the descent stops here)."""
    num_teeth: int = 19
    aligned_yaw_deg: float = 0.0
    """A yaw at which the gear meshes with the planets (used for reset sampling and privileged observations)."""
    yaw_offset_range_deg: float = 180.0 / 19
    """Initial yaw is sampled uniformly in ``aligned +/- range`` (half a tooth pitch covers every case)."""
    xy_noise: float = 0.0
    """Uniform XY offset of the insertion axis at reset [m] (models calibration error; the policy cannot fix it)."""
    max_yaw_rate_deg: float = 30.0
    """Yaw rate for an action of +/-1 [deg/s]."""
    descent_speed: float = 0.010
    """Downward speed while the contact force is below :attr:`force_hold` [m/s]."""
    backoff_speed: float = 0.005
    """Upward speed while the contact force is above :attr:`force_limit` [m/s]."""
    force_hold: float = 3.0
    """Stop descending above this upward contact force [N]."""
    force_limit: float = 10.0
    """Back off above this upward contact force [N]."""
