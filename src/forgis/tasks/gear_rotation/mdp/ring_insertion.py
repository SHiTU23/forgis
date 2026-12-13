# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ring gear insertion with a rim grasp on a free-standing gearbox.

The gripper pinches the ring's wall (one finger inside, one outside), so the tool center point (TCP) sits on the
ring's rim and every rotation pivots about that point. The policy commands a 6-D TCP velocity (x, y, z and
rotations about the world x, y, z axes through the TCP) and has to discover a strategy such as tilting the ring,
engaging one or two planets with its low edge, turning to match the others, and levelling out.

The carrier (assembly plate) is a free rigid body resting on the table: pushing the ring sideways can slide or tip
the whole gearbox. Its start pose is only roughly known; the policy (actor) observes only what the robot can measure
(wrist wrench about the TCP, TCP pose relative to its start, last action), while the critic also sees the carrier
pose and the ring pose in the carrier frame.

Contents: the action term, a reset event that moves the whole gearbox rigidly, and observation, reward and
termination terms.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ActionTermCfg, SceneEntityCfg
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass

from forgis.assets import gearbox as gb

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


CARRIER_CFG = SceneEntityCfg("carrier")
"""Default scene entity for the carrier in the observation, reward and termination terms."""


def _yaw_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Yaw [rad] of quaternions ``(x, y, z, w)``. Shape ``(N,)``."""
    x, y, z, w = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _tilt_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Angle [rad] between the rotated +Z axis and the reference +Z axis. Shape ``(N,)``."""
    z_axis = torch.zeros(q.shape[0], 3, device=q.device)
    z_axis[:, 2] = 1.0
    return torch.acos(math_utils.quat_apply(q, z_axis)[:, 2].clamp(-1.0, 1.0))


# =====================================================================================================================
# Action term
# =====================================================================================================================


class RimGraspInsertionAction(ActionTerm):
    """6-D TCP velocity control of a kinematic ring gear held by a rim grasp, with a contact-force safety limit.

    Every physics step: if the contact force exceeds :attr:`~RimGraspInsertionActionCfg.force_limit`, the command is
    replaced by a retreat along the contact force (away from the contact) and rotations stop. The TCP is kept in
    a workspace box around its start pose and below a maximum tilt. The ring pose follows from the TCP pose and the
    fixed grasp offset.
    """

    cfg: RimGraspInsertionActionCfg
    _asset: RigidObject

    def __init__(self, cfg: RimGraspInsertionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._sensor: ContactSensor = env.scene[cfg.contact_sensor_name]
        n, dev = env.num_envs, env.device
        self._dev = dev
        self._all_ids = torch.arange(n, device=dev)
        self._raw_actions = torch.zeros(n, 6, device=dev)
        self._processed_actions = torch.zeros(n, 6, device=dev)
        lin, tilt, yaw = cfg.max_lin_speed, math.radians(cfg.max_tilt_rate_deg), math.radians(cfg.max_yaw_rate_deg)
        self._scale = torch.tensor([lin, lin, lin, tilt, tilt, yaw], device=dev)
        self._grip = torch.tensor(cfg.grip_offset, device=dev).repeat(n, 1)
        self._nominal_ring_pos = torch.tensor(cfg.nominal_ring_pos, device=dev)
        self._tcp_pos = torch.zeros(n, 3, device=dev)
        self._tcp_quat = torch.zeros(n, 4, device=dev)
        self._tcp_quat[:, 3] = 1.0
        self._tcp_start_pos = torch.zeros_like(self._tcp_pos)
        self._tcp_start_quat = self._tcp_quat.clone()
        self._depth_at_step_start = torch.zeros(n, device=dev)

    # ------------------------------------------------------------------ properties

    @property
    def action_dim(self) -> int:
        return 6

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def tcp_pos_w(self) -> torch.Tensor:
        return self._tcp_pos

    @property
    def tcp_pose_rel(self) -> tuple[torch.Tensor, torch.Tensor]:
        """TCP position change [m] and rotation change (axis-angle, world axes) [rad] since the episode start."""
        dpos = self._tcp_pos - self._tcp_start_pos
        dquat = math_utils.quat_mul(self._tcp_quat, math_utils.quat_inv(self._tcp_start_quat))
        return dpos, math_utils.axis_angle_from_quat(dquat)

    @property
    def depth_progress(self) -> torch.Tensor:
        """Change of the (carrier-relative) insertion depth during the current environment step."""
        return ring_carrier_state(self._env, self.cfg.asset_name, self.cfg.carrier_name)["depth"] - (
            self._depth_at_step_start
        )

    def contact_force_w(self) -> torch.Tensor:
        """Net contact force on the ring [N], world frame. Shape ``(N, 3)``."""
        return self._sensor.data.net_forces_w.torch[:, 0, :]

    # ------------------------------------------------------------------ operations

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        self._processed_actions[:] = actions.clamp(-1.0, 1.0) * self._scale
        self._depth_at_step_start[:] = ring_carrier_state(self._env, self.cfg.asset_name, self.cfg.carrier_name)[
            "depth"
        ]

    def apply_actions(self):
        cfg = self.cfg
        dt = self._env.physics_dt
        lin = self._processed_actions[:, :3].clone()
        ang = self._processed_actions[:, 3:].clone()

        # Safety: retreat along the contact force when it is too high.
        force = self.contact_force_w()
        f_norm = force.norm(dim=-1, keepdim=True)
        over = f_norm.squeeze(-1) > cfg.force_limit
        retreat = force / f_norm.clamp_min(1e-6) * cfg.backoff_speed
        lin = torch.where(over.unsqueeze(-1), retreat, lin)
        ang = torch.where(over.unsqueeze(-1), torch.zeros_like(ang), ang)

        # Translate, then keep the TCP inside the workspace box around its start pose.
        pos = self._tcp_pos + lin * dt
        lo = self._tcp_start_pos + torch.tensor(
            [-cfg.workspace_xy, -cfg.workspace_xy, cfg.workspace_z[0]], device=self._dev
        )
        hi = self._tcp_start_pos + torch.tensor(
            [cfg.workspace_xy, cfg.workspace_xy, cfg.workspace_z[1]], device=self._dev
        )
        self._tcp_pos = torch.maximum(torch.minimum(pos, hi), lo)

        # Rotate about the world axes through the TCP; reject steps that exceed the tilt limit.
        angle = ang.norm(dim=-1) * dt
        axis = ang / ang.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        dquat = math_utils.quat_from_angle_axis(angle, axis)
        quat = math_utils.quat_mul(dquat, self._tcp_quat)
        quat = quat / quat.norm(dim=-1, keepdim=True)
        ok = _tilt_from_quat(quat) <= math.radians(cfg.max_tilt_deg)
        self._tcp_quat = torch.where(ok.unsqueeze(-1), quat, self._tcp_quat)

        self._write_ring_pose(self._all_ids)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        ids = self._resolve_ids(env_ids)
        if ids.numel() == 0:
            return
        cfg = self.cfg
        k = ids.numel()
        # Ring starts level above the *nominal* carrier position (the true carrier pose is randomized separately).
        noise = (torch.rand(k, 3, device=self._dev) * 2.0 - 1.0) * torch.tensor(
            [cfg.start_xy_noise, cfg.start_xy_noise, cfg.start_z_noise], device=self._dev
        )
        ring_pos = self._env.scene.env_origins[ids] + self._nominal_ring_pos + noise
        half = math.radians(cfg.start_yaw_range_deg)
        yaw = math.radians(cfg.nominal_yaw_deg) + (torch.rand(k, device=self._dev) * 2.0 - 1.0) * half
        zeros = torch.zeros_like(yaw)
        quat = torch.stack([zeros, zeros, torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)], dim=-1)
        self._tcp_quat[ids] = quat
        self._tcp_pos[ids] = ring_pos + math_utils.quat_apply(quat, self._grip[ids])
        self._tcp_start_pos[ids] = self._tcp_pos[ids]
        self._tcp_start_quat[ids] = quat
        self._raw_actions[ids] = 0.0
        self._processed_actions[ids] = 0.0
        self._depth_at_step_start[ids] = 0.0
        self._write_ring_pose(ids)

    # ------------------------------------------------------------------ helpers

    def _resolve_ids(self, env_ids) -> torch.Tensor:
        if env_ids is None or isinstance(env_ids, slice):
            return self._all_ids[env_ids if isinstance(env_ids, slice) else slice(None)]
        return torch.as_tensor(env_ids, device=self._dev, dtype=torch.long)

    def _write_ring_pose(self, ids: torch.Tensor) -> None:
        quat = self._tcp_quat[ids]
        pos = self._tcp_pos[ids] - math_utils.quat_apply(quat, self._grip[ids])
        self._asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=ids)


@configclass
class RimGraspInsertionActionCfg(ActionTermCfg):
    """Configuration of :class:`RimGraspInsertionAction`. Positions in meters, per-environment frame."""

    class_type: type[ActionTerm] = RimGraspInsertionAction

    asset_name: str = "ring_gear"
    carrier_name: str = "carrier"
    contact_sensor_name: str = "ring_gear_contact"
    grip_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """TCP position in the ring frame (ring origin = bottom face center)."""
    nominal_ring_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Ring start position (bottom face center) above the nominal carrier pose."""
    nominal_yaw_deg: float = 0.0
    start_xy_noise: float = 0.002
    start_z_noise: float = 0.001
    start_yaw_range_deg: float = 180.0 / 57
    max_lin_speed: float = 0.015
    """TCP speed per axis for an action of 1 [m/s]."""
    max_tilt_rate_deg: float = 10.0
    """Rotation rate about world X/Y through the TCP for an action of 1 [deg/s]."""
    max_yaw_rate_deg: float = 15.0
    """Rotation rate about world Z through the TCP for an action of 1 [deg/s]."""
    force_limit: float = 20.0
    """Above this contact force [N] the TCP retreats along the force."""
    backoff_speed: float = 0.01
    max_tilt_deg: float = 8.0
    workspace_xy: float = 0.015
    """Half-width of the TCP workspace box around the start position [m]."""
    workspace_z: tuple[float, float] = (-0.03, 0.03)
    """TCP z range relative to the start position [m]."""


# =====================================================================================================================
# Shared state: ring pose in the carrier frame
# =====================================================================================================================


RING_START_HEIGHT = gb.RING_INSERTION_START_Z - gb.RING_INSERTED_Z
"""Ring bottom height above its seat at the start of an episode (normalizes the depth)."""


def ring_carrier_state(
    env: ManagerBasedEnv,
    ring_name: str = "ring_gear",
    carrier_name: str = "carrier",
    planet_name: str = "planet_gear_0",
) -> dict[str, torch.Tensor]:
    """Ring pose relative to the carrier.

    Returns a dict of ``(N, ...)`` tensors: ``pos`` (ring origin in the carrier frame), ``height`` (above the seat),
    ``lateral`` (XY offset from the carrier axis), ``tilt`` [rad], ``depth`` (0 at start height, 1 seated),
    ``yaw_error`` (to the nearest yaw that meshes with the planets, accounting for planet rotation) [rad].
    """
    ring, carrier, planet = env.scene[ring_name], env.scene[carrier_name], env.scene[planet_name]
    c_pos, c_quat = carrier.data.root_pos_w.torch, carrier.data.root_quat_w.torch
    c_inv = math_utils.quat_inv(c_quat)
    rel_pos = math_utils.quat_apply(c_inv, ring.data.root_pos_w.torch - c_pos)
    rel_quat = math_utils.quat_mul(c_inv, ring.data.root_quat_w.torch)
    height = rel_pos[:, 2] - gb.RING_SEAT_Z
    depth = ((RING_START_HEIGHT - height) / RING_START_HEIGHT).clamp(0.0, 1.0)

    # Mesh condition between the ring and planet 0 (both in the carrier frame); see gb.meshing_ring_yaw_deg.
    pp, pr = 2.0 * math.pi / gb.GEAR_NUM_TEETH, 2.0 * math.pi / gb.RING_NUM_TEETH
    theta = math.radians(gb.PLANET_ANGLES_DEG[0])
    psi = _yaw_from_quat(math_utils.quat_mul(c_inv, planet.data.root_quat_w.torch))
    p = torch.remainder(theta - math.radians(gb.GEAR_TOOTH_PHASE_DEG) - psi, pp)
    q = pr * torch.remainder(p / pp - 0.5, 1.0)
    ring_required = theta - math.radians(gb.RING_TOOTH_PHASE_DEG) - q
    yaw_error = torch.remainder(_yaw_from_quat(rel_quat) - ring_required + 0.5 * pr, pr) - 0.5 * pr
    return {
        "pos": rel_pos,
        "height": height,
        "lateral": rel_pos[:, :2].norm(dim=-1),
        "tilt": _tilt_from_quat(rel_quat),
        "depth": depth,
        "yaw_error": yaw_error,
    }


# =====================================================================================================================
# Reset event
# =====================================================================================================================


def reset_gearbox_pose(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_names: Sequence[str],
    carrier_name: str = "carrier",
    xy_range: float = 0.003,
    yaw_range_deg: float = 10.0,
):
    """Move the carrier and everything on it rigidly by one random planar offset and yaw per environment.

    Models a gearbox placed only roughly in its nominal spot. All listed assets are rotated about the carrier's
    default position, so the planets and sun stay on their posts and in mesh.
    """
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long) if not isinstance(env_ids, slice) else env_ids
    carrier = env.scene[carrier_name]
    origins = env.scene.env_origins[ids]
    center = carrier.data.default_root_pose.torch[ids][:, :3] + origins
    k = center.shape[0]
    dxy = (torch.rand(k, 2, device=env.device) * 2.0 - 1.0) * xy_range
    yaw = (torch.rand(k, device=env.device) * 2.0 - 1.0) * math.radians(yaw_range_deg)
    zeros = torch.zeros_like(yaw)
    q_yaw = torch.stack([zeros, zeros, torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)], dim=-1)
    shift = torch.cat([dxy, zeros.unsqueeze(-1)], dim=-1)
    for name in asset_names:
        asset = env.scene[name]
        default = asset.data.default_root_pose.torch[ids]
        pos = center + math_utils.quat_apply(q_yaw, default[:, :3] + origins - center) + shift
        quat = math_utils.quat_mul(q_yaw, default[:, 3:7])
        asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=ids)
        asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(k, 6, device=env.device), env_ids=ids)


# =====================================================================================================================
# Observations
# =====================================================================================================================


def _term(env: ManagerBasedEnv, action_name: str) -> RimGraspInsertionAction:
    return env.action_manager.get_term(action_name)  # type: ignore[return-value]


def tcp_wrench(
    env: ManagerBasedEnv, action_name: str = "ring", force_scale: float = 10.0, torque_scale: float = 0.5
) -> torch.Tensor:
    """Contact wrench on the ring about the TCP, as a wrist F/T sensor would measure it (world axes).

    Force = net contact force. Torque = sum over filtered contact partners of ``(contact point - TCP) x force``,
    using the sensor's per-partner average contact points. Scaled and clipped to ``[-5, 5]``. Shape ``(N, 6)``.
    """
    term = _term(env, action_name)
    data = term._sensor.data
    force = term.contact_force_w()
    torque = torch.zeros_like(force)
    matrix, points = data.force_matrix_w, data.contact_pos_w
    if matrix is not None and points is not None:
        f = matrix.torch[:, 0]  # (N, partners, 3)
        c = points.torch[:, 0]  # (N, partners, 3); NaN where there is no contact
        lever = torch.nan_to_num(c - term.tcp_pos_w.unsqueeze(1), nan=0.0)
        torque = torch.linalg.cross(lever, f, dim=-1).sum(dim=1)
    w = torch.cat([force / force_scale, torque / torque_scale], dim=-1)
    return w.clamp(-5.0, 5.0)


def tcp_pose_rel(
    env: ManagerBasedEnv, action_name: str = "ring", pos_scale: float = 0.01, rot_scale: float = 0.1
) -> torch.Tensor:
    """TCP position [/1 cm] and rotation (axis-angle) [/0.1 rad] relative to the episode start. Shape ``(N, 6)``."""
    dpos, drot = _term(env, action_name).tcp_pose_rel
    return torch.cat([dpos / pos_scale, drot / rot_scale], dim=-1)


def carrier_pose_offset(
    env: ManagerBasedEnv, carrier_cfg: SceneEntityCfg = CARRIER_CFG, pos_scale: float = 0.01
) -> torch.Tensor:
    """Privileged: carrier position offset from its nominal pose [/1 cm], yaw and tilt [rad]. Shape ``(N, 5)``."""
    carrier = env.scene[carrier_cfg.name]
    nominal = carrier.data.default_root_pose.torch
    dpos = carrier.data.root_pos_w.torch - (nominal[:, :3] + env.scene.env_origins)
    q = carrier.data.root_quat_w.torch
    return torch.cat([dpos / pos_scale, _yaw_from_quat(q).unsqueeze(-1), _tilt_from_quat(q).unsqueeze(-1)], dim=-1)


def ring_in_carrier(env: ManagerBasedEnv, pos_scale: float = 0.01) -> torch.Tensor:
    """Privileged: ring position above its seat in the carrier frame [/1 cm], tilt [rad] and yaw error
    [tooth pitches]. Shape ``(N, 5)``."""
    s = ring_carrier_state(env)
    pitch = 2.0 * math.pi / gb.RING_NUM_TEETH
    seated = torch.zeros_like(s["pos"])
    seated[:, 2] = gb.RING_SEAT_Z
    return torch.cat(
        [
            (s["pos"] - seated) / pos_scale,
            s["tilt"].unsqueeze(-1),
            (s["yaw_error"] / pitch).unsqueeze(-1),
        ],
        dim=-1,
    )


# =====================================================================================================================
# Rewards
# =====================================================================================================================


def ring_insertion_progress(env: ManagerBasedRLEnv, action_name: str = "ring") -> torch.Tensor:
    """Carrier-relative insertion depth gained this step (sums to the total depth; stalling pays nothing)."""
    return _term(env, action_name).depth_progress


def ring_seated(
    env: ManagerBasedRLEnv, height_tol: float = 0.001, lateral_tol: float = 0.0015, tilt_tol_deg: float = 1.5
) -> torch.Tensor:
    """1 when the ring sits on the carrier: low enough, centered and level (in the carrier frame)."""
    s = ring_carrier_state(env)
    ok = (s["height"] < height_tol) & (s["lateral"] < lateral_tol) & (s["tilt"] < math.radians(tilt_tol_deg))
    return ok.float()


def ring_lateral_error(env: ManagerBasedRLEnv, scale: float = 0.005) -> torch.Tensor:
    """Ring axis offset from the carrier axis, normalized by ``scale`` [m] (dense shaping)."""
    return ring_carrier_state(env)["lateral"] / scale


def carrier_motion(
    env: ManagerBasedRLEnv, carrier_cfg: SceneEntityCfg = CARRIER_CFG, speed_scale: float = 0.01
) -> torch.Tensor:
    """Carrier speed (linear [/1 cm/s] plus angular [rad/s]): penalizes pushing the gearbox around."""
    carrier = env.scene[carrier_cfg.name]
    lin = carrier.data.root_lin_vel_w.torch.norm(dim=-1) / speed_scale
    ang = carrier.data.root_ang_vel_w.torch.norm(dim=-1)
    return lin + ang


def ring_excess_force(env: ManagerBasedRLEnv, action_name: str = "ring", force_ok: float = 15.0) -> torch.Tensor:
    """Contact force on the ring above ``force_ok``, normalized by ``force_ok``."""
    force = _term(env, action_name).contact_force_w().norm(dim=-1)
    return torch.relu(force - force_ok) / force_ok


# =====================================================================================================================
# Terminations
# =====================================================================================================================


def ring_seated_termination(
    env: ManagerBasedRLEnv, height_tol: float = 0.001, lateral_tol: float = 0.0015, tilt_tol_deg: float = 1.5
) -> torch.Tensor:
    """Success: the ring is seated (see :func:`ring_seated`)."""
    return ring_seated(env, height_tol, lateral_tol, tilt_tol_deg).bool()


def carrier_displaced(
    env: ManagerBasedRLEnv,
    carrier_cfg: SceneEntityCfg = CARRIER_CFG,
    max_distance: float = 0.03,
    max_tilt_deg: float = 10.0,
) -> torch.Tensor:
    """Failure: the gearbox was pushed too far from its nominal spot or tipped over."""
    carrier = env.scene[carrier_cfg.name]
    nominal = carrier.data.default_root_pose.torch[:, :3] + env.scene.env_origins
    dist = (carrier.data.root_pos_w.torch[:, :2] - nominal[:, :2]).norm(dim=-1)
    tilt = _tilt_from_quat(carrier.data.root_quat_w.torch)
    return (dist > max_distance) | (tilt > math.radians(max_tilt_deg))
