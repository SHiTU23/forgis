# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gear rotation environment: UR12e + Robotiq 2F-140 cell with an assembled 130 mm planetary gearbox."""

from __future__ import annotations

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from forgis.assets.gearbox import (
    CARRIER_POS,
    build_carrier_cfg,
    build_planet_gear_cfg,
    build_ring_gear_cfg,
    build_sun_gear_cfg,
)
from forgis.assets.ur12e_cell import UR12E_ARM_JOINT_NAMES
from forgis.tasks.balance.config.sun_gear.env_cfg import BalanceSceneCfg

from ... import mdp


@configclass
class GearRotationSceneCfg(BalanceSceneCfg):
    """Forgis cell (ground, light, base plate, plateau, UR12e) plus the assembled gearbox on the plateau.

    The carrier plate is a static collider. The sun, the four planets and the ring gear are dynamic rigid bodies:
    the planets sit on the carrier posts, the sun in the middle and the ring around them on the carrier plate,
    all phased so their teeth mesh.
    """

    carrier: AssetBaseCfg = build_carrier_cfg()
    sun_gear: RigidObjectCfg = build_sun_gear_cfg()
    planet_gear_0: RigidObjectCfg = build_planet_gear_cfg(0)
    planet_gear_1: RigidObjectCfg = build_planet_gear_cfg(1)
    planet_gear_2: RigidObjectCfg = build_planet_gear_cfg(2)
    planet_gear_3: RigidObjectCfg = build_planet_gear_cfg(3)
    ring_gear: RigidObjectCfg = build_ring_gear_cfg()


@configclass
class ActionsCfg:
    """Joint position control for the 6-DOF UR12e arm + binary open/close for the Robotiq 2F-140."""

    arm_action: ActionTerm = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(UR12E_ARM_JOINT_NAMES),
        scale=0.5,
        use_default_offset=True,
    )
    gripper_action: ActionTerm = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["finger_joint"],
        open_command_expr={"finger_joint": 0.0},
        close_command_expr={"finger_joint": 0.7},
    )


@configclass
class ObservationsCfg:
    """Policy observation group (joint positions and velocities)."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Reset the gearbox to its assembled pose and the robot around its ready pose."""

    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.02, 0.02),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class RewardsCfg:
    """Minimal baseline reward terms (to be extended with gear rotation rewards)."""

    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)


@configclass
class TerminationsCfg:
    """Episode timeout termination."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class GearRotationEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-based RL environment for rotating gears of the assembled planetary gearbox."""

    sim: SimulationCfg = SimulationCfg(dt=1.0 / 120.0, render_interval=2)
    scene: GearRotationSceneCfg = GearRotationSceneCfg(num_envs=1, env_spacing=4.5)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        """Configure simulation timing, episode length, and default viewer camera."""
        self.decimation = 2
        self.episode_length_s = 12.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        # Frame the camera on the gearbox in front of the robot.
        self.viewer.eye = (CARRIER_POS[0] + 0.9, CARRIER_POS[1] - 0.9, CARRIER_POS[2] + 0.7)
        self.viewer.lookat = (CARRIER_POS[0], CARRIER_POS[1], CARRIER_POS[2])
