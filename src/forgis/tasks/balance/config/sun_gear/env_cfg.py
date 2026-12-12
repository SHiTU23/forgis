# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab 3.0 environment configuration for the Forgis UR12e + Robotiq 2F-140 cell."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from forgis.assets.ur12e_cell import (
    BASE_PLATE_POS,
    BASE_PLATE_SIZE,
    GROUND_PLANE_Z,
    PLATEAU_POS,
    PLATEAU_SIZE,
    UR12E_ARM_JOINT_NAMES,
    build_ur12e_robotiq_2f140_cfg,
)

from ... import mdp


@configclass
class BalanceSceneCfg(InteractiveSceneCfg):
    """UR12e + Robotiq 2F-140 cell: 0.4x0.4m base plate (20 mm) and +Y 2x2m plateau (+5 mm)."""

    # Ground plane flush underneath both the 20 mm base plate and 25 mm plateau (z = -0.020 m)
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, GROUND_PLANE_Z)),
    )

    # Lighting
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2500.0, color=(0.85, 0.85, 0.85)),
    )

    # Square base plate under the robot: 0.40 x 0.40 x 0.020 m, top surface at z = 0.000 m
    base_plate = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/BasePlate",
        spawn=sim_utils.CuboidCfg(
            size=BASE_PLATE_SIZE,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.22, 0.24, 0.27),
                metallic=0.7,
                roughness=0.35,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=BASE_PLATE_POS),
    )

    # Worktable plateau in +Y: 2.00 x 2.00 x 0.025 m, centered in X, top surface at z = +0.005 m
    plateau = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Plateau",
        spawn=sim_utils.CuboidCfg(
            size=PLATEAU_SIZE,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.72, 0.74, 0.76),
                metallic=0.1,
                roughness=0.55,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=PLATEAU_POS),
    )

    # UR12e (= UR10e kinematics) + Robotiq 2F-140 gripper with base at (0, 0, 0)
    robot: ArticulationCfg = build_ur12e_robotiq_2f140_cfg()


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
    """Reset robot joints around the default ready pose."""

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
    """Minimal baseline reward terms (ready to extend with gear-assembly rewards)."""

    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)


@configclass
class TerminationsCfg:
    """Episode timeout termination."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class BalanceEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-based RL environment for the Forgis UR12e + Robotiq 2F-140 cell."""

    sim: SimulationCfg = SimulationCfg(dt=1.0 / 120.0, render_interval=2)
    scene: BalanceSceneCfg = BalanceSceneCfg(num_envs=1, env_spacing=4.5)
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
        # Frame camera on the UR12e base (0,0,0), 0.4x0.4m base plate, and +Y 2x2m plateau
        self.viewer.eye = (2.2, -1.2, 1.5)
        self.viewer.lookat = (0.0, 0.8, 0.25)
