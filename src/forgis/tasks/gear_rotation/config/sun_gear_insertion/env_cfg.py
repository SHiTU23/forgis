# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sun gear insertion: learn the end-effector yaw that meshes the sun gear with the four planet gears.

The sun gear is held rigidly by the end effector, modeled as a kinematic body (see
:class:`~forgis.tasks.gear_rotation.mdp.SunGearInsertionAction`). A scripted, force-limited descent pushes it
down along the carrier axis; the policy only outputs the yaw rate. It observes the contact wrench (as a wrist
force/torque sensor would), the insertion depth and how far it has turned. The episode succeeds when the gear
reaches the carrier plate.
"""

from __future__ import annotations

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from forgis.assets.gearbox import (
    CARRIER_POS,
    GEAR_NUM_TEETH,
    SUN_ALIGNED_YAW_DEG,
    SUN_INSERTED_Z,
    SUN_INSERTION_START_Z,
    SUN_INSERTION_XY,
    build_carrier_cfg,
    build_planet_gear_cfg,
    build_sun_gear_cfg,
)
from forgis.tasks.balance.config.sun_gear.env_cfg import BalanceSceneCfg

from ... import mdp

PLANET_NAMES = ("planet_gear_0", "planet_gear_1", "planet_gear_2", "planet_gear_3")


@configclass
class SunGearInsertionSceneCfg(BalanceSceneCfg):
    """Cell plates with the carrier and four planet gears; the sun gear hovers above, held by the end effector."""

    # The arm is not simulated in this task: the end effector is the kinematic sun gear itself.
    robot = None

    carrier: AssetBaseCfg = build_carrier_cfg()
    sun_gear: RigidObjectCfg = build_sun_gear_cfg(
        kinematic=True,
        contact_sensors=True,
        pos=(SUN_INSERTION_XY[0], SUN_INSERTION_XY[1], SUN_INSERTION_START_Z),
    )
    planet_gear_0: RigidObjectCfg = build_planet_gear_cfg(0)
    planet_gear_1: RigidObjectCfg = build_planet_gear_cfg(1)
    planet_gear_2: RigidObjectCfg = build_planet_gear_cfg(2)
    planet_gear_3: RigidObjectCfg = build_planet_gear_cfg(3)

    # Contact forces on the sun gear; the filter gives per-planet forces (used to estimate the axis torque).
    sun_gear_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/SunGear",
        filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/PlanetGear{i}" for i in range(4)],
        history_length=0,
    )


@configclass
class ActionsCfg:
    """Yaw rate of the end effector (1-D); descent and centering are scripted."""

    gear = mdp.SunGearInsertionActionCfg(
        asset_name="sun_gear",
        contact_sensor_name="sun_gear_contact",
        target_xy=SUN_INSERTION_XY,
        start_z=SUN_INSERTION_START_Z,
        inserted_z=SUN_INSERTED_Z,
        num_teeth=GEAR_NUM_TEETH,
        aligned_yaw_deg=SUN_ALIGNED_YAW_DEG,
    )


@configclass
class ObservationsCfg:
    """Actor sees only what the real robot can measure; the critic also gets the yaw alignment error."""

    @configclass
    class PolicyCfg(ObsGroup):
        wrench = ObsTerm(func=mdp.wrist_wrench, params={"planet_names": PLANET_NAMES})
        depth = ObsTerm(func=mdp.insertion_depth)
        yaw_travel = ObsTerm(func=mdp.yaw_travel)
        last_action = ObsTerm(func=mdp.last_action, params={"action_name": "gear"})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        yaw_error = ObsTerm(func=mdp.yaw_alignment_error)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Put the planets back on their posts in the assembled phase (the action term resets the sun gear)."""

    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset")


@configclass
class RewardsCfg:
    """Go down as far and as fast as possible without pushing hard; big bonus for full insertion."""

    progress = RewTerm(func=mdp.insertion_progress, weight=10.0)
    inserted = RewTerm(func=mdp.gear_inserted, weight=20.0)
    excess_force = RewTerm(func=mdp.excess_contact_force, weight=-0.5, params={"force_ok": 10.0})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)


@configclass
class TerminationsCfg:
    """Success when inserted; otherwise time out."""

    inserted = DoneTerm(func=mdp.gear_inserted_termination)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class SunGearInsertionEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-based RL environment for force-guided sun gear insertion (yaw-only policy)."""

    sim: SimulationCfg = SimulationCfg(dt=1.0 / 120.0, render_interval=2)
    scene: SunGearInsertionSceneCfg = SunGearInsertionSceneCfg(num_envs=64, env_spacing=2.5)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        """Configure simulation timing, episode length, and default viewer camera."""
        self.decimation = 2
        self.episode_length_s = 6.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        # Close-up of the gearbox.
        self.viewer.eye = (CARRIER_POS[0] + 0.25, CARRIER_POS[1] - 0.25, CARRIER_POS[2] + 0.2)
        self.viewer.lookat = (CARRIER_POS[0], CARRIER_POS[1], CARRIER_POS[2] + 0.02)
