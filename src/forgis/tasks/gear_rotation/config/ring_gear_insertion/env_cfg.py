# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ring gear insertion: learn the end-effector yaw that slides the ring gear down around the four planet gears.

Same scheme as the sun gear insertion task: the held ring gear is a kinematic body moved by
:class:`~forgis.tasks.gear_rotation.mdp.GearInsertionAction` (scripted force-limited descent, policy controls
only the yaw rate). The sun gear is already assembled (dynamic, meshed with the planets), so the planets turn
together and the ring must find their common tooth phase. The episode succeeds when the ring reaches the
carrier plate.
"""

from __future__ import annotations

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from forgis.assets.gearbox import (
    CARRIER_POS,
    RING_ALIGNED_YAW_DEG,
    RING_INSERTED_Z,
    RING_INSERTION_START_Z,
    RING_INSERTION_XY,
    RING_NUM_TEETH,
    build_carrier_cfg,
    build_planet_gear_cfg,
    build_ring_gear_cfg,
    build_sun_gear_cfg,
)
from forgis.tasks.balance.config.sun_gear.env_cfg import BalanceSceneCfg

from ... import mdp
from ..sun_gear_insertion.env_cfg import PLANET_NAMES, EventCfg, RewardsCfg, TerminationsCfg


@configclass
class RingGearInsertionSceneCfg(BalanceSceneCfg):
    """Carrier, four planets and the sun gear assembled; the ring gear hovers above, held by the end effector."""

    # The arm is not simulated in this task: the end effector is the kinematic ring gear itself.
    robot = None

    carrier: AssetBaseCfg = build_carrier_cfg()
    sun_gear: RigidObjectCfg = build_sun_gear_cfg()
    planet_gear_0: RigidObjectCfg = build_planet_gear_cfg(0)
    planet_gear_1: RigidObjectCfg = build_planet_gear_cfg(1)
    planet_gear_2: RigidObjectCfg = build_planet_gear_cfg(2)
    planet_gear_3: RigidObjectCfg = build_planet_gear_cfg(3)
    ring_gear: RigidObjectCfg = build_ring_gear_cfg(
        kinematic=True,
        contact_sensors=True,
        pos=(RING_INSERTION_XY[0], RING_INSERTION_XY[1], RING_INSERTION_START_Z),
    )

    # Contact forces on the ring; the filter gives per-planet forces (used to estimate the axis torque).
    ring_gear_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/RingGear",
        filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/PlanetGear{i}" for i in range(4)],
        history_length=0,
    )


@configclass
class ActionsCfg:
    """Yaw rate of the end effector (1-D); descent and centering are scripted."""

    gear = mdp.GearInsertionActionCfg(
        asset_name="ring_gear",
        contact_sensor_name="ring_gear_contact",
        target_xy=RING_INSERTION_XY,
        start_z=RING_INSERTION_START_Z,
        inserted_z=RING_INSERTED_Z,
        num_teeth=RING_NUM_TEETH,
        aligned_yaw_deg=RING_ALIGNED_YAW_DEG,
        yaw_offset_range_deg=180.0 / RING_NUM_TEETH,
        # The ring's tooth pitch is 6.3 deg (vs 18.9 deg for the sun) and 0.5 deg off already collides,
        # so turn more slowly.
        max_yaw_rate_deg=15.0,
    )


@configclass
class ObservationsCfg:
    """Actor sees only what the real robot can measure; the critic also gets the yaw alignment error."""

    @configclass
    class PolicyCfg(ObsGroup):
        wrench = ObsTerm(
            func=mdp.wrist_wrench,
            # Contacts sit on the ring's pitch circle (57 mm = 1.5 x the 38 mm planet orbit).
            params={"planet_names": PLANET_NAMES, "lever_ratio": 1.5, "torque_scale": 0.6},
        )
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
class RingGearInsertionEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-based RL environment for force-guided ring gear insertion (yaw-only policy)."""

    sim: SimulationCfg = SimulationCfg(dt=1.0 / 120.0, render_interval=2)
    scene: RingGearInsertionSceneCfg = RingGearInsertionSceneCfg(num_envs=64, env_spacing=2.5)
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
        self.viewer.eye = (CARRIER_POS[0] + 0.3, CARRIER_POS[1] - 0.3, CARRIER_POS[2] + 0.25)
        self.viewer.lookat = (CARRIER_POS[0], CARRIER_POS[1], CARRIER_POS[2] + 0.02)
