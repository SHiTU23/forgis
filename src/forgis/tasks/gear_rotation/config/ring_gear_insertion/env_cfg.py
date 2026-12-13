# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ring gear insertion with a rim grasp onto a free-standing gearbox.

- The gripper pinches the ring's wall (one finger inside, one outside) at 45 deg, between two planets. The ring is
  modeled as a kinematic body rigidly attached to the tool center point (TCP) on its rim, so rotations pivot there.
- The policy outputs a 6-D TCP velocity (x, y, z, rotation about world x, y, z through the TCP). A contact-force
  limit makes the TCP retreat along the contact force, and a workspace box and tilt limit bound the motion.
- The carrier (assembly plate) is a free rigid body on the table, placed only roughly (a few mm / degrees); the
  sun and planets move with it. Pushing the ring sideways can slide or tip the whole gearbox.
- The actor observes only robot-measurable signals: the wrench about the TCP, the TCP pose relative to its start
  and its last action. The critic also observes the carrier pose and the ring pose in the carrier frame.
- Success: the ring seated on the carrier (low, centered and level in the carrier frame). Failure: the gearbox
  pushed more than 3 cm or tipped more than 10 deg.
"""

from __future__ import annotations

from isaaclab.assets import RigidObjectCfg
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
    RING_ALIGNED_YAW_DEG,
    RING_GRIP_OFFSET,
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

GEARBOX_ASSETS = ("carrier", "sun_gear", "planet_gear_0", "planet_gear_1", "planet_gear_2", "planet_gear_3")


@configclass
class RingGearInsertionSceneCfg(BalanceSceneCfg):
    """Free-standing gearbox (carrier, sun, four planets) on the plateau; the ring hangs from the rim grasp."""

    # The arm is not simulated in this task: the end effector is the kinematic ring gear itself.
    robot = None

    carrier: RigidObjectCfg = build_carrier_cfg(dynamic=True)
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

    # Contacts on the ring, per partner (planets and carrier), with average contact points for the TCP torque.
    ring_gear_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/RingGear",
        filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/PlanetGear{i}" for i in range(4)] + ["{ENV_REGEX_NS}/Carrier"],
        track_contact_points=True,
        history_length=0,
    )


@configclass
class ActionsCfg:
    """6-D TCP velocity (x, y, z, rotations about world x, y, z through the rim-grasp TCP)."""

    ring = mdp.RimGraspInsertionActionCfg(
        asset_name="ring_gear",
        carrier_name="carrier",
        contact_sensor_name="ring_gear_contact",
        grip_offset=RING_GRIP_OFFSET,
        nominal_ring_pos=(RING_INSERTION_XY[0], RING_INSERTION_XY[1], RING_INSERTION_START_Z),
        nominal_yaw_deg=RING_ALIGNED_YAW_DEG,
        start_yaw_range_deg=180.0 / RING_NUM_TEETH,
    )


@configclass
class ObservationsCfg:
    """Actor: robot-measurable signals only. Critic: plus carrier pose and ring pose in the carrier frame."""

    @configclass
    class PolicyCfg(ObsGroup):
        wrench = ObsTerm(func=mdp.tcp_wrench, params={"action_name": "ring"})
        tcp_pose = ObsTerm(func=mdp.tcp_pose_rel, params={"action_name": "ring"})
        last_action = ObsTerm(func=mdp.last_action, params={"action_name": "ring"})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        carrier_pose = ObsTerm(func=mdp.carrier_pose_offset)
        ring_in_carrier = ObsTerm(func=mdp.ring_in_carrier)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Reset everything, then place the whole gearbox at a random offset around its nominal spot."""

    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    place_gearbox = EventTerm(
        func=mdp.reset_gearbox_pose,
        mode="reset",
        params={"asset_names": GEARBOX_ASSETS, "xy_range": 0.003, "yaw_range_deg": 10.0},
    )


@configclass
class RewardsCfg:
    """Insert (relative to the carrier) without shoving the gearbox around or pushing hard."""

    progress = RewTerm(func=mdp.ring_insertion_progress, weight=10.0, params={"action_name": "ring"})
    seated = RewTerm(func=mdp.ring_seated, weight=30.0)
    lateral = RewTerm(func=mdp.ring_lateral_error, weight=-0.05)
    carrier_motion = RewTerm(func=mdp.carrier_motion, weight=-0.2)
    excess_force = RewTerm(func=mdp.ring_excess_force, weight=-0.5, params={"action_name": "ring"})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)


@configclass
class TerminationsCfg:
    """Success when seated; failure when the gearbox is pushed away or tipped; otherwise time out."""

    inserted = DoneTerm(func=mdp.ring_seated_termination)
    carrier_displaced = DoneTerm(func=mdp.carrier_displaced)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class RingGearInsertionEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-based RL environment for rim-grasp ring gear insertion onto a free-standing gearbox."""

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
        self.episode_length_s = 12.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        # Close-up of the gearbox.
        self.viewer.eye = (CARRIER_POS[0] + 0.3, CARRIER_POS[1] - 0.3, CARRIER_POS[2] + 0.25)
        self.viewer.lookat = (CARRIER_POS[0], CARRIER_POS[1], CARRIER_POS[2] + 0.02)
