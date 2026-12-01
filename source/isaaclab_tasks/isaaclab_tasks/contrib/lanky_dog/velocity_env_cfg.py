# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flat-ground velocity tracking for the full Lanky Dog model.

This is a local locomotion task using Isaac Lab's velocity-tracking terms. The
upstream rcp-lab PR supplies the robot and hold-pose task, not this walking task.
"""

from isaaclab.envs import mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from isaaclab_tasks.core.velocity import mdp as velocity_mdp

from .hold_pose_env_cfg import LankyDogFullHoldPoseEnvCfg, ObservationsCfg, RewardsCfg


@configclass
class CommandsCfg:
    """Forward walking and turning commands in the robot's body frame."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.05,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(lin_vel_x=(0.2, 0.8), lin_vel_y=(0.0, 0.0), ang_vel_z=(-0.5, 0.5)),
    )


@configclass
class WalkingObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=UniformNoiseCfg(n_min=-0.1, n_max=0.1))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

    policy: PolicyCfg = PolicyCfg()


@configclass
class WalkingRewardsCfg(RewardsCfg):
    """Track commands while penalizing vertical motion, tilt, and foot sliding."""

    alive = None
    lin_vel = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.5, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": 0.5}
    )
    feet_air_time = RewTerm(
        func=velocity_mdp.feet_air_time,
        weight=0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_FOOT"),
            "command_name": "base_velocity",
            "threshold": 0.5,
        },
    )
    feet_slide = RewTerm(
        func=velocity_mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_FOOT"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_FOOT"),
        },
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_HIP_PITCH_LINK", ".*_SHOULDER_PITCH_LINK"]),
            "threshold": 1.0,
        },
    )


@configclass
class LankyDogFullFlatEnvCfg(LankyDogFullHoldPoseEnvCfg):
    """Learn forward walking and turning with the full four-bar-linkage model."""

    episode_length_s: float = 20.0
    observations: WalkingObservationsCfg = WalkingObservationsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: WalkingRewardsCfg = WalkingRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.contact_forces.track_air_time = True
        self.rewards.joint_pos_deviation.weight = -0.1
        self.rewards.policy_action_rate.weight = -0.02
        self.rewards.policy_action_rate2.weight = -0.01
        self.events.push_robot.interval_range_s = (10.0, 15.0)
