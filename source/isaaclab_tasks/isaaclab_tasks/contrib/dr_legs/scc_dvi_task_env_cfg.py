# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Restore the archived DR Legs DVI task while using upstream Kamino SCC."""

import math
import os

from isaaclab_newton.sensors import ContactSensorCfg

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

import isaaclab_tasks.contrib.dr_legs.mdp as mdp

from . import scc_dvi_task_mdp
from .agents.rsl_rl_ppo_cfg import DrLegsHoldPosePPORunnerCfg
from .hold_pose_env_cfg import ActionsCfg, EventCfg, ObservationsCfg
from .scc_walk_env_cfg import DrLegsSCCWalkEnvCfg


@configclass
class ArchivedWalkObservationsCfg(ObservationsCfg):
    """Original actor observations and one-harmonic gait clock."""

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": 1.0})

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObservationsCfg.CriticCfg):
        joint_vel_rel = ObsTerm(func=scc_dvi_task_mdp.AllRevoluteJointVelocities, scale=0.2)

    critic: CriticCfg = CriticCfg()


@configclass
class DrLegsSCCDviTaskEnvCfg(DrLegsSCCWalkEnvCfg):
    """Use the archived task contract and explicitly mapped constraint recovery."""

    observations: ArchivedWalkObservationsCfg = ArchivedWalkObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.class_type = "isaaclab.envs:ManagerBasedRLEnv"
        self.scene.robot.spawn.usd_path = os.environ["DR_LEGS_SCC_DVI_ASSET"]
        self.scene.robot.articulation_root_prim_path = "/RigidBodies/pelvis"
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.28)
        self.scene.contact_forces = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/RigidBodies/foot_[^/]*", history_length=3, track_air_time=True
        )
        driven = self.scene.robot.actuators["driven_joints"]
        driven.stiffness = 5.0
        driven.damping = 0.2
        driven.armature = 0.0
        driven.joint_velocity_limit = None
        self.scene.robot.actuators["passive_joints"].joint_velocity_limit = None
        self.actions.joint_pos.scale = 0.3
        self.events.reset_base.params.update(pose_range={}, velocity_range={})
        self.terminations.abnormal_joint_velocity = None
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.ranges.heading = (-math.pi, math.pi)

        rewards = self.rewards
        rewards.termination_penalty = None
        rewards.survival.weight = 10.0
        rewards.track_lin_vel_xy.weight = 5.0
        rewards.track_lin_vel_xy.params["std"] = math.sqrt(0.125)
        rewards.track_ang_vel_z.weight = 2.0
        rewards.track_ang_vel_z.params["std"] = math.sqrt(0.5)
        rewards.root_orientation.weight = 5.0
        rewards.foot_clearance.weight = 5.0
        rewards.feet_parallel.weight = 2.0
        rewards.feet_flat.weight = 2.0
        rewards.torques.params.update(stiffness=5.0, damping=0.2)
        rewards.contact_matching.params["gait_period"] = 1.0
        rewards.contact_matching.func = scc_dvi_task_mdp.contact_matching
        rewards.feet_touchdown_vel.func = scc_dvi_task_mdp.feet_touchdown_vel
        rewards.foot_clearance.params["gait_period"] = 1.0
        # This term returns zero and records task metrics only.
        rewards.success_rate.params["gait_period"] = 1.0

        self.sim.physics.default_shape_cfg.gap = 0.005
        constraints = self.sim.physics.solver_cfg.constraints
        # Original DVI bias: phi / (dt + alpha), where archived alpha=0.
        constraints.joint_recovery_time = 0.0
        constraints.joint_recovery_speed = 100000.0
        constraints.limit_recovery_time = 0.0
        constraints.limit_recovery_speed = 0.5
        constraints.contact_recovery_time = 0.0
        constraints.contact_recovery_speed = 1.0
        constraints.delta = 0.0
        constraints.contact_compliance = False
        constraints.limit_compliance = False
        self.sim.physics.solver_cfg.max_contacts_per_world = 64
        self.sim.physics.solver_cfg.dynamics_solver_cfg.max_alternating_iterations = 4
        self.sim.physics.solver_cfg.dynamics_solver_cfg.inequality_sweeps_per_iteration = 10


@configclass
class DrLegsSCCDviTaskPPORunnerCfg(DrLegsHoldPosePPORunnerCfg):
    """Original PPO exploration and action contract, trained from scratch."""

    clip_actions = None
    experiment_name = "dr_legs_scc_dvi_task"
