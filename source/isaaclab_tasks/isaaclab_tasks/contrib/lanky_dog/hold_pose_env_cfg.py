# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Hold-pose task adapted from disneyresearch/rcp-lab PR #55 for Newton SolverDVI."""

from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.sensors import ContactSensorCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg
from isaaclab.visualizers import VisualizerCfg

from isaaclab_assets.robots.lanky_dog import (
    LANKY_DOG_FULL_CFG,
    LANKY_DOG_FULL_MOTORS,
    LANKY_DOG_SERIAL_CFG,
    LANKY_DOG_SERIAL_JOINTS,
)

from . import mdp


@configclass
class LankyDogSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)))
    robot = replace(LANKY_DOG_SERIAL_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, update_period=0.004)
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    )


@configclass
class ActionsCfg:
    joint_pos = mdp.LankyDogJointPositionActionCfg(
        asset_name="robot",
        joint_names=LANKY_DOG_SERIAL_JOINTS,
        scale={
            ".*HIP_ROLL": 0.32,
            ".*HIP_PITCH": 0.75,
            ".*KNEE_PITCH": 0.61,
            ".*ANKLE_PITCH": 0.66,
            ".*SHOULDER_ROLL": 0.44,
            ".*SHOULDER_PITCH": 0.44,
            ".*ELBOW_PITCH": 0.44,
            ".*WRIST_PITCH": 0.44,
        },
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2))
        joint_pos = ObsTerm(func=mdp.measured_joint_position)
        joint_vel = ObsTerm(func=mdp.estimated_joint_velocity)
        setpoint_hist = ObsTerm(func=mdp.setpoint_history)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LANKY_DOG_SERIAL_JOINTS, preserve_order=True)},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LANKY_DOG_SERIAL_JOINTS, preserve_order=True)},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
    randomize_rigid_body_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "operation": "scale",
            "distribution": "uniform",
            "mass_distribution_params": (0.9, 1.1),
            "recompute_inertia": True,
        },
    )
    randomize_joint_parameters = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "operation": "scale",
            "distribution": "uniform",
            "armature_distribution_params": (0.8, 1.2),
        },
    )
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.4, 0.8),
            "dynamic_friction_range": (0.4, 0.8),
            "restitution_range": (0.0, 0.2),
            "num_buckets": 64,
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.2, 0.2)},
            "velocity_range": {
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2),
                "z": (-0.1, 0.1),
                "roll": (-0.2, 0.2),
                "pitch": (-0.2, 0.2),
                "yaw": (-0.4, 0.4),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.25, 0.25), "velocity_range": (-1.0, 1.0)},
    )
    reset_linkage_joints: EventTerm | None = None
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class RewardsCfg:
    alive = RewTerm(func=mdp.is_alive, weight=10.0)
    flat_orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    lin_vel = RewTerm(func=mdp.zero_base_linear_velocity, weight=-1.0)
    ang_vel = RewTerm(func=mdp.zero_base_angular_velocity, weight=-0.5)
    joint_vel = RewTerm(
        func=mdp.clipped_joint_velocity,
        weight=-1e-2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LANKY_DOG_SERIAL_JOINTS, preserve_order=True)},
    )
    joint_torque = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LANKY_DOG_SERIAL_JOINTS, preserve_order=True)},
    )
    joint_accel = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-8,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LANKY_DOG_SERIAL_JOINTS, preserve_order=True)},
    )
    policy_action_rate = RewTerm(func=mdp.setpoint_rate, weight=-0.1, params={"order": 1})
    policy_action_rate2 = RewTerm(func=mdp.setpoint_rate, weight=-0.1, params={"order": 2})
    joint_pos_deviation = RewTerm(
        func=mdp.clipped_joint_position_error,
        weight=-2.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LANKY_DOG_SERIAL_JOINTS, preserve_order=True)},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="PELVIS"), "threshold": 1.0},
    )
    bad_ori_proj_gravity = DoneTerm(func=mdp.scheduled_bad_orientation)


@configclass
class LankyDogHoldPoseEnvCfg(ManagerBasedRLEnvCfg):
    """Serial Lanky Dog hold pose, with Jacobi contacts by default."""

    decimation: int = 5
    episode_length_s: float = 10.0
    scene: LankyDogSceneCfg = LankyDogSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    sim: SimulationCfg = SimulationCfg(
        dt=0.004,
        render_interval=5,
        use_newton_actuators=False,
        physics=NewtonCfg(),
        default_visualizer_cfg=VisualizerCfg(eye=(4.0, 0.0, 2.5), lookat=(0.0, 0.0, 0.6)),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="max",
            restitution_combine_mode="max",
            static_friction=0.0,
            dynamic_friction=0.0,
            restitution=0.0,
        ),
    )

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 1
        self.events.randomize_rigid_body_mass = None
        self.events.randomize_joint_parameters = None
        self.events.physics_material.params["static_friction_range"] = (0.6, 0.6)
        self.events.physics_material.params["dynamic_friction_range"] = (0.6, 0.6)
        self.events.push_robot = None


@configclass
class LankyDogFullHoldPoseEnvCfg(LankyDogHoldPoseEnvCfg):
    """Full Lanky Dog with four-bar wrists and ankles, driven by 16 motors."""

    def __post_init__(self):
        self.scene.robot = replace(LANKY_DOG_FULL_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.joint_names = LANKY_DOG_FULL_MOTORS
        scales = self.actions.joint_pos.scale
        scales[".*WRIST_MOTOR_CRANK"] = scales.pop(".*WRIST_PITCH")
        scales[".*ANKLE_MOTOR_CRANK"] = scales.pop(".*ANKLE_PITCH")
        for term in (
            self.observations.critic.joint_pos,
            self.observations.critic.joint_vel,
            self.rewards.joint_vel,
            self.rewards.joint_torque,
            self.rewards.joint_accel,
            self.rewards.joint_pos_deviation,
        ):
            term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=LANKY_DOG_FULL_MOTORS, preserve_order=True)
        self.events.reset_robot_joints.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_ROLL", ".*_SHOULDER_PITCH", ".*_ELBOW_PITCH", ".*_HIP_PITCH", ".*_KNEE_PITCH"]
        )
        self.events.reset_linkage_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=[
                        ".*_MOTOR_CRANK",
                        ".*_CRANK_ROCKER",
                        ".*_WRIST_PITCH",
                        ".*_ANKLE_PITCH",
                        ".*_ROCKER_LINK",
                    ],
                ),
                "position_range": (0.0, 0.0),
                "velocity_range": (0.0, 0.0),
            },
        )
