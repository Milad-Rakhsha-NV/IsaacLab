# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lanky Dog assets and Maxon motor parameters from disneyresearch/rcp-lab PR #55.

Prepare the separately distributed USD assets with scripts/tools/prepare_lanky_dog_assets.py.
ISAACLAB_LANKY_DOG_ASSET_DIR can select another directory containing the two model folders.
"""

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

LANKY_DOG_ASSET_REVISION = "23b70eaf3b0d2f7b16329ad9fb9d9d9ddba7602b"
LANKY_DOG_ASSET_DIR = Path(
    os.environ.get(
        "ISAACLAB_LANKY_DOG_ASSET_DIR",
        str(Path.home() / ".cache/isaaclab/lanky_dog" / LANKY_DOG_ASSET_REVISION),
    )
)

LANKY_DOG_SERIAL_JOINTS = [
    "LEFT_SHOULDER_ROLL",
    "LEFT_SHOULDER_PITCH",
    "LEFT_ELBOW_PITCH",
    "LEFT_WRIST_PITCH",
    "RIGHT_SHOULDER_ROLL",
    "RIGHT_SHOULDER_PITCH",
    "RIGHT_ELBOW_PITCH",
    "RIGHT_WRIST_PITCH",
    "LEFT_HIP_ROLL",
    "LEFT_HIP_PITCH",
    "LEFT_KNEE_PITCH",
    "LEFT_ANKLE_PITCH",
    "RIGHT_HIP_ROLL",
    "RIGHT_HIP_PITCH",
    "RIGHT_KNEE_PITCH",
    "RIGHT_ANKLE_PITCH",
]
LANKY_DOG_FULL_MOTORS = [
    "LEFT_SHOULDER_ROLL",
    "LEFT_SHOULDER_PITCH",
    "LEFT_ELBOW_PITCH",
    "RIGHT_SHOULDER_ROLL",
    "RIGHT_SHOULDER_PITCH",
    "RIGHT_ELBOW_PITCH",
    "LEFT_HIP_ROLL",
    "LEFT_HIP_PITCH",
    "LEFT_KNEE_PITCH",
    "RIGHT_HIP_ROLL",
    "RIGHT_HIP_PITCH",
    "RIGHT_KNEE_PITCH",
    "LEFT_WRIST_MOTOR_CRANK",
    "RIGHT_WRIST_MOTOR_CRANK",
    "LEFT_ANKLE_MOTOR_CRANK",
    "RIGHT_ANKLE_MOTOR_CRANK",
]
LANKY_DOG_PASSIVE_JOINTS = [
    "LEFT_WRIST_PITCH",
    "RIGHT_WRIST_PITCH",
    "LEFT_ANKLE_PITCH",
    "RIGHT_ANKLE_PITCH",
    "LEFT_WRIST_CRANK_ROCKER",
    "RIGHT_WRIST_CRANK_ROCKER",
    "LEFT_ANKLE_CRANK_ROCKER",
    "RIGHT_ANKLE_CRANK_ROCKER",
]
LANKY_DOG_LOOP_JOINTS = [
    "LEFT_WRIST_ROCKER_LINK",
    "RIGHT_WRIST_ROCKER_LINK",
    "LEFT_ANKLE_ROCKER_LINK",
    "RIGHT_ANKLE_ROCKER_LINK",
]


@configclass
class LankyDogActuatorCfg(ImplicitActuatorCfg):
    """Hybrid Maxon actuator, retaining the upstream simulation parameters.

    These are the PR's placeholder motor parameters, not identified hardware values.
    """

    class_type: str = "{DIR}.lanky_dog_actuator:LankyDogActuator"
    stiffness: float = 180.0
    damping: float = 24.0
    armature: float = 0.093
    joint_effort_limit: float = 280.0
    actuator_effort_limit: float = 280.0
    actuator_velocity_limit: float = 13.0
    saturation_effort: float = 140.0
    friction: float = 0.45
    friction_coulomb_torque: float = 0.1
    friction_viscous_coeff: float = 0.09
    friction_static_vel: float = 0.1
    backlash_range: tuple[float, float] = (6.98e-4, 8.73e-4)
    backlash_threshold: float = 0.25
    encoder_offset_max: float = 0.02
    pos_noise_sigma: float = 5.0e-4
    vel_noise_sigma: float = 0.1


def _robot_cfg(model: str, joint_ordering: list[str], actuators: dict) -> ArticulationCfg:
    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LANKY_DOG_ASSET_DIR / f"lanky_dog_v1_{model}" / f"lanky_dog_v1_{model}.usda"),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False),
            joint_drive_props=sim_utils.JointDrivePropertiesCfg(ensure_drives_exist=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=1.25,
        joint_ordering=joint_ordering,
        actuators=actuators,
    )


LANKY_DOG_SERIAL_CFG = _robot_cfg(
    "serial",
    LANKY_DOG_SERIAL_JOINTS,
    {"motors": LankyDogActuatorCfg(joint_names_expr=LANKY_DOG_SERIAL_JOINTS)},
)
LANKY_DOG_FULL_CFG = _robot_cfg(
    "full",
    [*LANKY_DOG_FULL_MOTORS, *LANKY_DOG_PASSIVE_JOINTS, *LANKY_DOG_LOOP_JOINTS],
    {
        "motors": LankyDogActuatorCfg(joint_names_expr=LANKY_DOG_FULL_MOTORS),
        "passive": ImplicitActuatorCfg(
            joint_names_expr=LANKY_DOG_PASSIVE_JOINTS,
            stiffness=0.0,
            damping=0.01,
            armature=1e-4,
            friction=0.01,
            joint_effort_limit=400.0,
            joint_velocity_limit=100.0,
        ),
        # Closure joints remain physical constraints, but have no motors or artificial inertia.
        "closures": ImplicitActuatorCfg(
            joint_names_expr=LANKY_DOG_LOOP_JOINTS,
            stiffness=0.0,
            damping=0.0,
            armature=0.0,
            friction=0.0,
        ),
    },
)
