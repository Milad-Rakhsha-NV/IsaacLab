# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Full Lanky Dog walking with upstream Kamino SCC and explicit recovery mapping."""

import os

from isaaclab_newton.physics import (
    KaminoConstraintsCfg,
    KaminoDynamicsCfg,
    KaminoSCCCfg,
    KaminoSCCSolverCfg,
    NewtonCfg,
    NewtonShapeCfg,
)
from isaaclab_newton.sensors import ContactSensorCfg

from isaaclab.envs import mdp
from isaaclab.managers import RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from isaaclab_assets.robots.lanky_dog import LANKY_DOG_FULL_MOTORS, LANKY_DOG_PASSIVE_JOINTS

from .scc_mdp import MechanismValidity
from .velocity_env_cfg import LankyDogFullFlatEnvCfg


@configclass
class LankyDogSCCWalkEnvCfg(LankyDogFullFlatEnvCfg):
    """Preserve the local walking task while replacing its legacy DVI backend."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.robot.spawn.usd_path = os.environ["LANKY_DOG_SCC_ASSET"]
        self.scene.robot.spawn.joint_drive_props.ensure_drives_exist = False
        self.scene.robot.articulation_root_prim_path = "/PELVIS"
        # Closure joints stay in the native physical model, outside the tree view.
        self.scene.robot.joint_ordering = [*LANKY_DOG_FULL_MOTORS, *LANKY_DOG_PASSIVE_JOINTS]
        self.scene.robot.actuators.pop("closures")
        for actuator in self.scene.robot.actuators.values():
            actuator.friction = 0.0
        self.events.reset_linkage_joints.params["asset_cfg"].joint_names.remove(".*_ROCKER_LINK")
        self.terminations.mechanism_invalid = TerminationTermCfg(
            func=MechanismValidity, params={"max_anchor_error": 0.005, "max_body_speed": 100.0}
        )
        self.rewards.failure = RewardTermCfg(func=mdp.is_terminated, weight=-5.0)
        self.scene.contact_forces = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/[^/]*", history_length=3, track_air_time=True, update_period=0.004
        )
        self.sim.physics = NewtonCfg(
            solver_cfg=KaminoSCCSolverCfg(
                sparse_jacobian=True,
                sparse_dynamics=True,
                integrator="euler",
                # Linkage coordinates reset to their consistent nominal pose. Proximal
                # joint perturbations preserve all four closures. Tree FK avoids
                # prescribing retained closure angles as independent reset targets.
                use_fk_solver=False,
                use_collision_detector=True,
                max_contacts_per_world=128,
                dynamics=KaminoDynamicsCfg(
                    preconditioning=False, linear_solver_type="CR", linear_solver_kwargs={"maxiter": 9}
                ),
                constraints=KaminoConstraintsCfg(
                    joint_recovery_time=0.0,
                    joint_recovery_speed=100000.0,
                    limit_recovery_time=0.0,
                    limit_recovery_speed=0.5,
                    contact_recovery_time=0.0,
                    contact_recovery_speed=1.0,
                    delta=0.0,
                    contact_compliance=False,
                    limit_compliance=False,
                ),
                dynamics_solver_cfg=KaminoSCCCfg(
                    use_schur_complement=True,
                    max_alternating_iterations=4,
                    inequality_sweeps_per_iteration=10,
                    omega=1.0,
                    bilateral_solver_type="LLTBRCM",
                    bilateral_solver_kwargs={"parallel_factorization": True},
                ),
            ),
            num_substeps=1,
            use_cuda_graph=True,
            default_shape_cfg=NewtonShapeCfg(margin=0.0, gap=0.001),
        )
