# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""DR Legs walking with the pinned full linkage asset and upstream SCC."""

from pathlib import Path

from isaaclab_newton.physics import (
    KaminoConstraintsCfg,
    KaminoDynamicsCfg,
    KaminoSCCCfg,
    KaminoSCCSolverCfg,
    NewtonCfg,
    NewtonShapeCfg,
)
from newton.utils import download_asset

from isaaclab.utils import configclass

from .walk_env_cfg import DrLegsWalkEnvCfg

DR_LEGS_ASSET_REVISION = "f8fb7abcbeba2318814a74f3eeb02780ad7925d6"


@configclass
class DrLegsSCCWalkEnvCfg(DrLegsWalkEnvCfg):
    """Use Schur elimination while preserving the full robot's motor limits."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.dt = 0.004
        self.decimation = 5
        self.sim.render_interval = self.decimation
        self.sim.physics = NewtonCfg(
            solver_cfg=KaminoSCCSolverCfg(
                sparse_jacobian=True,
                sparse_dynamics=True,
                integrator="euler",
                use_fk_solver=True,
                use_collision_detector=True,
                max_contacts_per_world=32,
                dynamics=KaminoDynamicsCfg(
                    preconditioning=False, linear_solver_type="CR", linear_solver_kwargs={"maxiter": 9}
                ),
                constraints=KaminoConstraintsCfg(alpha=0.1, beta=0.011, gamma=0.015, delta=0.001),
                dynamics_solver_cfg=KaminoSCCCfg(
                    use_schur_complement=True,
                    max_alternating_iterations=2,
                    inequality_sweeps_per_iteration=2,
                    bilateral_solver_type="LLTBRCM",
                    bilateral_solver_kwargs={"parallel_factorization": True},
                ),
            ),
            num_substeps=1,
            use_cuda_graph=True,
            default_shape_cfg=NewtonShapeCfg(margin=0.0, gap=0.001),
        )
        asset = Path(download_asset("disneyresearch", ref=DR_LEGS_ASSET_REVISION))
        self.scene.robot.spawn.usd_path = str(asset / "dr_legs/usd/dr_legs.usda")
        driven = self.scene.robot.actuators["driven_joints"]
        driven.joint_effort_limit = 3.1
        driven.stiffness = 15.0
        driven.damping = 0.6
        driven.armature = 0.01
        self.rewards.torques.params.update(stiffness=15.0, damping=0.6)
