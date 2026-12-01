# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configure Kamino P-ADMM for the RSS locomotion comparison."""

from dataclasses import fields

from isaaclab_newton.physics import KaminoPADMMCfg, KaminoPADMMSolverCfg, KaminoSCCSolverCfg


def padmm_solver(scc: KaminoSCCSolverCfg, parameters: KaminoPADMMCfg) -> KaminoPADMMSolverCfg:
    """Use the task's physics and collision settings with Kamino's native P-ADMM linear solver."""
    shared = {
        field.name: getattr(scc, field.name)
        for field in fields(KaminoPADMMSolverCfg)
        if field.name not in {"dynamics", "sparse_dynamics", "dynamics_solver_cfg"}
    }
    return KaminoPADMMSolverCfg(**shared, dynamics_solver_cfg=parameters)
