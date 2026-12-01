# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train the paper DR Legs task with the selected physics and its original RSL-RL runner."""

import argparse

import gymnasium as gym
from rss_kamino_padmm import padmm_solver

from isaaclab_rl.entrypoints.backends import train_rsl_rl

from isaaclab_tasks.contrib.dr_legs.hold_pose_env_cfg import _kamino_newton_cfg
from isaaclab_tasks.contrib.dr_legs.scc_dvi_task_env_cfg import DrLegsSCCDviTaskEnvCfg
from isaaclab_tasks.contrib.dr_legs.scc_mjwarp import ClosedLoopJointVelocities, DrLegsMJWarpSolverCfg


def configure_dr_solver(cfg: DrLegsSCCDviTaskEnvCfg, solver: str, iterations: int) -> None:
    """Configure training and playback with the same numerical settings."""
    if solver == "mjwarp":
        cfg.observations.critic.joint_vel_rel.func = ClosedLoopJointVelocities
        cfg.scene.robot.actuators["driven_joints"].armature = 0.01
        cfg.sim.physics.solver_cfg = DrLegsMJWarpSolverCfg(iterations=iterations)
    elif solver == "padmm":
        parameters = _kamino_newton_cfg().solver_cfg.dynamics_solver_cfg
        # The 128-world PPO pilot retained bounded torque penalties with this fixed penalty.
        parameters.rho_0 = 0.5
        parameters.max_iterations = iterations
        cfg.sim.physics.solver_cfg = padmm_solver(cfg.sim.physics.solver_cfg, parameters)
    else:
        scc = cfg.sim.physics.solver_cfg.dynamics_solver_cfg
        scc.use_schur_complement = solver == "schur"
        scc.max_alternating_iterations = iterations
        scc.inequality_sweeps_per_iteration = 10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--solver", required=True, choices=("padmm", "mjwarp", "alternating", "schur"))
    parser.add_argument("--outer", required=True, type=int)
    args, runner_args = parser.parse_known_args()

    def env_cfg() -> DrLegsSCCDviTaskEnvCfg:
        cfg = DrLegsSCCDviTaskEnvCfg()
        configure_dr_solver(cfg, args.solver, args.outer)
        return cfg

    original = gym.spec("IsaacContrib-DrLegs-Walk-SCC-DviTask")
    task = f"RSS-DrLegs-Walk-{args.solver}-{args.outer}"
    gym.register(
        id=task,
        entry_point=original.entry_point,
        disable_env_checker=original.disable_env_checker,
        kwargs={**original.kwargs, "env_cfg_entry_point": env_cfg},
    )
    train_rsl_rl.run(["--task", task, *runner_args])


if __name__ == "__main__":
    main()
