# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lanky Dog hold-pose and full-model flat-ground locomotion tasks."""

import gymnasium as gym

gym.register(
    id="IsaacContrib-LankyDog-Walk-SCC",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.scc_walk_env_cfg:LankyDogSCCWalkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:LankyDogFullFlatPPORunnerCfg",
    },
)
