# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass, replace

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class LankyDogPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 500
    experiment_name = "lanky_dog_hold_pose"
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 512, 512],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 512, 512], activation="elu", obs_normalization=True)
    obs_groups = {"actor": ["policy"], "critic": ["policy", "critic"]}
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=False,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class LankyDogFullPPORunnerCfg(LankyDogPPORunnerCfg):
    experiment_name = "lanky_dog_full_hold_pose"


@configclass
class LankyDogFullFlatPPORunnerCfg(LankyDogPPORunnerCfg):
    experiment_name = "lanky_dog_full_velocity_flat"
    save_interval = 50
    algorithm = replace(LankyDogPPORunnerCfg().algorithm, entropy_coef=0.01)
