# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compatibility terms preserving the original DR Legs observation and contact contract."""

import torch
import warp as wp

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg


class AllRevoluteJointVelocities(ManagerTermBase):
    """Expose tree and loop-joint velocities to the critic in canonical order."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        manager = env.sim.backend_manager
        native = manager.backend.solver._solver_kamino
        count = manager.backend.model.joint_count // env.num_envs
        names = [name.rsplit("/", 1)[-1] for name in manager.backend.model.joint_label[:count]]
        order = [f"j{index}_{side}_{branch}" for side in ("l", "r") for branch in ("i", "o") for index in range(1, 10)]
        offsets = native._model.joints.dofs_offset.numpy()
        self._indices = torch.tensor([int(offsets[names.index(name)]) for name in order], device=env.device)
        self._velocities = wp.to_torch(native.data.joints.dq_j).view(env.num_envs, -1)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        return self._velocities[:, self._indices]


def contact_matching(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0, gait_period: float = 1.0
) -> torch.Tensor:
    """Apply the original gait reward using total contact force."""
    force = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    observed = torch.linalg.norm(force, dim=-1) > threshold
    phase = (env.episode_length_buf.float() * env.step_dt % gait_period) / gait_period
    reference = torch.stack((phase < 0.5, phase >= 0.5), dim=-1)
    return torch.sum(observed == reference, dim=1).float() - 1.0


def feet_touchdown_vel(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg, threshold: float = 1.0
) -> torch.Tensor:
    """Apply the original touchdown penalty using total contact force."""
    force = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    vertical_velocity = env.scene[asset_cfg.name].data.body_com_lin_vel_w.torch[:, asset_cfg.body_ids, 2]
    contact = (torch.linalg.norm(force, dim=-1) > threshold).float()
    return torch.sum(contact * torch.clamp(-vertical_velocity, min=0.0), dim=-1)
