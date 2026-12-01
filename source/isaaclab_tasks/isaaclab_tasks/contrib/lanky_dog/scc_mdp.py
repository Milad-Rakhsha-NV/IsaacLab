# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Explicit physical validity checks for full-linkage Lanky Dog training."""

import torch
import warp as wp

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply


class MechanismValidity(ManagerTermBase):
    """End invalid finite episodes; raise rather than resetting nonfinite physics."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._manager = env.sim.physics_manager
        model = self._manager.backend.model
        self._native = self._manager._solver._solver_kamino
        loops = [i for i, name in enumerate(model.joint_label) if name.endswith("_ROCKER_LINK")]
        assert len(loops) == 4 * env.num_envs
        ids = torch.tensor(loops, device=env.device)
        self._parents = wp.to_torch(model.joint_parent)[ids].long()
        self._children = wp.to_torch(model.joint_child)[ids].long()
        self._parent_anchor = wp.to_torch(model.joint_X_p)[ids, :3].clone()
        self._child_anchor = wp.to_torch(model.joint_X_c)[ids, :3].clone()
        self.loop_error = torch.zeros(env.num_envs, device=env.device)
        self.max_body_speed = torch.zeros_like(self.loop_error)

    def __call__(self, env, max_anchor_error: float, max_body_speed: float):
        state = self._manager.get_state_0()
        poses = wp.to_torch(state.body_q)
        velocities = wp.to_torch(state.body_qd).view(env.num_envs, -1, 6)
        if not torch.isfinite(poses).all() or not torch.isfinite(velocities).all():
            raise RuntimeError("Nonfinite native Lanky Dog physics before episode reset")
        parent = poses[self._parents]
        child = poses[self._children]
        left = parent[:, :3] + quat_apply(parent[:, 3:], self._parent_anchor)
        right = child[:, :3] + quat_apply(child[:, 3:], self._child_anchor)
        self.loop_error.copy_(torch.linalg.vector_norm(left - right, dim=-1).view(env.num_envs, 4).amax(dim=1))
        self.max_body_speed.copy_(velocities.abs().amax(dim=(1, 2)))
        return (self.loop_error > max_anchor_error) | (self.max_body_speed > max_body_speed)
