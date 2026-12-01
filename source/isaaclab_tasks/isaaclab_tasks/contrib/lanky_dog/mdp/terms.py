# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lanky Dog hold-pose observations, costs, and orientation curriculum."""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg


def measured_joint_position(env) -> torch.Tensor:
    """Return normalized motor encoder positions."""
    return env.action_manager.get_term("joint_pos").normalized_positions()


def estimated_joint_velocity(env) -> torch.Tensor:
    """Return filtered encoder velocities divided by 10 rad/s."""
    return env.action_manager.get_term("joint_pos").estimated_velocity / 10.0


def setpoint_history(env) -> torch.Tensor:
    """Return two normalized setpoints with the newest first."""
    return env.action_manager.get_term("joint_pos").normalized_history()


def clipped_joint_position_error(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Sum motor position errors squared, capped at 0.25 rad squared per joint."""
    data = env.scene[asset_cfg.name].data
    error = data.joint_pos.torch[:, asset_cfg.joint_ids] - data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    return error.square().clamp(max=0.25).sum(dim=-1)


def clipped_joint_velocity(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Sum motor velocity squares, capped at 0.25 per joint."""
    velocity = env.scene[asset_cfg.name].data.joint_vel.torch[:, asset_cfg.joint_ids]
    return velocity.square().clamp(max=0.25).sum(dim=-1)


def setpoint_rate(env, order: int) -> torch.Tensor:
    """Penalize first or second differences of the upstream wrapper's setpoints."""
    action = env.action_manager.get_term("joint_pos")
    difference = action.setpoints - action.previous_setpoints
    if order == 2:
        difference = difference - action.previous_setpoints + action.previous_previous_setpoints
    return difference.square().sum(dim=-1)


def scheduled_bad_orientation(env) -> torch.Tensor:
    """Terminate on tilt, relaxing the limit from 0.75 to 1.3 radians over training."""
    progress = min(max((env.common_step_counter - 24 * 200) / (24 * 300), 0.0), 1.0)
    threshold = 0.75 + progress * (1.3 - 0.75)
    gravity = env.scene["robot"].data.projected_gravity_b.torch
    return torch.acos(-gravity[:, 2].clamp(-1.0, 1.0)) > threshold


def zero_base_linear_velocity(env) -> torch.Tensor:
    """Penalize all three components of base linear velocity."""
    return env.scene["robot"].data.root_lin_vel_b.torch.square().sum(dim=-1)


def zero_base_angular_velocity(env) -> torch.Tensor:
    """Penalize all three components of base angular velocity."""
    return env.scene["robot"].data.root_ang_vel_b.torch.square().sum(dim=-1)
