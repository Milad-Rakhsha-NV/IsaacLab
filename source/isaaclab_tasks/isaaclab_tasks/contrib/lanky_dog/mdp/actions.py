# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task-local equivalent of the RCP Lab setpoint wrapper and interpolating action."""

from __future__ import annotations

import math

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils.modifiers import DigitalFilter, DigitalFilterCfg

from .actions_cfg import LankyDogJointPositionActionCfg


class LankyDogJointPositionAction(JointPositionAction):
    """Map normalized policy output to filtered motor targets in canonical order."""

    cfg: LankyDogJointPositionActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._decimation = env.cfg.decimation
        self._physics_step = 0
        self._default = self._asset.data.default_joint_pos.torch[:, self._joint_ids].clone()
        self._half_range = 0.5 * (
            self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids, 1]
            - self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids, 0]
        )
        if not torch.isfinite(self._half_range).all() or torch.any(self._half_range <= 0.0):
            raise ValueError("Lanky Dog motor observations require finite, nonzero joint ranges.")
        self._position_limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids].clone()
        stiffness = self._asset.data.joint_stiffness.torch[:, self._joint_ids]
        if torch.any(stiffness <= 0.0):
            raise ValueError("Lanky Dog action joints must be driven by positive-stiffness motors.")
        self._max_delta = (
            cfg.measured_delta_ratio * self._asset.data.joint_effort_limits.torch[:, self._joint_ids] / stiffness
        )
        self._all_measured = torch.zeros(self.num_envs, self._asset.num_joints, device=self.device)
        self.setpoints = self._default.clone()
        self.previous_setpoints = self._default.clone()
        self.previous_previous_setpoints = self._default.clone()
        self.estimated_velocity = torch.zeros_like(self._default)
        dt = env.cfg.sim.dt
        # Bilinear discretizations of w/(s+w) and w*s/(s+w), respectively.
        position_rate = math.tau * cfg.action_lpf_break_freq_factor / (dt * self._decimation)
        denominator = 2.0 + dt * position_rate
        self._position_filter = DigitalFilter(
            DigitalFilterCfg(A=[(dt * position_rate - 2.0) / denominator], B=[dt * position_rate / denominator] * 2),
            self._default.shape,
            self.device,
        )
        velocity_rate = math.tau * cfg.vel_differentiator_break_freq
        denominator = 2.0 + dt * velocity_rate
        self._velocity_filter = DigitalFilter(
            DigitalFilterCfg(
                A=[(dt * velocity_rate - 2.0) / denominator],
                B=[2.0 * velocity_rate / denominator, -2.0 * velocity_rate / denominator],
            ),
            self._default.shape,
            self.device,
        )
        self.reset()

    def process_actions(self, actions: torch.Tensor) -> None:
        self.previous_previous_setpoints.copy_(self.previous_setpoints)
        self.previous_setpoints.copy_(self.setpoints)
        super().process_actions(actions)
        measured = self.measured_positions()
        bounded = measured + torch.clamp(self._processed_actions - measured, -self._max_delta, self._max_delta)
        self.setpoints.copy_(torch.clamp(bounded, self._position_limits[..., 0], self._position_limits[..., 1]))
        self._processed_actions.copy_(self.setpoints)
        self._physics_step = 0

    def apply_actions(self) -> None:
        self._physics_step += 1
        fraction = self._physics_step / self._decimation
        target = self.previous_setpoints + fraction * (self.setpoints - self.previous_setpoints)
        self._asset.set_joint_position_target_index(target=self._position_filter(target), joint_ids=self._joint_ids)
        self.estimated_velocity.copy_(self._velocity_filter(self.measured_positions()))

    @torch.inference_mode()
    def reset(self, env_ids=None) -> None:
        # DigitalFilter replaces its rolling histories during policy inference;
        # its inference tensors must also be reset inside inference mode.
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        default = self._default[env_ids]
        for values in (self.setpoints, self.previous_setpoints, self.previous_previous_setpoints):
            values[env_ids] = default
        self._processed_actions[env_ids] = default
        self.estimated_velocity[env_ids] = 0.0
        self._position_filter.x_n[env_ids] = default.unsqueeze(-1)
        self._position_filter.y_n[env_ids] = default.unsqueeze(-1)
        self._velocity_filter.x_n[env_ids] = default.unsqueeze(-1)
        self._velocity_filter.y_n[env_ids] = 0.0

    def measured_positions(self) -> torch.Tensor:
        """Return encoder measurements in action order [rad]."""
        self._all_measured.copy_(self._asset.data.joint_pos.torch)
        motors = self._asset.actuators["motors"]
        self._all_measured[:, motors.joint_indices] = motors.measured_position
        return self._all_measured[:, self._joint_ids]

    def normalized_positions(self) -> torch.Tensor:
        """Normalize encoder positions by the motor's soft joint range."""
        return (self.measured_positions() - self._default) / self._half_range

    def normalized_history(self) -> torch.Tensor:
        """Return current then previous setpoints, matching the upstream policy [dimensionless]."""
        return torch.cat(
            (
                (self.setpoints - self._default) / self._half_range,
                (self.previous_setpoints - self._default) / self._half_range,
            ),
            dim=-1,
        )
