# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Maxon model adapted from disneyresearch/rcp-lab at 23b70ea."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.actuators import ImplicitActuator
from isaaclab.utils.types import ArticulationActions

if TYPE_CHECKING:
    from .lanky_dog import LankyDogActuatorCfg


class LankyDogActuator(ImplicitActuator):
    """Solver PD with torque-speed, friction, and encoder corrections."""

    cfg: LankyDogActuatorCfg

    def __init__(self, cfg: LankyDogActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self._encoder_offset = torch.zeros_like(self.computed_effort)
        self._half_backlash = torch.zeros_like(self.computed_effort)
        self.measured_position = torch.zeros_like(self.computed_effort)
        self.measured_velocity = torch.zeros_like(self.computed_effort)

    def reset(self, env_ids=None, env_mask: wp.array | None = None):
        super().reset(env_ids, env_mask)
        if env_mask is not None:
            selected = wp.to_torch(env_mask).unsqueeze(1)
            offsets = torch.empty_like(self._encoder_offset).uniform_(
                -self.cfg.encoder_offset_max, self.cfg.encoder_offset_max
            )
            backlash = torch.empty_like(self._half_backlash).uniform_(
                0.5 * self.cfg.backlash_range[0], 0.5 * self.cfg.backlash_range[1]
            )
            torch.where(selected, offsets, self._encoder_offset, out=self._encoder_offset)
            torch.where(selected, backlash, self._half_backlash, out=self._half_backlash)
            self.measured_position.masked_fill_(selected, 0.0)
            self.measured_velocity.masked_fill_(selected, 0.0)
            return
        if env_ids is None:
            env_ids = slice(None)
        shape = self._encoder_offset[env_ids].shape
        self._encoder_offset[env_ids] = torch.empty(shape, device=self._device).uniform_(
            -self.cfg.encoder_offset_max, self.cfg.encoder_offset_max
        )
        self._half_backlash[env_ids] = torch.empty(shape, device=self._device).uniform_(
            0.5 * self.cfg.backlash_range[0], 0.5 * self.cfg.backlash_range[1]
        )
        self.measured_position[env_ids] = 0.0
        self.measured_velocity[env_ids] = 0.0

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        position = control_action.joint_positions - self._encoder_offset
        velocity = control_action.joint_velocities
        if velocity is None:
            velocity = torch.zeros_like(joint_vel)
        feedforward = control_action.joint_efforts
        if feedforward is None:
            feedforward = torch.zeros_like(joint_pos)
        drive = self.stiffness * (position - joint_pos) + self.damping * (velocity - joint_vel)
        self.computed_effort.copy_(drive + feedforward)
        desired = self._clip_motor_effort(self.computed_effort, joint_vel)
        desired -= self.cfg.friction_coulomb_torque * torch.tanh(joint_vel / self.cfg.friction_static_vel)
        desired -= self.cfg.friction_viscous_coeff * joint_vel
        self.applied_effort.copy_(desired)
        # DVI clamps the sum of PD and joint_f. Subtract the unbounded drive so
        # saturation is applied once, after the motor's torque-speed correction.
        control_action.joint_efforts = desired - drive
        control_action.joint_positions = position
        control_action.joint_velocities = velocity
        backlash = self._half_backlash * torch.tanh(self.computed_effort / self.cfg.backlash_threshold)
        # Preserve buffers allocated outside inference_mode so explicit resets
        # remain valid after policy inference has populated the measurements.
        self.measured_position.copy_(
            joint_pos + self._encoder_offset + backlash + self.cfg.pos_noise_sigma * torch.randn_like(joint_pos)
        )
        self.measured_velocity.copy_(joint_vel + self.cfg.vel_noise_sigma * torch.randn_like(joint_vel))
        return control_action

    def _clip_motor_effort(self, effort: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
        max_velocity = self.actuator_velocity_limit * (1.0 + self.actuator_effort_limit / self.cfg.saturation_effort)
        velocity = torch.clamp(joint_vel, -max_velocity, max_velocity)
        upper = torch.minimum(
            self.cfg.saturation_effort * (1.0 - velocity / self.actuator_velocity_limit), self.actuator_effort_limit
        )
        lower = torch.maximum(
            self.cfg.saturation_effort * (-1.0 - velocity / self.actuator_velocity_limit), -self.actuator_effort_limit
        )
        return torch.clamp(effort, lower, upper)
