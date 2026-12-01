# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.envs.mdp.actions import JointPositionActionCfg
from isaaclab.utils import configclass


@configclass
class LankyDogJointPositionActionCfg(JointPositionActionCfg):
    """Motor setpoints with upstream limits, interpolation, and filtering."""

    class_type: str = "{DIR}.actions:LankyDogJointPositionAction"
    preserve_order: bool = True
    action_lpf_break_freq_factor: float = 0.75
    vel_differentiator_break_freq: float = 30.0
    measured_delta_ratio: float = 0.9
