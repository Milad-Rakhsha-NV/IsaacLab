# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the archived DR Legs task with the MJWarp solver with calibrated loop constraints."""

import mujoco
import newton
import numpy as np
import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg
from isaaclab_newton.physics.mjwarp_solver import MJWarpSolver

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, ObservationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply


class ClosedLoopJointVelocities(ManagerTermBase):
    """Return the 36 revolute velocities in the archived critic's order [rad/s]."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        manager = env.sim.backend_manager.backend
        self._manager = manager
        model = manager.model
        count = model.joint_count // env.num_envs
        names = [name.rsplit("/", 1)[-1] for name in model.joint_label[:count]]
        order = [f"j{index}_{side}_{branch}" for side in ("l", "r") for branch in ("i", "o") for index in range(1, 10)]
        joints = [names.index(name) for name in order]
        assert (model.joint_type.numpy()[joints] == int(newton.JointType.REVOLUTE)).all()

        def tensor(values):
            return torch.as_tensor(values, device=env.device)

        bodies = model.body_count // env.num_envs
        self._bodies = bodies
        self._parent = tensor(model.joint_parent.numpy()[joints])
        self._child = tensor(model.joint_child.numpy()[joints])
        assert self._parent.min() >= 0 and self._child.max() < bodies
        parent_rotation = tensor(model.joint_X_p.numpy()[joints, 3:])
        axis = tensor(model.joint_axis.numpy()[model.joint_qd_start.numpy()[joints]])
        self._parent_axis = quat_apply(parent_rotation, axis)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        state = self._manager.state_0
        orientation = wp.to_torch(state.body_q).view(env.num_envs, self._bodies, 7)
        velocity = wp.to_torch(state.body_qd).view(env.num_envs, self._bodies, 6)
        axis = quat_apply(orientation[:, self._parent, 3:], self._parent_axis)
        relative = velocity[:, self._child, 3:] - velocity[:, self._parent, 3:]
        return (relative * axis).sum(dim=-1)


class DrLegsMJWarpSolver(MJWarpSolver):
    """Preserve the six hinge closures and their calibrated equality parameters."""

    def build(self, model, mode, env_template):
        solver = super().build(model, mode, env_template)
        mapping = solver.mjc_eq_to_newton_jnt.numpy()[0]
        loop_mask = mapping >= 0
        loops, counts = np.unique(mapping[loop_mask], return_counts=True)
        assert len(loops) == 6 and (counts == 2).all(), mapping
        assert (solver.mj_model.eq_type[loop_mask] == int(mujoco.mjtEq.mjEQ_CONNECT)).all()
        assert solver.mj_model.eq_active0[loop_mask].all() and not solver.mj_model.eq_active0[~loop_mask].any()
        for name, override in (("eq_solref", (0.008, 1.0)), ("eq_solimp", (0.999, 0.999, 0.001, 0.5, 2.0))):
            getattr(solver.mj_model, name)[loop_mask] = override
            device_array = getattr(solver.mjw_model, name)
            values = device_array.numpy()
            values[..., loop_mask, :] = override
            device_array.assign(values)
        return solver


@configclass
class DrLegsMJWarpSolverCfg(MJWarpSolverCfg):
    """Parameters of the MJWarp run used for the RSS paper."""

    class_type: type = DrLegsMJWarpSolver
    solver: str = "newton"
    integrator: str = "implicitfast"
    cone: str = "elliptic"
    njmax: int = 768
    nconmax: int = 150
    impratio: float = 100.0
    iterations: int = 100
    ls_iterations: int = 50
    use_mujoco_contacts: bool = False
