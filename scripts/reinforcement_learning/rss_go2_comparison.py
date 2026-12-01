# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run one isolated Go2 SCC/MJWarp campaign job using Isaac Lab's native task and PPO runner."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import warp as wp
from rss_kamino_padmm import padmm_solver

wp.config.enable_backward = False

from isaaclab_newton.physics import (
    KaminoConstraintsCfg,
    KaminoMaterialsCfg,
    KaminoPADMMCfg,
    KaminoPADMMSolverCfg,
    KaminoSCCCfg,
    KaminoSCCSolverCfg,
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
)

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.io import dump_yaml
from isaaclab.utils.math import quat_apply
from isaaclab.utils.seed import configure_seed

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env

from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2FlatPPORunnerCfg
from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg


def write_json(path: Path, data: dict) -> None:
    """Write a complete JSON result without exposing partial writes to the campaign monitor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=str) + "\n")
    temporary.replace(path)


def configurations(args: argparse.Namespace):
    """Build a common task with only the requested numerical solver differing."""
    cfg = UnitreeGo2FlatEnvCfg()
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.sim.dt = 0.005
    cfg.decimation = 4
    cfg.sim.render_interval = 4
    cfg.episode_length_s = 20.0
    cfg.sim.use_newton_actuators = True
    cfg.scene.robot.actuators["base_legs"] = ImplicitActuatorCfg(
        joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
        actuator_effort_limit=23.5,
        joint_effort_limit=23.5,
        actuator_velocity_limit=30.0,
        stiffness=25.0,
        damping=0.5,
        armature=0.02,
        friction=0.0,
    )
    # Fixed physical properties isolate simulator differences in the first comparison.
    cfg.events.physics_material = None
    cfg.events.add_base_mass = None
    cfg.events.base_com = None
    cfg.events.base_external_force_torque = None
    cfg.events.push_robot = None
    cfg.scene.terrain.physics_material.static_friction = 0.8
    cfg.scene.terrain.physics_material.dynamic_friction = 0.8
    cfg.scene.terrain.physics_material.restitution = 0.0
    cfg.sim.physics_material = cfg.scene.terrain.physics_material
    cfg.scene.robot.spawn.physics_material = cfg.scene.terrain.physics_material
    cfg.commands.base_velocity.debug_vis = False
    cfg.commands.base_velocity.heading_command = False
    cfg.commands.base_velocity.rel_heading_envs = 0.0
    cfg.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
    cfg.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
    cfg.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

    collision = NewtonCollisionPipelineCfg(rigid_contact_max=args.num_envs * 64, max_triangle_pairs=100000)
    if args.solver == "mjwarp":
        solver = MJWarpSolverCfg(
            iterations=args.outer,
            ls_iterations=20,
            njmax=128,
            nconmax=64,
            cone="elliptic",
            integrator="implicitfast",
            use_mujoco_contacts=False,
            tolerance=1e-6,
        )
    else:
        solver = KaminoSCCSolverCfg(
            sparse_jacobian=True,
            sparse_dynamics=True,
            use_fk_solver=False,
            max_contacts_per_world=64,
            dynamics_solver_cfg=KaminoSCCCfg(
                use_schur_complement=args.solver == "schur",
                max_alternating_iterations=args.outer,
                inequality_sweeps_per_iteration=args.sweeps,
                bilateral_solver_type=args.bilateral,
                tolerance=1e-5,
                warmstart_mode="containers",
            ),
            constraints=KaminoConstraintsCfg(alpha=0.1, beta=0.01, gamma=0.01, delta=0.001),
            materials=KaminoMaterialsCfg(friction_mix_mode="average", restitution_mix_mode="min"),
        )
        if args.solver == "padmm":
            solver = padmm_solver(solver, KaminoPADMMCfg(max_iterations=args.outer))
    cfg.sim.physics = NewtonCfg(
        solver_cfg=solver,
        collision_cfg=collision,
        num_substeps=args.substeps,
        default_shape_cfg=NewtonShapeCfg(margin=0.0, gap=0.005, mu=0.8, ke=160000.0, kd=1100.0),
        use_cuda_graph=True,
    )
    if args.mode != "train":
        cfg.observations.policy.enable_corruption = False
        cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
        cfg.events.reset_base.params["velocity_range"] = {
            key: (0.0, 0.0) for key in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        cfg.commands.base_velocity.resampling_time_range = (10000.0, 10000.0)
        cfg.commands.base_velocity.rel_standing_envs = 0.0
        for key, value in zip(("lin_vel_x", "lin_vel_y", "ang_vel_z"), args.command, strict=True):
            setattr(cfg.commands.base_velocity.ranges, key, (value, value))
    if args.mode in ("evaluate", "endpoint"):
        cfg.events.reset_base.params["pose_range"] = {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-0.1, 0.1)}
        cfg.events.reset_base.params["velocity_range"] = {
            key: (-0.05, 0.05) for key in ("x", "y", "z", "roll", "pitch", "yaw")
        }
        cfg.events.reset_robot_joints.params["position_range"] = (0.95, 1.05)
    if args.motor_probe:
        cfg.sim.gravity = (0.0, 0.0, 0.0)
        cfg.scene.robot.init_state.pos = (0.0, 0.0, 1.5)
    agent = UnitreeGo2FlatPPORunnerCfg()
    agent.seed = args.seed
    agent.device = "cuda:0"
    agent.max_iterations = args.iterations
    agent.save_interval = 50
    agent.experiment_name = "go2_scc_mjwarp_20261128"
    agent.run_name = f"{args.solver}_seed{args.seed}"
    agent.logger = "tensorboard"
    agent.check_for_nan = True
    agent.actor.hidden_dims = [128, 128, 128]
    agent.critic.hidden_dims = [128, 128, 128]
    return cfg, agent


def audit(env: ManagerBasedRLEnv, output: Path) -> dict:
    """Archive the resolved model and check that the selected solver really runs."""
    import mujoco
    import mujoco_warp
    import newton

    from isaaclab.paths import ISAACLAB_ROOT

    backend = env.sim.backend_manager.backend
    model = backend.model
    arrays = {}
    for name in (
        "body_mass",
        "body_inertia",
        "body_com",
        "joint_armature",
        "joint_target_ke",
        "joint_target_kd",
        "joint_effort_limit",
        "joint_velocity_limit",
        "shape_type",
        "shape_scale",
        "shape_transform",
        "shape_material_mu",
        "shape_material_ke",
        "shape_material_kd",
    ):
        value = getattr(model, name, None)
        if value is not None:
            arrays[name] = value.numpy()
    robot = env.scene["robot"]
    arrays["initial_joint_pos"] = robot.data.joint_pos.torch.detach().cpu().numpy()
    arrays["initial_joint_vel"] = robot.data.joint_vel.torch.detach().cpu().numpy()
    np.savez_compressed(output / "physical_model.npz", **arrays)
    data = {
        "isaaclab_root": str(ISAACLAB_ROOT),
        "newton_file": newton.__file__,
        "versions": {
            "newton": newton.__version__,
            "warp": wp.__version__,
            "torch": torch.__version__,
            "mujoco": mujoco.__version__,
            "mjwarp": mujoco_warp.__version__,
        },
        "native_solver": type(backend.solver).__qualname__,
        "body_names": robot.body_names,
        "joint_names": robot.joint_names,
        "observation_shape": list(env.observation_manager.compute()["policy"].shape),
        "action_shape": [env.num_envs, env.action_manager.total_action_dim],
        "model_shapes": {name: list(value.shape) for name, value in arrays.items()},
        "physics_dt": env.physics_dt,
        "control_dt": env.step_dt,
    }
    owners = model.shape_body.numpy()
    flags = model.shape_flags.numpy()
    worlds = model.body_world.numpy()
    types = model.shape_type.numpy()
    spheres = []
    for name in robot.find_bodies(".*_foot")[1]:
        bodies = [i for i, label in enumerate(model.body_label) if worlds[i] == 0 and label.endswith("/" + name)]
        if len(bodies) != 1:
            break
        shapes = np.flatnonzero((owners == bodies[0]) & ((flags & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0))
        if len(shapes) != 1 or types[shapes[0]] != int(newton.GeoType.SPHERE):
            break
        shape = int(shapes[0])
        spheres.append(
            {
                "body": name,
                "radius": float(model.shape_scale.numpy()[shape, 0]),
                "offset": model.shape_transform.numpy()[shape, :3].tolist(),
            }
        )
    data["foot_spheres"] = spheres if len(spheres) == 4 else None
    if isinstance(env.cfg.sim.physics.solver_cfg, KaminoSCCSolverCfg):
        native_cfg = backend.solver._config
        data["native_scc_config"] = str(native_cfg.scc)
        data["native_schur_selection"] = native_cfg.scc.use_schur_complement
        data["native_schur_active"] = backend.solver._solver_kamino.solver_fd._use_schur_complement
        assert data["native_schur_active"] == data["native_schur_selection"]
    if isinstance(env.cfg.sim.physics.solver_cfg, KaminoPADMMSolverCfg):
        native_cfg = backend.solver._config
        assert native_cfg.dynamics_solver == "padmm"
        assert native_cfg.padmm.max_iterations == env.cfg.sim.physics.solver_cfg.dynamics_solver_cfg.max_iterations
        data["native_padmm_config"] = str(native_cfg.padmm)
        data["native_linear_solver"] = str(native_cfg.dynamics)
    write_json(output / "audit.json", data)
    return data


def rollout(env: ManagerBasedRLEnv, args: argparse.Namespace, policy=None) -> dict:
    """Score the initial episode of each world, excluding post-fall reset trajectories."""
    robot = env.scene["robot"]
    feet, _ = robot.find_bodies(".*_foot")
    sensor = env.scene.sensors["contact_forces"]
    sensor_feet, _ = sensor.find_sensors(".*_foot")
    observation = env.observation_manager.compute()
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    falls = torch.zeros_like(alive)
    total = torch.zeros(12, device=env.device, dtype=torch.float64)
    peaks = torch.zeros(3, device=env.device)
    geometry = json.loads((args.output / "audit.json").read_text())["foot_spheres"]
    if geometry is not None:
        offsets = torch.tensor([s["offset"] for s in geometry], device=env.device).expand(env.num_envs, -1, -1)
        radii = torch.tensor([s["radius"] for s in geometry], device=env.device)
    trace = []
    start = time.perf_counter()
    with torch.inference_mode():
        for step in range(args.steps):
            action = (
                torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
                if policy is None
                else policy(observation)
            )
            if args.motor_probe and 50 <= step < 150:
                action[:, 0] = 0.4
            observation, reward, terminated, truncated, _ = env.step(action)
            newly_fallen = terminated & alive
            falls |= newly_fallen
            alive &= ~(terminated | truncated)
            if step >= 50:
                velocity = robot.data.root_lin_vel_b.torch
                angular = robot.data.root_ang_vel_b.torch
                command = env.command_manager.get_command("base_velocity")
                error = velocity[:, :2] - command[:, :2]
                yaw_error = angular[:, 2] - command[:, 2]
                contact = torch.linalg.vector_norm(sensor.data.net_forces_w.torch[:, sensor_feet], dim=-1) > 1.0
                foot_speed = torch.linalg.vector_norm(robot.data.body_lin_vel_w.torch[:, feet, :2], dim=-1)
                valid_contact = contact & alive[:, None]
                total[0] += alive.sum()
                total[1] += (error.square().sum(-1) * alive).sum()
                total[2] += (yaw_error.square() * alive).sum()
                total[3] += (velocity[:, 0] * alive).sum()
                total[4] += (robot.data.root_pos_w.torch[:, 2] * alive).sum()
                total[5] += (foot_speed * valid_contact).sum()
                total[6] += valid_contact.sum()
                total[7] += (reward * alive).sum()
                total[8] += (sensor.data.net_forces_w.torch[:, :, 2].sum(-1) * alive).sum()
                total[9] += (sensor.data.current_contact_time.torch[:, sensor_feet].mean(-1) * alive).sum()
                if geometry is not None:
                    offset_w = quat_apply(robot.data.body_link_quat_w.torch[:, feet], offsets)
                    center = robot.data.body_link_pos_w.torch[:, feet] + offset_w
                    penetration = (radii[None, :] - center[:, :, 2]).clamp(min=0) * alive[:, None]
                    contact_offset = offset_w.clone()
                    contact_offset[:, :, 2] -= radii
                    point_velocity = robot.data.body_link_lin_vel_w.torch[:, feet] + torch.cross(
                        robot.data.body_link_ang_vel_w.torch[:, feet], contact_offset, dim=-1
                    )
                    slip = torch.linalg.vector_norm(point_velocity[:, :, :2], dim=-1)
                    total[10] += (slip * valid_contact).sum()
                    total[11] += penetration.sum()
                    peaks[0] = torch.maximum(peaks[0], penetration.max())
                limits = robot.data.joint_pos_limits.torch
                position = robot.data.joint_pos.torch
                violation = torch.maximum(limits[:, :, 0] - position, position - limits[:, :, 1]).clamp(min=0)
                peaks[1] = torch.maximum(peaks[1], (violation * alive[:, None]).max())
                peaks[2] = torch.maximum(peaks[2], (robot.data.applied_torque.torch.abs() * alive[:, None]).max())
            if step % 25 == 0:
                finite = (
                    torch.isfinite(robot.data.joint_vel.torch).all() & torch.isfinite(robot.data.root_pos_w.torch).all()
                )
                if not bool(finite):
                    raise FloatingPointError(f"Nonfinite state at control step {step}")
                trace.append(
                    [
                        step * env.step_dt,
                        robot.data.root_pos_w.torch[0, 2].item(),
                        robot.data.root_lin_vel_b.torch[0, 0].item(),
                        robot.data.joint_pos.torch[0, 0].item(),
                        robot.data.applied_torque.torch[0, 0].item(),
                    ]
                )
    torch.cuda.synchronize()
    values = total.cpu().numpy()
    maxima = peaks.cpu().tolist()
    count = max(values[0], 1)
    return {
        "worlds": env.num_envs,
        "steps": args.steps,
        "seconds": args.steps * env.step_dt,
        "falls": int(falls.sum().item()),
        # A time-limit truncation completes the first episode successfully.
        "completion_fraction": float((~falls).float().mean().item()),
        "xy_tracking_rmse_mps": float(np.sqrt(values[1] / count)) if values[0] else None,
        "yaw_rate_rmse_radps": float(np.sqrt(values[2] / count)) if values[0] else None,
        "mean_forward_speed_mps": float(values[3] / count),
        "mean_base_height_m": float(values[4] / count),
        "mean_contact_foot_speed_mps": float(values[5] / values[6]) if values[6] else None,
        "contact_foot_samples": int(values[6]),
        "mean_step_reward": float(values[7] / count),
        "mean_vertical_contact_force_n": float(values[8] / count),
        "mean_foot_contact_duration_s": float(values[9] / count),
        "robot_weight_n": float(env.sim.backend_manager.backend.model.body_mass.numpy().sum() / env.num_envs * 9.81),
        "mean_spherical_foot_slip_mps": float(values[10] / values[6]) if geometry and values[6] else None,
        "mean_spherical_foot_penetration_m": float(values[11] / count / 4) if geometry else None,
        "max_spherical_foot_penetration_m": maxima[0] if geometry else None,
        "max_joint_limit_violation_rad": maxima[1],
        "peak_reported_joint_effort_nm": maxima[2],
        "valid_samples": int(values[0]),
        "wall_seconds": time.perf_counter() - start,
        "first_world_trace": trace,
        "trace_columns": [
            "seconds",
            "base_height_m",
            "forward_speed_mps",
            "first_hip_angle_rad",
            "first_hip_torque_nm",
        ],
        "foot_speed_definition": (
            "Horizontal foot-link speed while its contact-force magnitude exceeds 1 N; a stance-slip proxy"
        ),
    }


def benchmark(env: ManagerBasedRLEnv, args: argparse.Namespace) -> dict:
    """Time the physics path separately from the full zero-action environment step."""

    def gpu_processes():
        rows = list(
            csv.reader(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,process_name,used_gpu_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                ).splitlines()
            )
        )
        unexpected = [row for row in rows if int(row[0]) != os.getpid() and "dcvagent" not in row[1]]
        if unexpected:
            raise RuntimeError(f"Concurrent GPU process during timing: {unexpected}")
        return rows

    before = gpu_processes()
    action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
    with torch.inference_mode():
        for _ in range(100):
            env.step(action)
        physics_ms, environment_ms = [], []
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            begin = wp.Event("cuda:0", enable_timing=True)
            end = wp.Event("cuda:0", enable_timing=True)
            wp.record_event(begin)
            for _ in range(20):
                env.sim.step(render=False)
            wp.record_event(end)
            physics_ticks = env.cfg.decimation if env.sim.backend_manager.backend.handles_decimation() else 1
            physics_ms.append(wp.get_event_elapsed_time(begin, end) / 20 / physics_ticks)
        env.reset(seed=args.seed)
        for _ in range(20):
            env.step(action)
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(20):
                env.step(action)
            torch.cuda.synchronize()
            environment_ms.append((time.perf_counter() - start) * 1000 / 20)
    return {
        "worlds": env.num_envs,
        "physics_step_ms": physics_ms,
        "environment_step_ms": environment_ms,
        "median_physics_step_ms": float(np.median(physics_ms)),
        "median_environment_step_ms": float(np.median(environment_ms)),
        "physics_world_steps_per_second": float(env.num_envs * 1000 / np.median(physics_ms)),
        "environment_transitions_per_second": float(env.num_envs * 1000 / np.median(environment_ms)),
        "peak_torch_memory_bytes": torch.cuda.max_memory_allocated(),
        "gpu_processes_before": before,
        "gpu_processes_after": gpu_processes(),
        "physics_boundary": (
            "Isaac Lab SimulationContext.step divided by its actual physics ticks per call; "
            "collision, assembly, factorization, solve, native actuators, integration; no policy or MDP"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "rollout", "benchmark", "train", "evaluate", "endpoint"))
    parser.add_argument("--solver", choices=("alternating", "schur", "mjwarp", "padmm"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=91)
    parser.add_argument("--outer", type=int, default=4)
    parser.add_argument("--sweeps", type=int, default=10)
    parser.add_argument("--bilateral", choices=("LLTB", "LLTBRCM"), default="LLTBRCM")
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--motor-probe", action="store_true")
    parser.add_argument("--command-profiles", nargs="+", choices=("forward", "backward", "lateral_turn"))
    parser.add_argument("--command", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    configure_seed(args.seed)
    cfg, agent = configurations(args)
    cfg.log_dir = str(args.output)
    dump_yaml(str(args.output / "env.yaml"), cfg)
    dump_yaml(str(args.output / "agent.yaml"), agent)
    write_json(args.output / "request.json", vars(args))
    with launch_simulation(cfg, {"visualizer": "none", "device": "cuda:0", "logging_level": "WARNING"}):
        env = ManagerBasedRLEnv(cfg=cfg)
        try:
            env.reset(seed=args.seed)
            audit_data = audit(env, args.output)
            print("AUDIT", json.dumps(audit_data), flush=True)
            if args.mode == "audit":
                result = {"passed": True}
            elif args.mode == "benchmark":
                result = benchmark(env, args)
            elif args.mode == "rollout":
                result = rollout(env, args)
            else:
                wrapped = wrap_rsl_rl_env(env, agent)
                configure_seed(args.seed)
                runner = create_rsl_rl_runner(
                    wrapped,
                    agent,
                    log_dir=str(args.output / "training") if args.mode == "train" else None,
                    inference=args.mode in ("evaluate", "endpoint"),
                )
                if args.mode == "evaluate":
                    runner.load(str(args.checkpoint), map_location=agent.device)
                    policy = runner.get_inference_policy(device=agent.device)
                    profiles = {
                        "forward": (0.5, 0.0, 0.0),
                        "backward": (-0.5, 0.0, 0.0),
                        "lateral_turn": (0.3, 0.2, 0.5),
                    }
                    scores = {}
                    for index, name in enumerate(args.command_profiles or ["configured"]):
                        command = args.command if name == "configured" else profiles[name]
                        term = env.command_manager.get_term("base_velocity")
                        for key, value in zip(("lin_vel_x", "lin_vel_y", "ang_vel_z"), command, strict=True):
                            setattr(term.cfg.ranges, key, (value, value))
                        env.reset(seed=args.seed + index)
                        score = rollout(env, args, policy)
                        score["command"] = command
                        scores[name] = score
                        write_json(args.output / "profiles" / name / "result.json", score)
                    result = dict(next(iter(scores.values())))
                    result["profiles"] = scores
                    result["completion_fraction"] = float(np.mean([s["completion_fraction"] for s in scores.values()]))
                    result["falls"] = sum(s["falls"] for s in scores.values())
                    result["evaluated_episodes"] = env.num_envs * len(scores)
                    result["valid_samples"] = sum(s["valid_samples"] for s in scores.values())
                    for key in ("xy_tracking_rmse_mps", "yaw_rate_rmse_radps"):
                        numerator = sum(s[key] ** 2 * s["valid_samples"] for s in scores.values() if s["valid_samples"])
                        result[key] = (
                            float(np.sqrt(numerator / result["valid_samples"])) if result["valid_samples"] else None
                        )
                    contacts = sum(s["contact_foot_samples"] for s in scores.values())
                    result["contact_foot_samples"] = contacts
                    result["mean_contact_foot_speed_mps"] = (
                        sum(
                            s["mean_contact_foot_speed_mps"] * s["contact_foot_samples"]
                            for s in scores.values()
                            if s["contact_foot_samples"]
                        )
                        / contacts
                        if contacts
                        else None
                    )
                    result["wall_seconds"] = sum(s["wall_seconds"] for s in scores.values())
                    point_scores = [s for s in scores.values() if s["mean_spherical_foot_slip_mps"] is not None]
                    point_contacts = sum(s["contact_foot_samples"] for s in point_scores)
                    result["mean_spherical_foot_slip_mps"] = (
                        sum(s["mean_spherical_foot_slip_mps"] * s["contact_foot_samples"] for s in point_scores)
                        / point_contacts
                        if point_contacts
                        else None
                    )
                    for key in (
                        "max_spherical_foot_penetration_m",
                        "max_joint_limit_violation_rad",
                        "peak_reported_joint_effort_nm",
                    ):
                        valid = [s[key] for s in scores.values() if s[key] is not None]
                        result[key] = max(valid) if valid else None
                    result["first_world_trace_command"] = result.pop("command")
                elif args.mode == "endpoint":
                    checkpoints = sorted(
                        args.checkpoint_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1])
                    )
                    scores = {}
                    first_pass = None
                    for checkpoint in checkpoints:
                        iteration = int(checkpoint.stem.split("_")[-1])
                        if iteration == 0:
                            continue
                        runner.load(str(checkpoint), map_location=agent.device)
                        policy = runner.get_inference_policy(device=agent.device)
                        env.reset(seed=args.seed)
                        score = rollout(env, args, policy)
                        score["checkpoint"] = str(checkpoint)
                        score["checkpoint_mtime"] = checkpoint.stat().st_mtime
                        scores[str(iteration)] = score
                        write_json(args.output / "checkpoints" / str(iteration) / "result.json", score)
                        if (
                            score["completion_fraction"] >= 0.95
                            and score["xy_tracking_rmse_mps"] <= 0.25
                            and score["yaw_rate_rmse_radps"] <= 0.5
                        ):
                            first_pass = iteration
                            break
                    result = {"first_pass_iteration": first_pass, "scores": scores}
                else:
                    runner.save(str(args.output / "initial.pt"))
                    state = torch.load(args.output / "initial.pt", weights_only=False, map_location="cpu")
                    initial_hash = hashlib.sha256()
                    for key in sorted(state):
                        if isinstance(state[key], dict):
                            for name, value in sorted(state[key].items()):
                                if isinstance(value, torch.Tensor):
                                    initial_hash.update(name.encode())
                                    initial_hash.update(value.numpy().tobytes())
                    torch.cuda.synchronize()
                    start_unix = time.time()
                    start = time.perf_counter()
                    write_json(
                        args.output / "training_started.json",
                        {
                            "training_start_unix": start_unix,
                            "initial_weights_sha256": initial_hash.hexdigest(),
                            "updates": args.iterations,
                            "worlds": args.num_envs,
                            "transitions_per_update": agent.num_steps_per_env * args.num_envs,
                        },
                    )
                    runner.learn(
                        num_learning_iterations=args.iterations, init_at_random_ep_len=agent.init_at_random_ep_len
                    )
                    torch.cuda.synchronize()
                    result = {
                        "training_wall_seconds": time.perf_counter() - start,
                        "training_start_unix": start_unix,
                        "iterations": args.iterations,
                        "transitions": args.iterations * agent.num_steps_per_env * args.num_envs,
                        "initial_weights_sha256": initial_hash.hexdigest(),
                    }
                    runner.save(str(args.output / "final.pt"))
            write_json(args.output / "result.json", result)
            print("RESULT", json.dumps(result), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
