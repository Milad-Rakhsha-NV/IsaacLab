# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Record one RSS closed-loop walking policy with its training physics and a constant evaluation command."""

import argparse
import json
import subprocess
from pathlib import Path

import gymnasium as gym
import imageio_ffmpeg
import numpy as np
import pyglet
import torch
import warp as wp
from PIL import Image, ImageDraw

from isaaclab.app import launch_simulation
from isaaclab.envs import mdp

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config


def configuration(args):
    lanky = args.robot == "lanky"
    task = "IsaacContrib-LankyDog-Walk-SCC" if lanky else "IsaacContrib-DrLegs-Walk-SCC-DviTask"
    cfg, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
    cfg.scene.num_envs = 1
    cfg.seed = 2027
    cfg.sim.physics.load_visual_shapes = True
    if args.solver == "mjwarp":
        if lanky:
            raise ValueError("The archived Lanky Dog policy uses Schur SCC.")
        from isaaclab_tasks.contrib.dr_legs.scc_mjwarp import ClosedLoopJointVelocities, DrLegsMJWarpSolverCfg

        cfg.observations.critic.joint_vel_rel.func = ClosedLoopJointVelocities
        cfg.scene.robot.actuators["driven_joints"].armature = 0.01
        cfg.sim.physics.solver_cfg = DrLegsMJWarpSolverCfg()
    else:
        scc = cfg.sim.physics.solver_cfg.dynamics_solver_cfg
        scc.use_schur_complement = args.solver == "schur"
        scc.max_alternating_iterations = args.iterations
        scc.inequality_sweeps_per_iteration = 10
    speed = 0.5 if lanky else 0.2
    if lanky:
        cfg.terminations.bad_ori_proj_gravity.func = mdp.bad_orientation
        cfg.terminations.bad_ori_proj_gravity.params = {"limit_angle": 1.3}
    cmd = cfg.commands.base_velocity
    cmd.debug_vis = cmd.heading_command = False
    cmd.ranges.lin_vel_x = (speed, speed)
    cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.rel_standing_envs = 0.0
    cmd.resampling_time_range = (1000.0, 1000.0)
    configure_rsl_rl_env_cfg(cfg, agent, inference=True)
    return task, cfg, agent, speed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("dr", "lanky"), required=True)
    parser.add_argument("--solver", choices=("mjwarp", "alternating", "schur"), required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pyglet.options["headless"] = True
    from newton.viewer import ViewerGL

    task, cfg, agent, speed = configuration(args)
    torch.manual_seed(cfg.seed)
    args.output.mkdir(exist_ok=True, parents=True)
    with launch_simulation(cfg, {"visualizer": "none"}):
        env = wrap_rsl_rl_env(gym.make(task, cfg=cfg), agent)
        raw = env.unwrapped
        runner = create_rsl_rl_runner(env, agent, inference=True)
        runner.load(
            str(args.checkpoint), load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False}
        )
        policy = runner.get_inference_policy(device=raw.device)
        obs = env.get_observations()
        robot = raw.scene["robot"]
        backend = raw.sim.backend_manager.backend
        if args.solver != "mjwarp":
            native = backend.solver._solver_kamino
            assert native.solver_fd._use_schur_complement == (args.solver == "schur")
            mass = native._model.bodies.m_i.numpy().sum()
            np.testing.assert_allclose(mass, 96.205925 if args.robot == "lanky" else 2.4708183, rtol=1e-6)
        viewer = ViewerGL(headless=True, width=960, height=720)
        viewer.show_ui = False
        viewer.set_model(backend.model)
        viewer.set_visible_worlds([0])
        viewer.set_world_offsets((0.0, 0.0, 0.0))
        temporary = args.output / "recording.mp4"
        period = raw.step_dt
        assert np.isclose(period, 0.02)
        encoder = subprocess.Popen(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "960x720",
                "-framerate",
                "25",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(temporary),
            ],
            stdin=subprocess.PIPE,
        )
        velocity, failures = [], 0
        camera = np.array([2.3, -3.3, 1.4] if args.robot == "lanky" else [0.45, -0.65, 0.28])
        try:
            for step in range(480):
                with torch.inference_mode():
                    obs, reward, dones, _ = env.step(policy(obs))
                    policy.reset(dones)
                state = backend.state_0
                if not (
                    np.isfinite(state.body_q.numpy()).all()
                    and np.isfinite(state.body_qd.numpy()).all()
                    and torch.isfinite(reward).all()
                    and all(torch.isfinite(v).all() for v in obs.values())
                ):
                    raise ValueError(f"Nonfinite state at control step {step}")
                failures += int(raw.termination_manager.terminated.sum())
                velocity.append(float(robot.data.root_lin_vel_b.torch[0, 0]))
                if step % 2 == 0:
                    root = robot.data.root_pos_w.torch[0].cpu().numpy()
                    viewer.set_camera(wp.vec3(root + camera), pitch=-25.0, yaw=125.0)
                    viewer.begin_frame((step + 1) * period)
                    viewer.log_state(state)
                    viewer.end_frame()
                    frame = Image.fromarray(viewer.get_frame().numpy())
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((0, 0, 960, 39), fill=(22, 28, 36))
                    draw.text(
                        (10, 8),
                        f"{task} | {args.solver} {args.iterations} | command {speed:.2f} m/s"
                        f" | measured {velocity[-1]:+.3f} m/s | early terminations {failures}",
                        fill="white",
                    )
                    encoder.stdin.write(np.asarray(frame).tobytes())
        finally:
            encoder.stdin.close()
            code = encoder.wait()
            viewer.close()
            env.close()
        if code:
            raise RuntimeError(f"ffmpeg exited {code}")
        temporary.replace(args.output / "policy.mp4")
        result = {
            "command_mps": speed,
            "mean_forward_mps_after_1s": float(np.mean(velocity[50:])),
            "falls": failures,
            "frames": 240,
            "fps": 25,
            "physics_dt": cfg.sim.dt,
            "control_dt": period,
        }
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
