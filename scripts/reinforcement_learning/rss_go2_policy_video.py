# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Record existing 500-update Go2 policies in their own training solvers."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pyglet
import torch
import warp as wp
from PIL import Image, ImageDraw, ImageFont

pyglet.options["headless"] = True

from newton.viewer import ViewerGL
from rss_go2_comparison import configurations

from isaaclab.app import launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.io import dump_yaml
from isaaclab.utils.seed import configure_seed

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True, help="Directory containing request.json and final.pt.")
    parser.add_argument("--output", type=Path, required=True, help="A new output directory.")
    args = parser.parse_args()
    training = args.training
    recorded = json.loads((training / "request.json").read_text())
    request = argparse.Namespace(**recorded)
    label = "MJWarp" if request.solver == "mjwarp" else f"SCC {request.solver} ({request.outer})"
    if request.solver == "padmm":
        label = f"Kamino P-ADMM ({request.outer})"
    request.mode, request.seed, request.num_envs = "evaluate", 2027, 1
    request.command = (0.5, 0.0, 0.0)
    configure_seed(request.seed)
    cfg, agent = configurations(request)
    cfg.sim.physics.load_visual_shapes = True
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    dump_yaml(str(folder / "env.yaml"), cfg)
    dump_yaml(str(folder / "agent.yaml"), agent)
    checkpoint = training / "final.pt"
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    with launch_simulation(cfg, {"visualizer": "none", "logging_level": "WARNING"}):
        raw = ManagerBasedRLEnv(cfg=cfg)
        raw.reset(seed=request.seed)
        env = wrap_rsl_rl_env(raw, agent)
        configure_seed(request.seed)
        runner = create_rsl_rl_runner(env, agent, inference=True)
        runner.load(str(checkpoint), load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False})
        policy = runner.get_inference_policy(device=raw.device)
        raw.reset(seed=request.seed)
        obs = env.get_observations()
        robot = raw.scene["robot"]
        backend = raw.sim.backend_manager.backend
        if request.solver == "padmm":
            assert backend.solver._config.dynamics_solver == "padmm"
        elif request.solver != "mjwarp":
            assert backend.solver._solver_kamino.solver_fd._use_schur_complement == (request.solver == "schur")
        viewer = ViewerGL(headless=True, width=960, height=720)
        viewer.show_ui = False
        viewer.set_model(backend.model)
        viewer.set_visible_worlds([0])
        viewer.set_world_offsets((0.0, 0.0, 0.0))
        temporary = folder / "policy.recording.mp4"
        video = folder / "policy.mp4"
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
        falls, frames = 0, 0
        velocities, poses, positions, termination = [], [], [], []
        try:
            for step in range(500):
                with torch.inference_mode():
                    obs, reward, dones, _ = env.step(policy(obs))
                    policy.reset(dones)
                state = backend.state_0
                body_q = state.body_q.numpy()
                if not np.isfinite(body_q).all() or not torch.isfinite(reward).all():
                    raise RuntimeError(f"Nonfinite state at control step {step}")
                fallen = bool(raw.termination_manager.terminated[0])
                falls += int(fallen)
                velocity = robot.data.root_lin_vel_b.torch[0].cpu().numpy().copy()
                root = robot.data.root_pos_w.torch[0].cpu().numpy().copy()
                velocities.append(velocity)
                positions.append(root)
                termination.append(fallen)
                if step % 2 == 0:
                    viewer.set_camera(wp.vec3(root + np.array([1.5, -2.0, 0.95])), pitch=-20.0, yaw=125.0)
                    viewer.begin_frame((step + 1) * raw.step_dt)
                    viewer.log_state(state)
                    viewer.end_frame()
                    frame = Image.fromarray(viewer.get_frame().numpy())
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((0, 0, 960, 84), fill=(22, 28, 36))
                    draw.text((16, 9), f"Go2 | {label} | trained policy, 500 PPO updates", font=font, fill="white")
                    draw.text(
                        (16, 43),
                        f"Own training solver | command +0.50 m/s | t={(step + 1) * raw.step_dt:.2f} s",
                        font=small,
                        fill=(210, 220, 230),
                    )
                    draw.text(
                        (16, 688),
                        f"Forward velocity {velocity[0]:+.3f} m/s | falls / resets: {falls}",
                        font=small,
                        fill=(30, 30, 30),
                        stroke_width=2,
                        stroke_fill="white",
                    )
                    if frames in (0, 50, 100, 150, 200):
                        frame.save(folder / f"frame_{frames:03d}.png")
                    encoder.stdin.write(np.asarray(frame).tobytes())
                    poses.append(body_q.copy())
                    frames += 1
                if step % 100 == 0:
                    print("RENDER", label, step, flush=True)
        finally:
            encoder.stdin.close()
            code = encoder.wait()
            viewer.close()
            raw.close()
        if code:
            raise RuntimeError(f"Encoder exited {code}")
        temporary.replace(video)
        velocity = np.asarray(velocities)
        result = {
            "variant": request.solver,
            "label": label,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "training_seed": recorded["seed"],
            "training_updates": recorded["iterations"],
            "evaluation_seed": request.seed,
            "solver": request.solver,
            "outer": request.outer,
            "inner_sweeps": request.sweeps,
            "command_mps": 0.5,
            "physics_dt": cfg.sim.dt,
            "control_dt": cfg.sim.dt * cfg.decimation,
            "seconds": 10.0,
            "falls": falls,
            "mean_forward_mps_after_1s": float(velocity[50:, 0].mean()),
            "xy_rmse_mps_after_1s": float(np.sqrt(np.mean(np.sum((velocity[50:, :2] - [0.5, 0]) ** 2, axis=-1)))),
            "video": str(video),
            "frames": frames,
            "fps": 25,
        }
        (folder / "result.json").write_text(json.dumps(result, indent=2))
        np.savez_compressed(
            folder / "trajectory.npz", velocity=velocity, position=positions, body_q=poses, terminated=termination
        )
        print("VIDEO_RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
