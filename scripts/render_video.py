#!/usr/bin/env python3
"""Render a short MuJoCo clip for the M1 dual-Panda scene.

This is the M1 proof-of-pipeline video: the arms hold the home pose, the objects
settle, and the camera slowly orbits.  The final T1/T2 bimanual task videos are a
later milestone; this script is intentionally structured so a scripted trajectory
or a policy rollout can replace ``step_once`` without changing the encoder.

Usage:
    MUJOCO_GL=glfw python scripts/render_video.py --out artifacts/m1_dual_panda.mp4
    # headless Linux without a display:
    xvfb-run -a env MUJOCO_GL=glfw python scripts/render_video.py ...
    # EGL/OSMesa are tried only if explicitly requested; this machine's EGL
    # context is broken, so glfw (+ xvfb if needed) is the supported path.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Must be set before importing mujoco.
os.environ.setdefault("MUJOCO_GL", "glfw")

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco  # noqa: E402

from embodied_agent.environment.dual_panda import DualPandaConfig, DualPandaEnv  # noqa: E402


def render(
    out: Path,
    *,
    width: int = 640,
    height: int = 360,
    fps: int = 20,
    frames: int = 120,
    steps_per_frame: int = 2,
    orbit_deg: float = 120.0,
) -> Path:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found; install ffmpeg or add it to PATH")
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    env = DualPandaEnv(cfg)
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.0, 0.0, 0.95]
    camera.distance = 2.2
    camera.elevation = -15.0
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="m1_frames_") as tmp:
        tmp_path = Path(tmp)
        for i in range(frames):
            for _ in range(steps_per_frame):
                env.step()
            # Side view: both arms are visible; a modest orbit avoids the
            # front-view overlap where one arm hides the other.
            camera.azimuth = 90.0 - orbit_deg / 2.0 + orbit_deg * (i / max(frames - 1, 1))
            renderer.update_scene(env.data, camera=camera)
            image = renderer.render()
            Image.fromarray(image).save(tmp_path / f"frame_{i:05d}.png")
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(fps),
            "-i", str(tmp_path / "frame_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(out),
        ]
        subprocess.run(cmd, check=True)
    renderer.close()
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "m1_dual_panda.mp4"))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--steps-per-frame", type=int, default=2)
    parser.add_argument("--orbit-deg", type=float, default=30.0)
    args = parser.parse_args()
    out = Path(args.out)
    path = render(
        out,
        width=args.width,
        height=args.height,
        fps=args.fps,
        frames=args.frames,
        steps_per_frame=args.steps_per_frame,
        orbit_deg=args.orbit_deg,
    )
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
