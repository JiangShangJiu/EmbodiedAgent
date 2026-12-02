#!/usr/bin/env python3
"""Render the T1/T2 showcase videos from real executions.

Modes:
    t1-success    scripted dual-arm tray co-carry (T1)
    t1-failure    single-arm baseline (right arm disabled), expected failure
    t1-m6         real M6 LLM-synthesized Release-complete skill (run_02/0.1.2)
    t1-no-coord   smoothed Cartesian no-coordination ablation (fails by slip)
    m2-push       M2 single-arm push Oracle on non-graspable disk
    t2            hold + peg-in-slot insertion (T2)
    showcase      concatenate original 3 clips + title card
    showcase-m7   concatenate full M2+M6+M7 showcase (6 clips + title card)
    all           render original clips + showcase
    all-extended  render all 6 clips + showcase_dual_arm.mp4 + showcase_m1_m7.mp4

Usage:
    MUJOCO_GL=glfw PYTHONPATH=src python3 scripts/render_demo.py --mode all
    # headless: xvfb-run -a env MUJOCO_GL=glfw PYTHONPATH=src python3 scripts/render_demo.py --mode all
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "glfw" if os.environ.get("DISPLAY") else "egl"

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_agent.config import GlobalLimits, SceneConfig  # noqa: E402
from embodied_agent.control.internal_force import estimate_bimanual_internal_force  # noqa: E402
from embodied_agent.environment.dual_panda import DualPandaConfig, DualPandaEnv, Pose  # noqa: E402
from embodied_agent.execution.primitives import PrimitiveRunner  # noqa: E402
from embodied_agent.planning.motion.closed_chain_ik import solve_closed_chain_ik  # noqa: E402
from embodied_agent.planning.motion.dual_arm_ik import hand_pose_from_grasp_pose, solve_arm_ik  # noqa: E402
from embodied_agent.planning.motion.dual_arm_motion import (  # noqa: E402
    plan_dual_arm_carry_trajectory,
    plan_dual_arm_motion,
)
from embodied_agent.safety.monitor import SafetyMonitor  # noqa: E402
from embodied_agent.skills.compiler import StaticCompiler  # noqa: E402
from embodied_agent.skills.registry import SkillRegistry  # noqa: E402
from embodied_agent.skills.samplers import SAMPLER_CATALOG  # noqa: E402
from embodied_agent.validation.l2_rollout import ScenePerturbation, validate_l2_rollout  # noqa: E402
from embodied_agent.validation.push_regression import run_single_arm_push_oracle  # noqa: E402
from embodied_agent.world_model.predicates import WorldModel, relative_pose  # noqa: E402
from embodied_agent.validation.t2_handover import run_t2_hold_and_insert  # noqa: E402

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
FONT = FONT_DIR / "DejaVuSans.ttf"
FONT_BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"

PHASE_LABEL = {
    "MoveJoint": "Joint move",
    "MoveToPose": "Reach",
    "MoveRelative": "Cartesian move",
    "Grasp": "Grasp",
    "Release": "Release",
    "Cohold": "Co-hold",
    "Cohold_approach": "Co-hold approach",
    "BimanualMove": "Co-carry",
    "MaintainRelativePose": "Maintain constraint",
    "CompliantMove": "Compliant insertion",
    "Observe": "Observe",
    "Wait": "Wait",
}


def _tilt_deg(env: DualPandaEnv, name: str) -> float:
    q = env.object_pose(name).quaternion
    r = np.empty(9)
    mujoco.mju_quat2Mat(r, q)
    return float(np.degrees(np.arccos(np.clip(r.reshape(3, 3)[2, 2], -1.0, 1.0))))


def _rel_error(env: DualPandaEnv, ref: Pose | None) -> tuple[float, float] | None:
    if ref is None:
        return None
    cur = relative_pose(env.ee_pose("left"), env.ee_pose("right"))
    dp = float(np.linalg.norm(cur.position - ref.position))
    q0 = ref.quaternion / np.linalg.norm(ref.quaternion)
    q1 = cur.quaternion / np.linalg.norm(cur.quaternion)
    dot = float(np.clip(abs(np.dot(q0, q1)), -1.0, 1.0))
    da = float(np.degrees(2.0 * np.arccos(dot)))
    return dp, da


class Recorder:
    def __init__(
        self,
        out: Path,
        *,
        title: str,
        width: int = 960,
        height: int = 540,
        fps: int = 30,
        frame_limit: int | None = None,
    ):
        self.out = out
        self.title = title
        self.width = width
        self.height = height
        self.fps = fps
        self.frame_limit = frame_limit
        self.env: DualPandaEnv | None = None
        self.renderer: mujoco.Renderer | None = None
        self.camera = mujoco.MjvCamera()
        self.tmp = tempfile.TemporaryDirectory(prefix="ea_demo_")
        self.tmp_path = Path(self.tmp.name)
        self.n_frames = 0
        self.last_capture_t = -1e9
        self.manual_phase = ""
        self.phase = ""
        self.subtitle = ""
        self.verdict: str | None = None
        self.verdict_detail: list[str] = []
        self.metrics_fn: Callable[[DualPandaEnv], list[tuple[str, str]]] | None = None
        self.max_force_n = 0.0
        self.last_info: dict[str, Any] = {}
        self.max_slip_m = 0.0

    # ------------------------------------------------------------- rendering
    def attach(self, env: DualPandaEnv) -> None:
        if self.env is not None:
            return
        self.env = env
        # Menagerie's scene defaults to a 640-wide offscreen buffer.  Grow the
        # runtime framebuffer (render-only; does not change the model hash).
        env.model.vis.global_.offwidth = max(int(self.width), int(env.model.vis.global_.offwidth))
        env.model.vis.global_.offheight = max(int(self.height), int(env.model.vis.global_.offheight))
        self.renderer = mujoco.Renderer(env.model, height=self.height, width=self.width)
        mujoco.mjv_defaultCamera(self.camera)
        self.camera.lookat[:] = [0.0, -0.03, 0.93]
        self.camera.distance = 2.15
        self.camera.elevation = -13.0
        self.camera.azimuth = 90.0

    def callback(self, env: DualPandaEnv, info: dict[str, Any]) -> None:
        if self.env is None:
            self.attach(env)
        self.last_info.update(info)
        if "slip_m" in info:
            self.max_slip_m = max(self.max_slip_m, float(info["slip_m"]))
        prim = str(info.get("primitive", ""))
        if not self.manual_phase:
            self.phase = PHASE_LABEL.get(prim, prim)
        else:
            self.phase = self.manual_phase
        self._maybe_capture()

    def tick(self, env: DualPandaEnv) -> None:
        if self.env is None:
            self.attach(env)
        self._maybe_capture()

    def _maybe_capture(self) -> None:
        if self.env is None:
            return
        if self.frame_limit is not None and self.n_frames >= self.frame_limit:
            return
        now = float(self.env.data.time)
        if now - self.last_capture_t < 1.0 / self.fps - 1e-9:
            return
        self.last_capture_t = now
        self.capture()

    def capture(self) -> None:
        if self.env is None or self.renderer is None:
            raise RuntimeError("capture called before attach")
        self.renderer.update_scene(self.env.data, camera=self.camera)
        img = Image.fromarray(self.renderer.render()).convert("RGB")
        self.max_force_n = max(self.max_force_n, self._current_max_force())
        img = self._draw_hud(img)
        img.save(self.tmp_path / f"frame_{self.n_frames:05d}.png")
        self.n_frames += 1

    def _current_max_force(self) -> float:
        if self.env is None:
            return 0.0
        try:
            return max(
                (
                    float(np.linalg.norm(c.force[:3]))
                    for c in self.env.contacts()
                    if c.body1.startswith(("left_", "right_"))
                    or c.body2.startswith(("left_", "right_"))
                ),
                default=0.0,
            )
        except Exception:
            return 0.0

    # ------------------------------------------------------------------- HUD
    def _font(self, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        path = FONT_BOLD if bold else FONT
        try:
            return ImageFont.truetype(str(path), size)
        except Exception:
            return ImageFont.load_default()

    def _draw_hud(self, img: Image.Image) -> Image.Image:
        rgba = img.convert("RGBA")
        overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        f_title = self._font(20, bold=True)
        f_phase = self._font(16)
        f_metric = self._font(15)
        f_small = self._font(13)

        lines: list[tuple[str, str]] = []
        if self.metrics_fn is not None and self.env is not None:
            try:
                lines = self.metrics_fn(self.env)
            except Exception:
                lines = []
        panel_w = 430
        panel_h = 74 + 22 * max(1, len(lines))
        draw.rounded_rectangle((14, 14, 14 + panel_w, 14 + panel_h), radius=10, fill=(10, 12, 16, 175))
        draw.text((28, 24), self.title, font=f_title, fill=(245, 245, 245, 255))
        if self.phase:
            draw.text((28, 48), f"Phase: {self.phase}", font=f_phase, fill=(120, 215, 255, 255))
        y = 70
        for label, value in lines:
            draw.text((28, y), f"{label}: {value}", font=f_metric, fill=(220, 220, 220, 255))
            y += 22
        draw.text(
            (self.width - 250, self.height - 24),
            "EmbodiedAgent · MuJoCo dual-Panda",
            font=f_small,
            fill=(200, 200, 200, 220),
        )

        if self.verdict is not None:
            f_verdict = self._font(34, bold=True)
            f_detail = self._font(16)
            box_w = 680
            box_h = 92 + 24 * len(self.verdict_detail)
            x0 = (self.width - box_w) // 2
            y0 = self.height - box_h - 30
            color = (40, 180, 90, 210) if self.verdict == "SUCCESS" else (200, 60, 50, 210)
            draw.rounded_rectangle((x0, y0, x0 + box_w, y0 + box_h), radius=14, fill=color)
            draw.text((x0 + 24, y0 + 14), self.verdict, font=f_verdict, fill=(255, 255, 255, 255))
            dy = y0 + 56
            for line in self.verdict_detail:
                draw.text((x0 + 26, dy), line, font=f_detail, fill=(245, 245, 245, 255))
                dy += 24

        return Image.alpha_composite(rgba, overlay).convert("RGB")

    # ------------------------------------------------------------- lifecycle
    def set_verdict(self, ok: bool, detail: list[str]) -> None:
        self.verdict = "SUCCESS" if ok else "FAIL"
        self.verdict_detail = detail

    def hold(self, seconds: float = 1.4) -> None:
        if self.env is None:
            return
        self.capture()
        last = self.tmp_path / f"frame_{self.n_frames - 1:05d}.png"
        extra = max(0, int(seconds * self.fps) - 1)
        for _ in range(extra):
            target = self.tmp_path / f"frame_{self.n_frames:05d}.png"
            shutil.copyfile(last, target)
            self.n_frames += 1

    def finish(self) -> Path:
        if self.n_frames == 0:
            raise RuntimeError("no frames captured")
        self.out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(self.fps),
            "-i", str(self.tmp_path / "frame_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            "-movflags", "+faststart",
            str(self.out),
        ]
        subprocess.run(cmd, check=True)
        if self.renderer is not None:
            self.renderer.close()
        self.tmp.cleanup()
        print(f"wrote {self.out} ({self.out.stat().st_size / 1e6:.2f} MB, {self.n_frames} frames)")
        return self.out


# --------------------------------------------------------------------- T1 run
def render_t1_success(out: Path, *, width: int, height: int, fps: int, frame_limit: int | None) -> Path:
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    limits = GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    env = DualPandaEnv(cfg)
    env.reset()
    env.set_object_pose("tray", np.array([0.0, -0.22, 0.765]), np.array([1.0, 0.0, 0.0, 0.0]))
    wm = WorldModel(env, limits, region=scene.target_region)
    monitor = SafetyMonitor(limits)

    state: dict[str, Any] = {"rel_ref": None, "sync_ms": 0.0, "f_int": 0.0}

    def metrics(e: DualPandaEnv) -> list[tuple[str, str]]:
        tray = e.object_pose("tray")
        tilt = _tilt_deg(e, "tray")
        rel = _rel_error(e, state["rel_ref"])
        rows = [
            ("Tray tilt", f"{tilt:5.2f} deg"),
            ("Tray z", f"{tray.position[2]:.3f} m"),
            ("In target", "yes" if wm.in_region("tray", region=scene.target_region) else "no"),
        ]
        if rel is not None:
            rows.append(("Rel pose err", f"{rel[0] * 1000:5.1f} mm / {rel[1]:.1f} deg"))
        try:
            f_int = float(estimate_bimanual_internal_force(e, "tray").internal_force_n)
        except Exception:
            f_int = float(state["f_int"])
        rows.append(("Internal force", f"{f_int:5.1f} N"))
        rows.append(("Sync err (plan)", f"{state['sync_ms']:.1f} ms"))
        rows.append(("Max contact", f"{max(rec.max_force_n, 0.0):.1f} N"))
        return rows

    rec = Recorder(
        out, title="T1 · Bimanual Tray Co-Carry", width=width, height=height,
        fps=fps, frame_limit=frame_limit,
    )
    rec.metrics_fn = metrics
    rec.attach(env)

    rec.manual_phase = "Settle"
    for _ in range(150):
        env.step_physics()
        rec.tick(env)

    runner = PrimitiveRunner(env, wm, limits, monitor, step_callback=rec.callback)
    p_start = env.object_pose("tray")
    p_goal = Pose(np.array([0.0, 0.08, 0.761]), np.array([1.0, 0.0, 0.0, 0.0]))
    hq_l = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
    hq_r = np.array([0.0, -np.sqrt(0.5), np.sqrt(0.5), 0.0])
    hl = hand_pose_from_grasp_pose(p_start.position + np.array([-0.17, 0.0, 0.02]), hq_l)
    hr = hand_pose_from_grasp_pose(p_start.position + np.array([+0.17, 0.0, 0.02]), hq_r)
    rel = relative_pose(hl, hr)
    hl_pre = Pose(hl.position + np.array([0.0, 0.0, 0.08]), hl.quaternion)
    hr_pre = Pose(hr.position + np.array([0.0, 0.0, 0.08]), hr.quaternion)

    rec.manual_phase = "Plan approach"
    cc_pre = solve_closed_chain_ik(env.model, env.data, hl_pre, hr_pre)
    q_l0 = np.array([env.data.qpos[env.model.jnt_qposadr[env.joint_ids[f"left_joint{i}"]]] for i in range(1, 8)])
    q_r0 = np.array([env.data.qpos[env.model.jnt_qposadr[env.joint_ids[f"right_joint{i}"]]] for i in range(1, 8)])
    approach = plan_dual_arm_motion(env.model, env.data, q_l0, q_r0, cc_pre.q_left, cc_pre.q_right)

    ok_all = approach.success and cc_pre.success
    rec.manual_phase = "Reach pre-grasp"
    r1 = runner.move_to_pose("left", approach.left, timeout_s=20.0) if ok_all else None
    r2 = runner.move_to_pose("right", approach.right, timeout_s=20.0) if ok_all else None
    ok_all = bool(r1 and r2 and r1.status == "success" and r2.status == "success")

    rec.manual_phase = "Descend to handles"
    d1 = runner.move_relative("left", np.array([0.0, 0.0, -0.08]), max_speed_m_s=0.06) if ok_all else None
    d2 = runner.move_relative("right", np.array([0.0, 0.0, -0.08]), max_speed_m_s=0.06) if ok_all else None
    ok_all = bool(d1 and d2 and d1.status == "success" and d2.status == "success")

    rec.manual_phase = "Co-hold"
    rc = runner.cohold("tray", hl, hr, rel_pose=rel, internal_force_n=35.0) if ok_all else None
    ok_all = bool(rc and rc.status == "success")
    if ok_all:
        state["rel_ref"] = relative_pose(env.ee_pose("left"), env.ee_pose("right"))

    carry = None
    rm = None
    if ok_all:
        rec.manual_phase = "Co-carry"
        carry = plan_dual_arm_carry_trajectory(
            env.model,
            env.data,
            "tray",
            p_start,
            p_goal,
            env.ee_pose("left").position - p_start.position,
            env.ee_pose("right").position - p_start.position,
            hq_l,
            hq_r,
        )
        if carry.success:
            state["sync_ms"] = float(carry.sync_error_ms)
            rm = runner.bimanual_move(
                "tray", carry.left, carry.right,
                rel_pose=state["rel_ref"], internal_force_n=35.0,
            )
            state["f_int"] = float(rm.internal_force_n)
            ok_all = rm.status == "success"
        else:
            ok_all = False

    if ok_all:
        rec.manual_phase = "Release"
        rr = runner.release(("left", "right"))
        ok_all = rr.status == "success"

    rec.manual_phase = "Settle"
    for _ in range(500):
        env.step_physics(runner._assemble_ctrl())
        rec.tick(env)

    final_tilt = _tilt_deg(env, "tray")
    in_region = wm.in_region("tray", region=scene.target_region)
    success = (
        ok_all
        and in_region
        and final_tilt < 5.0
        and monitor.safety_stop_count == 0
    )
    detail = [
        f"Final tilt: {final_tilt:.2f} deg   In target: {'yes' if in_region else 'no'}",
        f"Max tilt during carry: {max(rm.max_tilt_deg if rm else 0.0, final_tilt):.2f} deg",
    ]
    if rm is not None:
        detail.append(
            f"Rel pose: {rm.rel_pose_error_m * 1000:.1f} mm / {rm.rel_ori_error_deg:.1f} deg   "
            f"F_int: {rm.internal_force_n:.1f} N   Sync: {state['sync_ms']:.1f} ms"
        )
    if not ok_all:
        detail.append("A primitive failed before release; see phase panel.")
    rec.set_verdict(success, detail)
    rec.hold(1.6)
    return rec.finish()


def render_t1_failure(out: Path, *, width: int, height: int, fps: int, frame_limit: int | None) -> Path:
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    limits = GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    env = DualPandaEnv(cfg)
    env.reset()
    env.set_object_pose("tray", np.array([0.0, -0.22, 0.765]), np.array([1.0, 0.0, 0.0, 0.0]))
    wm = WorldModel(env, limits, region=scene.target_region)
    monitor = SafetyMonitor(limits)

    def metrics(e: DualPandaEnv) -> list[tuple[str, str]]:
        tray = e.object_pose("tray")
        return [
            ("Mode", "single-arm (right disabled)"),
            ("Tray tilt", f"{_tilt_deg(e, 'tray'):5.2f} deg"),
            ("Tray z", f"{tray.position[2]:.3f} m"),
            ("In target", "yes" if wm.in_region("tray", region=scene.target_region) else "no"),
            ("Max contact", f"{rec.max_force_n:.1f} N"),
        ]

    rec = Recorder(
        out, title="T1 · Single-Arm Baseline (right arm disabled)",
        width=width, height=height, fps=fps, frame_limit=frame_limit,
    )
    rec.metrics_fn = metrics
    rec.attach(env)
    rec.manual_phase = "Settle"
    for _ in range(150):
        env.step_physics()
        rec.tick(env)

    runner = PrimitiveRunner(env, wm, limits, monitor, step_callback=rec.callback)
    hq_l = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
    tp = env.object_pose("tray")
    hl = hand_pose_from_grasp_pose(tp.position + np.array([-0.17, 0.0, 0.02]), hq_l)
    ik = solve_arm_ik(env.model, env.data, "left", hl.position, hl.quaternion, ignored_bodies=("tray",))
    ok = ik.success
    if ok:
        rec.manual_phase = "Reach one handle"
        # 0.4 rad/s keeps the end-effector under the 0.25 m/s safety limit; the
        # default 1.2 rad/s trips ee_speed before the baseline attempt starts.
        ok = runner.move_joint("left", ik.q, max_joint_vel=0.4).status == "success"
    if ok:
        rec.manual_phase = "Grasp one handle"
        ok = runner.grasp("left", "tray").status == "success"
    if ok:
        rec.manual_phase = "Lift 14 cm"
        ok = runner.move_relative("left", np.array([0.0, 0.0, 0.14])).status == "success"
    if ok:
        rec.manual_phase = "Translate 25 cm"
        ok = runner.move_relative("left", np.array([0.0, 0.25, 0.0])).status == "success"

    rec.manual_phase = "Settle"
    for _ in range(300):
        env.step_physics(runner._assemble_ctrl())
        rec.tick(env)

    tp_after = env.object_pose("tray")
    tilt = _tilt_deg(env, "tray")
    in_region = wm.in_region("tray", region=scene.target_region)
    failed = (not in_region) or (tilt > 5.0) or (tp_after.position[2] < 0.77)
    detail = [
        f"Final tilt: {tilt:.2f} deg   In target: {'yes' if in_region else 'no'}   z: {tp_after.position[2]:.3f} m",
    ]
    if tp_after.position[2] < 0.77:
        detail.append("Failure mode: tray never left the table (single-hand grip slip under payload).")
    elif tilt > 5.0:
        detail.append("Failure mode: one-hand carrying tilts the tray beyond 5 deg.")
    else:
        detail.append("Failure mode: tray could not be placed inside the target region.")
    rec.set_verdict(not failed, detail)
    rec.hold(1.6)
    return rec.finish()


def render_t2(out: Path, *, width: int, height: int, fps: int, frame_limit: int | None) -> Path:
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_t2_handover.yaml")
    limits = GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t2_handover.yaml")
    table_top = float(cfg.table_pos[2] + cfg.table_size[2])
    state: dict[str, Any] = {"result": None}

    def metrics(e: DualPandaEnv) -> list[tuple[str, str]]:
        slot = e.object_pose("slot")
        peg = e.object_pose("peg")
        height = slot.position[2] - 0.025 - table_top
        depth = (slot.position[2] + 0.025) - (peg.position[2] - 0.045)
        lateral = float(np.linalg.norm(peg.position[:2] - slot.position[:2]))
        return [
            ("Slot height", f"{height * 1000:6.1f} mm"),
            ("Insertion depth", f"{max(depth, 0.0) * 1000:6.1f} mm"),
            ("Lateral error", f"{lateral * 1000:6.1f} mm"),
            ("Slot tilt", f"{_tilt_deg(e, 'slot'):5.2f} deg"),
            ("Peg tilt", f"{_tilt_deg(e, 'peg'):5.2f} deg"),
            ("Max contact", f"{rec.max_force_n:.1f} N"),
        ]

    rec = Recorder(
        out, title="T2 · Hold + Peg-in-Slot Insertion",
        width=width, height=height, fps=fps, frame_limit=frame_limit,
    )
    rec.metrics_fn = metrics
    res = run_t2_hold_and_insert(cfg, limits, scene, step_callback=rec.callback)
    state["result"] = res
    detail = [
        f"Slot height: {res.slot_height_above_table_m * 1000:.1f} mm   "
        f"Insertion: {res.insertion_depth_m * 1000:.1f} mm",
        f"Lateral error: {res.lateral_err_m * 1000:.1f} mm   "
        f"Max force: {res.max_force_n:.2f} N   Safety stop: {'yes' if res.safety_stopped else 'no'}",
    ]
    if not res.passed and res.reason:
        detail.append(f"Reason: {res.reason}")
    rec.set_verdict(res.passed, detail)
    rec.hold(1.6)
    return rec.finish()


# --------------------------------------------------------- M6 / No-coord / M2
DEFAULT_M6_RELEASE_REG = ROOT / "artifacts" / "m6_release_registered" / "registry"


def _render_t1_skill_rollout(
    out: Path,
    *,
    coordinated: bool,
    width: int,
    height: int,
    fps: int,
    frame_limit: int | None,
) -> Path:
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    limits = GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    env = DualPandaEnv(cfg)
    wm = WorldModel(env, limits, region=scene.target_region)
    compiler = StaticCompiler(limits, SAMPLER_CATALOG)
    reg = SkillRegistry(DEFAULT_M6_RELEASE_REG)
    spec = reg.load("bimanual_tray_carry", "0.1.2")
    compiled = compiler.compile(spec)

    title = (
        "T1 · M6 LLM Skill (bimanual_tray_carry v0.1.2)"
        if coordinated
        else "T1 · No-Coordination Ablation (smoothed Cartesian)"
    )
    rec = Recorder(out, title=title, width=width, height=height, fps=fps, frame_limit=frame_limit)
    rec.attach(env)

    def metrics(e: DualPandaEnv) -> list[tuple[str, str]]:
        tray = e.object_pose("tray")
        tilt = _tilt_deg(e, "tray")
        info = rec.last_info
        f_int = float(info.get("f_int", 0.0))
        if f_int <= 0.0:
            try:
                f_int = float(estimate_bimanual_internal_force(e, "tray").internal_force_n)
            except Exception:
                f_int = 0.0
        slip_mm = float(info.get("slip_m", 0.0)) * 1000.0
        rel_mm = float(info.get("rel_err_m", 0.0)) * 1000.0
        rel_deg = float(info.get("rel_err_deg", 0.0))
        return [
            ("Policy", "M6 DeepSeek DSL + TAMP" if coordinated else "No F_int / No Rel-Pose"),
            ("Tray tilt", f"{tilt:5.2f} deg   z: {tray.position[2]:.3f} m"),
            ("In target", "yes" if wm.in_region("tray", region=scene.target_region) else "no"),
            ("Internal force", f"{f_int:5.1f} N"),
            ("Grasp slip", f"{slip_mm:5.2f} mm (max {rec.max_slip_m * 1000:.2f} mm)"),
            ("Rel pose err", f"{rel_mm:5.1f} mm / {rel_deg:.1f} deg"),
            ("Max contact", f"{rec.max_force_n:5.1f} N"),
        ]

    rec.metrics_fn = metrics
    res = validate_l2_rollout(
        compiled,
        cfg,
        limits,
        scene,
        env=env,
        target_object="tray",
        perturbation=ScenePerturbation(scene_id="showcase_t1", seed=42),
        use_tamp=coordinated,
        check_end_in_region=True,
        use_internal_force_control=coordinated,
        use_rel_constraint=coordinated,
        step_callback=rec.callback,
    )
    if res.passed:
        detail = [
            f"Final in target: yes   Both arms released: yes   Max tilt: {res.max_tilt_deg:.2f} deg",
            f"Rel pose err: {res.rel_pose_error_m * 1000:.2f} mm / {res.rel_ori_error_deg:.2f} deg   F_int: {res.internal_force_n:.1f} N",
            f"Max grasp slip: {res.slip_m * 1000:.2f} mm (<= 5.0 mm)   TAMP: {'yes' if res.used_tamp else 'no'}",
        ]
    else:
        reason_clean = res.reason
        if "slip_limit" in reason_clean:
            reason_clean = f"safety_stop: slip_limit (slip {res.slip_m * 1000:.2f} mm > 5.0 mm)"
        elif "safety_stop" in reason_clean:
            reason_clean = reason_clean[:70]
        detail = [
            reason_clean,
            f"F_int mean: {res.internal_force_n:.1f} N   Max grasp slip: {res.slip_m * 1000:.2f} mm   Safety stop: {'yes' if res.safety_stopped else 'no'}",
            "Physical failure: loss of inward internal squeeze causes finger-handle slip.",
        ]
    rec.set_verdict(res.passed, detail)
    rec.hold(1.6)
    return rec.finish()


def render_m2_push(out: Path, *, width: int, height: int, fps: int, frame_limit: int | None) -> Path:
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    limits = GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    rec = Recorder(
        out, title="M2 · Single-Arm Push Oracle (disk)",
        width=width, height=height, fps=fps, frame_limit=frame_limit,
    )
    wm_ref: dict[str, Any] = {}

    def metrics(e: DualPandaEnv) -> list[tuple[str, str]]:
        disk = e.object_pose("disk")
        if "wm" not in wm_ref:
            wm_ref["wm"] = WorldModel(e, limits, region=scene.target_region)
        in_reg = wm_ref["wm"].in_region("disk", region=scene.target_region)
        return [
            ("Object", "disk (Graspable = False)"),
            ("Disk x,y", f"[{disk.position[0]:+.3f}, {disk.position[1]:+.3f}] m"),
            ("In target", "yes" if in_reg else "no"),
            ("Max contact", f"{rec.max_force_n:5.2f} N (limit 5.0 N)"),
        ]

    rec.metrics_fn = metrics
    res = run_single_arm_push_oracle(cfg, limits, scene, step_callback=rec.callback)
    detail = [
        f"Graspable(disk): {res.graspable}   End in target: {'yes' if res.end_in_region else 'no'}",
        f"Displacement: {res.displacement_m * 100:.1f} cm   Max contact: {res.max_force_n:.2f} N   Safety stop: {'yes' if res.safety_stopped else 'no'}",
    ]
    rec.set_verdict(res.passed, detail)
    rec.hold(1.6)
    return rec.finish()


# -------------------------------------------------------------- title/showcase
def make_title_card(
    out: Path,
    *,
    width: int,
    height: int,
    fps: int,
    seconds: float = 2.5,
    m7_showcase: bool = False,
) -> Path:
    img = Image.new("RGB", (width, height), (14, 16, 20))
    draw = ImageDraw.Draw(img)

    def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        try:
            return ImageFont.truetype(str(FONT_BOLD if bold else FONT), size)
        except Exception:
            return ImageFont.load_default()

    title = "EmbodiedAgent"
    sub = (
        "M1–M7: Bimanual Skill Synthesis, TAMP, Safety & Validation"
        if m7_showcase
        else "Dual-Arm Skill Synthesis, TAMP & Validation"
    )
    lines = (
        [
            "MuJoCo 3.4 · 2 × Franka Panda · DeepSeek LLM + PDDLStream + L0–L3 SPRT",
            "",
            "M2  Single-Arm Push Oracle on non-graspable disk  —  PASS",
            "T1  M6 LLM-synthesized Release skill (Holdout 92/100)  —  SUCCESS",
            "T1  No-Coordination (0/100) & Single-Arm (0/100)  —  SLIP / TILT FAIL",
            "T2  One-arm hold + peg insertion (85% ON vs 0% OFF)  —  SUCCESS",
        ]
        if m7_showcase
        else [
            "MuJoCo 3.4  ·  2 × Franka Panda  ·  scripted Oracle executions",
            "",
            "T1  bimanual tray co-carry  —  success",
            "T1  single-arm baseline  —  failure",
            "T2  one-arm hold + one-arm peg-in-slot insertion",
        ]
    )
    f_t = font(56, bold=True)
    f_s = font(24)
    f_l = font(18)
    tw = draw.textlength(title, font=f_t)
    draw.text(((width - tw) / 2, height * 0.22), title, font=f_t, fill=(245, 245, 245))
    sw = draw.textlength(sub, font=f_s)
    draw.text(((width - sw) / 2, height * 0.22 + 76), sub, font=f_s, fill=(120, 215, 255))
    y = height * 0.52
    for line in lines:
        lw = draw.textlength(line, font=f_l)
        draw.text(((width - lw) / 2, y), line, font=f_l, fill=(210, 210, 210))
        y += 28
    draw.text((width - 250, height - 24), "EmbodiedAgent · MuJoCo dual-Panda", font=font(13), fill=(160, 160, 160))

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ea_title_") as tmp:
        tmp_path = Path(tmp)
        for i in range(int(seconds * fps)):
            img.save(tmp_path / f"frame_{i:05d}.png")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(fps), "-i", str(tmp_path / "frame_%05d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                "-movflags", "+faststart", str(out),
            ],
            check=True,
        )
    return out


def concat_videos(out: Path, parts: list[Path], *, fps: int) -> Path:
    with tempfile.TemporaryDirectory(prefix="ea_concat_") as tmp:
        list_file = Path(tmp) / "list.txt"
        list_file.write_text(
            "".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(list_file),
                "-c", "copy", "-movflags", "+faststart", str(out),
            ],
            check=True,
        )
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=(
            "all",
            "all-extended",
            "t1-success",
            "t1-failure",
            "t1-m6",
            "t1-no-coord",
            "m2-push",
            "t2",
            "showcase",
            "showcase-m7",
            "new-showcase",
        ),
        default="all",
    )
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--quick", action="store_true", help="cap each clip at 90 frames")
    parser.add_argument("--no-showcase", action="store_true")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    limit = 90 if args.quick else None
    kwargs = dict(width=args.width, height=args.height, fps=args.fps, frame_limit=limit)

    paths = {
        "t1-success": out_dir / "t1_bimanual_carry_success.mp4",
        "t1-failure": out_dir / "t1_single_arm_failure.mp4",
        "t1-m6": out_dir / "t1_m6_generated_release.mp4",
        "t1-no-coord": out_dir / "t1_no_coordination_failure.mp4",
        "m2-push": out_dir / "m2_single_arm_push.mp4",
        "t2": out_dir / "t2_hold_and_insert.mp4",
    }
    t0 = time.time()
    if args.mode in ("all", "all-extended", "t1-success"):
        render_t1_success(paths["t1-success"], **kwargs)
    if args.mode in ("all", "all-extended", "t1-failure") or (
        args.mode == "new-showcase" and not paths["t1-failure"].exists()
    ):
        render_t1_failure(paths["t1-failure"], **kwargs)
    if args.mode in ("all-extended", "new-showcase", "t1-m6"):
        _render_t1_skill_rollout(paths["t1-m6"], coordinated=True, **kwargs)
    if args.mode in ("all-extended", "new-showcase", "t1-no-coord"):
        _render_t1_skill_rollout(paths["t1-no-coord"], coordinated=False, **kwargs)
    if args.mode in ("all-extended", "new-showcase", "m2-push"):
        render_m2_push(paths["m2-push"], **kwargs)
    if args.mode in ("all", "all-extended", "t2") or (
        args.mode == "new-showcase" and not paths["t2"].exists()
    ):
        render_t2(paths["t2"], **kwargs)

    if args.mode in ("all", "all-extended", "showcase") and not args.no_showcase:
        orig = [paths["t1-success"], paths["t1-failure"], paths["t2"]]
        missing = [p for p in orig if not p.exists()]
        if missing:
            raise SystemExit(f"cannot build showcase; missing {missing}")
        with tempfile.TemporaryDirectory(prefix="ea_showcase_") as tmp_dir:
            title = make_title_card(
                Path(tmp_dir) / "showcase_title.mp4",
                width=args.width, height=args.height, fps=args.fps,
            )
            concat_videos(
                out_dir / "showcase_dual_arm.mp4",
                [title, *orig],
                fps=args.fps,
            )
    if args.mode in ("all-extended", "new-showcase", "showcase-m7") and not args.no_showcase:
        ext = [paths["m2-push"], paths["t1-m6"], paths["t1-no-coord"], paths["t1-failure"], paths["t2"]]
        missing = [p for p in ext if not p.exists()]
        if missing:
            raise SystemExit(f"cannot build showcase-m7; missing {missing}")
        with tempfile.TemporaryDirectory(prefix="ea_showcase_m7_") as tmp_dir:
            title_m7 = make_title_card(
                Path(tmp_dir) / "showcase_m7_title.mp4",
                width=args.width, height=args.height, fps=args.fps, seconds=3.0, m7_showcase=True,
            )
            concat_videos(
                out_dir / "showcase_m1_m7.mp4",
                [title_m7, *ext],
                fps=args.fps,
            )
    print(f"done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
