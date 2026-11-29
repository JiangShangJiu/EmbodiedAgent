"""T2 extension scenario: suspended slot hold + 4 mm-gap peg insertion (with MaintainConstraint)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np

from ..config import GlobalLimits, SceneConfig
from ..environment.dual_panda import DualPandaConfig, DualPandaEnv, Pose
from ..execution.primitives import PrimitiveRunner
from ..planning.motion.dual_arm_ik import FINGERTIP_OFFSET_Z, hand_pose_from_grasp_pose, solve_arm_ik
from ..planning.motion.dual_arm_motion import plan_single_arm_rrt
from ..safety.monitor import SafetyMonitor
from ..world_model.predicates import WorldModel, relative_pose


def _q_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    return r @ v


def _hand_for_tip(tip_pos: np.ndarray, hand_quat: np.ndarray) -> Pose:
    # Tool Z axis points along +Z_hand by FINGERTIP_OFFSET_Z to fingertip pad center.
    z_axis = _q_rot(hand_quat, np.array([0.0, 0.0, 1.0]))
    return Pose(np.asarray(tip_pos, dtype=float) - FINGERTIP_OFFSET_Z * z_axis, np.asarray(hand_quat, dtype=float))


@dataclass
class T2Result:
    passed: bool
    reason: str = ""
    slot_height_above_table_m: float = 0.0
    insertion_depth_m: float = 0.0
    lateral_err_m: float = 0.0
    rel_pose_error_m: float = 0.0
    max_force_n: float = 0.0
    jammed: bool = False
    safety_stopped: bool = False
    handover_ok: bool = False
    elapsed_s: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


def run_t2_hold_and_insert(
    t2_config: DualPandaConfig,
    limits: GlobalLimits,
    scene_t2: SceneConfig,
    *,
    seed: int = 0,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
    pose_noise_xy_m: tuple[float, float] = (0.0, 0.0),
    use_maintain_constraint: bool = True,
    step_callback: Any | None = None,
) -> T2Result:
    """Execute T2: left holds suspended slotted receptacle (~13-15 cm), right inserts 4 mm-gap peg."""
    t0 = time.perf_counter()
    env = DualPandaEnv(t2_config)
    env.reset()

    if abs(mass_scale - 1.0) > 1e-6:
        for obj_name in ("slot", "peg"):
            if obj_name in env.body_ids:
                bid = env.body_ids[obj_name]
                env.model.body_mass[bid] *= float(mass_scale)
                env.model.body_inertia[bid] *= float(mass_scale)
    if abs(friction_scale - 1.0) > 1e-6:
        for pid in range(env.model.npair):
            env.model.pair_friction[pid, :2] *= float(friction_scale)

    p_slot0 = env.object_pose("slot")
    p_peg0 = env.object_pose("peg")
    env.set_object_pose(
        "slot",
        np.array([p_slot0.position[0] + pose_noise_xy_m[0], p_slot0.position[1] + pose_noise_xy_m[1], p_slot0.position[2]]),
        p_slot0.quaternion,
    )
    env.set_object_pose(
        "peg",
        np.array([p_peg0.position[0] - pose_noise_xy_m[0], p_peg0.position[1] - pose_noise_xy_m[1], p_peg0.position[2]]),
        p_peg0.quaternion,
    )
    for _ in range(120):
        env.step_physics()

    wm = WorldModel(env, limits, region=scene_t2.target_region)
    monitor = SafetyMonitor(limits)
    runner = PrimitiveRunner(env, wm, limits, monitor)

    max_f = 0.0
    def _cb(e, info):
        nonlocal max_f
        for c in e.contacts():
            max_f = max(max_f, float(np.linalg.norm(c.force[:3])))
        if step_callback is not None:
            step_callback(e, info)

    runner.step_callback = _cb

    # 1. Left arm grasps slot from -X side (leaving top +Z cavity completely open!)
    # Tool Z points +X_world, pitched 15 deg downward so the wrist clears the
    # table (a purely horizontal grasp puts link6 into the table during the
    # slide-in).  Fingers open along +/-Y around the 48 mm outer walls.
    slot_p = env.object_pose("slot")
    _yaw_pitch = math.radians(90.0 + 15.0)
    hq_side_l = np.array(
        [math.cos(_yaw_pitch / 2.0), 0.0, math.sin(_yaw_pitch / 2.0), 0.0]
    )
    h_slot_grasp = _hand_for_tip(slot_p.position + np.array([-0.016, 0.0, 0.002]), hq_side_l)
    h_slot_pre = Pose(h_slot_grasp.position + np.array([-0.08, 0.0, 0.0]), h_slot_grasp.quaternion)

    r_l1 = runner.move_to_pose("left", h_slot_pre, ignored_bodies=("slot", "peg"), timeout_s=20.0)
    if r_l1.status != "success":
        return T2Result(False, reason=f"left_approach:{r_l1.status}:{r_l1.message}", safety_stopped=(r_l1.status == "safety_stop"), elapsed_s=time.perf_counter() - t0)
    r_l2 = runner.move_relative("left", np.array([0.08, 0.0, 0.0]), max_speed_m_s=0.06, timeout_s=5.0)
    if r_l2.status != "success":
        return T2Result(False, reason=f"left_slide_in:{r_l2.status}", safety_stopped=(r_l2.status == "safety_stop"), elapsed_s=time.perf_counter() - t0)
    g_l = runner.grasp("left", "slot", timeout_s=2.5)
    if g_l.status != "success":
        return T2Result(False, reason=f"left_grasp:{g_l.status}:{g_l.message}", safety_stopped=(g_l.status == "safety_stop"), elapsed_s=time.perf_counter() - t0)
    # Lift slot ~140 mm off the table, then shift it toward +X (the right arm's
    # side).  A +Y lateral move drives joint5 into its hard limit from this
    # pitched grasp; +X keeps the wrist comfortably inside its range.
    r_l3 = runner.move_relative("left", np.array([0.0, 0.0, 0.14]), max_speed_m_s=0.06, timeout_s=8.0)
    if r_l3.status != "success":
        return T2Result(False, reason=f"left_lift:{r_l3.status}:{r_l3.message}", safety_stopped=(r_l3.status == "safety_stop"), elapsed_s=time.perf_counter() - t0)
    r_l3b = runner.move_relative("left", np.array([0.22, 0.0, 0.0]), max_speed_m_s=0.06, timeout_s=8.0)
    if r_l3b.status != "success":
        return T2Result(False, reason=f"left_shift:{r_l3b.status}:{r_l3b.message}", safety_stopped=(r_l3b.status == "safety_stop"), elapsed_s=time.perf_counter() - t0)

    slot_held = env.object_pose("slot")
    table_top_z = float(t2_config.table_pos[2] + t2_config.table_size[2])
    slot_height_above_table = float(slot_held.position[2] - 0.025 - table_top_z)

    # 2. Right arm picks up the 32 mm peg from above
    peg_p = env.object_pose("peg")
    hq_down = np.array([0.0, 1.0, 0.0, 0.0])
    # Grasp near the top of the 90 mm peg so the whole gripper stays above the
    # slot mouth during insertion.
    h_peg = hand_pose_from_grasp_pose(peg_p.position + np.array([0.0, 0.0, 0.035]), hq_down)
    h_peg_pre = Pose(h_peg.position + np.array([0.0, 0.0, 0.09]), h_peg.quaternion)
    r_r1 = runner.move_to_pose("right", h_peg_pre, ignored_bodies=("slot", "peg"), timeout_s=20.0)
    if r_r1.status != "success":
        return T2Result(False, reason=f"right_approach:{r_r1.status}:{r_r1.message}", slot_height_above_table_m=slot_height_above_table, safety_stopped=(r_r1.status == "safety_stop"), elapsed_s=time.perf_counter() - t0)
    r_r2 = runner.move_relative("right", np.array([0.0, 0.0, -0.09]), max_speed_m_s=0.06, timeout_s=5.0)
    if r_r2.status != "success":
        return T2Result(False, reason=f"right_descend:{r_r2.status}", safety_stopped=(r_r2.status == "safety_stop"), elapsed_s=time.perf_counter() - t0)
    g_r = runner.grasp("right", "peg", timeout_s=2.5)
    if g_r.status != "success":
        return T2Result(False, reason=f"right_grasp:{g_r.status}:{g_r.message}", slot_height_above_table_m=slot_height_above_table, safety_stopped=(g_r.status == "safety_stop"), elapsed_s=time.perf_counter() - t0)
    r_r3 = runner.move_relative("right", np.array([0.0, 0.0, 0.17]), max_speed_m_s=0.06, timeout_s=6.0)
    if r_r3.status != "success":
        return T2Result(False, reason=f"right_lift:{r_r3.status}", safety_stopped=(r_r3.status == "safety_stop"), elapsed_s=time.perf_counter() - t0)

    # Ablation without MaintainConstraint: left releases suspended slot so it drops / misaligns
    if not use_maintain_constraint:
        runner.release(("left",), timeout_s=2.0)

    # 3. Align peg above suspended slot cavity & maintain relative constraint.
    # Raise the peg first: the direct traverse from y=+0.18 to y=-0.18 passes
    # over the left forearm with only ~2 mm margin.  A high start plus a high
    # align target route the right hand well above the left arm.
    r_up = runner.move_relative("right", np.array([0.0, 0.0, 0.12]), max_speed_m_s=0.06, timeout_s=5.0)
    if r_up.status != "success":
        return T2Result(False, reason=f"right_raise:{r_up.status}:{r_up.message}", slot_height_above_table_m=slot_height_above_table, safety_stopped=(r_up.status == "safety_stop"), elapsed_s=time.perf_counter() - t0)
    slot_now = env.object_pose("slot")
    peg_now = env.object_pose("peg")
    ee_r_now = env.ee_pose("right")
    peg_to_hand_r = ee_r_now.position - peg_now.position
    above_slot_hand = slot_now.position + np.array([0.0, 0.0, 0.180]) + peg_to_hand_r
    r_align = runner.move_to_pose("right", Pose(above_slot_hand, hq_down), ignored_bodies=("slot", "peg"), timeout_s=25.0, use_rrt=True, max_joint_vel=0.18)
    if r_align.status != "success":
        return T2Result(False, reason=f"right_align:{r_align.status}:{r_align.message}", slot_height_above_table_m=slot_height_above_table, safety_stopped=(r_align.status == "safety_stop"), elapsed_s=time.perf_counter() - t0)

    rel_pre_insert = relative_pose(env.ee_pose("left"), env.ee_pose("right"))
    if use_maintain_constraint:
        mc = runner.maintain_constraint("closed_chain", rel_pose=rel_pre_insert, duration_s=0.2, timeout_s=2.0)
        if mc.status != "success":
            return T2Result(False, reason=f"maintain_constraint:{mc.status}", safety_stopped=(mc.status == "safety_stop"), elapsed_s=time.perf_counter() - t0)

    # 4. Compliant insertion straight down into the suspended 4 mm-clearance cavity.
    # Stop at ~20 mm insertion depth (acceptance is >= 15 mm).  The parallel
    # gripper fingers are wider than the peg, so a deeper 42 mm insertion would
    # drag the fingers through the 40 mm cavity, generating ~1.5 N wall contact
    # and pushing the weakly held slot out of the left gripper.
    slot_ins_base = env.object_pose("slot")
    # Peg center 50 mm above slot centre => 20 mm insertion depth for a 90 mm
    # peg (peg bottom = centre - 45 mm; slot mouth = centre + 25 mm).
    insert_hand = slot_ins_base.position + np.array([0.0, 0.0, 0.050]) + peg_to_hand_r
    ins_res = runner.compliant_move(
        "right",
        insert_hand,
        hq_down,
        stiffness_trans=np.array([450.0, 450.0, 350.0]),
        max_force_n=25.0,
        max_speed_m_s=0.035,
        timeout_s=6.0,
    )
    for _ in range(100):
        env.step_physics(runner._assemble_ctrl())

    slot_fin = env.object_pose("slot")
    peg_fin = env.object_pose("peg")
    lateral_err = float(np.linalg.norm(peg_fin.position[:2] - slot_fin.position[:2]))
    slot_mouth_z = float(slot_fin.position[2] + 0.025)
    peg_bottom_z = float(peg_fin.position[2] - 0.045)
    insertion_depth = float(slot_mouth_z - peg_bottom_z)
    rel_fin = relative_pose(env.ee_pose("left"), env.ee_pose("right"))
    rel_err = float(np.linalg.norm(rel_fin.position - rel_pre_insert.position))
    max_f = max(max_f, ins_res.max_force_n)
    jammed = ins_res.status == "guard_triggered" and max_f > 22.0

    height_fin = float(slot_fin.position[2] - 0.025 - table_top_z)
    ok = (
        ins_res.status == "success"
        and height_fin >= 0.08
        and insertion_depth >= 0.015
        and lateral_err <= 0.015
        and not jammed
        and monitor.safety_stop_count == 0
    )
    reason = ""
    if not ok:
        if ins_res.status != "success":
            reason = f"insert_{ins_res.status}:{ins_res.message}"
        elif height_fin < 0.08:
            reason = f"slot_not_suspended:{height_fin:.3f}m"
        elif insertion_depth < 0.015:
            reason = f"shallow_insertion:{insertion_depth:.4f}m"
        elif lateral_err > 0.015:
            reason = f"lateral_miss:{lateral_err:.4f}m"
        else:
            reason = "jammed_or_safety"
    return T2Result(
        passed=ok,
        reason=reason,
        slot_height_above_table_m=height_fin,
        insertion_depth_m=insertion_depth,
        lateral_err_m=lateral_err,
        rel_pose_error_m=rel_err,
        max_force_n=max_f,
        jammed=jammed,
        safety_stopped=(monitor.safety_stop_count > 0),
        handover_ok=True,
        elapsed_s=time.perf_counter() - t0,
    )
