"""M2 single-arm planar push Oracle regression on non-graspable objects (TASKS.md §9.2 M2)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable

import mujoco
import numpy as np

from ..config import GlobalLimits, SceneConfig
from ..environment.dual_panda import DualPandaConfig, DualPandaEnv, Pose
from ..execution.primitives import PrimitiveRunner
from ..planning.motion.dual_arm_ik import hand_pose_from_grasp_pose
from ..safety.monitor import SafetyMonitor
from ..world_model.predicates import WorldModel


@dataclass
class PushRegressionResult:
    passed: bool
    reason: str
    graspable: bool
    start_in_region: bool
    end_in_region: bool
    displacement_m: float
    max_force_n: float
    safety_stopped: bool
    disk_pose: tuple[float, float, float]
    elapsed_s: float


def run_single_arm_push_oracle(
    config: DualPandaConfig,
    limits: GlobalLimits,
    scene: SceneConfig,
    *,
    object_name: str = "disk",
    arm: str = "left",
    start_xy: tuple[float, float] = (-0.10, 0.28),
    goal_xy: tuple[float, float] = (-0.10, 0.04),
    step_callback: Callable[[DualPandaEnv, dict[str, Any]], None] | None = None,
) -> PushRegressionResult:
    """Push a non-graspable cylinder/object into ``scene.target_region`` with one arm."""
    t0 = time.perf_counter()
    env = DualPandaEnv(config)
    # Keep tray parked outside target_region (T1 start pose) so the table center is clear.
    if "tray" in env.body_ids and object_name != "tray":
        tray_z = float(env.object_pose("tray").position[2])
        env.set_object_pose("tray", np.array([0.0, -0.22, tray_z]), np.array([1.0, 0.0, 0.0, 0.0]))
    start_z = float(env.object_pose(object_name).position[2])
    env.set_object_pose(
        object_name,
        np.array([float(start_xy[0]), float(start_xy[1]), start_z]),
        np.array([1.0, 0.0, 0.0, 0.0]),
    )
    for _ in range(80):
        env.step_physics()

    wm = WorldModel(env, limits, region=scene.target_region)
    monitor = SafetyMonitor(limits)
    runner = PrimitiveRunner(env, wm, limits, monitor)

    graspable = bool(wm.graspable(object_name))
    start_in_reg = bool(wm.in_region(object_name, region=scene.target_region))
    p_start = env.object_pose(object_name)

    half = wm._object_half_extents(object_name)
    radius_m = float(max(half[0], half[1]))
    d_xy = np.array([float(goal_xy[0]) - float(p_start.position[0]), float(goal_xy[1]) - float(p_start.position[1])])
    dist_xy = float(np.linalg.norm(d_xy))
    if dist_xy < 1e-6:
        raise ValueError("push start and goal must differ")
    u_xy = d_xy / dist_xy

    # Close fingers into a flat pusher paddle perpendicular to push direction u_xy.
    # For push predominantly along Y, align fingers along X ([0, sqrt(0.5), sqrt(0.5), 0]).
    runner._gripper_cmd[arm] = 0.0
    standoff_m = radius_m + 0.036
    tip_z = float(p_start.position[2]) + 0.008
    if abs(u_xy[1]) >= abs(u_xy[0]):
        hq = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
    else:
        hq = np.array([0.0, 1.0, 0.0, 0.0]) if arm == "left" else np.array([0.0, 0.0, 1.0, 0.0])

    pre_tip = np.array([
        float(p_start.position[0]) - standoff_m * float(u_xy[0]),
        float(p_start.position[1]) - standoff_m * float(u_xy[1]),
        tip_z + 0.06,
    ])
    pre_hand = hand_pose_from_grasp_pose(pre_tip, hq)

    max_force = 0.0

    def _obs_cb(e: DualPandaEnv, _info: dict[str, Any]) -> None:
        nonlocal max_force
        for c in e.contacts():
            if object_name in (c.body1, c.body2) and (
                c.body1.startswith(f"{arm}_") or c.body2.startswith(f"{arm}_")
            ):
                max_force = max(max_force, float(np.linalg.norm(c.force[:3])))
        if step_callback is not None:
            step_callback(e, _info)

    runner.step_callback = _obs_cb

    res_pre = runner.move_to_pose(arm, pre_hand, ignored_bodies=(object_name,), max_joint_vel=0.35, timeout_s=10.0)
    if res_pre.status != "success":
        p_cur = env.object_pose(object_name)
        return PushRegressionResult(
            False,
            f"pre_push_failed:{res_pre.status}:{res_pre.message}",
            graspable,
            start_in_reg,
            wm.in_region(object_name),
            float(np.linalg.norm(p_cur.position[:2] - p_start.position[:2])),
            max_force,
            monitor.safety_stop_count > 0,
            tuple(round(float(v), 4) for v in p_cur.position),
            time.perf_counter() - t0,
        )

    # Settle fingers closed before descending
    for _ in range(100):
        env.step_physics(runner._assemble_ctrl())

    res_down = runner.move_relative(
        arm,
        np.array([0.0, 0.0, -0.06]),
        max_speed_m_s=0.04,
        stiffness_trans=np.array([700.0, 700.0, 400.0]),
        timeout_s=5.0,
    )
    if res_down.status != "success":
        p_cur = env.object_pose(object_name)
        return PushRegressionResult(
            False,
            f"descend_failed:{res_down.status}:{res_down.message}",
            graspable,
            start_in_reg,
            wm.in_region(object_name),
            float(np.linalg.norm(p_cur.position[:2] - p_start.position[:2])),
            max_force,
            monitor.safety_stop_count > 0,
            tuple(round(float(v), 4) for v in p_cur.position),
            time.perf_counter() - t0,
        )

    push_vec = np.array([
        float(u_xy[0]) * (dist_xy + standoff_m * 0.40),
        float(u_xy[1]) * (dist_xy + standoff_m * 0.40),
        0.0,
    ])
    res_push = runner.move_relative(
        arm,
        push_vec,
        max_speed_m_s=0.030,
        stiffness_trans=np.array([700.0, 700.0, 350.0]),
        timeout_s=15.0,
    )
    if res_push.status != "success":
        p_cur = env.object_pose(object_name)
        return PushRegressionResult(
            False,
            f"push_failed:{res_push.status}:{res_push.message}",
            graspable,
            start_in_reg,
            wm.in_region(object_name),
            float(np.linalg.norm(p_cur.position[:2] - p_start.position[:2])),
            max_force,
            monitor.safety_stop_count > 0,
            tuple(round(float(v), 4) for v in p_cur.position),
            time.perf_counter() - t0,
        )

    res_up = runner.move_relative(arm, np.array([0.0, 0.0, 0.08]), max_speed_m_s=0.08, timeout_s=4.0)
    for _ in range(300):
        env.step_physics(runner._assemble_ctrl())

    p_end = env.object_pose(object_name)
    disp = float(np.linalg.norm(p_end.position[:2] - p_start.position[:2]))
    end_in_reg = bool(wm.in_region(object_name, region=scene.target_region, vel_tol=0.01))
    obj_lim = float(limits.object_contact_force_limits_n.get(object_name, limits.max_contact_force_n))
    safety_stopped = monitor.safety_stop_count > 0 or res_up.status == "safety_stop"

    reason = ""
    if safety_stopped:
        reason = "safety_stop"
    elif max_force > obj_lim:
        reason = f"force_exceeded:{max_force:.2f}>{obj_lim:.2f}"
    elif not end_in_reg:
        reason = "end_not_in_region"

    return PushRegressionResult(
        passed=(not safety_stopped and max_force <= obj_lim and end_in_reg and not graspable),
        reason=reason,
        graspable=graspable,
        start_in_region=start_in_reg,
        end_in_region=end_in_reg,
        displacement_m=disp,
        max_force_n=max_force,
        safety_stopped=safety_stopped,
        disk_pose=tuple(round(float(v), 4) for v in p_end.position),
        elapsed_s=time.perf_counter() - t0,
    )
