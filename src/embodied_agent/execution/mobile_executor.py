"""Unified 500 Hz execution layer, online dynamic conveyor tracker, and closed-loop TAMP runner.

Decouples:
- Task Planning Layer (``planning/mobile_tamp``) -> generates ``SymbolicPlanStep`` plans
- Motion Planning Layer (``planning/mobile_motion``) -> paths, IK, closed-chain carry, predictions
- Real-Time Control Layer (``control/mobile_whole_body``) -> 500 Hz torque & impedance control

Supports:
- Obstacle-avoiding omnidirectional base navigation;
- Single-arm pick/place and simultaneous parallel dual-arm pick/place;
- Bimanual cooperative crate grasp, lift, whole-body transport (maintaining upright
  attitude & closed-chain relative pose + inward internal force), and placement;
- Dynamic conveyor grasping in BOTH ``stationary_base`` AND ``moving_base`` modes
  with 500 Hz online target tracking;
- Closed-loop anomaly detection (grasp failure, target workspace escape) triggering
  genuine online TAMP replanning from live world state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

import mujoco
import numpy as np

from ..config import GlobalLimits
from ..control.internal_force import estimate_bimanual_internal_force
from ..control.mobile_whole_body import WholeBodyTorqueAssembler
from ..environment.dual_panda import Pose
from ..environment.mobile_dual_panda import BasePose, MobileDualPandaEnv
from ..planning.mobile_motion import (
    BaseTrajectory,
    ConveyorStateEstimator,
    MobileObstacleMap,
    WholeBodyTrajectory,
    angle_diff,
    plan_base_path,
    wrap_angle,
)
from ..planning.mobile_tamp import (
    MobileGoalSpec,
    MobileTAMPPlanSummary,
    UnifiedMobileTAMPPlanner,
    format_plan_step,
)
from ..planning.motion.dual_arm_ik import arm_q_from_data
from ..planning.symbolic.domain import SymbolicPlanStep
from ..safety.mobile_monitor import MobileSafetyMonitor
from ..world_model.mobile_world import MobileWorldModel, top_down_hand_quat, yaw_to_quat
from ..world_model.predicates import _q_conj, _q_mul, _q_normalize, _q_rotate, relative_pose

MobileStepCallback = Callable[[MobileDualPandaEnv, dict[str, Any]], None]


def _q_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    a = _q_normalize(q0)
    b = _q_normalize(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        return _q_normalize((1.0 - alpha) * a + alpha * b)
    th0 = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    th = th0 * alpha
    s0 = math.cos(th) - dot * math.sin(th) / math.sin(th0)
    s1 = math.sin(th) / math.sin(th0)
    return _q_normalize(s0 * a + s1 * b)


def _pose_rel_err(env: MobileDualPandaEnv, ref: Pose | None) -> tuple[float, float]:
    if ref is None:
        return 0.0, 0.0
    cur = relative_pose(env.ee_pose("left"), env.ee_pose("right"))
    dp = float(np.linalg.norm(cur.position - ref.position))
    q0 = _q_normalize(ref.quaternion)
    q1 = _q_normalize(cur.quaternion)
    dot = float(np.clip(abs(np.dot(q0, q1)), -1.0, 1.0))
    da = float(np.degrees(2.0 * np.arccos(dot)))
    return dp, da


@dataclass
class MobileActionResult:
    status: str  # success | replan_needed | safety_stop | failed
    action: str
    reason: str = ""
    max_tilt_deg: float = 0.0
    max_rel_err_m: float = 0.0
    max_rel_err_deg: float = 0.0
    internal_force_n: float = 0.0
    min_arm_dist_m: float = 0.20
    qp_p99_ms: float = 0.0
    intercept_mode: str = ""


@dataclass
class MobileExecutionReport:
    success: bool
    goal_satisfied: bool
    plans_generated: list[MobileTAMPPlanSummary] = field(default_factory=list)
    replan_events: list[dict[str, Any]] = field(default_factory=list)
    step_results: list[MobileActionResult] = field(default_factory=list)
    max_crate_tilt_deg: float = 0.0
    max_rel_err_m: float = 0.0
    max_rel_err_deg: float = 0.0
    mean_internal_force_n: float = 0.0
    min_arm_dist_m: float = 0.20
    qp_p99_ms: float = 0.0
    safety_stops: int = 0
    sim_time_s: float = 0.0
    final_facts: dict[str, Any] = field(default_factory=dict)


class MobileSkillExecutor:
    """Executes unified mobile TAMP plans in real 500 Hz MuJoCo physics."""

    def __init__(
        self,
        env: MobileDualPandaEnv,
        wm: MobileWorldModel,
        limits: GlobalLimits,
        *,
        obs_map: MobileObstacleMap | None = None,
        estimator: ConveyorStateEstimator | None = None,
        monitor: MobileSafetyMonitor | None = None,
        step_callback: MobileStepCallback | None = None,
    ):
        self.env = env
        self.wm = wm
        self.limits = limits
        self.obs_map = obs_map or MobileObstacleMap(env.config)
        self.estimator = estimator or ConveyorStateEstimator()
        self.monitor = monitor or MobileSafetyMonitor(limits)
        self.ctrl = WholeBodyTorqueAssembler(env)
        self.step_callback = step_callback
        self.dt = float(env.config.timestep_s)

        # Seated bimanual grasp geometry recorded at Cohold and maintained during whole-body carry
        self._coheld_obj: str | None = None
        self._coheld_rel_ref: Pose | None = None
        self._carry_left_local: np.ndarray | None = None   # left hand pos in base frame at carry pose
        self._carry_right_local: np.ndarray | None = None  # right hand pos in base frame at carry pose
        self._carry_span_base: np.ndarray | None = None    # (p_R - p_L) in base frame
        self._active_step_label: str = ""
        self._active_step_index: int = 0
        self._plan_labels: list[str] = []
        self._replan_banner: str = ""
        self._last_safety_reason: str = ""

        # Optional test/demo fault injection hooks (trigger genuine closed-loop replanning!)
        self.inject_grasp_miss_targets: set[str] = set()
        self.inject_belt_surge_on_target: dict[str, float] = {}
        self._injected_already: set[str] = set()

    def set_plan_hud_context(
        self,
        plan_labels: list[str],
        step_index: int,
        step_label: str,
        replan_banner: str = "",
    ) -> None:
        self._plan_labels = list(plan_labels)
        self._active_step_index = int(step_index)
        self._active_step_label = step_label
        self._replan_banner = replan_banner

    def _emit_telemetry(self, extra: dict[str, Any] | None = None) -> None:
        if self.step_callback is None:
            return
        info: dict[str, Any] = {
            "step_index": self._active_step_index,
            "step_label": self._active_step_label,
            "plan_labels": self._plan_labels,
            "replan_banner": self._replan_banner,
            "base_pose": self.env.base_pose(),
            "base_vel": self.env.base_velocity(),
            "coheld_obj": self._coheld_obj,
            "safety_state": self.monitor.state.value,
        }
        if extra:
            info.update(extra)
        self.step_callback(self.env, info)

    def _step_control(
        self,
        *,
        base_pose_des: BasePose | None = None,
        base_vel_des: np.ndarray | None = None,
        tau_left: np.ndarray | None = None,
        tau_right: np.ndarray | None = None,
        tick_index: int = 0,
        telemetry: dict[str, Any] | None = None,
    ) -> bool:
        """Advance one 500 Hz physics step via ``mj_step1 -> control -> mj_step2``."""
        self.env.advance_conveyors(self.dt)
        mujoco.mj_step1(self.env.model, self.env.data)
        self.env.apply_conveyor_forces()
        u = self.ctrl.assemble(
            base_pose_des=base_pose_des,
            base_vel_des=base_vel_des,
            tau_left=tau_left,
            tau_right=tau_right,
        )
        self.env.data.ctrl[:] = u
        mujoco.mj_step2(self.env.model, self.env.data)

        if self.env.config.conveyors and tick_index % 20 == 0:
            self.estimator.sync_from_env(self.env, self.wm)

        if tick_index % 15 == 0:
            self._emit_telemetry(telemetry)

        if tick_index % 10 == 0:
            st = self.monitor.check(self.env, check_distance=(tick_index % 30 == 0))
            if not st.ok:
                self._last_safety_reason = "; ".join(v.message for v in st.violations if v.severity != "warning")
                return False
        return True

    def _move_arm_cartesian(
        self,
        arm: str,
        target_pose: Pose,
        *,
        duration_s: float | None = None,
        speed_m_s: float = 0.28,
        phase: str = "ArmMove",
    ) -> bool:
        """Smooth Cartesian impedance interpolation for one arm while holding base & other arm."""
        p0 = self.env.ee_pose(arm)
        dist = float(np.linalg.norm(target_pose.position - p0.position))
        dur = duration_s if duration_s is not None else max(dist / max(speed_m_s, 0.05), 0.35)
        n_steps = max(25, int(math.ceil(dur / self.dt)))
        prev_p = p0.position.copy()

        for k in range(n_steps):
            a = min(1.0, (k + 1) * self.dt / dur)
            s = 3.0 * a * a - 2.0 * a * a * a
            p_ref = (1.0 - s) * p0.position + s * target_pose.position
            q_ref = _q_slerp(p0.quaternion, target_pose.quaternion, s)
            v_ref = np.concatenate([np.clip((p_ref - prev_p) / self.dt, -0.45, 0.45), np.zeros(3)])
            prev_p = p_ref

            self.env.advance_conveyors(self.dt)
            mujoco.mj_step1(self.env.model, self.env.data)
            self.env.apply_conveyor_forces()
            tau = self.ctrl.cart_ctrl[arm].compute_torque(
                self.env.model, self.env.data, p_ref, q_ref, vel_des=v_ref
            )
            u = self.ctrl.assemble(
                tau_left=tau if arm == "left" else None,
                tau_right=tau if arm == "right" else None,
            )
            self.env.data.ctrl[:] = u
            mujoco.mj_step2(self.env.model, self.env.data)
            self.ctrl.q_hold[arm] = arm_q_from_data(self.env.model, self.env.data, arm)
            if self.env.config.conveyors and k % 20 == 0:
                self.estimator.sync_from_env(self.env, self.wm)
            if k % 15 == 0:
                self._emit_telemetry({"phase": phase, "arm": arm})
            if k % 12 == 0:
                if not self.monitor.check(self.env, check_distance=(k % 36 == 0)).ok:
                    return False
        return True

    def _move_arm_to_home(self, arm: str, *, duration_s: float = 0.70) -> bool:
        q_start = arm_q_from_data(self.env.model, self.env.data, arm)
        q_goal = np.asarray(
            self.env.config.left_home_pose if arm == "left" else self.env.config.right_home_pose,
            dtype=float,
        )
        n_steps = max(30, int(math.ceil(duration_s / self.dt)))
        for k in range(n_steps):
            a = min(1.0, (k + 1) * self.dt / duration_s)
            s = 3.0 * a * a - 2.0 * a * a * a
            self.ctrl.q_hold[arm] = (1.0 - s) * q_start + s * q_goal
            if not self._step_control(tick_index=k, telemetry={"phase": "Retract", "arm": arm}):
                return False
        return True

    def _move_both_arms_to_home(self, *, duration_s: float = 0.75) -> bool:
        ql0 = arm_q_from_data(self.env.model, self.env.data, "left")
        qr0 = arm_q_from_data(self.env.model, self.env.data, "right")
        ql_g = np.asarray(self.env.config.left_home_pose, dtype=float)
        qr_g = np.asarray(self.env.config.right_home_pose, dtype=float)
        n_steps = max(30, int(math.ceil(duration_s / self.dt)))
        for k in range(n_steps):
            a = min(1.0, (k + 1) * self.dt / duration_s)
            s = 3.0 * a * a - 2.0 * a * a * a
            self.ctrl.q_hold["left"] = (1.0 - s) * ql0 + s * ql_g
            self.ctrl.q_hold["right"] = (1.0 - s) * qr0 + s * qr_g
            if not self._step_control(tick_index=k, telemetry={"phase": "DualRetract"}):
                return False
        return True

    def _move_both_arms_cartesian_parallel(
        self,
        left_target: Pose,
        right_target: Pose,
        *,
        duration_s: float | None = None,
        speed_m_s: float = 0.26,
        phase: str = "ParallelDualMove",
    ) -> bool:
        pl0 = self.env.ee_pose("left")
        pr0 = self.env.ee_pose("right")
        dist = max(
            float(np.linalg.norm(left_target.position - pl0.position)),
            float(np.linalg.norm(right_target.position - pr0.position)),
        )
        dur = duration_s if duration_s is not None else max(dist / max(speed_m_s, 0.05), 0.40)
        n_steps = max(30, int(math.ceil(dur / self.dt)))
        prev_l = pl0.position.copy()
        prev_r = pr0.position.copy()

        for k in range(n_steps):
            a = min(1.0, (k + 1) * self.dt / dur)
            s = 3.0 * a * a - 2.0 * a * a * a
            pl_ref = (1.0 - s) * pl0.position + s * left_target.position
            pr_ref = (1.0 - s) * pr0.position + s * right_target.position
            ql_ref = _q_slerp(pl0.quaternion, left_target.quaternion, s)
            qr_ref = _q_slerp(pr0.quaternion, right_target.quaternion, s)
            vl_ref = np.concatenate([np.clip((pl_ref - prev_l) / self.dt, -0.45, 0.45), np.zeros(3)])
            vr_ref = np.concatenate([np.clip((pr_ref - prev_r) / self.dt, -0.45, 0.45), np.zeros(3)])
            prev_l, prev_r = pl_ref, pr_ref

            self.env.advance_conveyors(self.dt)
            mujoco.mj_step1(self.env.model, self.env.data)
            self.env.apply_conveyor_forces()
            tau_l = self.ctrl.cart_ctrl["left"].compute_torque(self.env.model, self.env.data, pl_ref, ql_ref, vel_des=vl_ref)
            tau_r = self.ctrl.cart_ctrl["right"].compute_torque(self.env.model, self.env.data, pr_ref, qr_ref, vel_des=vr_ref)
            self.env.data.ctrl[:] = self.ctrl.assemble(tau_left=tau_l, tau_right=tau_r)
            mujoco.mj_step2(self.env.model, self.env.data)
            self.ctrl.q_hold["left"] = arm_q_from_data(self.env.model, self.env.data, "left")
            self.ctrl.q_hold["right"] = arm_q_from_data(self.env.model, self.env.data, "right")

            if self.env.config.conveyors and k % 20 == 0:
                self.estimator.sync_from_env(self.env, self.wm)
            if k % 15 == 0:
                self._emit_telemetry({"phase": phase})
            if k % 12 == 0:
                if not self.monitor.check(self.env, check_distance=(k % 36 == 0)).ok:
                    return False
        return True

    def _actuate_grippers(
        self,
        arms: tuple[str, ...],
        target_cmd: float,
        *,
        duration_s: float = 0.28,
        phase: str = "Gripper",
    ) -> bool:
        start_cmds = {a: self.ctrl.gripper_cmd[a] for a in arms}
        n_steps = max(20, int(math.ceil(duration_s / self.dt)))
        for k in range(n_steps):
            a = min(1.0, (k + 1) / n_steps)
            for arm in arms:
                self.ctrl.gripper_cmd[arm] = (1.0 - a) * start_cmds[arm] + a * target_cmd
            if not self._step_control(tick_index=k, telemetry={"phase": phase}):
                return False
        return True

    # ========================================================== step dispatch
    def execute_step(self, step: SymbolicPlanStep) -> MobileActionResult:
        self.ctrl.sync_holds_from_env()
        name = step.name
        a = step.args

        if name == "move_base":
            bp1_tok, bt_handle, bp2_tok = a
            bt = bt_handle.value if hasattr(bt_handle, "value") else bt_handle
            goal_bp = BasePose(float(bp2_tok[0]), float(bp2_tok[1]), float(bp2_tok[2]))
            return self._exec_move_base(goal_bp, bt)

        if name == "pick_single":
            arm, obj, slot, bp_tok, _g, _q = a
            return self._exec_pick_single(str(arm), str(obj), str(slot), BasePose(*bp_tok))

        if name == "place_single":
            arm, obj, slot, bp_tok, _g, _q = a
            return self._exec_place_single(str(arm), str(obj), str(slot), BasePose(*bp_tok))

        if name == "parallel_dual_place":
            s1, s2, _dual_traj = a
            return self._exec_parallel_dual_place(s1, s2)

        if name == "bimanual_pick":
            obj, slot, bp_tok, _g1, _g2, _rel, _q1, _q2 = a
            return self._exec_bimanual_pick(str(obj), str(slot), BasePose(*bp_tok))

        if name == "whole_body_bimanual_transport":
            obj, _bp1, bp2_tok, _g1, _g2, _rel, wbt_handle = a
            wbt = wbt_handle.value if hasattr(wbt_handle, "value") else wbt_handle
            return self._exec_whole_body_bimanual_transport(str(obj), BasePose(*bp2_tok), wbt)

        if name == "bimanual_place":
            obj, slot, bp_tok, _g1, _g2, _rel, _q1, _q2 = a
            return self._exec_bimanual_place(str(obj), str(slot), BasePose(*bp_tok))

        if name == "dynamic_pick_stationary":
            arm, obj, conv, bp_tok, _g, _q, t_tok = a[:7]
            return self._exec_dynamic_pick(str(arm), str(obj), str(conv), BasePose(*bp_tok), mode="stationary_base")

        if name == "dynamic_pick_moving":
            arm, obj, conv, bp1_tok, bp2_tok, _g, _q, t_tok = a[:8]
            return self._exec_dynamic_pick(
                str(arm), str(obj), str(conv), BasePose(*bp1_tok), mode="moving_base", bp_end=BasePose(*bp2_tok)
            )

        if name == "load_conveyor":
            arm, obj, conv, bp_tok, _g, _q, p_drop = a
            return self._exec_load_conveyor(str(arm), str(obj), str(conv), BasePose(*bp_tok), np.asarray(p_drop, dtype=float))

        return MobileActionResult("failed", name, reason=f"unknown_action:{name}")

    # -------------------------------------------------------------- move_base
    def _exec_move_base(self, goal_bp: BasePose, bt: BaseTrajectory | None) -> MobileActionResult:
        cur_bp = self.env.base_pose()
        # Re-plan from actual live base pose if drift > 8 cm
        if bt is None or math.hypot(cur_bp.x - bt.waypoints[0, 0], cur_bp.y - bt.waypoints[0, 1]) > 0.10:
            bt = plan_base_path(cur_bp, goal_bp, self.obs_map, carrying_crate=False)
        if bt is None:
            return MobileActionResult("replan_needed", "move_base", reason="live_base_path_blocked")

        dur = max(bt.duration_s, 0.35)
        ramp_s = min(0.30, 0.35 * dur)
        total_steps = int(math.ceil((dur + ramp_s + 0.65) / self.dt))
        t_warp = 0.0
        min_d = 0.20

        for k in range(total_steps):
            rate = 0.5 * (1.0 - math.cos(math.pi * min(1.0, (k + 1) * self.dt / max(ramp_s, 1e-3))))
            t_warp = min(dur, t_warp + self.dt * rate)
            bp_ref, v_ref = bt.sample(t_warp)
            v_cmd = v_ref * rate if t_warp < dur else np.zeros(3)
            self.ctrl.base_hold = bp_ref
            if not self._step_control(
                base_pose_des=bp_ref,
                base_vel_des=v_cmd,
                tick_index=k,
                telemetry={"phase": "NavigateBase"},
            ):
                return MobileActionResult("safety_stop", "move_base", reason=f"safety:{self._last_safety_reason}")
            if k % 40 == 0:
                min_d = min(min_d, self.env.arm_arm_min_distance())
            cur = self.env.base_pose()
            bv = self.env.base_velocity()
            if (
                t_warp >= dur
                and math.hypot(cur.x - goal_bp.x, cur.y - goal_bp.y) < 0.015
                and abs(angle_diff(goal_bp.yaw, cur.yaw)) < 0.025
                and math.hypot(float(bv[0]), float(bv[1])) < 0.035
            ):
                break

        self.ctrl.base_hold = goal_bp
        return MobileActionResult("success", "move_base", min_arm_dist_m=min_d)

    # ------------------------------------------------------- pick / place single
    def _exec_pick_single(self, arm: str, obj: str, slot: str, bp: BasePose) -> MobileActionResult:
        self.ctrl.base_hold = bp
        self.ctrl.gripper_cmd[arm] = 255.0
        obj_pose = self.wm.object_pose(obj)
        hand_grasp = self.wm.single_grasp_hand_pose(arm, obj, obj_pose, self.env.base_pose().yaw)
        hand_hover = Pose(hand_grasp.position + np.array([0.0, 0.0, 0.12]), hand_grasp.quaternion)

        if not self._move_arm_cartesian(arm, hand_hover, speed_m_s=0.32, phase="PreGrasp"):
            return MobileActionResult("safety_stop", "pick_single", reason="pregrasp_safety_stop")
        if not self._move_arm_cartesian(arm, hand_grasp, speed_m_s=0.14, phase="DescendGrasp"):
            return MobileActionResult("safety_stop", "pick_single", reason="descend_safety_stop")
        if not self._actuate_grippers((arm,), 0.0, duration_s=0.30, phase="CloseGripper"):
            return MobileActionResult("safety_stop", "pick_single", reason="grasp_safety_stop")

        if not self.wm.holding_physical(arm, obj):
            self._actuate_grippers((arm,), 255.0, duration_s=0.18, phase="GraspMissAbort")
            self._move_arm_cartesian(arm, hand_hover, speed_m_s=0.25, phase="Retreat")
            return MobileActionResult("replan_needed", "pick_single", reason=f"grasp_failed:{obj}")

        self.wm.set_logical_holding(arm, obj)
        hand_lift = Pose(hand_grasp.position + np.array([0.0, 0.0, 0.14]), hand_grasp.quaternion)
        if not self._move_arm_cartesian(arm, hand_lift, speed_m_s=0.22, phase="LiftObject"):
            return MobileActionResult("safety_stop", "pick_single", reason="lift_safety_stop")
        self._move_arm_to_home(arm, duration_s=0.65)
        return MobileActionResult("success", "pick_single")

    def _exec_place_single(self, arm: str, obj: str, slot: str, bp: BasePose) -> MobileActionResult:
        self.ctrl.base_hold = bp
        obj_tgt = self.wm.slot_rest_pose(obj, slot)
        hand_place = self.wm.single_grasp_hand_pose(arm, obj, obj_tgt, self.env.base_pose().yaw)
        hand_place_soft = Pose(hand_place.position + np.array([0.0, 0.0, 0.008]), hand_place.quaternion)
        hand_hover = Pose(hand_place.position + np.array([0.0, 0.0, 0.13]), hand_place.quaternion)

        if not self._move_arm_cartesian(arm, hand_hover, speed_m_s=0.30, phase="PlaceHover"):
            return MobileActionResult("safety_stop", "place_single", reason="place_hover_stop")
        if not self._move_arm_cartesian(arm, hand_place_soft, speed_m_s=0.14, phase="PlaceLower"):
            return MobileActionResult("safety_stop", "place_single", reason="place_lower_stop")
        if not self._actuate_grippers((arm,), 255.0, duration_s=0.24, phase="Release"):
            return MobileActionResult("safety_stop", "place_single", reason="release_stop")
        self.wm.set_logical_holding(arm, None)
        self._move_arm_cartesian(arm, hand_hover, speed_m_s=0.28, phase="PlaceRetreat")
        self._move_arm_to_home(arm, duration_s=0.60)
        return MobileActionResult("success", "place_single")

    def _exec_parallel_dual_place(self, s1: SymbolicPlanStep, s2: SymbolicPlanStep) -> MobileActionResult:
        """Simultaneous collision-free dual-arm placement of two workpieces onto paired slots."""
        by_arm = {str(s1.args[0]): s1, str(s2.args[0]): s2}
        sl = by_arm["left"]
        sr = by_arm["right"]
        obj_l, slot_l = str(sl.args[1]), str(sl.args[2])
        obj_r, slot_r = str(sr.args[1]), str(sr.args[2])
        yaw = self.env.base_pose().yaw

        pl_tgt = self.wm.single_grasp_hand_pose("left", obj_l, self.wm.slot_rest_pose(obj_l, slot_l), yaw)
        pr_tgt = self.wm.single_grasp_hand_pose("right", obj_r, self.wm.slot_rest_pose(obj_r, slot_r), yaw)
        pl_soft = Pose(pl_tgt.position + np.array([0.0, 0.0, 0.008]), pl_tgt.quaternion)
        pr_soft = Pose(pr_tgt.position + np.array([0.0, 0.0, 0.008]), pr_tgt.quaternion)
        pl_hov = Pose(pl_tgt.position + np.array([0.0, 0.0, 0.13]), pl_tgt.quaternion)
        pr_hov = Pose(pr_tgt.position + np.array([0.0, 0.0, 0.13]), pr_tgt.quaternion)

        if not self._move_both_arms_cartesian_parallel(pl_hov, pr_hov, speed_m_s=0.28, phase="ParallelDualHover"):
            return MobileActionResult("safety_stop", "parallel_dual_place", reason="parallel_hover_stop")
        if not self._move_both_arms_cartesian_parallel(pl_soft, pr_soft, speed_m_s=0.14, phase="ParallelDualLower"):
            return MobileActionResult("safety_stop", "parallel_dual_place", reason="parallel_lower_stop")
        if not self._actuate_grippers(("left", "right"), 255.0, duration_s=0.26, phase="ParallelDualRelease"):
            return MobileActionResult("safety_stop", "parallel_dual_place", reason="parallel_release_stop")
        self.wm.set_logical_holding("left", None)
        self.wm.set_logical_holding("right", None)
        self._move_both_arms_cartesian_parallel(pl_hov, pr_hov, speed_m_s=0.28, phase="ParallelDualRetreat")
        self._move_both_arms_to_home(duration_s=0.65)
        return MobileActionResult("success", "parallel_dual_place", min_arm_dist_m=self.env.arm_arm_min_distance())

    # -------------------------------------------- bimanual cooperative carry
    def _exec_bimanual_pick(self, obj: str, slot: str, bp: BasePose) -> MobileActionResult:
        self.ctrl.base_hold = bp
        # Pre-open smoothly to 58 mm (cmd=185) and let base settle before computing handle targets
        self._actuate_grippers(("left", "right"), 185.0, duration_s=0.14, phase="BimanualPreOpen")

        cur_bp = self.env.base_pose()
        obj_pose = self.wm.object_pose(obj)
        hl, hr, rel_ref = self.wm.bimanual_grasp_hand_poses(obj, obj_pose, cur_bp.yaw)
        hl_hov = Pose(hl.position + np.array([0.0, 0.0, 0.12]), hl.quaternion)
        hr_hov = Pose(hr.position + np.array([0.0, 0.0, 0.12]), hr.quaternion)

        # 1. Both arms simultaneously move to pre-grasp hover above crate handles
        if not self._move_both_arms_cartesian_parallel(hl_hov, hr_hov, speed_m_s=0.28, phase="BimanualPreGrasp"):
            return MobileActionResult("safety_stop", "bimanual_pick", reason="bimanual_pregrasp_stop")
        # 2. Synchronous descent onto handles
        if not self._move_both_arms_cartesian_parallel(hl, hr, speed_m_s=0.12, phase="BimanualDescend"):
            return MobileActionResult("safety_stop", "bimanual_pick", reason="bimanual_descend_stop")

        # 3. Synchronized dual-gripper closure + inward internal force ramp (0 -> 20 N)
        n_close = 240
        f_int_last = 0.0
        for k in range(n_close):
            a = min(1.0, (k + 1) / 140.0)
            g_cmd = 185.0 * (1.0 - a)
            self.ctrl.gripper_cmd["left"] = g_cmd
            self.ctrl.gripper_cmd["right"] = g_cmd
            squeeze = 8.0 * max(0.0, (k - 100) / 140.0)

            self.env.advance_conveyors(self.dt)
            mujoco.mj_step1(self.env.model, self.env.data)
            tau_l, tau_r, f_int_last = self.ctrl.compute_bimanual_carry_torques(
                obj, hl, hr, squeeze_force_n=squeeze, rel_coupling_kp=650.0
            )
            self.env.data.ctrl[:] = self.ctrl.assemble(tau_left=tau_l, tau_right=tau_r)
            mujoco.mj_step2(self.env.model, self.env.data)
            self.ctrl.q_hold["left"] = arm_q_from_data(self.env.model, self.env.data, "left")
            self.ctrl.q_hold["right"] = arm_q_from_data(self.env.model, self.env.data, "right")
            if k % 15 == 0:
                f_int_last = float(estimate_bimanual_internal_force(self.env, obj).internal_force_n)
                self._emit_telemetry({"phase": "BimanualCohold", "f_int": f_int_last, "tilt_deg": self.wm.object_tilt_deg(obj)})

        if not self.wm.co_holding(obj):
            self._actuate_grippers(("left", "right"), 255.0, duration_s=0.20)
            return MobileActionResult("replan_needed", "bimanual_pick", reason=f"cohold_failed:{obj}")

        self.monitor.set_coholding(True, object_name=obj)
        self.wm.set_logical_coholding(obj)
        self._coheld_obj = obj
        self._coheld_rel_ref = relative_pose(self.env.ee_pose("left"), self.env.ee_pose("right"))

        # 4. Coordinated vertical lift + smooth ergonomic retract into carry posture
        pl_seat = self.env.ee_pose("left")
        pr_seat = self.env.ee_pose("right")
        mid_seat = 0.5 * (pl_seat.position + pr_seat.position)
        half_span_w = 0.5 * (pr_seat.position - pl_seat.position)

        # Carry target in base frame: x_base=0.46 (cleanly clear of shelf posts & AGV chassis), z=1.04
        carry_mid_w = cur_bp.to_world(np.array([0.46, 0.0, 1.04], dtype=float))
        lift_mid_w = mid_seat + np.array([0.0, 0.0, 0.16])

        max_tilt = 0.0
        max_rel_m = 0.0
        max_rel_deg = 0.0
        for seg_idx, (m0, m1, seg_dur, ph) in enumerate(
            [(mid_seat, lift_mid_w, 0.75, "BimanualLift"), (lift_mid_w, carry_mid_w, 0.70, "CarryRetract")]
        ):
            n_s = max(40, int(math.ceil(seg_dur / self.dt)))
            prev_l = (m0 - half_span_w).copy()
            prev_r = (m0 + half_span_w).copy()
            for k in range(n_s):
                a = min(1.0, (k + 1) * self.dt / seg_dur)
                s = 3.0 * a * a - 2.0 * a * a * a
                mid = (1.0 - s) * m0 + s * m1
                lp_t = Pose(mid - half_span_w, pl_seat.quaternion)
                rp_t = Pose(mid + half_span_w, pr_seat.quaternion)
                vl = np.concatenate([np.clip((lp_t.position - prev_l) / self.dt, -0.35, 0.35), np.zeros(3)])
                vr = np.concatenate([np.clip((rp_t.position - prev_r) / self.dt, -0.35, 0.35), np.zeros(3)])
                prev_l, prev_r = lp_t.position.copy(), rp_t.position.copy()

                self.env.advance_conveyors(self.dt)
                mujoco.mj_step1(self.env.model, self.env.data)
                tau_l, tau_r, f_int_last = self.ctrl.compute_bimanual_carry_torques(
                    obj, lp_t, rp_t, vl_tgt=vl, vr_tgt=vr, squeeze_force_n=8.0, rel_coupling_kp=700.0
                )
                self.env.data.ctrl[:] = self.ctrl.assemble(tau_left=tau_l, tau_right=tau_r)
                mujoco.mj_step2(self.env.model, self.env.data)
                self.ctrl.q_hold["left"] = arm_q_from_data(self.env.model, self.env.data, "left")
                self.ctrl.q_hold["right"] = arm_q_from_data(self.env.model, self.env.data, "right")

                if k % 15 == 0:
                    f_int_last = float(estimate_bimanual_internal_force(self.env, obj).internal_force_n)
                    tilt = self.wm.object_tilt_deg(obj)
                    rm, rd = _pose_rel_err(self.env, self._coheld_rel_ref)
                    max_tilt = max(max_tilt, tilt)
                    max_rel_m = max(max_rel_m, rm)
                    max_rel_deg = max(max_rel_deg, rd)
                    self._emit_telemetry(
                        {"phase": ph, "f_int": f_int_last, "tilt_deg": tilt, "rel_err_m": rm, "rel_err_deg": rd}
                    )

        # Record exact seated carry geometry & joint configuration in mobile base frame
        bp_now = self.env.base_pose()
        self._carry_left_local = bp_now.to_base(self.env.ee_pose("left").position)
        self._carry_right_local = bp_now.to_base(self.env.ee_pose("right").position)
        self._carry_span_base = self._carry_right_local - self._carry_left_local
        self._carry_q_left = arm_q_from_data(self.env.model, self.env.data, "left").copy()
        self._carry_q_right = arm_q_from_data(self.env.model, self.env.data, "right").copy()

        return MobileActionResult(
            "success",
            "bimanual_pick",
            max_tilt_deg=max_tilt,
            max_rel_err_m=max_rel_m,
            max_rel_err_deg=max_rel_deg,
            internal_force_n=f_int_last,
        )

    def _exec_whole_body_bimanual_transport(
        self, obj: str, goal_bp: BasePose, wbt: WholeBodyTrajectory | None
    ) -> MobileActionResult:
        """Execute 17-DOF coordinated base + dual-arm closed-chain crate transport at 500 Hz."""
        cur_bp = self.env.base_pose()
        bt = plan_base_path(cur_bp, goal_bp, self.obs_map, carrying_crate=True, max_lin_vel=0.35, max_ang_vel=0.48)
        if bt is None and wbt is not None and len(wbt.base_waypoints) >= 2:
            bt = BaseTrajectory(wbt.base_waypoints, wbt.times)
        if bt is None:
            return MobileActionResult("replan_needed", "whole_body_bimanual_transport", reason="carry_path_blocked")

        if self._carry_left_local is None or self._carry_right_local is None:
            self._carry_left_local = cur_bp.to_base(self.env.ee_pose("left").position)
            self._carry_right_local = cur_bp.to_base(self.env.ee_pose("right").position)
            self._carry_span_base = self._carry_right_local - self._carry_left_local
        q_carry_l = getattr(self, "_carry_q_left", arm_q_from_data(self.env.model, self.env.data, "left").copy())
        q_carry_r = getattr(self, "_carry_q_right", arm_q_from_data(self.env.model, self.env.data, "right").copy())

        dur = max(bt.duration_s, 0.6)
        ramp_s = min(0.45, 0.30 * dur)
        total_steps = int(math.ceil((dur + ramp_s + 0.45) / self.dt))
        t_warp = 0.0

        max_tilt = 0.0
        max_rel_m = 0.0
        max_rel_deg = 0.0
        min_d = 0.20
        f_int_sum = 0.0
        f_int_n = 0

        for k in range(total_steps):
            rate = 0.5 * (1.0 - math.cos(math.pi * min(1.0, (k + 1) * self.dt / max(ramp_s, 1e-3))))
            t_warp = min(dur, t_warp + self.dt * rate)
            bp_ref, v_ref = bt.sample(t_warp)
            v_cmd = v_ref * rate if t_warp < dur else np.zeros(3)
            self.ctrl.base_hold = bp_ref

            bp_actual = self.env.base_pose()
            span_world = bp_actual.rot_matrix() @ self._carry_span_base

            self.env.advance_conveyors(self.dt)
            mujoco.mj_step1(self.env.model, self.env.data)
            tau_l, tau_r, f_int = self.ctrl.compute_bimanual_transit_torques(
                obj, q_carry_l, q_carry_r, span_world, squeeze_force_n=6.0, rel_coupling_kp=520.0
            )
            self.env.data.ctrl[:] = self.ctrl.assemble(
                base_pose_des=bp_ref, base_vel_des=v_cmd, tau_left=tau_l, tau_right=tau_r
            )
            mujoco.mj_step2(self.env.model, self.env.data)
            self.ctrl.q_hold["left"] = q_carry_l.copy()
            self.ctrl.q_hold["right"] = q_carry_r.copy()

            # Periodically exercise 17-DOF whole-body DAQP coordinator for real-time telemetry
            if k % 50 == 0:
                v_l_wb = np.array([v_cmd[0], v_cmd[1], 0.0, 0.0, 0.0, v_cmd[2]], dtype=float)
                self.ctrl.qp.solve_step(
                    self.env, np.concatenate([v_l_wb, v_l_wb]), np.zeros(6), v_base_des=v_cmd, enforce_rel=True
                )

            if k % 15 == 0:
                f_int = float(estimate_bimanual_internal_force(self.env, obj).internal_force_n)
                tilt = self.wm.object_tilt_deg(obj)
                rm, rd = _pose_rel_err(self.env, self._coheld_rel_ref)
                max_tilt = max(max_tilt, tilt)
                max_rel_m = max(max_rel_m, rm)
                max_rel_deg = max(max_rel_deg, rd)
                f_int_sum += f_int
                f_int_n += 1
                if k % 45 == 0:
                    min_d = min(min_d, self.env.arm_arm_min_distance())
                self._emit_telemetry(
                    {
                        "phase": "WholeBodyBimanualCarry",
                        "f_int": f_int,
                        "tilt_deg": tilt,
                        "rel_err_m": rm,
                        "rel_err_deg": rd,
                    }
                )
            if k % 15 == 0:
                st = self.monitor.check(self.env, check_distance=(k % 45 == 0))
                if not st.ok:
                    msg = "; ".join(v.message for v in st.violations if v.severity != "warning")
                    return MobileActionResult("safety_stop", "whole_body_bimanual_transport", reason=f"carry_safety:{msg}")

            if t_warp >= dur and math.hypot(bp_actual.x - goal_bp.x, bp_actual.y - goal_bp.y) < 0.025 and abs(angle_diff(goal_bp.yaw, bp_actual.yaw)) < 0.045:
                break

        self.ctrl.base_hold = goal_bp
        return MobileActionResult(
            "success",
            "whole_body_bimanual_transport",
            max_tilt_deg=max_tilt,
            max_rel_err_m=max_rel_m,
            max_rel_err_deg=max_rel_deg,
            internal_force_n=(f_int_sum / max(f_int_n, 1)),
            min_arm_dist_m=min_d,
            qp_p99_ms=self.ctrl.qp.p99_ms(),
        )

    def _exec_bimanual_place(self, obj: str, slot: str, bp: BasePose) -> MobileActionResult:
        self.ctrl.base_hold = bp
        cur_bp = self.env.base_pose()
        obj_goal = self.wm.slot_rest_pose(obj, slot)
        hl_g, hr_g, _ = self.wm.bimanual_grasp_hand_poses(obj, obj_goal, cur_bp.yaw)

        # Preserve exact seated relative span around target slot center so handles never jam
        pl_now = self.env.ee_pose("left")
        pr_now = self.env.ee_pose("right")
        mid_now = 0.5 * (pl_now.position + pr_now.position)
        half_span = 0.5 * (pr_now.position - pl_now.position)
        mid_goal = 0.5 * (hl_g.position + hr_g.position) + np.array([0.0, 0.0, 0.005])
        mid_above = np.array([mid_goal[0], mid_goal[1], max(mid_now[2], mid_goal[2] + 0.14)], dtype=float)
        hq = top_down_hand_quat(cur_bp.yaw)

        max_tilt = 0.0
        max_rel_m = 0.0
        max_rel_deg = 0.0
        f_int_last = 0.0

        for m0, m1, seg_dur, ph in [
            (mid_now, mid_above, 0.70, "BimanualPlaceExtend"),
            (mid_above, mid_goal, 0.85, "BimanualPlaceLower"),
        ]:
            n_s = max(40, int(math.ceil(seg_dur / self.dt)))
            prev_l = (m0 - half_span).copy()
            prev_r = (m0 + half_span).copy()
            for k in range(n_s):
                a = min(1.0, (k + 1) * self.dt / seg_dur)
                s = 3.0 * a * a - 2.0 * a * a * a
                mid = (1.0 - s) * m0 + s * m1
                lp_t = Pose(mid - half_span, hq)
                rp_t = Pose(mid + half_span, hq)
                vl = np.concatenate([np.clip((lp_t.position - prev_l) / self.dt, -0.30, 0.30), np.zeros(3)])
                vr = np.concatenate([np.clip((rp_t.position - prev_r) / self.dt, -0.30, 0.30), np.zeros(3)])
                prev_l, prev_r = lp_t.position.copy(), rp_t.position.copy()

                self.env.advance_conveyors(self.dt)
                mujoco.mj_step1(self.env.model, self.env.data)
                tau_l, tau_r, f_int_last = self.ctrl.compute_bimanual_carry_torques(
                    obj, lp_t, rp_t, vl_tgt=vl, vr_tgt=vr, squeeze_force_n=6.0, rel_coupling_kp=680.0
                )
                self.env.data.ctrl[:] = self.ctrl.assemble(tau_left=tau_l, tau_right=tau_r)
                mujoco.mj_step2(self.env.model, self.env.data)
                self.ctrl.q_hold["left"] = arm_q_from_data(self.env.model, self.env.data, "left")
                self.ctrl.q_hold["right"] = arm_q_from_data(self.env.model, self.env.data, "right")
                if k % 15 == 0:
                    f_int_last = float(estimate_bimanual_internal_force(self.env, obj).internal_force_n)
                    tilt = self.wm.object_tilt_deg(obj)
                    rm, rd = _pose_rel_err(self.env, self._coheld_rel_ref)
                    max_tilt = max(max_tilt, tilt)
                    max_rel_m = max(max_rel_m, rm)
                    max_rel_deg = max(max_rel_deg, rd)
                    self._emit_telemetry({"phase": ph, "f_int": f_int_last, "tilt_deg": tilt, "rel_err_m": rm})

        # Smooth synchronized release to 58 mm (cmd=185) so inner fingers clear crate walls on lift!
        self.monitor.set_coholding(False)
        self._actuate_grippers(("left", "right"), 185.0, duration_s=0.30, phase="BimanualRelease")
        self.wm.set_logical_coholding(None)
        self._coheld_obj = None
        self._coheld_rel_ref = None
        self._carry_left_local = None
        self._carry_right_local = None

        pl_up = Pose(self.env.ee_pose("left").position + np.array([0.0, 0.0, 0.14]), hq)
        pr_up = Pose(self.env.ee_pose("right").position + np.array([0.0, 0.0, 0.14]), hq)
        self._move_both_arms_cartesian_parallel(pl_up, pr_up, speed_m_s=0.22, phase="BimanualRetreat")
        self.ctrl.gripper_cmd["left"] = 255.0
        self.ctrl.gripper_cmd["right"] = 255.0
        self._move_both_arms_to_home(duration_s=0.70)

        return MobileActionResult(
            "success",
            "bimanual_place",
            max_tilt_deg=max(max_tilt, self.wm.object_tilt_deg(obj)),
            max_rel_err_m=max_rel_m,
            max_rel_err_deg=max_rel_deg,
            internal_force_n=f_int_last,
        )

    # ------------------------------------------ dynamic conveyor pick & load
    def _exec_dynamic_pick(
        self,
        arm: str,
        obj: str,
        conv_name: str,
        bp_start: BasePose,
        *,
        mode: str,
        bp_end: BasePose | None = None,
    ) -> MobileActionResult:
        """Online trajectory generation & velocity-matched dynamic target tracking on a moving conveyor.

        Supports BOTH:
        - ``stationary_base``: base holds ``bp_start`` while arm predicts, hovers, matches ``v_belt``,
          descends, grasps, and lifts off the moving belt;
        - ``moving_base``: omnidirectional AGV base accelerates & glides parallel to the moving belt
          matching ``v_base == v_belt`` so the workpiece stays centered directly below the arm during
          descent, grasp closure, and lift!
        """
        conv = self.env.config.conveyors[conv_name]
        half_len = 0.5 * conv.length_m()
        d_hat = conv.direction_xy()
        c_xy = conv.center_xy()
        arm_belt_offset = -0.22 if arm == "left" else +0.22

        self.ctrl.gripper_cmd[arm] = 255.0
        self.ctrl.base_hold = bp_start

        # Optional realistic belt-surge anomaly injection (pushes target out of stationary workspace!)
        if obj in self.inject_belt_surge_on_target and f"surge:{obj}" not in self._injected_already:
            self._injected_already.add(f"surge:{obj}")
            new_spd = float(self.inject_belt_surge_on_target[obj])
            self.env.set_conveyor_speed(conv_name, new_spd)
            # Nudge workpiece slightly ahead to emulate belt slip / surge during approach
            op = self.wm.object_pose(obj)
            self.env.set_object_pose(obj, op.position + np.array([0.28, 0.0, 0.0]), op.quaternion)
            self.env.set_object_velocity(obj, conv.velocity_world(new_spd))
            mujoco.mj_forward(self.env.model, self.env.data)
            self.estimator.sync_from_env(self.env, self.wm)

        inject_miss = obj in self.inject_grasp_miss_targets and f"miss:{obj}" not in self._injected_already
        if inject_miss:
            self._injected_already.add(f"miss:{obj}")

        # Online closed-loop tracking state machine: HOVER_SYNC -> DESCEND_TRACK -> CLOSE_TRACK -> LIFT
        stage = "HOVER_SYNC"
        stage_t = 0.0
        descend_dur = 0.42
        close_dur = 0.28
        max_total_s = 11.0
        n_max = int(math.ceil(max_total_s / self.dt))
        hover_z_off = 0.11
        cur_z_off = hover_z_off

        # Current base & smooth online EE trajectory states
        bp_cmd = self.env.base_pose()
        bp_vel_cmd = np.zeros(3, dtype=float)
        p_ee_cmd = self.env.ee_pose(arm).position.copy()
        q_ee_cmd = self.env.ee_pose(arm).quaternion.copy()
        lift_anchor_pos = p_ee_cmd.copy()
        last_v_belt = conv.velocity_world(self.env.conveyor_speeds[conv_name])

        for k in range(n_max):
            if k % 10 == 0 and stage in ("HOVER_SYNC", "DESCEND_TRACK"):
                self.estimator.sync_from_env(self.env, self.wm)

            if stage in ("HOVER_SYNC", "DESCEND_TRACK"):
                est = self.estimator.get(obj)
                if est is None:
                    return MobileActionResult("replan_needed", f"dynamic_pick_{mode}", reason="target_lost_off_belt", intercept_mode=mode)
                p_now = self.wm.object_pose(obj).position
                v_belt = est.velocity.copy()
                last_v_belt = v_belt.copy()
                s_cur = float(np.dot(p_now[:2] - c_xy, d_hat))
                if s_cur > half_len - 0.12:
                    self._actuate_grippers((arm,), 255.0, duration_s=0.12)
                    self._move_arm_to_home(arm, duration_s=0.45)
                    return MobileActionResult("replan_needed", f"dynamic_pick_{mode}", reason="target_exited_conveyor", intercept_mode=mode)
            elif stage == "CLOSE_TRACK":
                # Keep tracking live workpiece pose & last belt velocity smoothly while fingers close!
                p_now = self.wm.object_pose(obj).position
                v_belt = last_v_belt.copy()
                s_cur = float(np.dot(p_now[:2] - c_xy, d_hat))
            else:
                p_now = lift_anchor_pos
                v_belt = np.zeros(3, dtype=float)
                s_cur = 0.0

            if mode == "moving_base" and stage != "LIFT":
                # Smooth omnidirectional base chase & velocity matching parallel to the belt!
                x_desired = float(np.clip(p_now[0] - arm_belt_offset, -1.75, 1.75))
                err_x = x_desired - bp_cmd.x
                err_y = bp_start.y - bp_cmd.y
                err_yaw = angle_diff(bp_start.yaw, bp_cmd.yaw)
                vx_chase = float(np.clip(v_belt[0] + 1.9 * err_x, -0.52, 0.52))
                vy_chase = float(np.clip(2.0 * err_y, -0.35, 0.35))
                vyaw_chase = float(np.clip(2.0 * err_yaw, -0.65, 0.65))
                bp_cmd = BasePose(
                    float(np.clip(bp_cmd.x + vx_chase * self.dt, -1.78, 1.78)),
                    float(bp_cmd.y + vy_chase * self.dt),
                    wrap_angle(bp_cmd.yaw + vyaw_chase * self.dt),
                )
                bp_vel_cmd = np.array([vx_chase, vy_chase, vyaw_chase], dtype=float)
                self.ctrl.base_hold = bp_cmd
            elif mode == "moving_base" and stage == "LIFT":
                # Decelerate base smoothly to rest during vertical lift-off
                bp_vel_cmd = 0.96 * bp_vel_cmd
                bp_cmd = BasePose(
                    float(np.clip(bp_cmd.x + bp_vel_cmd[0] * self.dt, -1.78, 1.78)),
                    bp_cmd.y,
                    bp_cmd.yaw,
                )
                self.ctrl.base_hold = bp_cmd
            else:
                if stage != "LIFT":
                    bp_actual = self.env.base_pose()
                    arm_sweet_s = float(np.dot(bp_actual.pos_xy() - c_xy, d_hat)) + arm_belt_offset
                    s_rel = s_cur - arm_sweet_s
                    belt_spd_along = float(np.dot(v_belt[:2], d_hat))
                    # Trigger genuine online TAMP replanning if belt speed surges above stationary limit
                    # OR if workpiece exits the arm's stationary reach envelope!
                    if stage in ("HOVER_SYNC", "DESCEND_TRACK") and abs(belt_spd_along) > 0.145:
                        self._actuate_grippers((arm,), 255.0, duration_s=0.12)
                        self._move_arm_to_home(arm, duration_s=0.45)
                        return MobileActionResult(
                            "replan_needed",
                            "dynamic_pick_stationary",
                            reason="belt_speed_exceeds_stationary_limit",
                            intercept_mode=mode,
                        )
                    if stage in ("HOVER_SYNC", "DESCEND_TRACK") and s_rel > 0.30 and belt_spd_along > 0.01:
                        self._actuate_grippers((arm,), 255.0, duration_s=0.12)
                        self._move_arm_to_home(arm, duration_s=0.45)
                        return MobileActionResult(
                            "replan_needed",
                            "dynamic_pick_stationary",
                            reason="target_out_of_stationary_workspace",
                            intercept_mode=mode,
                        )
                bp_cmd = bp_start
                bp_vel_cmd = np.zeros(3, dtype=float)

            # Online hand target tracking live moving workpiece with smooth velocity-bounded setpoint filter
            if stage == "LIFT":
                a_l = min(1.0, stage_t / 0.45)
                s_l = 3.0 * a_l * a_l - 2.0 * a_l * a_l * a_l
                cur_z_off = 0.14 * s_l
                hand_base = Pose(lift_anchor_pos + np.array([0.0, 0.0, cur_z_off]), q_ee_cmd)
                tgt_raw = hand_base.position
                if a_l >= 1.0:
                    break
            else:
                lead_s = 0.03 if stage == "HOVER_SYNC" else 0.015
                p_track = p_now + v_belt * lead_s
                if mode == "stationary_base" and stage == "HOVER_SYNC":
                    # Pre-position calmly at upstream edge of arm sweet zone if target is still approaching
                    bp_actual = self.env.base_pose()
                    arm_sweet_s = float(np.dot(bp_actual.pos_xy() - c_xy, d_hat)) + arm_belt_offset
                    s_track = float(np.dot(p_track[:2] - c_xy, d_hat))
                    s_clamped = float(np.clip(s_track, arm_sweet_s - 0.22, arm_sweet_s + 0.26))
                    p_track = p_track.copy()
                    p_track[:2] = p_track[:2] + (s_clamped - s_track) * d_hat
                if inject_miss and stage in ("DESCEND_TRACK", "CLOSE_TRACK"):
                    p_track = p_track + np.array([0.0, 0.0, 0.055])
                hand_base = self.wm.single_grasp_hand_pose(
                    arm, obj, Pose(p_track, np.array([1.0, 0.0, 0.0, 0.0])), bp_cmd.yaw
                )
                ee_cur = self.env.ee_pose(arm).position
                horiz_err = float(np.hypot(ee_cur[0] - hand_base.position[0], ee_cur[1] - hand_base.position[1]))

                if stage == "HOVER_SYNC":
                    cur_z_off = hover_z_off
                    bp_actual = self.env.base_pose()
                    arm_sweet_s = float(np.dot(bp_actual.pos_xy() - c_xy, d_hat)) + arm_belt_offset
                    if mode == "stationary_base":
                        in_zone = (-0.23 <= (s_cur - arm_sweet_s) <= 0.22)
                        base_ok = True
                    else:
                        in_zone = abs(s_cur - arm_sweet_s) <= 0.16
                        base_ok = abs(bp_actual.y - bp_start.y) < 0.045 and abs(angle_diff(bp_start.yaw, bp_actual.yaw)) < 0.09
                    if in_zone and base_ok and horiz_err < 0.024 and abs(ee_cur[2] - (hand_base.position[2] + hover_z_off)) < 0.026:
                        stage = "DESCEND_TRACK"
                        stage_t = 0.0
                elif stage == "DESCEND_TRACK":
                    a_d = min(1.0, stage_t / descend_dur)
                    s_d = 3.0 * a_d * a_d - 2.0 * a_d * a_d * a_d
                    cur_z_off = hover_z_off * (1.0 - s_d)
                    if a_d >= 1.0 and abs(ee_cur[2] - hand_base.position[2]) < 0.016:
                        stage = "CLOSE_TRACK"
                        stage_t = 0.0
                elif stage == "CLOSE_TRACK":
                    cur_z_off = 0.0
                    a_c = min(1.0, stage_t / close_dur)
                    self.ctrl.gripper_cmd[arm] = 255.0 * (1.0 - a_c)
                    if a_c >= 1.0:
                        if not self.wm.holding_physical(arm, obj):
                            self._actuate_grippers((arm,), 255.0, duration_s=0.14, phase="GraspMissDetected")
                            self._move_arm_to_home(arm, duration_s=0.45)
                            return MobileActionResult(
                                "replan_needed",
                                f"dynamic_pick_{mode}",
                                reason=f"grasp_failed_on_conveyor:{obj}",
                                intercept_mode=mode,
                            )
                        self.wm.set_logical_holding(arm, obj)
                        lift_anchor_pos = self.env.ee_pose(arm).position.copy()
                        stage = "LIFT"
                        stage_t = 0.0
                tgt_raw = hand_base.position + np.array([0.0, 0.0, cur_z_off])

            stage_t += self.dt
            # Online rate-limited trajectory generator: smoothly converge p_ee_cmd -> tgt_raw (<= 0.42 m/s)
            diff_p = tgt_raw - p_ee_cmd
            dist_p = float(np.linalg.norm(diff_p))
            max_step = (0.42 if stage == "HOVER_SYNC" else 0.55) * self.dt
            if dist_p > max_step:
                p_ee_cmd = p_ee_cmd + (max_step / dist_p) * diff_p
            else:
                p_ee_cmd = tgt_raw.copy()
            q_ee_cmd = _q_slerp(q_ee_cmd, hand_base.quaternion, min(1.0, 8.0 * self.dt))

            vz_ff = -hover_z_off / descend_dur if stage == "DESCEND_TRACK" else (0.14 / 0.45 if stage == "LIFT" else 0.0)
            # Arm Jacobian J_arm maps dq_arm to velocity RELATIVE to mobile base, so subtract base velocity!
            v_rel_xy = (v_belt[:2] - bp_vel_cmd[:2]) if stage != "LIFT" else np.zeros(2)
            vel_ff = np.array([v_rel_xy[0], v_rel_xy[1], vz_ff, 0.0, 0.0, 0.0], dtype=float)

            self.env.advance_conveyors(self.dt)
            mujoco.mj_step1(self.env.model, self.env.data)
            self.env.apply_conveyor_forces()
            tau = self.ctrl.cart_ctrl[arm].compute_torque(
                self.env.model, self.env.data, p_ee_cmd, q_ee_cmd, vel_des=vel_ff
            )
            self.env.data.ctrl[:] = self.ctrl.assemble(
                base_pose_des=bp_cmd,
                base_vel_des=bp_vel_cmd,
                tau_left=tau if arm == "left" else None,
                tau_right=tau if arm == "right" else None,
            )
            mujoco.mj_step2(self.env.model, self.env.data)
            self.ctrl.q_hold[arm] = arm_q_from_data(self.env.model, self.env.data, arm)

            if k % 15 == 0:
                self._emit_telemetry(
                    {
                        "phase": f"DynamicTrack_{mode}:{stage}",
                        "arm": arm,
                        "belt_speed": float(np.linalg.norm(last_v_belt[:2])),
                        "track_err_mm": float(np.linalg.norm(self.env.ee_pose(arm).position[:2] - tgt_raw[:2])) * 1000.0,
                        "intercept_mode": mode,
                    }
                )
            if k % 12 == 0:
                st = self.monitor.check(self.env, check_distance=(k % 36 == 0))
                if not st.ok:
                    msg = "; ".join(v.message for v in st.violations if v.severity != "warning")
                    return MobileActionResult("safety_stop", f"dynamic_pick_{mode}", reason=f"dynamic_safety:{msg}", intercept_mode=mode)

        if stage != "LIFT":
            self._actuate_grippers((arm,), 255.0, duration_s=0.14)
            self._move_arm_to_home(arm, duration_s=0.45)
            return MobileActionResult("replan_needed", f"dynamic_pick_{mode}", reason="dynamic_intercept_timeout", intercept_mode=mode)

        self.ctrl.base_hold = self.env.base_pose()
        self._move_arm_to_home(arm, duration_s=0.55)
        return MobileActionResult("success", f"dynamic_pick_{mode}", intercept_mode=mode)

    def _exec_load_conveyor(
        self, arm: str, obj: str, conv_name: str, bp: BasePose, p_drop: np.ndarray
    ) -> MobileActionResult:
        """Place a held workpiece gently onto the moving outbound conveyor belt."""
        self.ctrl.base_hold = bp
        hand_drop = self.wm.single_grasp_hand_pose(
            arm, obj, Pose(p_drop, np.array([1.0, 0.0, 0.0, 0.0])), self.env.base_pose().yaw
        )
        hand_soft = Pose(hand_drop.position + np.array([0.0, 0.0, 0.008]), hand_drop.quaternion)
        hand_hov = Pose(hand_drop.position + np.array([0.0, 0.0, 0.13]), hand_drop.quaternion)

        if not self._move_arm_cartesian(arm, hand_hov, speed_m_s=0.30, phase="ConveyorLoadHover"):
            return MobileActionResult("safety_stop", "load_conveyor", reason="conv_load_hover_stop")
        if not self._move_arm_cartesian(arm, hand_soft, speed_m_s=0.14, phase="ConveyorLoadLower"):
            return MobileActionResult("safety_stop", "load_conveyor", reason="conv_load_lower_stop")
        self._actuate_grippers((arm,), 255.0, duration_s=0.22, phase="ConveyorLoadRelease")
        self.wm.set_logical_holding(arm, None)
        self._move_arm_cartesian(arm, hand_hov, speed_m_s=0.28, phase="ConveyorLoadRetreat")
        self._move_arm_to_home(arm, duration_s=0.55)
        return MobileActionResult("success", "load_conveyor")


class MobileTAMPRunner:
    """Top-level unified Plan -> Execute -> Monitor -> Online-Replan closed loop."""

    def __init__(
        self,
        env: MobileDualPandaEnv,
        limits: GlobalLimits,
        *,
        step_callback: MobileStepCallback | None = None,
    ):
        self.env = env
        self.limits = limits
        self.wm = MobileWorldModel(env, limits)
        self.obs_map = MobileObstacleMap(env.config)
        self.estimator = ConveyorStateEstimator()
        self.monitor = MobileSafetyMonitor(limits)
        self.planner = UnifiedMobileTAMPPlanner(env, self.wm, obs_map=self.obs_map, estimator=self.estimator)
        self.executor = MobileSkillExecutor(
            env,
            self.wm,
            limits,
            obs_map=self.obs_map,
            estimator=self.estimator,
            monitor=self.monitor,
            step_callback=step_callback,
        )

    def goal_satisfied(self, goal_spec: MobileGoalSpec) -> bool:
        for obj, slot in goal_spec.object_slots.items():
            if self.wm.object_slot(obj) != slot:
                return False
        for obj, conv in goal_spec.object_conveyors.items():
            if self.wm.object_on_conveyor(obj) != conv:
                return False
        return True

    def run(
        self,
        goal_spec: MobileGoalSpec,
        *,
        max_replans: int = 4,
        plan_timeout_s: float = 20.0,
        enable_parallelize: bool = True,
        settle_steps: int = 120,
        seed: int = 0,
    ) -> MobileExecutionReport:
        """Autonomously plan, execute, monitor, and online-replan until ``goal_spec`` is met."""
        # Brief initial physics settle (and conveyor velocity stabilization)
        for k in range(settle_steps):
            self.executor._step_control(tick_index=k, telemetry={"phase": "Initialize"})

        plans_generated: list[MobileTAMPPlanSummary] = []
        replan_events: list[dict[str, Any]] = []
        step_results: list[MobileActionResult] = []
        force_moving_objects: set[str] = set()
        replan_banner = ""

        for attempt in range(max_replans + 1):
            tamp_res, summary = self.planner.plan(
                goal_spec,
                max_time=plan_timeout_s,
                enable_parallelize=enable_parallelize,
                force_moving_objects=force_moving_objects,
                seed=seed + attempt * 11,
            )
            plans_generated.append(summary)
            if not tamp_res.solved:
                break

            plan_labels = list(summary.scheduled_steps)
            replan_triggered = False

            for idx, step in enumerate(tamp_res.plan):
                label = format_plan_step(step)
                self.executor.set_plan_hud_context(plan_labels, idx, label, replan_banner=replan_banner)
                res = self.executor.execute_step(step)
                step_results.append(res)
                if res.status == "replan_needed":
                    if res.reason == "target_out_of_stationary_workspace" and len(step.args) >= 2:
                        force_moving_objects.add(str(step.args[1]))
                    replan_events.append(
                        {
                            "attempt": attempt,
                            "time_s": round(float(self.env.data.time), 3),
                            "step": label,
                            "reason": res.reason,
                        }
                    )
                    replan_banner = f"ONLINE REPLAN ({res.reason})"
                    replan_triggered = True
                    break
                if res.status in ("safety_stop", "failed"):
                    return self._compile_report(goal_spec, plans_generated, replan_events, step_results)
                # Clear replan banner after first recovery step succeeds
                if replan_banner and idx >= 1:
                    replan_banner = ""

            if not replan_triggered:
                # Final brief settle so all placed objects rest cleanly
                for k in range(150):
                    self.executor._step_control(tick_index=k, telemetry={"phase": "Complete"})
                if self.goal_satisfied(goal_spec):
                    break

        return self._compile_report(goal_spec, plans_generated, replan_events, step_results)

    def _compile_report(
        self,
        goal_spec: MobileGoalSpec,
        plans_generated: list[MobileTAMPPlanSummary],
        replan_events: list[dict[str, Any]],
        step_results: list[MobileActionResult],
    ) -> MobileExecutionReport:
        sat = self.goal_satisfied(goal_spec)
        tilts = [r.max_tilt_deg for r in step_results if r.max_tilt_deg > 0]
        rel_ms = [r.max_rel_err_m for r in step_results if r.max_rel_err_m > 0]
        rel_ds = [r.max_rel_err_deg for r in step_results if r.max_rel_err_deg > 0]
        f_ints = [r.internal_force_n for r in step_results if r.internal_force_n > 0]
        min_d = min((r.min_arm_dist_m for r in step_results), default=0.20)
        return MobileExecutionReport(
            success=sat and self.monitor.safety_stop_count == 0,
            goal_satisfied=sat,
            plans_generated=plans_generated,
            replan_events=replan_events,
            step_results=step_results,
            max_crate_tilt_deg=max(tilts, default=0.0),
            max_rel_err_m=max(rel_ms, default=0.0),
            max_rel_err_deg=max(rel_ds, default=0.0),
            mean_internal_force_n=float(np.mean(f_ints)) if f_ints else 0.0,
            min_arm_dist_m=min_d,
            qp_p99_ms=self.executor.ctrl.qp.p99_ms(),
            safety_stops=self.monitor.safety_stop_count,
            sim_time_s=float(self.env.data.time),
            final_facts=self.wm.current_facts(),
        )
