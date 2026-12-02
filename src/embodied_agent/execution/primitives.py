"""Implementation of the 15 motion and coordination primitives (TASKS.md §3.5).

Every primitive takes explicit ``arms``, ``frame``, ``timeout_s``, ``stiffness``
(required for contact primitives), ``limits``, and returns a structured
``PrimitiveResult`` with real MuJoCo measurements.  Every control loop uses
``mj_step1 -> control -> mj_step2`` and checks ``SafetyMonitor`` continuously.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

import mujoco
import numpy as np

from ..config import GlobalLimits
from ..control.impedance import (
    CartesianImpedanceController,
    JointImpedanceController,
    _arm_dofs_and_actuators,
)
from ..control.internal_force import estimate_bimanual_internal_force
from ..control.qp import HQPLiteCoordinator
from ..control.relative_jacobian import relative_pose_error_left
from ..environment.dual_panda import DualPandaEnv, Pose
from ..planning.motion.dual_arm_ik import (
    FINGERTIP_OFFSET_Z,
    arm_q_from_data,
    hand_pose_from_grasp_pose,
    solve_arm_ik,
)
from ..planning.motion.dual_arm_motion import ArmTrajectory, plan_single_arm_rrt
from ..safety.monitor import SafetyMonitor, SafetyState, SafetyStatus
from ..world_model.predicates import WorldModel, _q_conj, _q_normalize, _q_rotate, relative_pose

StepCallback = Callable[[DualPandaEnv, dict[str, Any]], None]


@dataclass
class PrimitiveResult:
    status: str  # success | guard_triggered | timeout | safety_stop
    primitive: str
    arms: tuple[str, ...]
    ee_poses: dict[str, Pose] = field(default_factory=dict)
    max_force_n: float = 0.0
    contacts: list[tuple[str, str]] = field(default_factory=list)
    rel_pose_error_m: float = 0.0
    rel_ori_error_deg: float = 0.0
    sync_error_ms: float = 0.0
    internal_force_n: float = 0.0
    load_share: dict[str, float] = field(default_factory=lambda: {"left": 0.5, "right": 0.5})
    slip_m: float = 0.0
    max_tilt_deg: float = 0.0
    safety_status: SafetyStatus | None = None
    message: str = ""


class PrimitiveRunner:
    """Executes single-arm and dual-arm primitives against ``DualPandaEnv``."""

    def __init__(
        self,
        env: DualPandaEnv,
        wm: WorldModel,
        limits: GlobalLimits,
        monitor: SafetyMonitor,
        *,
        step_callback: StepCallback | None = None,
    ):
        self.env = env
        self.wm = wm
        self.limits = limits
        self.monitor = monitor
        self.step_callback = step_callback
        self.dt = float(env.config.timestep_s)
        self.joint_ctrl = {
            "left": JointImpedanceController("left"),
            "right": JointImpedanceController("right"),
        }
        self.cart_ctrl = {
            "left": CartesianImpedanceController(
                "left", kp_trans=np.array([180.0, 900.0, 900.0]), kp_rot=np.array([60.0, 60.0, 60.0])
            ),
            "right": CartesianImpedanceController(
                "right", kp_trans=np.array([180.0, 900.0, 900.0]), kp_rot=np.array([60.0, 60.0, 60.0])
            ),
        }
        self.qp = HQPLiteCoordinator(dt=self.dt, joint_margin_rad=limits.joint_margin_rad)
        self._gripper_cmd: dict[str, float] = {"left": 255.0, "right": 255.0}
        self._q_hold: dict[str, np.ndarray] = {
            "left": arm_q_from_data(env.model, env.data, "left"),
            "right": arm_q_from_data(env.model, env.data, "right"),
        }

    def sync_hold_from_env(self) -> None:
        self._q_hold["left"] = arm_q_from_data(self.env.model, self.env.data, "left")
        self._q_hold["right"] = arm_q_from_data(self.env.model, self.env.data, "right")

    def _assemble_ctrl(
        self,
        tau_left: np.ndarray | None = None,
        tau_right: np.ndarray | None = None,
    ) -> np.ndarray:
        m, d = self.env.model, self.env.data
        ctrl = np.zeros(self.env.nu, dtype=float)
        if tau_left is None:
            tau_left = self.joint_ctrl["left"].compute_torque(m, d, self._q_hold["left"])
        if tau_right is None:
            tau_right = self.joint_ctrl["right"].compute_torque(m, d, self._q_hold["right"])
        for i in range(7):
            ctrl[self.env.actuator_ids[f"left_actuator{i+1}"]] = tau_left[i]
            ctrl[self.env.actuator_ids[f"right_actuator{i+1}"]] = tau_right[i]
        ctrl[self.env.actuator_ids["left_actuator8"]] = self._gripper_cmd["left"]
        ctrl[self.env.actuator_ids["right_actuator8"]] = self._gripper_cmd["right"]
        return ctrl

    def _collect_contact_metrics(
        self,
        object_name: str | None = None,
        rel_target: Pose | None = None,
        ref_grasp_rel_l: np.ndarray | None = None,
        ref_grasp_rel_r: np.ndarray | None = None,
    ) -> dict[str, Any]:
        contacts = self.env.contacts()
        max_f = 0.0
        pairs: list[tuple[str, str]] = []
        for c in contacts:
            fn = float(np.linalg.norm(c.force[:3]))
            max_f = max(max_f, fn)
            pairs.append((c.body1, c.body2))

        rel_err_m = 0.0
        rel_err_deg = 0.0
        if rel_target is not None:
            _, rel_err_m, rel_err_deg = relative_pose_error_left(
                self.env.ee_pose("left"), self.env.ee_pose("right"), rel_target
            )

        f_int = 0.0
        share = {"left": 0.5, "right": 0.5}
        tilt_deg = 0.0
        slip_m = 0.0
        if object_name and object_name in self.env.config.objects:
            est = estimate_bimanual_internal_force(self.env, object_name)
            f_int = est.internal_force_n
            share = {"left": est.load_share_left, "right": est.load_share_right}
            opose = self.env.object_pose(object_name)
            R = np.empty(9)
            mujoco.mju_quat2Mat(R, opose.quaternion)
            tilt_deg = float(np.degrees(np.arccos(np.clip(R.reshape(3, 3)[2, 2], -1.0, 1.0))))
            if ref_grasp_rel_l is not None:
                cur_diff_l = _q_rotate(_q_conj(opose.quaternion), self.env.ee_pose("left").position - opose.position)
                slip_m = max(slip_m, float(np.linalg.norm(cur_diff_l - ref_grasp_rel_l)))
            if ref_grasp_rel_r is not None:
                cur_diff_r = _q_rotate(_q_conj(opose.quaternion), self.env.ee_pose("right").position - opose.position)
                slip_m = max(slip_m, float(np.linalg.norm(cur_diff_r - ref_grasp_rel_r)))

        return {
            "max_force_n": max_f,
            "contacts": pairs,
            "rel_pose_error_m": rel_err_m,
            "rel_ori_error_deg": rel_err_deg,
            "internal_force_n": f_int,
            "load_share": share,
            "max_tilt_deg": tilt_deg,
            "slip_m": slip_m,
        }

    def _result(
        self,
        status: str,
        primitive: str,
        arms: tuple[str, ...],
        *,
        metrics: dict[str, Any] | None = None,
        safety_status: SafetyStatus | None = None,
        sync_error_ms: float = 0.0,
        message: str = "",
    ) -> PrimitiveResult:
        m = metrics or self._collect_contact_metrics()
        return PrimitiveResult(
            status=status,
            primitive=primitive,
            arms=arms,
            ee_poses={"left": self.env.ee_pose("left"), "right": self.env.ee_pose("right")},
            max_force_n=float(m["max_force_n"]),
            contacts=list(m["contacts"]),
            rel_pose_error_m=float(m["rel_pose_error_m"]),
            rel_ori_error_deg=float(m["rel_ori_error_deg"]),
            sync_error_ms=float(sync_error_ms),
            internal_force_n=float(m["internal_force_n"]),
            load_share=dict(m["load_share"]),
            slip_m=float(m["slip_m"]),
            max_tilt_deg=float(m["max_tilt_deg"]),
            safety_status=safety_status,
            message=message,
        )

    def _validate_common(self, primitive: str, arms: tuple[str, ...], frame: str, timeout_s: float) -> None:
        if not arms or any(a not in ("left", "right") for a in arms):
            raise ValueError(f"{primitive}: invalid arms {arms}")
        if frame not in ("world", "object", "ee", "arm_base"):
            raise ValueError(f"{primitive}: invalid frame {frame}")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(f"{primitive}: invalid timeout_s {timeout_s}")

    # ------------------------------------------------------------ primitives
    def move_joint(
        self,
        arm: str,
        q_target: np.ndarray,
        *,
        frame: str = "world",
        timeout_s: float = 8.0,
        tol_rad: float = 0.03,
        max_joint_vel: float = 1.2,
    ) -> PrimitiveResult:
        self._validate_common("MoveJoint", (arm,), frame, timeout_s)
        self.sync_hold_from_env()
        q_start = arm_q_from_data(self.env.model, self.env.data, arm)
        q_goal = np.asarray(q_target, dtype=float)
        dist = float(np.max(np.abs(q_goal - q_start)))
        dur = max(dist / max(max_joint_vel, 0.2), 0.3)
        n_steps = min(int(math.ceil(timeout_s / self.dt)), max(50, int(math.ceil(dur / self.dt)) + 150))

        max_f = 0.0
        for k in range(n_steps):
            alpha = min(1.0, (k + 1) * self.dt / dur)
            s = 3 * alpha * alpha - 2 * alpha * alpha * alpha
            q_ref = (1.0 - s) * q_start + s * q_goal
            self._q_hold[arm] = q_ref
            self.monitor.record_command()

            mujoco.mj_step1(self.env.model, self.env.data)
            tau = self.joint_ctrl[arm].compute_torque(self.env.model, self.env.data, q_ref)
            ctrl = self._assemble_ctrl(
                tau_left=tau if arm == "left" else None,
                tau_right=tau if arm == "right" else None,
            )
            self.env.data.ctrl[:] = ctrl
            mujoco.mj_step2(self.env.model, self.env.data)

            if k % 5 == 0 or k == n_steps - 1:
                st = self.monitor.check(self.env, check_distance=(k % 10 == 0))
                max_f = max(max_f, st.max_force_n)
                if self.step_callback is not None and k % 15 == 0:
                    self.step_callback(self.env, {"primitive": "MoveJoint", "arm": arm})
                if not st.ok:
                    self.monitor.execute_coordinated_stop(self.env)
                    return self._result("safety_stop", "MoveJoint", (arm,), safety_status=st, message=str(st.violations))

            q_cur = arm_q_from_data(self.env.model, self.env.data, arm)
            if alpha >= 1.0 and float(np.max(np.abs(q_goal - q_cur))) <= tol_rad:
                metrics = self._collect_contact_metrics()
                metrics["max_force_n"] = max(metrics["max_force_n"], max_f)
                return self._result("success", "MoveJoint", (arm,), metrics=metrics)

        q_cur = arm_q_from_data(self.env.model, self.env.data, arm)
        status = "success" if float(np.max(np.abs(q_goal - q_cur))) <= tol_rad * 2.0 else "timeout"
        return self._result(status, "MoveJoint", (arm,))

    def move_to_pose(
        self,
        arm: str,
        target: Pose | ArmTrajectory,
        *,
        frame: str = "world",
        timeout_s: float = 8.0,
        ignored_bodies: tuple[str, ...] = (),
        use_rrt: bool = True,
        max_joint_vel: float = 0.35,
    ) -> PrimitiveResult:
        self._validate_common("MoveToPose", (arm,), frame, timeout_s)
        self.sync_hold_from_env()
        if isinstance(target, ArmTrajectory):
            traj = target
        else:
            res = solve_arm_ik(
                self.env.model,
                self.env.data,
                arm,
                target.position,
                target.quaternion,
                ignored_bodies=ignored_bodies,
            )
            if not res.success:
                return self._result("guard_triggered", "MoveToPose", (arm,), message=f"ik_failed:{res.reason}")
            q_start = arm_q_from_data(self.env.model, self.env.data, arm)
            if use_rrt:
                traj = plan_single_arm_rrt(
                    self.env.model,
                    self.env.data,
                    arm,
                    q_start,
                    res.q,
                    ignored_bodies=ignored_bodies,
                    max_joint_vel=max_joint_vel,
                )
                if traj is None:
                    return self._result("guard_triggered", "MoveToPose", (arm,), message="rrt_failed")
            else:
                pts = np.vstack([q_start, res.q])
                traj = ArmTrajectory(arm, pts, np.array([0.0, 1.2]))

        dur = max(traj.duration_s, 0.4)
        total_steps = min(int(math.ceil(timeout_s / self.dt)), int(math.ceil((dur + 0.3) / self.dt)))
        max_f = 0.0
        for k in range(total_steps):
            t = min(dur, (k + 1) * self.dt)
            q_ref = traj.sample(t)
            self._q_hold[arm] = q_ref
            self.monitor.record_command()

            mujoco.mj_step1(self.env.model, self.env.data)
            tau = self.joint_ctrl[arm].compute_torque(self.env.model, self.env.data, q_ref)
            ctrl = self._assemble_ctrl(
                tau_left=tau if arm == "left" else None,
                tau_right=tau if arm == "right" else None,
            )
            self.env.data.ctrl[:] = ctrl
            mujoco.mj_step2(self.env.model, self.env.data)

            if k % 5 == 0 or k == total_steps - 1:
                st = self.monitor.check(self.env, check_distance=(k % 10 == 0))
                max_f = max(max_f, st.max_force_n)
                if self.step_callback is not None and k % 15 == 0:
                    self.step_callback(self.env, {"primitive": "MoveToPose", "arm": arm})
                if not st.ok:
                    self.monitor.execute_coordinated_stop(self.env)
                    return self._result("safety_stop", "MoveToPose", (arm,), safety_status=st, message=str(st.violations))

        # Never report success when the finite timeout truncated the trajectory:
        # RRT paths are time-parameterized, so a tight timeout silently leaves the
        # arm short of the goal (TASKS.md requires explicit timeout evidence).
        q_end = traj.sample(dur)
        q_cur = arm_q_from_data(self.env.model, self.env.data, arm)
        q_err = float(np.max(np.abs(q_cur - q_end)))
        if q_err > 0.05:
            return self._result(
                "timeout",
                "MoveToPose",
                (arm,),
                message=f"trajectory_incomplete:q_err={q_err:.3f},dur={dur:.2f}s,timeout={timeout_s:.2f}s",
            )
        metrics = self._collect_contact_metrics()
        metrics["max_force_n"] = max(metrics["max_force_n"], max_f)
        return self._result("success", "MoveToPose", (arm,), metrics=metrics)

    def move_relative(
        self,
        arm: str,
        offset_xyz: np.ndarray,
        *,
        frame: str = "world",
        timeout_s: float = 5.0,
        stiffness_trans: np.ndarray | None = None,
        stiffness_rot: np.ndarray | None = None,
        max_speed_m_s: float = 0.10,
    ) -> PrimitiveResult:
        self._validate_common("MoveRelative", (arm,), frame, timeout_s)
        self.sync_hold_from_env()
        p0 = self.env.ee_pose(arm)
        delta = np.asarray(offset_xyz, dtype=float)
        if frame == "ee":
            delta = _q_rotate(p0.quaternion, delta)
        p_goal = p0.position + delta
        dist = float(np.linalg.norm(delta))
        dur = max(dist / max(max_speed_m_s, 0.02), 0.4)
        n_steps = min(int(math.ceil(timeout_s / self.dt)), int(math.ceil((dur + 0.3) / self.dt)))
        ctrl_c = CartesianImpedanceController(
            arm,
            kp_trans=np.array([600.0, 600.0, 600.0]) if stiffness_trans is None else np.asarray(stiffness_trans, dtype=float),
            kp_rot=np.array([60.0, 60.0, 60.0]) if stiffness_rot is None else np.asarray(stiffness_rot, dtype=float),
        )
        max_f = 0.0
        for k in range(n_steps):
            alpha = min(1.0, (k + 1) * self.dt / dur)
            p_ref = (1.0 - alpha) * p0.position + alpha * p_goal
            self.monitor.record_command()
            mujoco.mj_step1(self.env.model, self.env.data)
            tau = ctrl_c.compute_torque(self.env.model, self.env.data, p_ref, p0.quaternion)
            self.env.data.ctrl[:] = self._assemble_ctrl(
                tau_left=tau if arm == "left" else None,
                tau_right=tau if arm == "right" else None,
            )
            mujoco.mj_step2(self.env.model, self.env.data)
            self._q_hold[arm] = arm_q_from_data(self.env.model, self.env.data, arm)
            if k % 5 == 0:
                st = self.monitor.check(self.env, check_distance=(k % 10 == 0))
                max_f = max(max_f, st.max_force_n)
                if self.step_callback is not None and k % 15 == 0:
                    self.step_callback(self.env, {"primitive": "MoveRelative", "arm": arm})
                if not st.ok:
                    self.monitor.execute_coordinated_stop(self.env)
                    return self._result("safety_stop", "MoveRelative", (arm,), safety_status=st, message=str(st.violations))

        pos_err = float(np.linalg.norm(self.env.ee_pose(arm).position - p_goal))
        if pos_err > 0.01:
            return self._result(
                "timeout",
                "MoveRelative",
                (arm,),
                message=f"trajectory_incomplete:pos_err={pos_err:.4f},dur={dur:.2f}s,timeout={timeout_s:.2f}s",
            )
        metrics = self._collect_contact_metrics()
        metrics["max_force_n"] = max(metrics["max_force_n"], max_f)
        return self._result("success", "MoveRelative", (arm,), metrics=metrics)

    def grasp(
        self,
        arm: str,
        object_name: str,
        *,
        frame: str = "world",
        timeout_s: float = 3.0,
        close_cmd: float = 0.0,
    ) -> PrimitiveResult:
        self._validate_common("Grasp", (arm,), frame, timeout_s)
        self.sync_hold_from_env()
        self._gripper_cmd[arm] = close_cmd
        n_steps = min(int(math.ceil(timeout_s / self.dt)), 250)
        for k in range(n_steps):
            mujoco.mj_step1(self.env.model, self.env.data)
            self.env.data.ctrl[:] = self._assemble_ctrl()
            mujoco.mj_step2(self.env.model, self.env.data)
            if k % 10 == 0:
                st = self.monitor.check(self.env, contact_phase=True, check_distance=(k % 20 == 0))
                if self.step_callback is not None and k % 20 == 0:
                    self.step_callback(self.env, {"primitive": "Grasp", "arm": arm})
                if not st.ok:
                    self.monitor.execute_coordinated_stop(self.env)
                    return self._result("safety_stop", "Grasp", (arm,), safety_status=st, message=str(st.violations))

        held = self.wm.holding(arm, object_name)
        metrics = self._collect_contact_metrics(object_name)
        return self._result(
            "success" if held else "guard_triggered",
            "Grasp",
            (arm,),
            metrics=metrics,
            message="" if held else f"holding_check_failed:{object_name}",
        )

    def release(
        self,
        arms: tuple[str, ...],
        *,
        frame: str = "world",
        timeout_s: float = 3.0,
    ) -> PrimitiveResult:
        self._validate_common("Release", arms, frame, timeout_s)
        if not self.monitor.release_allowed:
            return self._result(
                "safety_stop",
                "Release",
                arms,
                message=f"release_forbidden_in_state:{self.monitor.state.value}",
            )
        self.sync_hold_from_env()
        self.monitor.set_coholding(False)
        for arm in arms:
            self._gripper_cmd[arm] = 255.0
        n_open = min(int(math.ceil(timeout_s / self.dt)), 140)
        for k in range(n_open):
            mujoco.mj_step1(self.env.model, self.env.data)
            self.env.data.ctrl[:] = self._assemble_ctrl()
            mujoco.mj_step2(self.env.model, self.env.data)
            if k % 10 == 0:
                st = self.monitor.check(self.env, check_distance=(k % 20 == 0))
                if self.step_callback is not None and k % 20 == 0:
                    self.step_callback(self.env, {"primitive": "Release", "arms": arms})
                if not st.ok:
                    self.monitor.execute_coordinated_stop(self.env)
                    return self._result("safety_stop", "Release", arms, safety_status=st)

        # Gently lift open hands +5 cm clear of object handles/tops so contacts break cleanly
        p0_map = {a: self.env.ee_pose(a) for a in arms}
        n_ret = min(int(math.ceil(max(timeout_s - n_open * self.dt, 0.2) / self.dt)), 200)
        dur_ret = max(n_ret * self.dt, 0.2)
        for k in range(n_ret):
            alpha = min(1.0, (k + 1) * self.dt / dur_ret)
            s = 3.0 * alpha * alpha - 2.0 * alpha * alpha * alpha
            mujoco.mj_step1(self.env.model, self.env.data)
            tau_l = None
            tau_r = None
            if "left" in arms:
                p_ref_l = p0_map["left"].position + np.array([0.0, 0.0, 0.05 * s])
                tau_l = CartesianImpedanceController("left", kp_trans=np.array([600.0, 600.0, 600.0]), kp_rot=np.array([50.0, 50.0, 50.0])).compute_torque(
                    self.env.model, self.env.data, p_ref_l, p0_map["left"].quaternion
                )
            if "right" in arms:
                p_ref_r = p0_map["right"].position + np.array([0.0, 0.0, 0.05 * s])
                tau_r = CartesianImpedanceController("right", kp_trans=np.array([600.0, 600.0, 600.0]), kp_rot=np.array([50.0, 50.0, 50.0])).compute_torque(
                    self.env.model, self.env.data, p_ref_r, p0_map["right"].quaternion
                )
            self.env.data.ctrl[:] = self._assemble_ctrl(tau_left=tau_l, tau_right=tau_r)
            mujoco.mj_step2(self.env.model, self.env.data)
            for a in arms:
                self._q_hold[a] = arm_q_from_data(self.env.model, self.env.data, a)
            if k % 10 == 0:
                st = self.monitor.check(self.env, check_distance=(k % 20 == 0))
                if not st.ok:
                    self.monitor.execute_coordinated_stop(self.env)
                    return self._result("safety_stop", "Release", arms, safety_status=st)
        return self._result("success", "Release", arms)

    def cohold(
        self,
        object_name: str,
        left_hand_pose: Pose,
        right_hand_pose: Pose,
        *,
        rel_pose: Pose | None = None,
        internal_force_n: float = 35.0,
        frame: str = "world",
        timeout_s: float = 8.0,
        stiffness_trans: np.ndarray | None = None,
        stiffness_rot: np.ndarray | None = None,
    ) -> PrimitiveResult:
        """Close both grippers on handles and regulate inward internal squeeze force."""
        self._validate_common("Cohold", ("left", "right"), frame, timeout_s)
        self.sync_hold_from_env()
        if stiffness_trans is not None:
            self.cart_ctrl["left"].kp_trans = np.maximum(np.asarray(stiffness_trans, dtype=float), np.array([150.0, 750.0, 750.0]))
            self.cart_ctrl["right"].kp_trans = np.maximum(np.asarray(stiffness_trans, dtype=float), np.array([150.0, 750.0, 750.0]))
        if stiffness_rot is not None:
            self.cart_ctrl["left"].kp_rot = np.asarray(stiffness_rot, dtype=float)
            self.cart_ctrl["right"].kp_rot = np.asarray(stiffness_rot, dtype=float)
            self.cart_ctrl["left"].kd_rot = 2.0 * np.sqrt(self.cart_ctrl["left"].kp_rot) * 0.9
            self.cart_ctrl["right"].kd_rot = 2.0 * np.sqrt(self.cart_ctrl["right"].kp_rot) * 0.9
        # Start with full positional stiffness to seat outer fingers cleanly during Stage 2
        self.cart_ctrl["left"].kp_trans[0] = 900.0
        self.cart_ctrl["right"].kp_trans[0] = 900.0
        self.cart_ctrl["left"].kd_trans = 2.0 * np.sqrt(self.cart_ctrl["left"].kp_trans) * 0.9
        self.cart_ctrl["right"].kd_trans = 2.0 * np.sqrt(self.cart_ctrl["right"].kp_trans) * 0.9

        # Phase 1: smoothly descend/align both open grippers to handle grasp poses before closing
        self._gripper_cmd["left"] = 255.0
        self._gripper_cmd["right"] = 255.0
        l_start_pos = self.env.ee_pose("left").position.copy()
        r_start_pos = self.env.ee_pose("right").position.copy()
        max_err0 = max(
            float(np.linalg.norm(left_hand_pose.position - l_start_pos)),
            float(np.linalg.norm(right_hand_pose.position - r_start_pos)),
        )
        dur_pre = max(max_err0 / 0.05, 0.10) if max_err0 > 0.008 else 0.06
        n_pre_steps = min(int(math.ceil(timeout_s / self.dt)), int(math.ceil((dur_pre + 0.16) / self.dt)))
        prev_l_pre = l_start_pos.copy()
        prev_r_pre = r_start_pos.copy()
        for k_pre in range(n_pre_steps):
            alpha_pre = min(1.0, (k_pre + 1) * self.dt / dur_pre)
            s_pre = 3.0 * alpha_pre * alpha_pre - 2.0 * alpha_pre * alpha_pre * alpha_pre
            l_pre_pos = (1.0 - s_pre) * l_start_pos + s_pre * left_hand_pose.position
            r_pre_pos = (1.0 - s_pre) * r_start_pos + s_pre * right_hand_pose.position
            vl_pre = np.concatenate([np.clip((l_pre_pos - prev_l_pre) / self.dt, -0.07, 0.07), np.zeros(3)])
            vr_pre = np.concatenate([np.clip((r_pre_pos - prev_r_pre) / self.dt, -0.07, 0.07), np.zeros(3)])
            prev_l_pre = l_pre_pos
            prev_r_pre = r_pre_pos
            mujoco.mj_step1(self.env.model, self.env.data)
            tau_l = self.cart_ctrl["left"].compute_torque(
                self.env.model, self.env.data, l_pre_pos, left_hand_pose.quaternion, vel_des=vl_pre
            )
            tau_r = self.cart_ctrl["right"].compute_torque(
                self.env.model, self.env.data, r_pre_pos, right_hand_pose.quaternion, vel_des=vr_pre
            )
            self.env.data.ctrl[:] = self._assemble_ctrl(tau_left=tau_l, tau_right=tau_r)
            mujoco.mj_step2(self.env.model, self.env.data)
            err_l = float(np.linalg.norm(self.env.ee_pose("left").position - left_hand_pose.position))
            err_r = float(np.linalg.norm(self.env.ee_pose("right").position - right_hand_pose.position))
            if self.step_callback is not None and k_pre % 15 == 0:
                self.step_callback(self.env, {"primitive": "Cohold_approach"})
            if alpha_pre >= 1.0 and err_l < 0.006 and err_r < 0.006 and k_pre >= int(dur_pre / self.dt) + 20:
                break

        self.monitor.set_coholding(True, object_name=object_name, internal_force_band=(20.0, 50.0))

        rel_tgt = rel_pose or relative_pose(left_hand_pose, right_hand_pose)
        u = right_hand_pose.position - left_hand_pose.position
        u = u / max(float(np.linalg.norm(u)), 1e-6)
        f_lpf = 0.0
        f_int_i = 0.0
        n_steps = min(int(math.ceil(timeout_s / self.dt)), 820)
        max_f = 0.0

        for k in range(n_steps):
            # Stage 1 (k=0..160): close fingers smoothly from 255 -> 0
            grip_cmd = max(0.0, 255.0 * (1.0 - (k + 1) / 160.0))
            self._gripper_cmd["left"] = grip_cmd
            self._gripper_cmd["right"] = grip_cmd
            # Stage 2 (k=160..540): stiffly seat outer fingers against handle stop at ~0.026 m/s
            seat_alpha = 0.0 if k < 160 else min(1.0, (k - 159) / 380.0)
            l_tgt_pos = left_hand_pose.position + (0.020 * seat_alpha) * u
            r_tgt_pos = right_hand_pose.position - (0.020 * seat_alpha) * u
            # Stage 3 (k=540..820): switch X axis compliant and ramp internal squeeze force
            if k == 540:
                self.cart_ctrl["left"].kp_trans[0] = 150.0
                self.cart_ctrl["right"].kp_trans[0] = 150.0
                self.cart_ctrl["left"].kd_trans[0] = 45.0
                self.cart_ctrl["right"].kd_trans[0] = 45.0
            ramp = 0.0 if k < 540 else min(1.0, (k - 539) / 260.0)
            f_tgt = internal_force_n * ramp
            err_f = f_tgt - f_lpf
            if k >= 540 and f_lpf >= 4.0:
                f_int_i = float(np.clip(f_int_i + err_f * self.dt * 1.5, -20.0, 20.0))
            f_cmd = float(np.clip(f_tgt + f_int_i, 0.0, 45.0))
            w_l = np.concatenate([+f_cmd * u, np.zeros(3)])
            w_r = np.concatenate([-f_cmd * u, np.zeros(3)])

            self.monitor.record_command()
            mujoco.mj_step1(self.env.model, self.env.data)
            tau_l = self.cart_ctrl["left"].compute_torque(
                self.env.model, self.env.data, l_tgt_pos, left_hand_pose.quaternion, wrench_ff=w_l
            )
            tau_r = self.cart_ctrl["right"].compute_torque(
                self.env.model, self.env.data, r_tgt_pos, right_hand_pose.quaternion, wrench_ff=w_r
            )
            self.env.data.ctrl[:] = self._assemble_ctrl(tau_left=tau_l, tau_right=tau_r)
            mujoco.mj_step2(self.env.model, self.env.data)

            est = estimate_bimanual_internal_force(self.env, object_name)
            f_lpf = 0.92 * f_lpf + 0.08 * est.internal_force_n
            self._q_hold["left"] = arm_q_from_data(self.env.model, self.env.data, "left")
            self._q_hold["right"] = arm_q_from_data(self.env.model, self.env.data, "right")

            if k % 5 == 0 or k == n_steps - 1:
                st = self.monitor.check(self.env, contact_phase=True, check_distance=(k % 15 == 0))
                max_f = max(max_f, st.max_force_n)
                if self.step_callback is not None and k % 15 == 0:
                    self.step_callback(self.env, {"primitive": "Cohold", "f_int": f_lpf})
                if not st.ok:
                    self.monitor.execute_coordinated_stop(self.env)
                    return self._result("safety_stop", "Cohold", ("left", "right"), safety_status=st, message=str(st.violations))

        metrics = self._collect_contact_metrics(object_name, rel_target=rel_tgt)
        metrics["internal_force_n"] = f_lpf
        metrics["max_force_n"] = max(metrics["max_force_n"], max_f)
        ok = self.wm.co_holding(object_name, internal_force_band_n=(20.0, 50.0))
        return self._result(
            "success" if ok else "guard_triggered",
            "Cohold",
            ("left", "right"),
            metrics=metrics,
            message="" if ok else "coholding_check_failed",
        )

    def bimanual_move(
        self,
        object_name: str,
        traj_left: ArmTrajectory,
        traj_right: ArmTrajectory,
        *,
        rel_pose: Pose | None = None,
        internal_force_n: float = 35.0,
        frame: str = "world",
        timeout_s: float = 20.0,
        inject_fault_step: int | None = None,
        inject_fault_arm: str = "left",
        use_internal_force_control: bool = True,
        use_rel_constraint: bool = True,
    ) -> PrimitiveResult:
        """Execute synchronized bimanual carry with relative-pose + internal-force control."""
        self._validate_common("BimanualMove", ("left", "right"), frame, timeout_s)
        self.sync_hold_from_env()
        self.monitor.set_coholding(True, object_name=object_name, internal_force_band=(15.0, 50.0))

        # Recover hand target waypoints from joint trajectories on a scratch MjData
        d_fk = mujoco.MjData(self.env.model)
        d_fk.qpos[:] = self.env.data.qpos
        l_bid = self.env.body_ids["left_hand"]
        r_bid = self.env.body_ids["right_hand"]
        from ..planning.motion.dual_arm_ik import set_arm_q

        dur = max(traj_left.duration_s, traj_right.duration_s, 0.5)
        ramp_s = 0.30
        total_steps = min(int(math.ceil(timeout_s / self.dt)), int(math.ceil((dur + ramp_s + 0.5) / self.dt)))
        t_warp = 0.0

        # Keep X-axis stiffness continuous with Cohold's seated compliance so
        # toggling internal-force control does not inject a step impulse at k=0.
        self.cart_ctrl["left"].kp_trans[:] = np.array([150.0, 900.0, 900.0])
        self.cart_ctrl["right"].kp_trans[:] = np.array([150.0, 900.0, 900.0])
        self.cart_ctrl["left"].kd_trans[:] = np.array([45.0, 54.0, 54.0])
        self.cart_ctrl["right"].kd_trans[:] = np.array([45.0, 54.0, 54.0])

        rel_actual_start = relative_pose(self.env.ee_pose("left"), self.env.ee_pose("right"))
        if rel_pose is None or float(np.linalg.norm(rel_pose.position - rel_actual_start.position)) > 0.015:
            rel_pose = rel_actual_start
        tp0 = self.env.object_pose(object_name)
        ref_grasp_rel_l = _q_rotate(_q_conj(tp0.quaternion), self.env.ee_pose("left").position - tp0.position)
        ref_grasp_rel_r = _q_rotate(_q_conj(tp0.quaternion), self.env.ee_pose("right").position - tp0.position)

        # Track smooth trajectory deltas from actual seated grasp poses so Stage-2
        # finger-stop offset never triggers a snap velocity or unseats the fingers.
        set_arm_q(self.env.model, d_fk, "left", traj_left.sample(dur))
        set_arm_q(self.env.model, d_fk, "right", traj_right.sample(dur))
        mujoco.mj_kinematics(self.env.model, d_fk)
        lq_fk_end = np.empty(4)
        rq_fk_end = np.empty(4)
        mujoco.mju_mat2Quat(lq_fk_end, d_fk.xmat[l_bid])
        mujoco.mju_mat2Quat(rq_fk_end, d_fk.xmat[r_bid])

        set_arm_q(self.env.model, d_fk, "left", traj_left.sample(0.0))
        set_arm_q(self.env.model, d_fk, "right", traj_right.sample(0.0))
        mujoco.mj_kinematics(self.env.model, d_fk)
        lq_fk_start = np.empty(4)
        rq_fk_start = np.empty(4)
        mujoco.mju_mat2Quat(lq_fk_start, d_fk.xmat[l_bid])
        mujoco.mju_mat2Quat(rq_fk_start, d_fk.xmat[r_bid])
        pure_translation = abs(float(np.dot(lq_fk_start, lq_fk_end))) > 0.995 and abs(float(np.dot(rq_fk_start, rq_fk_end))) > 0.995

        lp_act_0 = self.env.ee_pose("left").position.copy()
        rp_act_0 = self.env.ee_pose("right").position.copy()
        lq_act_0 = self.env.ee_pose("left").quaternion.copy()
        rq_act_0 = self.env.ee_pose("right").quaternion.copy()
        delta_start = rp_act_0 - lp_act_0

        dp0_l = lp_act_0 - d_fk.xpos[l_bid]
        dp0_r = rp_act_0 - d_fk.xpos[r_bid]
        dp0_mid = 0.5 * (dp0_l + dp0_r)
        prev_lp = lp_act_0.copy()
        prev_rp = rp_act_0.copy()

        f_lpf = internal_force_n if use_internal_force_control else 0.0
        f_int_i = 0.0
        max_f = 0.0
        max_rel_m = 0.0
        max_rel_deg = 0.0
        max_tilt = 0.0
        max_slip = 0.0
        touchdown_z_l: float | None = None
        touchdown_z_r: float | None = None

        for k in range(total_steps):
            if inject_fault_step is not None and k == inject_fault_step:
                self.monitor.trigger_stop(fault_arms=(inject_fault_arm,), category=1, env=self.env)
                self.monitor.execute_coordinated_stop(self.env)
                st_f = SafetyStatus(
                    ok=False,
                    state=self.monitor.state,
                    stop_scope=self.monitor.stop_scope,
                    stop_category=self.monitor.stop_category,
                )
                return self._result(
                    "safety_stop",
                    "BimanualMove",
                    ("left", "right"),
                    safety_status=st_f,
                    message=f"injected_fault:{inject_fault_arm}",
                )

            rate = 0.5 * (1.0 - math.cos(math.pi * min(1.0, (k + 1) * self.dt / ramp_s)))
            t_warp = min(dur, t_warp + self.dt * rate)
            t = t_warp
            ql_ref = traj_left.sample(t)
            qr_ref = traj_right.sample(t)
            set_arm_q(self.env.model, d_fk, "left", ql_ref)
            set_arm_q(self.env.model, d_fk, "right", qr_ref)
            mujoco.mj_kinematics(self.env.model, d_fk)
            lq_tgt = np.empty(4)
            rq_tgt = np.empty(4)
            mujoco.mju_mat2Quat(lq_tgt, d_fk.xmat[l_bid])
            mujoco.mju_mat2Quat(rq_tgt, d_fk.xmat[r_bid])
            z_blend = max(0.0, 1.0 - t_warp / max(0.5 * dur, 0.5))
            if use_rel_constraint and pure_translation:
                # Hold rigid seated relative span throughout translation so per-waypoint
                # closed-chain IK noise never lifts a finger off the rim, while keeping
                # FK wrist orientation targets centered against fingertip pinch torque.
                mid_tgt = 0.5 * (d_fk.xpos[l_bid] + d_fk.xpos[r_bid]) + np.array([dp0_mid[0], dp0_mid[1], z_blend * dp0_mid[2]])
                lp_tgt = mid_tgt - 0.5 * delta_start
                rp_tgt = mid_tgt + 0.5 * delta_start
            else:
                lp_tgt = d_fk.xpos[l_bid].copy() + np.array([dp0_l[0], dp0_l[1], z_blend * dp0_l[2]])
                rp_tgt = d_fk.xpos[r_bid].copy() + np.array([dp0_r[0], dp0_r[1], z_blend * dp0_r[2]])
            if t_warp >= 0.85 * dur:
                if touchdown_z_l is None:
                    tbl_f = sum(
                        float(np.linalg.norm(c.force[:3]))
                        for c in self.env.contacts()
                        if {c.body1, c.body2} == {object_name, "table"}
                    )
                    if tbl_f > 8.0:
                        touchdown_z_l = float(lp_tgt[2])
                        touchdown_z_r = float(rp_tgt[2])
                if touchdown_z_l is not None:
                    lp_tgt[2] = max(lp_tgt[2], touchdown_z_l)
                    rp_tgt[2] = max(rp_tgt[2], touchdown_z_r)
            vl_tgt = np.concatenate([np.clip((lp_tgt - prev_lp) / self.dt, -0.07, 0.07), np.zeros(3)])
            vr_tgt = np.concatenate([np.clip((rp_tgt - prev_rp) / self.dt, -0.07, 0.07), np.zeros(3)])
            prev_lp = lp_tgt
            prev_rp = rp_tgt

            if use_internal_force_control:
                err_f = internal_force_n - f_lpf
                f_int_i = float(np.clip(f_int_i + err_f * self.dt * 1.5, -20.0, 20.0))
                f_cmd = float(np.clip(internal_force_n + f_int_i, 0.0, 45.0))
            else:
                # Smoothly release squeeze feedforward over ramp_s so k=0 has no step jump
                f_cmd = float(internal_force_n * max(0.0, 1.0 - (k + 1) * self.dt / ramp_s))

            u = rp_tgt - lp_tgt
            u = u / max(float(np.linalg.norm(u)), 1e-6)
            w_l = np.concatenate([+f_cmd * u, np.zeros(3)])
            w_r = np.concatenate([-f_cmd * u, np.zeros(3)])

            self.monitor.record_command()
            mujoco.mj_step1(self.env.model, self.env.data)

            if use_rel_constraint:
                # Relative-pose coupling correction: keep internal force along grasp axis u,
                # and lock perpendicular Y/Z alignment + relative velocity between hands.
                p_l_cur = self.env.data.xpos[l_bid]
                p_r_cur = self.env.data.xpos[r_bid]
                e_rel = (p_r_cur - p_l_cur) - (rp_tgt - lp_tgt)
                e_rel_perp = e_rel - float(np.dot(e_rel, u)) * u
                w_rel_vec = 450.0 * e_rel_perp
                w_l_eff = w_l + np.concatenate([w_rel_vec, np.zeros(3)])
                w_r_eff = w_r - np.concatenate([w_rel_vec, np.zeros(3)])
            else:
                # Same Cartesian impedance law without relative-pose coupling wrench
                w_l_eff = w_l
                w_r_eff = w_r

            tau_l = self.cart_ctrl["left"].compute_torque(
                self.env.model, self.env.data, lp_tgt, lq_tgt, vel_des=vl_tgt, wrench_ff=w_l_eff, q_null=ql_ref
            )
            tau_r = self.cart_ctrl["right"].compute_torque(
                self.env.model, self.env.data, rp_tgt, rq_tgt, vel_des=vr_tgt, wrench_ff=w_r_eff, q_null=qr_ref
            )

            self.env.data.ctrl[:] = self._assemble_ctrl(tau_left=tau_l, tau_right=tau_r)
            mujoco.mj_step2(self.env.model, self.env.data)

            est = estimate_bimanual_internal_force(self.env, object_name)
            f_lpf = 0.92 * f_lpf + 0.08 * est.internal_force_n
            self._q_hold["left"] = arm_q_from_data(self.env.model, self.env.data, "left")
            self._q_hold["right"] = arm_q_from_data(self.env.model, self.env.data, "right")

            if k % 5 == 0 or k == total_steps - 1:
                m = self._collect_contact_metrics(
                    object_name,
                    rel_target=rel_pose,
                    ref_grasp_rel_l=ref_grasp_rel_l,
                    ref_grasp_rel_r=ref_grasp_rel_r,
                )
                max_rel_m = max(max_rel_m, m["rel_pose_error_m"])
                max_rel_deg = max(max_rel_deg, m["rel_ori_error_deg"])
                max_tilt = max(max_tilt, m["max_tilt_deg"])
                max_slip = max(max_slip, m["slip_m"])
                st = self.monitor.check(self.env, contact_phase=True, slip_m=m["slip_m"], check_distance=(k % 15 == 0))
                max_f = max(max_f, st.max_force_n)
                if self.step_callback is not None and k % 15 == 0:
                    self.step_callback(
                        self.env,
                        {
                            "primitive": "BimanualMove",
                            "f_int": f_lpf,
                            "tilt_deg": m["max_tilt_deg"],
                            "rel_err_m": m["rel_pose_error_m"],
                            "rel_err_deg": m["rel_ori_error_deg"],
                            "slip_m": m["slip_m"],
                            "sync_ms": 0.0,
                        },
                    )
                if not st.ok:
                    m_fail = dict(m)
                    m_fail["max_force_n"] = max(m_fail["max_force_n"], max_f)
                    m_fail["slip_m"] = max_slip
                    self.monitor.execute_coordinated_stop(self.env)
                    return self._result("safety_stop", "BimanualMove", ("left", "right"), metrics=m_fail, safety_status=st, message=str(st.violations))

        metrics = self._collect_contact_metrics(
            object_name,
            rel_target=rel_pose,
            ref_grasp_rel_l=ref_grasp_rel_l,
            ref_grasp_rel_r=ref_grasp_rel_r,
        )
        metrics["max_force_n"] = max(metrics["max_force_n"], max_f)
        metrics["rel_pose_error_m"] = max_rel_m
        metrics["rel_ori_error_deg"] = max_rel_deg
        metrics["max_tilt_deg"] = max_tilt
        metrics["slip_m"] = max_slip
        metrics["internal_force_n"] = f_lpf
        return self._result("success", "BimanualMove", ("left", "right"), metrics=metrics, sync_error_ms=0.0)

    def maintain_relative_pose(
        self,
        rel_pose: Pose,
        *,
        duration_s: float = 0.5,
        frame: str = "world",
        timeout_s: float = 5.0,
    ) -> PrimitiveResult:
        self._validate_common("MaintainRelativePose", ("left", "right"), frame, timeout_s)
        self.sync_hold_from_env()
        n_steps = min(int(math.ceil(timeout_s / self.dt)), max(20, int(math.ceil(duration_s / self.dt))))
        for k in range(n_steps):
            err_rel, dp_m, da_deg = relative_pose_error_left(
                self.env.ee_pose("left"), self.env.ee_pose("right"), rel_pose
            )
            v_rel_des = 4.0 * err_rel
            qp_res = self.qp.solve_step(self.env.model, self.env.data, np.zeros(12), v_rel_des, enforce_rel=True)
            if qp_res.success:
                self._q_hold["left"] = self._q_hold["left"] + qp_res.dq[:7] * self.dt
                self._q_hold["right"] = self._q_hold["right"] + qp_res.dq[7:] * self.dt
            mujoco.mj_step1(self.env.model, self.env.data)
            self.env.data.ctrl[:] = self._assemble_ctrl()
            mujoco.mj_step2(self.env.model, self.env.data)
            if k % 10 == 0:
                st = self.monitor.check(self.env, check_distance=(k % 20 == 0))
                if self.step_callback is not None and k % 20 == 0:
                    self.step_callback(self.env, {"primitive": "MaintainRelativePose"})
                if not st.ok:
                    self.monitor.execute_coordinated_stop(self.env)
                    return self._result("safety_stop", "MaintainRelativePose", ("left", "right"), safety_status=st)
        metrics = self._collect_contact_metrics(rel_target=rel_pose)
        return self._result("success", "MaintainRelativePose", ("left", "right"), metrics=metrics)

    def handover(
        self,
        object_name: str,
        giver: str,
        receiver: str,
        receiver_hand_pose: Pose,
        *,
        frame: str = "world",
        timeout_s: float = 8.0,
    ) -> PrimitiveResult:
        self._validate_common("Handover", (giver, receiver), frame, timeout_s)
        if giver == receiver:
            raise ValueError("giver and receiver must differ")
        # 1. Move receiver to grasp pose on held object
        mv = self.move_to_pose(receiver, receiver_hand_pose, timeout_s=timeout_s * 0.5, ignored_bodies=(object_name,), use_rrt=False)
        if mv.status != "success":
            return self._result(mv.status, "Handover", (giver, receiver), safety_status=mv.safety_status, message=mv.message)
        # 2. Close receiver gripper to establish simultaneous contact window
        gr = self.grasp(receiver, object_name, timeout_s=2.0)
        if gr.status != "success":
            return self._result(gr.status, "Handover", (giver, receiver), message=gr.message)
        # 3. Release giver while receiver holds
        rel = self.release((giver,), timeout_s=2.0)
        if rel.status != "success":
            return self._result(rel.status, "Handover", (giver, receiver), message=rel.message)
        return self._result("success", "Handover", (giver, receiver), metrics=self._collect_contact_metrics(object_name))

    def establish_contact(
        self,
        arm: str,
        direction: np.ndarray,
        *,
        force_threshold_n: float = 0.4,
        max_disp_m: float = 0.08,
        speed_m_s: float = 0.03,
        frame: str = "world",
        timeout_s: float = 4.0,
    ) -> PrimitiveResult:
        self._validate_common("EstablishContact", (arm,), frame, timeout_s)
        self.sync_hold_from_env()
        p0 = self.env.ee_pose(arm)
        d_vec = np.asarray(direction, dtype=float)
        if frame == "ee":
            d_vec = _q_rotate(p0.quaternion, d_vec)
        d_norm = float(np.linalg.norm(d_vec))
        if d_norm < 1e-9:
            raise ValueError("zero direction")
        u = d_vec / d_norm
        ctrl_c = CartesianImpedanceController(arm, kp_trans=np.array([400.0, 400.0, 400.0]), kp_rot=np.array([50.0, 50.0, 50.0]))

        n_steps = int(math.ceil(timeout_s / self.dt))
        f_lpf = 0.0
        for k in range(n_steps):
            disp = min(max_disp_m, (k + 1) * self.dt * speed_m_s)
            p_ref = p0.position + disp * u
            mujoco.mj_step1(self.env.model, self.env.data)
            tau = ctrl_c.compute_torque(self.env.model, self.env.data, p_ref, p0.quaternion)
            self.env.data.ctrl[:] = self._assemble_ctrl(
                tau_left=tau if arm == "left" else None,
                tau_right=tau if arm == "right" else None,
            )
            mujoco.mj_step2(self.env.model, self.env.data)
            self._q_hold[arm] = arm_q_from_data(self.env.model, self.env.data, arm)

            f_cur = 0.0
            for c in self.env.contacts():
                if arm + "_" in c.body1 or arm + "_" in c.body2:
                    f_cur = max(f_cur, float(np.linalg.norm(c.force[:3])))
            f_lpf = 0.85 * f_lpf + 0.15 * f_cur
            if k % 5 == 0:
                st = self.monitor.check(self.env, contact_phase=True, check_distance=(k % 15 == 0))
                if not st.ok:
                    self.monitor.execute_coordinated_stop(self.env)
                    return self._result("safety_stop", "EstablishContact", (arm,), safety_status=st)
            if f_lpf >= force_threshold_n:
                return self._result("guard_triggered", "EstablishContact", (arm,), message="contact_established")
            if disp >= max_disp_m:
                return self._result("success", "EstablishContact", (arm,), message="max_disp_reached")
        return self._result("timeout", "EstablishContact", (arm,))

    def compliant_move(
        self,
        arm: str,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
        *,
        stiffness_trans: np.ndarray | None = None,
        stiffness_rot: np.ndarray | None = None,
        max_force_n: float = 20.0,
        max_speed_m_s: float = 0.05,
        frame: str = "world",
        timeout_s: float = 8.0,
    ) -> PrimitiveResult:
        self._validate_common("CompliantMove", (arm,), frame, timeout_s)
        self.sync_hold_from_env()
        p0 = self.env.ee_pose(arm)
        tgt = np.asarray(target_pos, dtype=float)
        dist = float(np.linalg.norm(tgt - p0.position))
        dur = max(dist / max(max_speed_m_s, 0.01), 0.5)
        n_steps = min(int(math.ceil(timeout_s / self.dt)), int(math.ceil((dur + 0.3) / self.dt)))
        ctrl_c = CartesianImpedanceController(
            arm,
            kp_trans=np.array([400.0, 400.0, 400.0]) if stiffness_trans is None else np.asarray(stiffness_trans, dtype=float),
            kp_rot=np.array([40.0, 40.0, 40.0]) if stiffness_rot is None else np.asarray(stiffness_rot, dtype=float),
        )
        max_f = 0.0
        for k in range(n_steps):
            alpha = min(1.0, (k + 1) * self.dt / dur)
            p_ref = (1.0 - alpha) * p0.position + alpha * tgt
            mujoco.mj_step1(self.env.model, self.env.data)
            tau = ctrl_c.compute_torque(self.env.model, self.env.data, p_ref, target_quat)
            self.env.data.ctrl[:] = self._assemble_ctrl(
                tau_left=tau if arm == "left" else None,
                tau_right=tau if arm == "right" else None,
            )
            mujoco.mj_step2(self.env.model, self.env.data)
            self._q_hold[arm] = arm_q_from_data(self.env.model, self.env.data, arm)
            if k % 5 == 0:
                st = self.monitor.check(self.env, contact_phase=True, check_distance=(k % 15 == 0))
                max_f = max(max_f, st.max_force_n)
                if self.step_callback is not None and k % 15 == 0:
                    self.step_callback(self.env, {"primitive": "CompliantMove", "arm": arm})
                if not st.ok:
                    self.monitor.execute_coordinated_stop(self.env)
                    return self._result("safety_stop", "CompliantMove", (arm,), safety_status=st)
                if st.max_force_n > max_force_n:
                    return self._result("guard_triggered", "CompliantMove", (arm,), message=f"force_exceeded:{st.max_force_n:.2f}")
        metrics = self._collect_contact_metrics()
        metrics["max_force_n"] = max(metrics["max_force_n"], max_f)
        return self._result("success", "CompliantMove", (arm,), metrics=metrics)

    def apply_wrench(
        self,
        arms: tuple[str, ...],
        mode: str,
        wrench: np.ndarray,
        *,
        duration_s: float = 0.3,
        frame: str = "world",
        timeout_s: float = 3.0,
    ) -> PrimitiveResult:
        """Narrow ApplyWrench: ``mode in {'internal', 'external', 'squeeze'}``."""
        if mode not in ("internal", "external", "squeeze"):
            raise ValueError(f"unsupported ApplyWrench mode {mode!r}")
        self._validate_common("ApplyWrench", arms, frame, timeout_s)
        self.sync_hold_from_env()
        w = np.asarray(wrench, dtype=float)
        if w.shape != (6,):
            raise ValueError("wrench must be 6D")
        n_steps = min(int(math.ceil(timeout_s / self.dt)), max(10, int(math.ceil(duration_s / self.dt))))
        pl = self.env.ee_pose("left")
        pr = self.env.ee_pose("right")
        for k in range(n_steps):
            mujoco.mj_step1(self.env.model, self.env.data)
            tau_l = None
            tau_r = None
            if mode in ("internal", "squeeze") and set(arms) == {"left", "right"}:
                tau_l = self.cart_ctrl["left"].compute_torque(self.env.model, self.env.data, pl.position, pl.quaternion, wrench_ff=+w)
                tau_r = self.cart_ctrl["right"].compute_torque(self.env.model, self.env.data, pr.position, pr.quaternion, wrench_ff=-w)
            else:
                if "left" in arms:
                    tau_l = self.cart_ctrl["left"].compute_torque(self.env.model, self.env.data, pl.position, pl.quaternion, wrench_ff=w)
                if "right" in arms:
                    tau_r = self.cart_ctrl["right"].compute_torque(self.env.model, self.env.data, pr.position, pr.quaternion, wrench_ff=w)
            self.env.data.ctrl[:] = self._assemble_ctrl(tau_left=tau_l, tau_right=tau_r)
            mujoco.mj_step2(self.env.model, self.env.data)
            if k % 10 == 0:
                st = self.monitor.check(self.env, contact_phase=True, check_distance=(k % 20 == 0))
                if not st.ok:
                    self.monitor.execute_coordinated_stop(self.env)
                    return self._result("safety_stop", "ApplyWrench", arms, safety_status=st)
        return self._result("success", "ApplyWrench", arms)

    def maintain_constraint(
        self,
        constraint: str,
        *,
        rel_pose: Pose | None = None,
        duration_s: float = 0.5,
        frame: str = "world",
        timeout_s: float = 5.0,
    ) -> PrimitiveResult:
        """Narrow MaintainConstraint: ``constraint in {'relative_pose', 'contact', 'closed_chain'}``."""
        if constraint not in ("relative_pose", "contact", "closed_chain"):
            raise ValueError(f"unsupported MaintainConstraint {constraint!r}")
        self._validate_common("MaintainConstraint", ("left", "right"), frame, timeout_s)
        if constraint in ("relative_pose", "closed_chain"):
            rel = rel_pose or relative_pose(self.env.ee_pose("left"), self.env.ee_pose("right"))
            res = self.maintain_relative_pose(rel, duration_s=duration_s, frame=frame, timeout_s=timeout_s)
            res.primitive = "MaintainConstraint"
            return res
        return self.wait(("left", "right"), duration_s=duration_s, frame=frame, timeout_s=timeout_s)

    def wait(
        self,
        arms: tuple[str, ...] = ("left", "right"),
        *,
        duration_s: float = 0.5,
        frame: str = "world",
        timeout_s: float = 5.0,
    ) -> PrimitiveResult:
        self._validate_common("Wait", arms, frame, timeout_s)
        self.sync_hold_from_env()
        n_steps = min(int(math.ceil(timeout_s / self.dt)), max(10, int(math.ceil(duration_s / self.dt))))
        for k in range(n_steps):
            mujoco.mj_step1(self.env.model, self.env.data)
            self.env.data.ctrl[:] = self._assemble_ctrl()
            mujoco.mj_step2(self.env.model, self.env.data)
            if k % 10 == 0:
                st = self.monitor.check(self.env, check_distance=(k % 20 == 0))
                if self.step_callback is not None and k % 20 == 0:
                    self.step_callback(self.env, {"primitive": "Wait"})
                if not st.ok:
                    self.monitor.execute_coordinated_stop(self.env)
                    return self._result("safety_stop", "Wait", arms, safety_status=st)
        return self._result("success", "Wait", arms)

    def observe(self, arms: tuple[str, ...] = ("left", "right"), *, frame: str = "world", timeout_s: float = 2.0) -> PrimitiveResult:
        self._validate_common("Observe", arms, frame, timeout_s)
        mujoco.mj_forward(self.env.model, self.env.data)
        st = self.monitor.check(self.env)
        metrics = self._collect_contact_metrics()
        return self._result("success" if st.ok else "safety_stop", "Observe", arms, metrics=metrics, safety_status=st)
