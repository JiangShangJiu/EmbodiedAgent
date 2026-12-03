"""500 Hz whole-body mobile dual-arm control layer (decoupled from planning).

Reuses ``JointImpedanceController``, ``CartesianImpedanceController``,
``relative_pose_jacobian``, ``relative_pose_error_left``,
``estimate_bimanual_internal_force``, and DAQP QP coordination from existing
``control/`` modules, extending them with:
- 3-DOF holonomic mobile base impedance + velocity feedforward control;
- 17-DOF whole-body DAQP coordination QP (base SE(2) + left 7-DOF + right 7-DOF)
  with closed-chain relative-pose priority and arm-arm CBF safety constraint;
- Unified 19-actuator torque assembly for single-arm, parallel dual-arm,
  whole-body cooperative crate transport, and dynamic conveyor target tracking.

Layer rule: this module MUST NOT import ``planning/`` or ``execution/``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import daqp
import mujoco
import numpy as np

from ..environment.dual_panda import Pose
from ..environment.mobile_dual_panda import BasePose, MobileDualPandaEnv
from .impedance import (
    CartesianImpedanceController,
    JointImpedanceController,
    _arm_dofs_and_actuators,
)
from .internal_force import estimate_bimanual_internal_force
from .relative_jacobian import skew


def _wrap_angle(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass
class MobileBaseController:
    """500 Hz impedance + velocity feedforward controller for the 3-DOF holonomic AGV base."""

    kp: np.ndarray = None  # type: ignore[assignment]
    kd: np.ndarray = None  # type: ignore[assignment]
    force_limits: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.kp is None:
            # High stiffness for crisp stance holding & smooth trajectory tracking on 75 kg AGV
            self.kp = np.array([1800.0, 1800.0, 750.0], dtype=float)
        else:
            self.kp = np.asarray(self.kp, dtype=float)
        if self.kd is None:
            self.kd = np.array([420.0, 420.0, 180.0], dtype=float)
        else:
            self.kd = np.asarray(self.kd, dtype=float)
        if self.force_limits is None:
            self.force_limits = np.array([450.0, 450.0, 220.0], dtype=float)
        else:
            self.force_limits = np.asarray(self.force_limits, dtype=float)

    def compute_wrench(
        self,
        env: MobileDualPandaEnv,
        pose_des: BasePose,
        vel_des: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute generalized base actuation ``[Fx, Fy, Tau_yaw]``."""
        cur = env.base_pose()
        v_cur = env.base_velocity()
        v_tgt = np.zeros(3, dtype=float) if vel_des is None else np.asarray(vel_des, dtype=float)

        err = np.array(
            [
                pose_des.x - cur.x,
                pose_des.y - cur.y,
                _wrap_angle(pose_des.yaw - cur.yaw),
            ],
            dtype=float,
        )
        dofs = env.base_dof_adr
        comp = env.data.qfrc_bias[dofs] - env.data.qfrc_passive[dofs]
        u = comp + self.kp * err + self.kd * (v_tgt - v_cur)
        return np.clip(u, -self.force_limits, self.force_limits)


@dataclass(frozen=True)
class WholeBodyQPResult:
    success: bool
    v_base: np.ndarray       # (3,) [vx, vy, vyaw]
    dq_left: np.ndarray      # (7,)
    dq_right: np.ndarray     # (7,)
    solve_time_ms: float
    status: int
    arm_arm_dist_m: float


class WholeBodyQPCoordinator:
    """17-DOF whole-body HQP-lite coordinator (3 base + 7 left + 7 right) solved with DAQP.

    Priority structure:
    1. Hard constraints: base velocity limits, arm joint position margins,
       arm joint velocity bounds, and arm-arm minimum separation CBF.
    2. High priority: dual-arm closed-chain relative-pose maintenance ``J_rel_wb @ dq = v_rel_des``.
    3. Medium priority: absolute world-frame left/right hand twist tracking + base velocity tracking.
    4. Low priority: ergonomic posture regularization toward home joints.
    """

    def __init__(
        self,
        *,
        dt: float = 0.002,
        joint_margin_rad: float = 0.05,
        max_joint_vel: float = 1.5,
        max_base_lin_vel: float = 0.65,
        max_base_yaw_vel: float = 1.0,
        arm_arm_safe_m: float = 0.04,
        w_rel: float = 220.0,
        w_abs: float = 25.0,
        w_base: float = 18.0,
        w_reg: float = 0.25,
    ):
        self.dt = float(dt)
        self.joint_margin_rad = float(joint_margin_rad)
        self.max_joint_vel = float(max_joint_vel)
        self.max_base_lin_vel = float(max_base_lin_vel)
        self.max_base_yaw_vel = float(max_base_yaw_vel)
        self.arm_arm_safe_m = float(arm_arm_safe_m)
        self.w_rel = float(w_rel)
        self.w_abs = float(w_abs)
        self.w_base = float(w_base)
        self.w_reg = float(w_reg)
        self.solve_times_ms: list[float] = []

    def solve_step(
        self,
        env: MobileDualPandaEnv,
        v_abs_des: np.ndarray,   # (12,) [v_L(3), w_L(3), v_R(3), w_R(3)] in world frame
        v_rel_des: np.ndarray,   # (6,)  relative twist in left_hand frame
        *,
        v_base_des: np.ndarray | None = None,
        q_posture: np.ndarray | None = None,
        enforce_rel: bool = True,
    ) -> WholeBodyQPResult:
        t0 = time.perf_counter()
        m, d = env.model, env.data
        base_dofs = env.base_dof_adr
        qpos_l, dofs_l, _ = _arm_dofs_and_actuators(m, "left")
        qpos_r, dofs_r, _ = _arm_dofs_and_actuators(m, "right")
        wb_dofs = list(base_dofs) + list(dofs_l) + list(dofs_r)  # 17 DOFs

        q_arms = np.concatenate([d.qpos[qpos_l], d.qpos[qpos_r]])
        lo_q, hi_q = [], []
        for arm in ("left", "right"):
            for i in range(1, 8):
                jid = env.joint_ids[f"{arm}_joint{i}"]
                jlo, jhi = m.jnt_range[jid]
                lo_q.append(float(jlo) + self.joint_margin_rad)
                hi_q.append(float(jhi) - self.joint_margin_rad)
        lo_q_arr = np.asarray(lo_q, dtype=float)
        hi_q_arr = np.asarray(hi_q, dtype=float)

        horizon = max(5.0 * self.dt, 0.01)
        dq_arm_lb = np.minimum(np.maximum(-self.max_joint_vel, (lo_q_arr - q_arms) / horizon), 0.0)
        dq_arm_ub = np.maximum(np.minimum(self.max_joint_vel, (hi_q_arr - q_arms) / horizon), 0.0)
        vb_lim = np.array([self.max_base_lin_vel, self.max_base_lin_vel, self.max_base_yaw_vel], dtype=float)
        lb = np.concatenate([-vb_lim, dq_arm_lb])
        ub = np.concatenate([+vb_lim, dq_arm_ub])

        bid_l = env.body_ids["left_hand"]
        bid_r = env.body_ids["right_hand"]
        jacp_l = np.zeros((3, m.nv), dtype=float)
        jacr_l = np.zeros((3, m.nv), dtype=float)
        jacp_r = np.zeros((3, m.nv), dtype=float)
        jacr_r = np.zeros((3, m.nv), dtype=float)
        mujoco.mj_jacBody(m, d, jacp_l, jacr_l, bid_l)
        mujoco.mj_jacBody(m, d, jacp_r, jacr_r, bid_r)

        # Full 6x17 whole-body hand Jacobians (include mobile base coupling automatically!)
        J_l_wb = np.vstack([jacp_l[:, wb_dofs], jacr_l[:, wb_dofs]])
        J_r_wb = np.vstack([jacp_r[:, wb_dofs], jacr_r[:, wb_dofs]])
        J_abs = np.vstack([J_l_wb, J_r_wb])  # 12x17

        q_ref = (
            np.concatenate([env.config.left_home_pose, env.config.right_home_pose])
            if q_posture is None
            else np.asarray(q_posture, dtype=float)
        )
        dq_post = np.concatenate([np.zeros(3), np.clip(1.0 * (q_ref - q_arms), -0.5, 0.5)])

        H = self.w_abs * (J_abs.T @ J_abs) + self.w_reg * np.eye(17)
        f = -self.w_abs * (J_abs.T @ np.asarray(v_abs_des, dtype=float)) - self.w_reg * dq_post

        # Base velocity tracking task
        vb_tgt = np.zeros(3, dtype=float) if v_base_des is None else np.asarray(v_base_des, dtype=float)
        H[:3, :3] += self.w_base * np.eye(3)
        f[:3] -= self.w_base * vb_tgt

        if enforce_rel:
            R_l_T = d.xmat[bid_l].reshape(3, 3).T
            r = d.xpos[bid_r] - d.xpos[bid_l]
            M_l = np.zeros((6, 6), dtype=float)
            M_l[:3, :3] = R_l_T
            M_l[:3, 3:] = -R_l_T @ skew(r)
            M_l[3:, 3:] = R_l_T
            M_r = np.zeros((6, 6), dtype=float)
            M_r[:3, :3] = R_l_T
            M_r[3:, 3:] = R_l_T
            J_rel_wb = M_r @ J_r_wb - M_l @ J_l_wb  # 6x17 (base translation cancels identically!)
            H += self.w_rel * (J_rel_wb.T @ J_rel_wb)
            f -= self.w_rel * (J_rel_wb.T @ np.asarray(v_rel_des, dtype=float))

        H = 0.5 * (H + H.T) + 1e-6 * np.eye(17)

        # Arm-arm separation CBF linear constraint
        diff = d.xpos[bid_r] - d.xpos[bid_l]
        dist = float(np.linalg.norm(diff))
        A = np.zeros((1, 17), dtype=float)
        b_upper = np.array([1e6], dtype=float)
        b_lower = np.array([-1e6], dtype=float)
        if 1e-6 < dist < 0.25:
            n = diff / dist
            A[0, :] = n @ (jacp_l[:, wb_dofs] - jacp_r[:, wb_dofs])
            b_upper[0] = 5.0 * (dist - self.arm_arm_safe_m)

        A_full = np.vstack([np.eye(17, dtype=float), A])
        b_up_full = np.concatenate([ub, b_upper])
        b_lo_full = np.concatenate([lb, b_lower])
        sense_full = np.zeros(18, dtype=np.int32)

        x, _fval, exitflag, _info = daqp.solve(H, f, A_full, b_up_full, b_lo_full, sense_full)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.solve_times_ms.append(elapsed_ms)

        if exitflag >= 1 and np.isfinite(x).all():
            x_arr = np.asarray(x, dtype=float)
            return WholeBodyQPResult(True, x_arr[:3], x_arr[3:10], x_arr[10:17], elapsed_ms, int(exitflag), dist)
        return WholeBodyQPResult(False, np.zeros(3), np.zeros(7), np.zeros(7), elapsed_ms, int(exitflag), dist)

    def p99_ms(self) -> float:
        return float(np.percentile(self.solve_times_ms, 99)) if self.solve_times_ms else 0.0


class WholeBodyTorqueAssembler:
    """Real-time 500 Hz whole-body controller combining mobile base + dual-arm impedance & internal force."""

    def __init__(self, env: MobileDualPandaEnv):
        self.env = env
        self.base_ctrl = MobileBaseController(force_limits=np.asarray(env.config.base_force_limits, dtype=float))
        self.joint_ctrl = {
            "left": JointImpedanceController(
                "left",
                kp=np.array([450.0, 450.0, 450.0, 450.0, 180.0, 180.0, 100.0]),
                kd=np.array([42.0, 42.0, 42.0, 42.0, 18.0, 18.0, 10.0]),
            ),
            "right": JointImpedanceController(
                "right",
                kp=np.array([450.0, 450.0, 450.0, 450.0, 180.0, 180.0, 100.0]),
                kd=np.array([42.0, 42.0, 42.0, 42.0, 18.0, 18.0, 10.0]),
            ),
        }
        self.cart_ctrl = {
            "left": CartesianImpedanceController(
                "left", kp_trans=np.array([1100.0, 1100.0, 1100.0]), kp_rot=np.array([95.0, 95.0, 95.0])
            ),
            "right": CartesianImpedanceController(
                "right", kp_trans=np.array([1100.0, 1100.0, 1100.0]), kp_rot=np.array([95.0, 95.0, 95.0])
            ),
        }
        self.qp = WholeBodyQPCoordinator(dt=env.config.timestep_s)
        self.base_hold = env.base_pose()
        self.q_hold = {
            "left": np.asarray(env.config.left_home_pose, dtype=float).copy(),
            "right": np.asarray(env.config.right_home_pose, dtype=float).copy(),
        }
        self.gripper_cmd = {"left": 255.0, "right": 255.0}

    def sync_holds_from_env(self) -> None:
        self.base_hold = self.env.base_pose()
        for arm in ("left", "right"):
            qpos_adr, _, _ = _arm_dofs_and_actuators(self.env.model, arm)
            self.q_hold[arm] = self.env.data.qpos[qpos_adr].copy()

    def assemble(
        self,
        *,
        base_pose_des: BasePose | None = None,
        base_vel_des: np.ndarray | None = None,
        tau_left: np.ndarray | None = None,
        tau_right: np.ndarray | None = None,
    ) -> np.ndarray:
        m, d = self.env.model, self.env.data
        bp_des = self.base_hold if base_pose_des is None else base_pose_des
        u_base = self.base_ctrl.compute_wrench(self.env, bp_des, vel_des=base_vel_des)
        if tau_left is None:
            tau_left = self.joint_ctrl["left"].compute_torque(m, d, self.q_hold["left"])
        if tau_right is None:
            tau_right = self.joint_ctrl["right"].compute_torque(m, d, self.q_hold["right"])

        ctrl = np.zeros(self.env.nu, dtype=float)
        for aid, val in zip(self.env.base_act_ids, u_base):
            ctrl[aid] = val
        for i in range(7):
            ctrl[self.env.actuator_ids[f"left_actuator{i+1}"]] = tau_left[i]
            ctrl[self.env.actuator_ids[f"right_actuator{i+1}"]] = tau_right[i]
        ctrl[self.env.actuator_ids["left_actuator8"]] = self.gripper_cmd["left"]
        ctrl[self.env.actuator_ids["right_actuator8"]] = self.gripper_cmd["right"]
        return ctrl

    def compute_bimanual_carry_torques(
        self,
        object_name: str,
        lp_tgt: Pose,
        rp_tgt: Pose,
        *,
        vl_tgt: np.ndarray | None = None,
        vr_tgt: np.ndarray | None = None,
        squeeze_force_n: float = 20.0,
        rel_coupling_kp: float = 520.0,
        q_null_l: np.ndarray | None = None,
        q_null_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute coordinated dual-arm torques preserving closed-chain relative pose & inward squeeze."""
        m, d = self.env.model, self.env.data
        l_bid = self.env.body_ids["left_hand"]
        r_bid = self.env.body_ids["right_hand"]

        # Inward squeeze direction u from left handle toward right handle (rotates with crate yaw!)
        span = rp_tgt.position - lp_tgt.position
        u = span / max(float(np.linalg.norm(span)), 1e-6)

        # Full 3D closed-chain relative-pose coupling (locks exact inter-handle span & height/alignment)
        e_rel = (d.xpos[r_bid] - d.xpos[l_bid]) - span
        f_rel = rel_coupling_kp * e_rel
        # Gentle regulated inward preload only when inter-handle distance is within closed-chain tolerance
        span_err = float(np.dot(e_rel, u))
        f_squeeze_eff = squeeze_force_n if span_err > -0.004 else 0.0

        w_l = np.concatenate([+f_squeeze_eff * u + f_rel, np.zeros(3)])
        w_r = np.concatenate([-f_squeeze_eff * u - f_rel, np.zeros(3)])

        tau_l = self.cart_ctrl["left"].compute_torque(
            m, d, lp_tgt.position, lp_tgt.quaternion, vel_des=vl_tgt, wrench_ff=w_l, q_null=q_null_l
        )
        tau_r = self.cart_ctrl["right"].compute_torque(
            m, d, rp_tgt.position, rp_tgt.quaternion, vel_des=vr_tgt, wrench_ff=w_r, q_null=q_null_r
        )
        return tau_l, tau_r, float(f_squeeze_eff)

    def compute_bimanual_transit_torques(
        self,
        object_name: str,
        q_carry_l: np.ndarray,
        q_carry_r: np.ndarray,
        span_world_des: np.ndarray,
        *,
        squeeze_force_n: float = 6.0,
        rel_coupling_kp: float = 550.0,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Whole-body bimanual transit torques during SE(2) base motion & rotation.

        Holds seated closed-chain carry joint configuration with full MuJoCo
        Newton-Euler Coriolis/centrifugal/gravity compensation (``qfrc_bias``)
        plus 3D closed-chain relative-pose coupling & regulated internal preload.
        """
        m, d = self.env.model, self.env.data
        l_bid = self.env.body_ids["left_hand"]
        r_bid = self.env.body_ids["right_hand"]
        _, dofs_l, _ = _arm_dofs_and_actuators(m, "left")
        _, dofs_r, _ = _arm_dofs_and_actuators(m, "right")

        jacp_l = np.zeros((3, m.nv), dtype=float)
        jacp_r = np.zeros((3, m.nv), dtype=float)
        mujoco.mj_jacBody(m, d, jacp_l, None, l_bid)
        mujoco.mj_jacBody(m, d, jacp_r, None, r_bid)
        Jp_l = jacp_l[:, dofs_l]
        Jp_r = jacp_r[:, dofs_r]

        u = span_world_des / max(float(np.linalg.norm(span_world_des)), 1e-6)
        e_rel = (d.xpos[r_bid] - d.xpos[l_bid]) - span_world_des
        span_err = float(np.dot(e_rel, u))
        f_sq = squeeze_force_n if span_err > -0.004 else 0.0
        f_l = +f_sq * u + rel_coupling_kp * e_rel
        f_r = -f_sq * u - rel_coupling_kp * e_rel

        tau_l = self.joint_ctrl["left"].compute_torque(m, d, q_carry_l, tau_ff=Jp_l.T @ f_l)
        tau_r = self.joint_ctrl["right"].compute_torque(m, d, q_carry_r, tau_ff=Jp_r.T @ f_r)
        return tau_l, tau_r, float(f_sq)
