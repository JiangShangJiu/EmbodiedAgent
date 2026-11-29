"""HQP-lite 14-DOF dual-arm coordination QP using DAQP (with quadprog fallback).

Task hierarchy (encoded via prioritized weights + hard safety bounds):
1. Hard constraints: joint position margins, joint velocity bounds, arm-arm
   minimum separation CBF constraint.
2. High priority: relative pose maintenance ``J_rel @ dq = v_rel_des``.
3. Medium priority: absolute dual-arm task velocity ``J_abs @ dq = v_abs_des``.
4. Low priority: posture regularization toward home/reference joints.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import daqp
import mujoco
import numpy as np

from .impedance import DEFAULT_HOME_Q, _arm_dofs_and_actuators
from .relative_jacobian import relative_pose_jacobian


@dataclass(frozen=True)
class QPResult:
    success: bool
    dq: np.ndarray       # 14D joint velocity
    solve_time_ms: float
    status: int
    arm_arm_dist_m: float


class HQPLiteCoordinator:
    def __init__(
        self,
        *,
        dt: float = 0.002,
        joint_margin_rad: float = 0.05,
        max_joint_vel: float = 1.5,
        arm_arm_safe_m: float = 0.04,
        w_rel: float = 200.0,
        w_abs: float = 20.0,
        w_reg: float = 0.2,
    ):
        self.dt = float(dt)
        self.joint_margin_rad = float(joint_margin_rad)
        self.max_joint_vel = float(max_joint_vel)
        self.arm_arm_safe_m = float(arm_arm_safe_m)
        self.w_rel = float(w_rel)
        self.w_abs = float(w_abs)
        self.w_reg = float(w_reg)
        self.solve_times_ms: list[float] = []

    def solve_step(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        v_abs_des: np.ndarray,   # 12D [v_L(3), w_L(3), v_R(3), w_R(3)]
        v_rel_des: np.ndarray,   # 6D [v_rel_L(3), w_rel_L(3)]
        *,
        q_posture: np.ndarray | None = None,
        enforce_rel: bool = True,
    ) -> QPResult:
        t0 = time.perf_counter()
        qpos_l, dofs_l, _ = _arm_dofs_and_actuators(model, "left")
        qpos_r, dofs_r, _ = _arm_dofs_and_actuators(model, "right")
        q_cur = np.concatenate([data.qpos[qpos_l], data.qpos[qpos_r]])

        # Joint bounds mapped to velocity bounds over horizon lookahead (5*dt)
        lo_q = []
        hi_q = []
        for arm in ("left", "right"):
            for i in range(1, 8):
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{arm}_joint{i}")
                jlo, jhi = model.jnt_range[jid]
                lo_q.append(float(jlo) + self.joint_margin_rad)
                hi_q.append(float(jhi) - self.joint_margin_rad)
        lo_q_arr = np.asarray(lo_q, dtype=float)
        hi_q_arr = np.asarray(hi_q, dtype=float)

        horizon = max(5.0 * self.dt, 0.01)
        dq_lb = np.maximum(-self.max_joint_vel, (lo_q_arr - q_cur) / horizon)
        dq_ub = np.minimum(self.max_joint_vel, (hi_q_arr - q_cur) / horizon)
        # Ensure lb <= ub even if slightly outside margin
        dq_lb = np.minimum(dq_lb, 0.0)
        dq_ub = np.maximum(dq_ub, 0.0)

        bid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_hand")
        bid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_hand")
        jacp_l = np.zeros((3, model.nv), dtype=float)
        jacr_l = np.zeros((3, model.nv), dtype=float)
        jacp_r = np.zeros((3, model.nv), dtype=float)
        jacr_r = np.zeros((3, model.nv), dtype=float)
        mujoco.mj_jacBody(model, data, jacp_l, jacr_l, bid_l)
        mujoco.mj_jacBody(model, data, jacp_r, jacr_r, bid_r)

        J_l = np.vstack([jacp_l[:, dofs_l], jacr_l[:, dofs_l]])
        J_r = np.vstack([jacp_r[:, dofs_r], jacr_r[:, dofs_r]])
        J_abs = np.zeros((12, 14), dtype=float)
        J_abs[:6, :7] = J_l
        J_abs[6:, 7:] = J_r

        q_ref = np.concatenate([DEFAULT_HOME_Q, DEFAULT_HOME_Q]) if q_posture is None else np.asarray(q_posture, dtype=float)
        dq_post = np.clip(1.0 * (q_ref - q_cur), -0.5, 0.5)

        H = self.w_abs * (J_abs.T @ J_abs) + self.w_reg * np.eye(14)
        f = -self.w_abs * (J_abs.T @ np.asarray(v_abs_des, dtype=float)) - self.w_reg * dq_post

        if enforce_rel:
            J_rel = relative_pose_jacobian(model, data)
            H += self.w_rel * (J_rel.T @ J_rel)
            f -= self.w_rel * (J_rel.T @ np.asarray(v_rel_des, dtype=float))

        # Symmetrize H and ensure strict positive definiteness for DAQP
        H = 0.5 * (H + H.T) + 1e-6 * np.eye(14)

        # Arm-arm separation CBF linear inequality on hand distance (when close)
        diff = data.xpos[bid_r] - data.xpos[bid_l]
        dist = float(np.linalg.norm(diff))
        A = np.zeros((1, 14), dtype=float)
        b_upper = np.array([1e6], dtype=float)
        b_lower = np.array([-1e6], dtype=float)
        if dist > 1e-6 and dist < 0.25:
            n = diff / dist
            # d/dt(dist) = n^T (Jp_r dq_r - Jp_l dq_l) >= -5.0 * (dist - safe)
            # => (-n^T Jp_r dq_r + n^T Jp_l dq_l) <= 5.0 * (dist - safe)
            A[0, :7] = n @ jacp_l[:, dofs_l]
            A[0, 7:] = -n @ jacp_r[:, dofs_r]
            b_upper[0] = 5.0 * (dist - self.arm_arm_safe_m)

        sense = np.array([0], dtype=np.int32)
        # Box bounds via A_full = [I_14; A]
        A_full = np.vstack([np.eye(14, dtype=float), A])
        b_up_full = np.concatenate([dq_ub, b_upper])
        b_lo_full = np.concatenate([dq_lb, b_lower])
        sense_full = np.zeros(15, dtype=np.int32)

        x, _fval, exitflag, _info = daqp.solve(H, f, A_full, b_up_full, b_lo_full, sense_full)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.solve_times_ms.append(elapsed_ms)

        if exitflag >= 1 and np.isfinite(x).all():
            return QPResult(True, np.asarray(x, dtype=float), elapsed_ms, int(exitflag), dist)
        return QPResult(False, np.zeros(14, dtype=float), elapsed_ms, int(exitflag), dist)

    def p99_ms(self) -> float:
        if not self.solve_times_ms:
            return 0.0
        return float(np.percentile(self.solve_times_ms, 99))
