"""Per-arm joint and Cartesian torque impedance controllers for MuJoCo Panda.

Control law uses MuJoCo's two-phase step:
``mj_step1`` -> read ``qfrc_bias``, ``qfrc_passive``, Jacobians -> compute torque -> ``mj_step2``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np

from ..world_model.predicates import _q_angle, _q_conj, _q_mul, _q_normalize

DEFAULT_TORQUE_LIMITS = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=float)
DEFAULT_HOME_Q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=float)


def _arm_dofs_and_actuators(model: mujoco.MjModel, arm: str) -> tuple[list[int], list[int], list[int]]:
    qpos_adr = []
    dof_adr = []
    act_ids = []
    for i in range(1, 8):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{arm}_joint{i}")
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{arm}_actuator{i}")
        qpos_adr.append(int(model.jnt_qposadr[jid]))
        dof_adr.append(int(model.jnt_dofadr[jid]))
        act_ids.append(int(aid))
    return qpos_adr, dof_adr, act_ids


@dataclass
class JointImpedanceController:
    arm: str
    kp: np.ndarray = None  # type: ignore[assignment]
    kd: np.ndarray = None  # type: ignore[assignment]
    torque_limits: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.kp is None:
            self.kp = np.array([400.0, 400.0, 400.0, 400.0, 150.0, 150.0, 80.0], dtype=float)
        else:
            self.kp = np.asarray(self.kp, dtype=float)
        if self.kd is None:
            self.kd = np.array([40.0, 40.0, 40.0, 40.0, 15.0, 15.0, 8.0], dtype=float)
        else:
            self.kd = np.asarray(self.kd, dtype=float)
        if self.torque_limits is None:
            self.torque_limits = DEFAULT_TORQUE_LIMITS.copy()
        else:
            self.torque_limits = np.asarray(self.torque_limits, dtype=float)

    def compute_torque(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        q_des: np.ndarray,
        dq_des: np.ndarray | None = None,
        *,
        tau_ff: np.ndarray | None = None,
    ) -> np.ndarray:
        qpos_adr, dof_adr, _ = _arm_dofs_and_actuators(model, self.arm)
        q = data.qpos[qpos_adr]
        dq = data.qvel[dof_adr]
        dq_tgt = np.zeros(7, dtype=float) if dq_des is None else np.asarray(dq_des, dtype=float)
        comp = data.qfrc_bias[dof_adr] - data.qfrc_passive[dof_adr]
        tau = comp + self.kp * (np.asarray(q_des, dtype=float) - q) + self.kd * (dq_tgt - dq)
        if tau_ff is not None:
            tau = tau + np.asarray(tau_ff, dtype=float)
        return np.clip(tau, -self.torque_limits, self.torque_limits)


@dataclass
class CartesianImpedanceController:
    arm: str
    kp_trans: np.ndarray = None  # type: ignore[assignment]
    kp_rot: np.ndarray = None  # type: ignore[assignment]
    kd_trans: np.ndarray = None  # type: ignore[assignment]
    kd_rot: np.ndarray = None  # type: ignore[assignment]
    kp_null: float = 12.0
    kd_null: float = 4.0
    torque_limits: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.kp_trans is None:
            self.kp_trans = np.array([800.0, 800.0, 400.0], dtype=float)
        else:
            self.kp_trans = np.asarray(self.kp_trans, dtype=float)
        if self.kp_rot is None:
            self.kp_rot = np.array([50.0, 50.0, 50.0], dtype=float)
        else:
            self.kp_rot = np.asarray(self.kp_rot, dtype=float)
        if self.kd_trans is None:
            self.kd_trans = 2.0 * np.sqrt(self.kp_trans) * 0.9
        else:
            self.kd_trans = np.asarray(self.kd_trans, dtype=float)
        if self.kd_rot is None:
            self.kd_rot = 2.0 * np.sqrt(self.kp_rot) * 0.9
        else:
            self.kd_rot = np.asarray(self.kd_rot, dtype=float)
        if self.torque_limits is None:
            self.torque_limits = DEFAULT_TORQUE_LIMITS.copy()
        else:
            self.torque_limits = np.asarray(self.torque_limits, dtype=float)

    def compute_torque(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        pos_des: np.ndarray,
        quat_des: np.ndarray,
        *,
        vel_des: np.ndarray | None = None,
        wrench_ff: np.ndarray | None = None,
        q_null: np.ndarray | None = None,
    ) -> np.ndarray:
        qpos_adr, dof_adr, _ = _arm_dofs_and_actuators(model, self.arm)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{self.arm}_hand")
        q = data.qpos[qpos_adr]
        dq = data.qvel[dof_adr]

        jacp = np.zeros((3, model.nv), dtype=float)
        jacr = np.zeros((3, model.nv), dtype=float)
        mujoco.mj_jacBody(model, data, jacp, jacr, bid)
        J = np.vstack([jacp[:, dof_adr], jacr[:, dof_adr]])  # 6x7

        cur_pos = data.xpos[bid]
        cur_quat = np.empty(4, dtype=float)
        mujoco.mju_mat2Quat(cur_quat, data.xmat[bid])
        cur_quat = _q_normalize(cur_quat)
        tgt_quat = _q_normalize(np.asarray(quat_des, dtype=float))
        if float(np.dot(cur_quat, tgt_quat)) < 0.0:
            tgt_quat = -tgt_quat

        dp = np.asarray(pos_des, dtype=float) - cur_pos
        q_err = _q_mul(tgt_quat, _q_conj(cur_quat))
        if q_err[0] < 0.0:
            q_err = -q_err
        angle = _q_angle(q_err)
        s = float(np.linalg.norm(q_err[1:]))
        rot_err = np.zeros(3) if s < 1e-9 else (q_err[1:] / s) * angle

        twist = J @ dq
        v_tgt = np.zeros(6, dtype=float) if vel_des is None else np.asarray(vel_des, dtype=float)
        f_trans = self.kp_trans * dp + self.kd_trans * (v_tgt[:3] - twist[:3])
        f_rot = self.kp_rot * rot_err + self.kd_rot * (v_tgt[3:] - twist[3:])
        wrench = np.concatenate([f_trans, f_rot])
        if wrench_ff is not None:
            wrench = wrench + np.asarray(wrench_ff, dtype=float)

        # Dynamically consistent-lite nullspace projection
        JJt = J @ J.T + 1e-4 * np.eye(6)
        J_pinv = J.T @ np.linalg.inv(JJt)
        N_T = np.eye(7) - (J_pinv @ J).T
        q_ref = DEFAULT_HOME_Q if q_null is None else np.asarray(q_null, dtype=float)
        tau_null = N_T @ (self.kp_null * (q_ref - q) - self.kd_null * dq)

        comp = data.qfrc_bias[dof_adr] - data.qfrc_passive[dof_adr]
        tau = comp + J.T @ wrench + tau_null
        return np.clip(tau, -self.torque_limits, self.torque_limits)


def control_step_two_phase(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    control_fn: Callable[[mujoco.MjModel, mujoco.MjData], np.ndarray],
) -> np.ndarray:
    """Run one MuJoCo step as ``mj_step1 -> control_fn -> mj_step2``."""
    mujoco.mj_step1(model, data)
    ctrl = np.asarray(control_fn(model, data), dtype=float)
    data.ctrl[:] = ctrl
    mujoco.mj_step2(model, data)
    return ctrl
