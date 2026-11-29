"""MuJoCo Jacobian-based multi-start inverse kinematics for 7-DOF Panda arms.

All IK and collision checks run on a dedicated scratch ``MjData`` instance
so the live simulation state is never modified during planning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import mujoco
import numpy as np
from scipy.optimize import least_squares

from ...environment.dual_panda import Pose
from ...world_model.predicates import _q_angle, _q_conj, _q_mul, _q_normalize, _q_rotate

FINGERTIP_OFFSET_Z = 0.103
HOME_Q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=float)


@dataclass(frozen=True)
class IKResult:
    success: bool
    q: np.ndarray
    pos_error_m: float
    ori_error_deg: float
    collision_free: bool
    reason: str = ""


def arm_joint_ids(model: mujoco.MjModel, arm: str) -> list[int]:
    return [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{arm}_joint{i}")
        for i in range(1, 8)
    ]


def arm_q_from_data(model: mujoco.MjModel, data: mujoco.MjData, arm: str) -> np.ndarray:
    return np.array(
        [data.qpos[model.jnt_qposadr[jid]] for jid in arm_joint_ids(model, arm)],
        dtype=float,
    )


def set_arm_q(model: mujoco.MjModel, data: mujoco.MjData, arm: str, q: np.ndarray) -> None:
    for jid, val in zip(arm_joint_ids(model, arm), q):
        data.qpos[model.jnt_qposadr[jid]] = float(val)


def arm_limits(model: mujoco.MjModel, arm: str, margin_rad: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = [], []
    for jid in arm_joint_ids(model, arm):
        jlo, jhi = model.jnt_range[jid]
        lo.append(float(jlo) + margin_rad)
        hi.append(float(jhi) - margin_rad)
    return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)


def hand_pose_from_grasp_pose(
    grasp_pos: np.ndarray,
    grasp_quat: np.ndarray,
    *,
    pad_offset_z: float = FINGERTIP_OFFSET_Z,
) -> Pose:
    """Convert desired fingertip-center pose (where +Z points into object/down) to hand body pose."""
    q = _q_normalize(np.asarray(grasp_quat, dtype=float))
    # In hand local frame, fingertip pad center is at (0, 0, +pad_offset_z).
    offset_world = _q_rotate(q, np.array([0.0, 0.0, pad_offset_z]))
    return Pose(np.asarray(grasp_pos, dtype=float) - offset_world, q)


def clone_data(model: mujoco.MjModel, data_src: mujoco.MjData) -> mujoco.MjData:
    d = mujoco.MjData(model)
    d.qpos[:] = data_src.qpos
    d.qvel[:] = data_src.qvel
    d.ctrl[:] = data_src.ctrl
    mujoco.mj_forward(model, d)
    return d


def arm_collision_free(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm: str,
    *,
    ignored_bodies: Iterable[str] = (),
    min_arm_arm_dist_m: float = 0.03,
) -> tuple[bool, str]:
    """Check whether ``arm`` is free of self, table, and arm-arm collisions."""
    ignored = set(ignored_bodies)
    prefix = f"{arm}_"
    other_prefix = "right_" if arm == "left" else "left_"

    for i in range(data.ncon):
        c = data.contact[i]
        if c.dist > 0.001:
            continue
        b1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom1]) or ""
        b2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom2]) or ""
        if b1 in ignored or b2 in ignored:
            continue
        involves_arm = b1.startswith(prefix) or b2.startswith(prefix)
        if not involves_arm:
            continue
        if b1.startswith(other_prefix) or b2.startswith(other_prefix):
            return False, f"arm_arm_collision:{b1}-{b2}"
        if "table" in (b1, b2) or "floor" in (b1, b2):
            return False, f"env_collision:{b1}-{b2}"
        # Both on same arm (if not excluded by model)
        if b1.startswith(prefix) and b2.startswith(prefix):
            return False, f"self_collision:{b1}-{b2}"
        # Any non-ignored object collision during free motion
        if c.dist < -0.002:
            return False, f"object_penetration:{b1}-{b2}"

    # Check arm-arm minimum separation on collision geoms.
    if min_arm_arm_dist_m > 0.0:
        g_left = [
            gid
            for gid in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid]) or "").startswith("left_")
            and (model.geom_contype[gid] != 0 or model.geom_conaffinity[gid] != 0)
        ]
        g_right = [
            gid
            for gid in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid]) or "").startswith("right_")
            and (model.geom_contype[gid] != 0 or model.geom_conaffinity[gid] != 0)
        ]
        nat_bit = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        prev_flags = int(model.opt.disableflags)
        model.opt.disableflags = prev_flags | nat_bit
        try:
            for g1 in g_left:
                p1 = data.geom_xpos[g1]
                r1 = model.geom_rbound[g1]
                for g2 in g_right:
                    if float(np.linalg.norm(p1 - data.geom_xpos[g2])) - r1 - model.geom_rbound[g2] >= min_arm_arm_dist_m:
                        continue
                    d = mujoco.mj_geomDistance(model, data, g1, g2, min_arm_arm_dist_m + 0.02, None)
                    if d < min_arm_arm_dist_m:
                        return False, f"arm_arm_distance:{d:.4f}<{min_arm_arm_dist_m}"
        finally:
            model.opt.disableflags = prev_flags
    return True, ""


def _pose_err_6d(
    cur_pos: np.ndarray,
    cur_quat: np.ndarray,
    tgt_pos: np.ndarray,
    tgt_quat: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    dp = tgt_pos - cur_pos
    # Ensure shortest quaternion path
    qc = _q_normalize(cur_quat)
    qt = _q_normalize(tgt_quat)
    if float(np.dot(qc, qt)) < 0.0:
        qt = -qt
    # Error rotation R_err = R_target * R_cur^T => q_err = qt * qc^-1
    q_err = _q_mul(qt, _q_conj(qc))
    if q_err[0] < 0.0:
        q_err = -q_err
    angle = _q_angle(q_err)
    sin_half = np.linalg.norm(q_err[1:])
    if sin_half < 1e-9:
        rot_err = np.zeros(3)
    else:
        axis = q_err[1:] / sin_half
        rot_err = axis * angle
    err6 = np.concatenate([dp, rot_err])
    return err6, float(np.linalg.norm(dp)), float(np.degrees(angle))


def solve_arm_ik(
    model: mujoco.MjModel,
    data_src: mujoco.MjData,
    arm: str,
    target_hand_pos: np.ndarray,
    target_hand_quat: np.ndarray,
    *,
    q_init: np.ndarray | None = None,
    seed: int = 0,
    max_restarts: int = 8,
    max_iters: int = 80,
    tol_m: float = 0.003,
    tol_deg: float = 2.0,
    joint_margin_rad: float = 0.12,
    check_collision: bool = True,
    ignored_bodies: Iterable[str] = (),
    min_arm_arm_dist_m: float = 0.03,
) -> IKResult:
    """Solve collision-free 7-DOF IK for ``arm`` on a scratch ``MjData`` copy."""
    if arm not in ("left", "right"):
        raise ValueError(arm)
    d = clone_data(model, data_src)
    hand_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{arm}_hand")
    dofs = [model.jnt_dofadr[jid] for jid in arm_joint_ids(model, arm)]
    lo, hi = arm_limits(model, arm, margin_rad=joint_margin_rad)
    tgt_pos = np.asarray(target_hand_pos, dtype=float)
    tgt_quat = _q_normalize(np.asarray(target_hand_quat, dtype=float))
    # Quick kinematic sphere check from shoulder (link1/link0 + 0.333m) to avoid wasted restarts.
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{arm}_link0")
    if base_bid >= 0:
        shoulder = d.xpos[base_bid] + np.array([0.0, 0.0, 0.333])
        if float(np.linalg.norm(tgt_pos - shoulder)) > 0.92:
            return IKResult(False, arm_q_from_data(model, d, arm), float("inf"), float("inf"), False, "out_of_reach")

    rng = np.random.default_rng(seed)
    base_q = np.clip(
        np.asarray(q_init if q_init is not None else arm_q_from_data(model, d, arm), dtype=float),
        lo,
        hi,
    )
    q7_samples = np.linspace(lo[6] + 0.1, hi[6] - 0.1, max(1, max_restarts))

    jacp = np.zeros((3, model.nv), dtype=float)
    jacr = np.zeros((3, model.nv), dtype=float)
    cur_quat = np.zeros(4, dtype=float)

    best_q = base_q.copy()
    best_pos_err = float("inf")
    best_ori_err = float("inf")
    last_reason = "no_ik"

    pos_w = 10.0
    ori_w = 2.0

    def _residual(q_vec: np.ndarray) -> np.ndarray:
        set_arm_q(model, d, arm, q_vec)
        mujoco.mj_kinematics(model, d)
        cp = d.xpos[hand_bid]
        mujoco.mju_mat2Quat(cur_quat, d.xmat[hand_bid])
        e6, _, _ = _pose_err_6d(cp, cur_quat, tgt_pos, tgt_quat)
        return np.concatenate([pos_w * e6[:3], ori_w * e6[3:]])

    for attempt in range(max(1, max_restarts)):
        if attempt == 0:
            if q_init is not None:
                q0 = base_q.copy()
            else:
                q0 = np.clip(np.array([0.0, -0.3, 0.0, -2.0, 0.0, 1.7, 0.785]), lo, hi)
        elif attempt == 1:
            if q_init is not None:
                q0 = np.clip(np.array([0.0, -0.3, 0.0, -2.0, 0.0, 1.7, 0.785]), lo, hi)
            else:
                q0 = base_q.copy()
        else:
            q0 = rng.uniform(lo + 0.1, hi - 0.1)
            q0[6] = q7_samples[attempt % len(q7_samples)]
            q0 = np.clip(q0, lo, hi)

        sol = least_squares(
            _residual,
            q0,
            jac="2-point",
            diff_step=1e-5,
            bounds=(lo, hi),
            max_nfev=max(240, max_iters * 3),
            xtol=1e-5,
            ftol=1e-7,
        )
        q = np.clip(sol.x, lo, hi)

        set_arm_q(model, d, arm, q)
        mujoco.mj_forward(model, d)
        cur_pos = d.xpos[hand_bid].copy()
        mujoco.mju_mat2Quat(cur_quat, d.xmat[hand_bid])
        _, pos_err, ori_err = _pose_err_6d(cur_pos, cur_quat, tgt_pos, tgt_quat)

        if pos_err + 0.01 * ori_err < best_pos_err + 0.01 * best_ori_err:
            best_q = q.copy()
            best_pos_err = pos_err
            best_ori_err = ori_err

        if pos_err <= tol_m and ori_err <= tol_deg:
            if not check_collision:
                return IKResult(True, q.copy(), pos_err, ori_err, True, "")
            cfree, reason = arm_collision_free(
                model,
                d,
                arm,
                ignored_bodies=ignored_bodies,
                min_arm_arm_dist_m=min_arm_arm_dist_m,
            )
            if cfree:
                return IKResult(True, q.copy(), pos_err, ori_err, True, "")
            last_reason = reason
        else:
            last_reason = f"no_ik:pos={pos_err:.4f},ori={ori_err:.2f}"

    return IKResult(False, best_q, best_pos_err, best_ori_err, False, last_reason)
