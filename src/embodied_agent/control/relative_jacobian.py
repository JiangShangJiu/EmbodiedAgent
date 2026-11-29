"""Relative Jacobian and SE(3) relative pose error for dual-arm coordination."""

from __future__ import annotations

import mujoco
import numpy as np

from ..environment.dual_panda import Pose
from ..world_model.predicates import _q_angle, _q_conj, _q_mul, _q_normalize, relative_pose


def skew(v: np.ndarray) -> np.ndarray:
    """3x3 skew-symmetric cross-product matrix [v]_x."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=float,
    )


def adjoint_matrix(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """6x6 SE(3) adjoint matrix mapping spatial twists ``[v; w]`` by transform ``(R, p)``."""
    out = np.zeros((6, 6), dtype=float)
    out[:3, :3] = R
    out[:3, 3:] = skew(p) @ R
    out[3:, 3:] = R
    return out


def relative_pose_jacobian(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    left_body: str = "left_hand",
    right_body: str = "right_hand",
) -> np.ndarray:
    """Compute the 6x14 relative Jacobian ``J_rel`` mapping ``[dq_L; dq_R]`` to
    the body-frame velocity ``[d/dt p_rel_L; R_L^T (w_R - w_L)]`` of ``right`` in ``left`` frame.
    """
    bid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, left_body)
    bid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, right_body)
    dofs_l = [
        int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"left_joint{i}")])
        for i in range(1, 8)
    ]
    dofs_r = [
        int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"right_joint{i}")])
        for i in range(1, 8)
    ]

    jacp_l = np.zeros((3, model.nv), dtype=float)
    jacr_l = np.zeros((3, model.nv), dtype=float)
    jacp_r = np.zeros((3, model.nv), dtype=float)
    jacr_r = np.zeros((3, model.nv), dtype=float)
    mujoco.mj_jacBody(model, data, jacp_l, jacr_l, bid_l)
    mujoco.mj_jacBody(model, data, jacp_r, jacr_r, bid_r)

    J_l = np.vstack([jacp_l[:, dofs_l], jacr_l[:, dofs_l]])  # 6x7 in world frame
    J_r = np.vstack([jacp_r[:, dofs_r], jacr_r[:, dofs_r]])  # 6x7 in world frame

    R_l = data.xmat[bid_l].reshape(3, 3)
    R_l_T = R_l.T
    r = data.xpos[bid_r] - data.xpos[bid_l]

    # T_left^-1 T_right velocity in left frame:
    # v_rel_L = R_L^T (v_R - v_L + [r]_x w_L)
    # w_rel_L = R_L^T (w_R - w_L)
    M_l = np.zeros((6, 6), dtype=float)
    M_l[:3, :3] = R_l_T
    M_l[:3, 3:] = -R_l_T @ skew(r)
    M_l[3:, 3:] = R_l_T

    M_r = np.zeros((6, 6), dtype=float)
    M_r[:3, :3] = R_l_T
    M_r[3:, 3:] = R_l_T

    return np.hstack([-M_l @ J_l, M_r @ J_r])


def relative_pose_error_left(
    left_pose: Pose,
    right_pose: Pose,
    rel_target: Pose,
) -> tuple[np.ndarray, float, float]:
    """Return 6D relative pose error ``(dp_L, dtheta_L)`` in ``left`` frame plus scalar norms."""
    cur_rel = relative_pose(left_pose, right_pose)
    dp = rel_target.position - cur_rel.position
    qc = _q_normalize(cur_rel.quaternion)
    qt = _q_normalize(rel_target.quaternion)
    if float(np.dot(qc, qt)) < 0.0:
        qt = -qt
    # Left-frame rotation correction expressed in left_hand frame:
    # cur_rel * q_delta_body = qt  -> delta expressed in left_rel, wait:
    # For angular velocity R_L^T (w_R - w_L) = R_rel * w_body, world-of-left error is q_err = qt * qc^-1.
    q_err = _q_mul(qt, _q_conj(qc))
    if q_err[0] < 0.0:
        q_err = -q_err
    ang = _q_angle(q_err)
    s = float(np.linalg.norm(q_err[1:]))
    rot = np.zeros(3) if s < 1e-9 else (q_err[1:] / s) * ang
    return np.concatenate([dp, rot]), float(np.linalg.norm(dp)), float(np.degrees(ang))
