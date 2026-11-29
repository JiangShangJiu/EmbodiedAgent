"""Grasp matrix, nullspace internal force, load sharing, and contact-force estimation."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from ..environment.dual_panda import DualPandaEnv
from .relative_jacobian import skew


@dataclass(frozen=True)
class InternalForceEstimate:
    internal_force_n: float
    left_force_world_n: np.ndarray
    right_force_world_n: np.ndarray
    load_share_left: float
    load_share_right: float
    left_contacts: int
    right_contacts: int


def grasp_matrix(r_left: np.ndarray, r_right: np.ndarray) -> np.ndarray:
    """6x12 grasp matrix mapping ``[f_L, tau_L, f_R, tau_R]`` to net object wrench."""
    W = np.zeros((6, 12), dtype=float)
    I3 = np.eye(3, dtype=float)
    W[:3, 0:3] = I3
    W[:3, 6:9] = I3
    W[3:, 0:3] = skew(r_left)
    W[3:, 3:6] = I3
    W[3:, 6:9] = skew(r_right)
    W[3:, 9:12] = I3
    return W


def force_grasp_matrix(r_left: np.ndarray, r_right: np.ndarray) -> np.ndarray:
    """6x6 pure-force grasp matrix mapping ``[f_L, f_R]`` to net object wrench."""
    W = np.zeros((6, 6), dtype=float)
    I3 = np.eye(3, dtype=float)
    W[:3, 0:3] = I3
    W[:3, 3:6] = I3
    W[3:, 0:3] = skew(r_left)
    W[3:, 3:6] = skew(r_right)
    return W


def internal_force_wrench(
    p_left: np.ndarray,
    p_right: np.ndarray,
    squeeze_force_n: float,
) -> np.ndarray:
    """Return a 12D wrench in the exact nullspace of ``grasp_matrix`` (``W h_int = 0``).

    Positive ``squeeze_force_n`` pushes the left contact toward the right contact
    and the right contact toward the left contact (inward squeeze).
    """
    diff = np.asarray(p_right, dtype=float) - np.asarray(p_left, dtype=float)
    norm = float(np.linalg.norm(diff))
    if norm < 1e-9:
        return np.zeros(12, dtype=float)
    u = diff / norm
    h_int = np.zeros(12, dtype=float)
    h_int[0:3] = squeeze_force_n * u
    h_int[6:9] = -squeeze_force_n * u
    return h_int


def distribute_object_wrench(
    w_obj: np.ndarray,
    p_obj: np.ndarray,
    p_left: np.ndarray,
    p_right: np.ndarray,
    *,
    alpha_left: float = 0.5,
    squeeze_force_n: float = 35.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Distribute desired object wrench ``w_obj`` across arms with load share + internal force.

    Returns ``(h_left_6d, h_right_6d)`` acting *on* the object such that
    ``W @ [h_left; h_right] == w_obj``.
    """
    if not (0.0 <= alpha_left <= 1.0):
        raise ValueError(f"alpha_left must be in [0, 1], got {alpha_left}")
    alpha_right = 1.0 - alpha_left
    r_left = np.asarray(p_left, dtype=float) - np.asarray(p_obj, dtype=float)
    r_right = np.asarray(p_right, dtype=float) - np.asarray(p_obj, dtype=float)
    W = grasp_matrix(r_left, r_right)

    # Weighted right pseudoinverse prioritizing force balance per load share:
    # M^-1 weights left/right according to alpha_left/alpha_right.
    w_l = max(alpha_left, 1e-3)
    w_r = max(alpha_right, 1e-3)
    M_inv = np.diag([w_l, w_l, w_l, 0.1 * w_l, 0.1 * w_l, 0.1 * w_l,
                     w_r, w_r, w_r, 0.1 * w_r, 0.1 * w_r, 0.1 * w_r])
    A = W @ M_inv @ W.T
    h_ext = M_inv @ W.T @ np.linalg.solve(A + 1e-9 * np.eye(6), np.asarray(w_obj, dtype=float))
    h_int = internal_force_wrench(p_left, p_right, squeeze_force_n)
    h_tot = h_ext + h_int
    return h_tot[:6], h_tot[6:]


def estimate_bimanual_internal_force(env: DualPandaEnv, object_name: str) -> InternalForceEstimate:
    """Estimate squeezing internal force & vertical load sharing from live MuJoCo contacts."""
    m, d = env.model, env.data
    left_fingers = {"left_left_finger", "left_right_finger", "left_hand"}
    right_fingers = {"right_left_finger", "right_right_finger", "right_hand"}

    f_l = np.zeros(3, dtype=float)
    f_r = np.zeros(3, dtype=float)
    n_l = 0
    n_r = 0
    force6 = np.zeros(6, dtype=float)

    for i in range(d.ncon):
        c = d.contact[i]
        b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or ""
        b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or ""
        if object_name not in (b1, b2):
            continue
        other = b2 if b1 == object_name else b1
        if other not in left_fingers and other not in right_fingers:
            continue
        mujoco.mj_contactForce(m, d, i, force6)
        R = c.frame.reshape(3, 3)
        # Contact force on geom2 in world frame; negate if object is geom1.
        fw_on_obj = R.T @ force6[:3]
        if b1 == object_name:
            fw_on_obj = -fw_on_obj
        if other in left_fingers:
            f_l += fw_on_obj
            n_l += 1
        else:
            f_r += fw_on_obj
            n_r += 1

    p_l = env.ee_pose("left").position
    p_r = env.ee_pose("right").position
    diff = p_r - p_l
    norm = float(np.linalg.norm(diff))
    u = diff / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])

    # Left pushes toward +u on object; right pushes toward -u on object.
    f_int = 0.5 * (float(np.dot(f_l, u)) - float(np.dot(f_r, u)))
    fz_l = max(float(f_l[2]), 0.0)
    fz_r = max(float(f_r[2]), 0.0)
    fz_tot = fz_l + fz_r
    if fz_tot > 1e-4:
        share_l = fz_l / fz_tot
        share_r = fz_r / fz_tot
    else:
        share_l = 0.5
        share_r = 0.5

    return InternalForceEstimate(
        internal_force_n=f_int,
        left_force_world_n=f_l,
        right_force_world_n=f_r,
        load_share_left=share_l,
        load_share_right=share_r,
        left_contacts=n_l,
        right_contacts=n_r,
    )
