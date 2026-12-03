"""Whole-body and stance-conditioned dual-arm IK reusing existing Panda IK solvers.

Directly reuses ``solve_arm_ik``, ``solve_closed_chain_ik``, ``clone_data``,
``arm_limits``, ``set_arm_q``, and ``arm_q_from_data`` from
``planning/motion/dual_arm_ik.py`` and ``closed_chain_ik.py``, while adding:
- Base-pose conditioning on scratch ``MjData``;
- Mobile robot full-environment collision checking (shelves, pallets,
  conveyors, obstacles, mobile chassis, and arm-arm separation);
- True 17-DOF whole-body IK optimizing ``(base_x, base_y, base_yaw, q_left, q_right)``
  jointly with closed-chain relative-pose maintenance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import mujoco
import numpy as np
from scipy.optimize import least_squares

from ...environment.dual_panda import Pose
from ...environment.mobile_dual_panda import BasePose, MobileDualPandaEnv
from ...world_model.predicates import _q_normalize, pose_error, relative_pose
from ..motion.closed_chain_ik import ClosedChainIKResult, solve_closed_chain_ik
from ..motion.dual_arm_ik import (
    IKResult,
    _pose_err_6d,
    arm_limits,
    arm_q_from_data,
    clone_data,
    set_arm_q,
    solve_arm_ik,
)
from .base_planner import MobileObstacleMap


@dataclass(frozen=True)
class WholeBodyIKResult:
    success: bool
    base_pose: BasePose
    q_left: np.ndarray
    q_right: np.ndarray
    left_pos_err_m: float
    right_pos_err_m: float
    rel_pos_err_m: float
    rel_ori_err_deg: float
    reason: str = ""


def set_base_q(model: mujoco.MjModel, data: mujoco.MjData, bp: BasePose) -> None:
    for jname, val in (("base_x", bp.x), ("base_y", bp.y), ("base_yaw", bp.yaw)):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = float(val)


def mobile_collision_free(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    arms: Iterable[str] = ("left", "right"),
    ignored_bodies: Iterable[str] = (),
    min_arm_arm_dist_m: float = 0.035,
) -> tuple[bool, str]:
    """Check full MuJoCo collision for the mobile dual-arm platform (base + both arms)."""
    ignored = set(ignored_bodies)
    arm_prefixes = tuple(f"{a}_" for a in arms)

    for i in range(data.ncon):
        c = data.contact[i]
        if c.dist > -0.0005:
            continue
        b1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom1]) or ""
        b2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom2]) or ""
        if b1 in ignored or b2 in ignored:
            continue
        is_robot_1 = b1 == "mobile_base" or b1.startswith(("left_", "right_"))
        is_robot_2 = b2 == "mobile_base" or b2.startswith(("left_", "right_"))
        if not (is_robot_1 or is_robot_2):
            continue
        if b1 == "world" or b2 == "world":
            # Only fail if an arm link hits the floor
            other = b2 if b1 == "world" else b1
            if other.startswith(arm_prefixes):
                return False, f"floor_collision:{other}"
            continue
        if (b1.startswith("left_") and b2.startswith("right_")) or (
            b2.startswith("left_") and b1.startswith("right_")
        ):
            return False, f"arm_arm_collision:{b1}-{b2}"
        if b1.startswith(arm_prefixes) or b2.startswith(arm_prefixes):
            return False, f"arm_env_collision:{b1}-{b2}"
        if b1 == "mobile_base" or b2 == "mobile_base":
            return False, f"base_env_collision:{b1}-{b2}"

    if min_arm_arm_dist_m > 0.0 and len(tuple(arms)) == 2:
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


def solve_mobile_arm_ik(
    env: MobileDualPandaEnv,
    base_pose: BasePose,
    arm: str,
    target_hand_pose: Pose,
    *,
    q_init: np.ndarray | None = None,
    other_arm_q: np.ndarray | None = None,
    seed: int = 0,
    max_restarts: int = 6,
    tol_m: float = 0.004,
    tol_deg: float = 3.0,
    ignored_bodies: Iterable[str] = (),
    min_arm_arm_dist_m: float = 0.035,
    check_collision: bool = True,
) -> IKResult:
    """Solve single-arm collision-free 7-DOF IK at a given mobile base pose.

    Reuses ``solve_arm_ik`` directly on a base-positioned scratch ``MjData``.
    """
    d = clone_data(env.model, env.data)
    set_base_q(env.model, d, base_pose)
    if other_arm_q is not None:
        other = "right" if arm == "left" else "left"
        set_arm_q(env.model, d, other, other_arm_q)
    mujoco.mj_forward(env.model, d)

    q0 = q_init
    if q0 is None:
        q0 = np.asarray(
            env.config.left_home_pose if arm == "left" else env.config.right_home_pose,
            dtype=float,
        )

    res = solve_arm_ik(
        env.model,
        d,
        arm,
        target_hand_pose.position,
        target_hand_pose.quaternion,
        q_init=q0,
        seed=seed,
        max_restarts=max_restarts,
        tol_m=tol_m,
        tol_deg=tol_deg,
        check_collision=False,
        ignored_bodies=ignored_bodies,
        min_arm_arm_dist_m=0.0,
    )
    if not res.success:
        return res
    if not check_collision:
        return res

    set_arm_q(env.model, d, arm, res.q)
    mujoco.mj_forward(env.model, d)
    ok, reason = mobile_collision_free(
        env.model,
        d,
        arms=(arm,),
        ignored_bodies=ignored_bodies,
        min_arm_arm_dist_m=min_arm_arm_dist_m,
    )
    if ok:
        return res
    return IKResult(False, res.q, res.pos_error_m, res.ori_error_deg, False, reason)


def solve_mobile_closed_chain_ik(
    env: MobileDualPandaEnv,
    base_pose: BasePose,
    left_hand_pose: Pose,
    right_hand_pose: Pose,
    *,
    rel_pose: Pose | None = None,
    q_left_init: np.ndarray | None = None,
    q_right_init: np.ndarray | None = None,
    seed: int = 0,
    max_restarts: int = 8,
    tol_m: float = 0.005,
    tol_deg: float = 4.0,
    min_arm_dist_m: float = 0.035,
    ignored_bodies: Iterable[str] = (),
) -> ClosedChainIKResult:
    """Solve closed-chain dual-arm IK at a given mobile base pose, reusing ``solve_closed_chain_ik``."""
    d = clone_data(env.model, env.data)
    set_base_q(env.model, d, base_pose)
    if q_left_init is not None:
        set_arm_q(env.model, d, "left", q_left_init)
    else:
        set_arm_q(env.model, d, "left", np.asarray(env.config.left_home_pose, dtype=float))
    if q_right_init is not None:
        set_arm_q(env.model, d, "right", q_right_init)
    else:
        set_arm_q(env.model, d, "right", np.asarray(env.config.right_home_pose, dtype=float))
    mujoco.mj_forward(env.model, d)

    ql_res = solve_mobile_arm_ik(
        env,
        base_pose,
        "left",
        left_hand_pose,
        q_init=q_left_init,
        other_arm_q=q_right_init,
        seed=seed,
        max_restarts=max(4, max_restarts // 2),
        tol_m=min(0.0025, tol_m * 0.5),
        tol_deg=min(2.0, tol_deg * 0.5),
        ignored_bodies=ignored_bodies,
        min_arm_arm_dist_m=0.0,
        check_collision=True,
    )
    if not ql_res.success:
        # Delegate fallback to existing solve_closed_chain_ik for extra randomized restarts
        cc = solve_closed_chain_ik(
            env.model,
            d,
            left_hand_pose,
            right_hand_pose,
            rel_pose=rel_pose,
            q_left_init=q_left_init,
            q_right_init=q_right_init,
            seed=seed + 13,
            max_restarts=max_restarts,
            tol_m=tol_m,
            tol_deg=tol_deg,
            min_arm_dist_m=min_arm_dist_m,
            ignored_bodies=ignored_bodies,
        )
        return cc

    qr_res = solve_mobile_arm_ik(
        env,
        base_pose,
        "right",
        right_hand_pose,
        q_init=q_right_init,
        other_arm_q=ql_res.q,
        seed=seed + 19,
        max_restarts=max(4, max_restarts // 2),
        tol_m=min(0.0025, tol_m * 0.5),
        tol_deg=min(2.0, tol_deg * 0.5),
        ignored_bodies=ignored_bodies,
        min_arm_arm_dist_m=min_arm_dist_m,
        check_collision=True,
    )
    if not qr_res.success:
        return ClosedChainIKResult(False, ql_res.q, qr_res.q, float("inf"), float("inf"), 0.0, f"right:{qr_res.reason}")

    set_arm_q(env.model, d, "left", ql_res.q)
    set_arm_q(env.model, d, "right", qr_res.q)
    mujoco.mj_forward(env.model, d)
    ok, reason = mobile_collision_free(
        env.model, d, arms=("left", "right"), ignored_bodies=ignored_bodies, min_arm_arm_dist_m=min_arm_dist_m
    )
    if not ok:
        return ClosedChainIKResult(False, ql_res.q, qr_res.q, float("inf"), float("inf"), 0.0, reason)

    target_rel = rel_pose or relative_pose(left_hand_pose, right_hand_pose)
    l_bid = env.body_ids["left_hand"]
    r_bid = env.body_ids["right_hand"]
    lq = np.empty(4)
    rq = np.empty(4)
    mujoco.mju_mat2Quat(lq, d.xmat[l_bid])
    mujoco.mju_mat2Quat(rq, d.xmat[r_bid])
    actual_rel = relative_pose(Pose(d.xpos[l_bid].copy(), lq), Pose(d.xpos[r_bid].copy(), rq))
    rel_dp, rel_da = pose_error(actual_rel, target_rel.position, target_rel.quaternion)
    rel_deg = float(np.degrees(rel_da))
    dist = float(np.linalg.norm(d.xpos[l_bid] - d.xpos[r_bid]))
    if rel_dp <= tol_m and rel_deg <= tol_deg:
        return ClosedChainIKResult(True, ql_res.q.copy(), qr_res.q.copy(), rel_dp, rel_deg, dist, "")
    return ClosedChainIKResult(False, ql_res.q, qr_res.q, rel_dp, rel_deg, dist, f"rel_err:{rel_dp:.4f}m,{rel_deg:.2f}deg")


def solve_whole_body_ik(
    env: MobileDualPandaEnv,
    left_hand_pose: Pose,
    right_hand_pose: Pose,
    obs_map: MobileObstacleMap,
    *,
    base_init: BasePose | None = None,
    base_search_box: tuple[float, float, float] = (0.35, 0.35, 0.45),
    rel_pose: Pose | None = None,
    q_left_init: np.ndarray | None = None,
    q_right_init: np.ndarray | None = None,
    tol_m: float = 0.005,
    tol_deg: float = 4.0,
    ignored_bodies: Iterable[str] = (),
) -> WholeBodyIKResult:
    """True 17-DOF whole-body IK solving ``[base_x, base_y, base_yaw, q_left(7), q_right(7)]`` jointly.

    Simultaneously optimizes base SE(2) stance and both 7-DOF arms under closed-chain
    relative-pose consistency, joint limits, and full obstacle/arm-arm collision checks.
    """
    d = clone_data(env.model, env.data)
    bp0 = base_init or env.base_pose()
    ql0 = np.asarray(env.config.left_home_pose if q_left_init is None else q_left_init, dtype=float)
    qr0 = np.asarray(env.config.right_home_pose if q_right_init is None else q_right_init, dtype=float)
    lo_l, hi_l = arm_limits(env.model, "left", margin_rad=0.10)
    lo_r, hi_r = arm_limits(env.model, "right", margin_rad=0.10)

    bx_r, by_r, byaw_r = base_search_box
    xmin, xmax, ymin, ymax = env.config.base_bounds_xy
    lo_b = np.array([max(xmin, bp0.x - bx_r), max(ymin, bp0.y - by_r), bp0.yaw - byaw_r], dtype=float)
    hi_b = np.array([min(xmax, bp0.x + bx_r), min(ymax, bp0.y + by_r), bp0.yaw + byaw_r], dtype=float)

    lo = np.concatenate([lo_b, lo_l, lo_r])
    hi = np.concatenate([hi_b, hi_l, hi_r])
    x0 = np.clip(np.concatenate([[bp0.x, bp0.y, bp0.yaw], ql0, qr0]), lo, hi)

    l_bid = env.body_ids["left_hand"]
    r_bid = env.body_ids["right_hand"]
    tgt_rel = rel_pose or relative_pose(left_hand_pose, right_hand_pose)
    lq_cur = np.empty(4)
    rq_cur = np.empty(4)

    def _residual(x: np.ndarray) -> np.ndarray:
        set_base_q(env.model, d, BasePose(float(x[0]), float(x[1]), float(x[2])))
        set_arm_q(env.model, d, "left", x[3:10])
        set_arm_q(env.model, d, "right", x[10:17])
        mujoco.mj_kinematics(env.model, d)
        mujoco.mju_mat2Quat(lq_cur, d.xmat[l_bid])
        mujoco.mju_mat2Quat(rq_cur, d.xmat[r_bid])
        el6, _, _ = _pose_err_6d(d.xpos[l_bid], lq_cur, left_hand_pose.position, left_hand_pose.quaternion)
        er6, _, _ = _pose_err_6d(d.xpos[r_bid], rq_cur, right_hand_pose.position, right_hand_pose.quaternion)
        # Mild posture regularization + base proximity regularization
        reg_q = 0.08 * np.concatenate([x[3:10] - ql0, x[10:17] - qr0])
        reg_b = 0.15 * (x[:3] - np.array([bp0.x, bp0.y, bp0.yaw]))
        return np.concatenate([12.0 * el6[:3], 2.5 * el6[3:], 12.0 * er6[:3], 2.5 * er6[3:], reg_q, reg_b])

    sol = least_squares(_residual, x0, bounds=(lo, hi), jac="2-point", diff_step=1e-5, max_nfev=260, xtol=1e-5, ftol=1e-7)
    x = np.clip(sol.x, lo, hi)
    bp_sol = BasePose(float(x[0]), float(x[1]), float(x[2]))
    ql_sol = x[3:10].copy()
    qr_sol = x[10:17].copy()

    set_base_q(env.model, d, bp_sol)
    set_arm_q(env.model, d, "left", ql_sol)
    set_arm_q(env.model, d, "right", qr_sol)
    mujoco.mj_forward(env.model, d)

    mujoco.mju_mat2Quat(lq_cur, d.xmat[l_bid])
    mujoco.mju_mat2Quat(rq_cur, d.xmat[r_bid])
    _, l_dp, l_da = _pose_err_6d(d.xpos[l_bid], lq_cur, left_hand_pose.position, left_hand_pose.quaternion)
    _, r_dp, r_da = _pose_err_6d(d.xpos[r_bid], rq_cur, right_hand_pose.position, right_hand_pose.quaternion)
    act_rel = relative_pose(Pose(d.xpos[l_bid].copy(), lq_cur), Pose(d.xpos[r_bid].copy(), rq_cur))
    rel_dp, rel_da = pose_error(act_rel, tgt_rel.position, tgt_rel.quaternion)
    rel_deg = float(np.degrees(rel_da))

    if max(l_dp, r_dp) > tol_m or max(l_da, r_da) > tol_deg or rel_dp > tol_m * 1.5:
        return WholeBodyIKResult(False, bp_sol, ql_sol, qr_sol, l_dp, r_dp, rel_dp, rel_deg, "wb_ik_tolerance")

    ok_b, b_reason = obs_map.pose_collision_free(bp_sol)
    if not ok_b:
        return WholeBodyIKResult(False, bp_sol, ql_sol, qr_sol, l_dp, r_dp, rel_dp, rel_deg, b_reason)
    ok_c, c_reason = mobile_collision_free(env.model, d, arms=("left", "right"), ignored_bodies=ignored_bodies)
    if not ok_c:
        return WholeBodyIKResult(False, bp_sol, ql_sol, qr_sol, l_dp, r_dp, rel_dp, rel_deg, c_reason)

    return WholeBodyIKResult(True, bp_sol, ql_sol, qr_sol, l_dp, r_dp, rel_dp, rel_deg, "")
