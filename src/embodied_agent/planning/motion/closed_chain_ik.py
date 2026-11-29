"""Closed-chain dual-arm IK solver maintaining relative pose and separation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import mujoco
import numpy as np

from ...environment.dual_panda import Pose
from ...world_model.predicates import pose_error, relative_pose
from .dual_arm_ik import (
    arm_collision_free,
    clone_data,
    set_arm_q,
    solve_arm_ik,
)


@dataclass(frozen=True)
class ClosedChainIKResult:
    success: bool
    q_left: np.ndarray
    q_right: np.ndarray
    rel_pos_error_m: float
    rel_ori_error_deg: float
    min_arm_distance_m: float
    reason: str = ""


def solve_closed_chain_ik(
    model: mujoco.MjModel,
    data_src: mujoco.MjData,
    left_hand_pose: Pose,
    right_hand_pose: Pose,
    *,
    rel_pose: Pose | None = None,
    q_left_init: np.ndarray | None = None,
    q_right_init: np.ndarray | None = None,
    seed: int = 0,
    max_restarts: int = 12,
    tol_m: float = 0.005,
    tol_deg: float = 5.0,
    min_arm_dist_m: float = 0.03,
    ignored_bodies: Iterable[str] = (),
) -> ClosedChainIKResult:
    """Solve paired `(q_left, q_right)` satisfying closed-chain relative pose & separation."""
    d = clone_data(model, data_src)
    target_rel = rel_pose or relative_pose(left_hand_pose, right_hand_pose)
    ignored = list(ignored_bodies)

    last_reason = "closed_chain_infeasible"
    best_left = np.zeros(7)
    best_right = np.zeros(7)

    for attempt in range(max(1, max_restarts)):
        res_l = solve_arm_ik(
            model,
            d,
            "left",
            left_hand_pose.position,
            left_hand_pose.quaternion,
            q_init=q_left_init,
            seed=seed + attempt * 17,
            max_restarts=4,
            tol_m=min(0.0015, tol_m * 0.3),
            tol_deg=min(1.5, tol_deg * 0.45),
            check_collision=True,
            ignored_bodies=ignored,
            min_arm_arm_dist_m=0.0,
        )
        if not res_l.success:
            last_reason = f"left:{res_l.reason}"
            continue

        d_pair = clone_data(model, d)
        set_arm_q(model, d_pair, "left", res_l.q)
        mujoco.mj_forward(model, d_pair)

        res_r = solve_arm_ik(
            model,
            d_pair,
            "right",
            right_hand_pose.position,
            right_hand_pose.quaternion,
            q_init=q_right_init,
            seed=seed + attempt * 31 + 7,
            max_restarts=4,
            tol_m=min(0.0015, tol_m * 0.3),
            tol_deg=min(1.5, tol_deg * 0.45),
            check_collision=True,
            ignored_bodies=ignored,
            min_arm_arm_dist_m=min_arm_dist_m,
        )
        best_left, best_right = res_l.q, res_r.q
        if not res_r.success:
            last_reason = f"right:{res_r.reason}"
            continue

        set_arm_q(model, d_pair, "right", res_r.q)
        mujoco.mj_forward(model, d_pair)
        ok_l, reason_l = arm_collision_free(
            model, d_pair, "left", ignored_bodies=ignored, min_arm_arm_dist_m=min_arm_dist_m
        )
        ok_r, reason_r = arm_collision_free(
            model, d_pair, "right", ignored_bodies=ignored, min_arm_arm_dist_m=min_arm_dist_m
        )
        if not (ok_l and ok_r):
            last_reason = reason_l or reason_r
            continue

        l_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_hand")
        r_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_hand")
        lq = np.empty(4)
        rq = np.empty(4)
        mujoco.mju_mat2Quat(lq, d_pair.xmat[l_bid])
        mujoco.mju_mat2Quat(rq, d_pair.xmat[r_bid])
        actual_rel = relative_pose(
            Pose(d_pair.xpos[l_bid].copy(), lq),
            Pose(d_pair.xpos[r_bid].copy(), rq),
        )
        rel_dp, rel_da = pose_error(actual_rel, target_rel.position, target_rel.quaternion)
        rel_deg = float(np.degrees(rel_da))
        if rel_dp <= tol_m and rel_deg <= tol_deg:
            dist = float(np.linalg.norm(d_pair.xpos[l_bid] - d_pair.xpos[r_bid]))
            return ClosedChainIKResult(
                success=True,
                q_left=res_l.q.copy(),
                q_right=res_r.q.copy(),
                rel_pos_error_m=rel_dp,
                rel_ori_error_deg=rel_deg,
                min_arm_distance_m=dist,
                reason="",
            )
        last_reason = f"rel_err:{rel_dp:.4f}m,{rel_deg:.2f}deg"

    return ClosedChainIKResult(
        success=False,
        q_left=best_left,
        q_right=best_right,
        rel_pos_error_m=float("inf"),
        rel_ori_error_deg=float("inf"),
        min_arm_distance_m=0.0,
        reason=last_reason,
    )
