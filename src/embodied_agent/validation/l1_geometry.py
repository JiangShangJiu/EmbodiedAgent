"""L1 geometric validation for compiled DSL v2 skills (no dynamics stepped)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from ..config import GlobalLimits, SceneConfig
from ..environment.dual_panda import DualPandaEnv, Pose
from ..planning.motion.closed_chain_ik import solve_closed_chain_ik
from ..planning.motion.dual_arm_ik import (
    FINGERTIP_OFFSET_Z,
    arm_collision_free,
    arm_q_from_data,
    clone_data,
    hand_pose_from_grasp_pose,
    solve_arm_ik,
)
from ..planning.motion.dual_arm_motion import (
    plan_dual_arm_carry_trajectory,
    plan_dual_arm_motion,
    plan_single_arm_rrt,
)
from ..skills.schema import SkillSpec
from ..world_model.predicates import WorldModel, relative_pose


@dataclass
class L1Result:
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    min_arm_distance_m: float = 0.0
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def _grasp_quat(arm: str, axis: str = "x") -> np.ndarray:
    if axis == "x":
        return (
            np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
            if arm == "left"
            else np.array([0.0, -np.sqrt(0.5), np.sqrt(0.5), 0.0])
        )
    return np.array([0.0, 1.0, 0.0, 0.0]) if arm == "left" else np.array([0.0, 0.0, 1.0, 0.0])


def validate_l1_geometry(
    skill: SkillSpec,
    env: DualPandaEnv,
    wm: WorldModel,
    limits: GlobalLimits,
    scene: SceneConfig | None = None,
    *,
    target_object: str | None = None,
    start_pose: Pose | None = None,
    goal_pose: Pose | None = None,
    seed: int = 0,
) -> L1Result:
    """Verify IK, closed-chain feasibility, arm-arm distance, and swept collisions on cloned data."""
    d_scratch = clone_data(env.model, env.data)
    checks: dict[str, bool] = {}

    if target_object is None:
        target_object = "tray" if skill.arms.mode == "both" else "box"
    if target_object not in wm.objects:
        return L1Result(False, checks, reason=f"unknown_object:{target_object}")

    obj = wm.objects[target_object]
    if start_pose is not None:
        jid = env.object_joint_ids[target_object]
        adr = env.model.jnt_qposadr[jid]
        d_scratch.qpos[adr : adr + 3] = start_pose.position
        d_scratch.qpos[adr + 3 : adr + 7] = start_pose.quaternion
        mujoco.mj_forward(env.model, d_scratch)
    else:
        pos = d_scratch.xpos[env.body_ids[target_object]].copy()
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, d_scratch.xmat[env.body_ids[target_object]])
        start_pose = Pose(pos, quat)

    if goal_pose is None:
        if scene is not None:
            cx = 0.5 * (scene.target_region.x_min + scene.target_region.x_max)
            cy = 0.5 * (scene.target_region.y_min + scene.target_region.y_max)
            goal_pose = Pose(np.array([cx, cy, start_pose.position[2]]), np.array([1.0, 0.0, 0.0, 0.0]))
        else:
            goal_pose = Pose(start_pose.position + np.array([0.0, 0.12, 0.0]), start_pose.quaternion)

    min_sep_req = float(limits.arm_arm_distance.get("red_m", 0.03))

    if skill.arms.mode in ("left", "right"):
        arm = skill.arms.mode
        q_g = _grasp_quat(arm, axis="y")
        h_tgt = hand_pose_from_grasp_pose(start_pose.position, q_g)
        q_0 = arm_q_from_data(env.model, d_scratch, arm)
        ik_start = solve_arm_ik(
            env.model,
            d_scratch,
            arm,
            h_tgt.position,
            h_tgt.quaternion,
            seed=seed,
            ignored_bodies=(target_object,),
        )
        checks["ik_single"] = ik_start.success
        if not ik_start.success:
            return L1Result(False, checks, reason=f"ik_failed:{ik_start.reason}")
        traj = plan_single_arm_rrt(
            env.model,
            d_scratch,
            arm,
            q_0,
            ik_start.q,
            seed=seed,
            ignored_bodies=(target_object,),
        )
        checks["path_collision"] = traj is not None
        if traj is None:
            return L1Result(False, checks, reason="rrt_failed")
        return L1Result(True, checks, min_arm_distance_m=0.20, details={"object": target_object})

    # Dual-arm geometry validation
    if target_object == "tray":
        hx = (obj.size[0] + 0.02) if obj.kind == "tray" else (obj.handle_spacing_m or 0.30) / 2.0
        z_off = 0.027
    else:
        hx = obj.size[0]
        z_off = 0.0
    hq_l = _grasp_quat("left", axis="x")
    hq_r = _grasp_quat("right", axis="x")
    off_l = np.array([-hx, 0.0, z_off])
    off_r = np.array([+hx, 0.0, z_off])
    hl = hand_pose_from_grasp_pose(start_pose.position + off_l, hq_l)
    hr = hand_pose_from_grasp_pose(start_pose.position + off_r, hq_r)
    rel = relative_pose(hl, hr)

    cc = solve_closed_chain_ik(
        env.model,
        d_scratch,
        hl,
        hr,
        rel_pose=rel,
        seed=seed,
        min_arm_dist_m=min_sep_req,
        ignored_bodies=(target_object,),
    )
    checks["ik_both"] = cc.success
    checks["closed_chain_ik"] = cc.success
    checks["arm_arm_collision"] = cc.min_arm_distance_m >= min_sep_req
    if not cc.success:
        return L1Result(
            False,
            checks,
            min_arm_distance_m=cc.min_arm_distance_m,
            reason=f"closed_chain_ik_failed:{cc.reason}",
        )

    # Check pre-grasp approach motion
    hl_pre = Pose(hl.position + np.array([0.0, 0.0, 0.06]), hl.quaternion)
    hr_pre = Pose(hr.position + np.array([0.0, 0.0, 0.06]), hr.quaternion)
    cc_pre = solve_closed_chain_ik(
        env.model,
        d_scratch,
        hl_pre,
        hr_pre,
        seed=seed + 3,
        min_arm_dist_m=min_sep_req,
    )
    if not cc_pre.success:
        checks["path_collision"] = False
        return L1Result(False, checks, reason=f"pregrasp_ik_failed:{cc_pre.reason}")

    q_l0 = arm_q_from_data(env.model, d_scratch, "left")
    q_r0 = arm_q_from_data(env.model, d_scratch, "right")
    app = plan_dual_arm_motion(
        env.model, d_scratch, q_l0, q_r0, cc_pre.q_left, cc_pre.q_right, seed=seed
    )
    checks["path_collision"] = app.success
    if not app.success:
        return L1Result(False, checks, reason=f"approach_motion_failed:{app.reason}")

    # Check carry / handover trajectory
    has_carry = any(c.primitive in ("BimanualMove", "CompliantMove") for c in skill.execution)
    if has_carry:
        carry = plan_dual_arm_carry_trajectory(
            env.model,
            d_scratch,
            target_object,
            start_pose,
            goal_pose,
            off_l + np.array([0.0, 0.0, FINGERTIP_OFFSET_Z]),
            off_r + np.array([0.0, 0.0, FINGERTIP_OFFSET_Z]),
            hq_l,
            hq_r,
            seed=seed,
        )
        checks["swept_object_collision"] = carry.success
        if not carry.success:
            return L1Result(False, checks, min_arm_distance_m=cc.min_arm_distance_m, reason=carry.reason)
    else:
        checks["swept_object_collision"] = True

    return L1Result(
        True,
        checks,
        min_arm_distance_m=cc.min_arm_distance_m,
        details={"object": target_object, "rel_pos_err_m": cc.rel_pos_error_m},
    )
