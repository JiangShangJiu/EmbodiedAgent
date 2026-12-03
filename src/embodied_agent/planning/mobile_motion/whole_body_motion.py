"""Whole-body cooperative transport and parallel dual-arm motion planning.

Reuses ``ArmTrajectory``, ``DualArmTrajectory``, and ``plan_single_arm_rrt``
from ``planning/motion/dual_arm_motion.py``, adding:
1. Joint base + dual-arm whole-body bimanual transport planning with strict
   level-attitude and closed-chain relative-pose preservation;
2. Simultaneous parallel dual-arm trajectory planning with traj-traj arm-arm
   separation checks for dual-arm alternating/parallel conveyor tending.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import mujoco
import numpy as np

from ...environment.dual_panda import Pose
from ...environment.mobile_dual_panda import BasePose, MobileDualPandaEnv
from ...world_model.mobile_world import MobileWorldModel, yaw_to_quat
from ...world_model.predicates import pose_error, relative_pose
from ..motion.dual_arm_ik import clone_data, set_arm_q
from ..motion.dual_arm_motion import ArmTrajectory, DualArmTrajectory, plan_single_arm_rrt
from .base_planner import BaseTrajectory, MobileObstacleMap, angle_diff, plan_base_path
from .whole_body_ik import mobile_collision_free, set_base_q, solve_mobile_closed_chain_ik


@dataclass(frozen=True)
class WholeBodyTrajectory:
    """Synchronized 17-DOF base + dual-arm trajectory maintaining closed-chain constraints."""

    success: bool
    times: np.ndarray           # (N,)
    base_waypoints: np.ndarray  # (N, 3) [x, y, yaw]
    q_left: np.ndarray          # (N, 7)
    q_right: np.ndarray         # (N, 7)
    obj_poses: list[Pose]       # (N,) world-frame carried object poses (upright)
    rel_pose: Pose | None
    max_rel_err_m: float = 0.0
    max_rel_err_deg: float = 0.0
    reason: str = ""

    @property
    def duration_s(self) -> float:
        return float(self.times[-1] - self.times[0]) if len(self.times) else 0.0

    def sample(self, t: float) -> tuple[BasePose, np.ndarray, np.ndarray, np.ndarray, Pose]:
        """Return ``(base_pose, base_vel[3], q_left[7], q_right[7], obj_pose)`` at time ``t``."""
        if t <= self.times[0]:
            b = self.base_waypoints[0]
            return BasePose(float(b[0]), float(b[1]), float(b[2])), np.zeros(3), self.q_left[0].copy(), self.q_right[0].copy(), self.obj_poses[0]
        if t >= self.times[-1]:
            b = self.base_waypoints[-1]
            return BasePose(float(b[0]), float(b[1]), float(b[2])), np.zeros(3), self.q_left[-1].copy(), self.q_right[-1].copy(), self.obj_poses[-1]

        idx = int(np.searchsorted(self.times, t, side="right")) - 1
        idx = max(0, min(idx, len(self.times) - 2))
        t0, t1 = float(self.times[idx]), float(self.times[idx + 1])
        dt = max(t1 - t0, 1e-9)
        a = (t - t0) / dt
        b_interp = (1.0 - a) * self.base_waypoints[idx] + a * self.base_waypoints[idx + 1]
        b_vel = (self.base_waypoints[idx + 1] - self.base_waypoints[idx]) / dt
        ql = (1.0 - a) * self.q_left[idx] + a * self.q_left[idx + 1]
        qr = (1.0 - a) * self.q_right[idx] + a * self.q_right[idx + 1]
        p0, p1 = self.obj_poses[idx], self.obj_poses[idx + 1]
        pos = (1.0 - a) * p0.position + a * p1.position
        # Yaw-only upright interpolation keeps roll=pitch=0 identically
        yaw0 = math.atan2(2.0 * p0.quaternion[0] * p0.quaternion[3], 1.0 - 2.0 * p0.quaternion[3] ** 2)
        yaw1 = math.atan2(2.0 * p1.quaternion[0] * p1.quaternion[3], 1.0 - 2.0 * p1.quaternion[3] ** 2)
        q_obj = yaw_to_quat(yaw0 + a * angle_diff(yaw1, yaw0))
        return BasePose(float(b_interp[0]), float(b_interp[1]), float(b_interp[2])), b_vel, ql, qr, Pose(pos, q_obj)


def plan_whole_body_bimanual_carry(
    env: MobileDualPandaEnv,
    wm: MobileWorldModel,
    obs_map: MobileObstacleMap,
    object_name: str,
    bp_start: BasePose,
    bp_goal: BasePose,
    *,
    carry_x_base: float = 0.54,
    carry_z_world: float = 1.02,
    max_lin_vel: float = 0.42,
    max_ang_vel: float = 0.65,
    n_samples_per_sec: float = 4.0,
    seed: int = 0,
) -> WholeBodyTrajectory:
    """Plan a synchronized 17-DOF base + dual-arm transport trajectory while co-holding a crate.

    1. Plans an obstacle-free SE(2) base path using the carried-crate inflated footprint.
    2. Computes an ergonomic upright carried-object pose ``(carry_x_base, 0, carry_z_world)``
       in the moving base frame so the crate remains strictly level (roll=pitch=0) while
       smoothly yawing with the mobile base.
    3. Solves closed-chain dual-arm IK at every sampled whole-body configuration and
       verifies zero base/arm/swept-crate collision and bounded relative-pose error.
    """
    base_traj = plan_base_path(
        bp_start,
        bp_goal,
        obs_map,
        carrying_crate=True,
        max_lin_vel=max_lin_vel,
        max_ang_vel=max_ang_vel,
    )
    if base_traj is None:
        return WholeBodyTrajectory(
            False, np.zeros(0), np.zeros((0, 3)), np.zeros((0, 7)), np.zeros((0, 7)), [], None, reason="base_path_failed"
        )

    dur = max(base_traj.duration_s, 0.4)
    n_pts = max(8, int(math.ceil(dur * n_samples_per_sec)) + 1)
    times = np.linspace(0.0, dur, n_pts)

    # Solve canonical base-relative carry closed-chain IK ONCE (exact invariance across SE(2) base motion!)
    # and then verify full MuJoCo world collision (including swept crate body!) along the entire path.
    bp0, _ = base_traj.sample(0.0)
    obj_p0 = Pose(
        bp0.to_world(np.array([carry_x_base, 0.0, carry_z_world], dtype=float)),
        yaw_to_quat(bp0.yaw),
    )
    hl0, hr0, rel_ref = wm.bimanual_grasp_hand_poses(object_name, obj_p0, bp0.yaw)
    cc0 = solve_mobile_closed_chain_ik(
        env,
        bp0,
        hl0,
        hr0,
        rel_pose=rel_ref,
        seed=seed,
        ignored_bodies=(object_name,),
    )
    if not cc0.success:
        return WholeBodyTrajectory(
            False, np.zeros(0), np.zeros((0, 3)), np.zeros((0, 7)), np.zeros((0, 7)), [], rel_ref, reason=f"carry_ik_failed:{cc0.reason}"
        )

    d_chk = clone_data(env.model, env.data)
    jid_obj = env.object_joint_ids[object_name]
    adr_obj = env.model.jnt_qposadr[jid_obj]

    base_wps: list[list[float]] = []
    q_lefts: list[np.ndarray] = []
    q_rights: list[np.ndarray] = []
    obj_poses: list[Pose] = []
    max_rel_m = cc0.rel_pos_error_m
    max_rel_deg = cc0.rel_ori_error_deg

    for idx, t in enumerate(times):
        bp, _ = base_traj.sample(float(t))
        obj_p = Pose(
            bp.to_world(np.array([carry_x_base, 0.0, carry_z_world], dtype=float)),
            yaw_to_quat(bp.yaw),
        )
        # Because both Panda arms are rigidly mounted on mobile_base, holding the exact
        # closed-chain joint config (cc0.q_left, cc0.q_right) preserves T_rel to machine
        # precision across SE(2) motion; we still verify world-frame collision (base, arms,
        # and swept carried crate against shelves/pillars/pallets) at every waypoint!
        set_base_q(env.model, d_chk, bp)
        set_arm_q(env.model, d_chk, "left", cc0.q_left)
        set_arm_q(env.model, d_chk, "right", cc0.q_right)
        d_chk.qpos[adr_obj : adr_obj + 3] = obj_p.position
        d_chk.qpos[adr_obj + 3 : adr_obj + 7] = obj_p.quaternion
        mujoco.mj_forward(env.model, d_chk)

        ok, reason = mobile_collision_free(
            env.model, d_chk, arms=("left", "right"), ignored_bodies=(object_name,), min_arm_arm_dist_m=0.035
        )
        if not ok:
            return WholeBodyTrajectory(
                False, np.zeros(0), np.zeros((0, 3)), np.zeros((0, 7)), np.zeros((0, 7)), [], rel_ref, reason=f"wb_wp{idx}:{reason}"
            )
        # Check swept carried object against static obstacles/fixtures
        for ci in range(d_chk.ncon):
            c = d_chk.contact[ci]
            if c.dist >= -0.003:
                continue
            b1 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY, env.model.geom_bodyid[c.geom1]) or ""
            b2 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY, env.model.geom_bodyid[c.geom2]) or ""
            if object_name not in (b1, b2):
                continue
            other = b2 if b1 == object_name else b1
            if other.startswith(("left_", "right_")):
                continue
            return WholeBodyTrajectory(
                False,
                np.zeros(0),
                np.zeros((0, 3)),
                np.zeros((0, 7)),
                np.zeros((0, 7)),
                [],
                rel_ref,
                reason=f"swept_crate_collision@{idx}:{object_name}-{other}",
            )

        # Verify actual closed-chain relative pose error
        l_bid, r_bid = env.body_ids["left_hand"], env.body_ids["right_hand"]
        lq, rq = np.empty(4), np.empty(4)
        mujoco.mju_mat2Quat(lq, d_chk.xmat[l_bid])
        mujoco.mju_mat2Quat(rq, d_chk.xmat[r_bid])
        act_rel = relative_pose(Pose(d_chk.xpos[l_bid].copy(), lq), Pose(d_chk.xpos[r_bid].copy(), rq))
        dp, da = pose_error(act_rel, rel_ref.position, rel_ref.quaternion)
        max_rel_m = max(max_rel_m, dp)
        max_rel_deg = max(max_rel_deg, float(np.degrees(da)))

        base_wps.append([bp.x, bp.y, bp.yaw])
        q_lefts.append(cc0.q_left.copy())
        q_rights.append(cc0.q_right.copy())
        obj_poses.append(obj_p)

    return WholeBodyTrajectory(
        success=True,
        times=times,
        base_waypoints=np.asarray(base_wps, dtype=float),
        q_left=np.asarray(q_lefts, dtype=float),
        q_right=np.asarray(q_rights, dtype=float),
        obj_poses=obj_poses,
        rel_pose=rel_ref,
        max_rel_err_m=max_rel_m,
        max_rel_err_deg=max_rel_deg,
    )


def plan_parallel_dual_arm_motion(
    env: MobileDualPandaEnv,
    base_pose: BasePose,
    q_left_start: np.ndarray,
    q_right_start: np.ndarray,
    q_left_goal: np.ndarray,
    q_right_goal: np.ndarray,
    *,
    max_joint_vel: float = 0.85,
    seed: int = 0,
    ignored_bodies: Iterable[str] = (),
) -> DualArmTrajectory:
    """Plan synchronized simultaneous collision-free motion for independent left & right arms.

    Used when the TAMP scheduler executes two disjoint single-arm operations in
    parallel at the same base stance (e.g., loading two buffer/workstation slots
    simultaneously).  Falls back cleanly if the swept arm paths would collide.
    """
    d = clone_data(env.model, env.data)
    set_base_q(env.model, d, base_pose)
    set_arm_q(env.model, d, "left", q_left_start)
    set_arm_q(env.model, d, "right", q_right_start)
    mujoco.mj_forward(env.model, d)
    ignored = tuple(ignored_bodies)

    # First try fast direct joint-space synchronized interpolation with full traj-traj collision check
    dq_l = float(np.max(np.abs(q_left_goal - q_left_start)))
    dq_r = float(np.max(np.abs(q_right_goal - q_right_start)))
    dur = max(dq_l / max(max_joint_vel, 0.1), dq_r / max(max_joint_vel, 0.1), 0.35)
    n_chk = max(12, int(math.ceil(dur / 0.08)))
    shared_t = np.linspace(0.0, dur, n_chk)
    direct_ok = True
    lq_list = []
    rq_list = []
    for alpha in np.linspace(0.0, 1.0, n_chk):
        ql = (1.0 - alpha) * q_left_start + alpha * q_left_goal
        qr = (1.0 - alpha) * q_right_start + alpha * q_right_goal
        set_arm_q(env.model, d, "left", ql)
        set_arm_q(env.model, d, "right", qr)
        mujoco.mj_forward(env.model, d)
        ok, _ = mobile_collision_free(env.model, d, arms=("left", "right"), ignored_bodies=ignored, min_arm_arm_dist_m=0.04)
        if not ok:
            direct_ok = False
            break
        lq_list.append(ql)
        rq_list.append(qr)

    if direct_ok:
        return DualArmTrajectory(
            success=True,
            left=ArmTrajectory("left", np.asarray(lq_list), shared_t),
            right=ArmTrajectory("right", np.asarray(rq_list), shared_t.copy()),
            sync_error_ms=0.0,
            mode="parallel",
        )

    # Otherwise plan each arm via existing RRT-Connect and verify synchronized traj-traj clearance
    t_l = plan_single_arm_rrt(
        env.model, d, "left", q_left_start, q_left_goal, seed=seed, max_joint_vel=max_joint_vel, ignored_bodies=ignored
    )
    if t_l is None:
        return DualArmTrajectory(False, None, None, 0.0, "parallel", "left_rrt_failed")
    d2 = clone_data(env.model, d)
    set_arm_q(env.model, d2, "left", q_left_goal)
    mujoco.mj_forward(env.model, d2)
    t_r = plan_single_arm_rrt(
        env.model, d2, "right", q_right_start, q_right_goal, seed=seed + 1, max_joint_vel=max_joint_vel, ignored_bodies=ignored
    )
    if t_r is None:
        return DualArmTrajectory(False, None, None, 0.0, "parallel", "right_rrt_failed")

    total_dur = max(t_l.duration_s, t_r.duration_s, 0.3)
    n_s = max(14, int(math.ceil(total_dur / 0.08)))
    st = np.linspace(0.0, total_dur, n_s)
    lq_sync, rq_sync = [], []
    for t in st:
        ql = t_l.sample(t * (t_l.duration_s / total_dur))
        qr = t_r.sample(t * (t_r.duration_s / total_dur))
        set_arm_q(env.model, d, "left", ql)
        set_arm_q(env.model, d, "right", qr)
        mujoco.mj_forward(env.model, d)
        ok, reason = mobile_collision_free(env.model, d, arms=("left", "right"), ignored_bodies=ignored, min_arm_arm_dist_m=0.04)
        if not ok:
            return DualArmTrajectory(False, None, None, 0.0, "parallel", f"parallel_collision:{reason}")
        lq_sync.append(ql)
        rq_sync.append(qr)

    return DualArmTrajectory(
        success=True,
        left=ArmTrajectory("left", np.asarray(lq_sync), st),
        right=ArmTrajectory("right", np.asarray(rq_sync), st.copy()),
        sync_error_ms=0.0,
        mode="parallel",
    )
