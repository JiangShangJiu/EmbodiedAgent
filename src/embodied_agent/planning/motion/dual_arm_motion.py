"""Single-arm RRT-Connect and dual-arm coupled / leader-follower motion planning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import mujoco
import numpy as np

from ...environment.dual_panda import Pose
from ...world_model.predicates import _q_normalize, _q_rotate
from .closed_chain_ik import solve_closed_chain_ik
from .dual_arm_ik import (
    arm_collision_free,
    arm_limits,
    arm_q_from_data,
    clone_data,
    set_arm_q,
    solve_arm_ik,
)


@dataclass(frozen=True)
class ArmTrajectory:
    arm: str
    waypoints: np.ndarray  # (N, 7)
    times: np.ndarray      # (N,)

    @property
    def duration_s(self) -> float:
        return float(self.times[-1] - self.times[0]) if len(self.times) else 0.0

    def sample(self, t: float) -> np.ndarray:
        if t <= self.times[0]:
            return self.waypoints[0].copy()
        if t >= self.times[-1]:
            return self.waypoints[-1].copy()
        idx = int(np.searchsorted(self.times, t, side="right")) - 1
        idx = max(0, min(idx, len(self.times) - 2))
        t0, t1 = float(self.times[idx]), float(self.times[idx + 1])
        alpha = (t - t0) / max(t1 - t0, 1e-9)
        return (1.0 - alpha) * self.waypoints[idx] + alpha * self.waypoints[idx + 1]


@dataclass(frozen=True)
class DualArmTrajectory:
    success: bool
    left: ArmTrajectory | None
    right: ArmTrajectory | None
    sync_error_ms: float
    mode: str
    reason: str = ""


def _q_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    a = _q_normalize(q0)
    b = _q_normalize(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        return _q_normalize((1.0 - alpha) * a + alpha * b)
    theta0 = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    theta = theta0 * alpha
    sin_theta = np.sin(theta)
    sin_theta0 = np.sin(theta0)
    s0 = np.cos(theta) - dot * sin_theta / sin_theta0
    s1 = sin_theta / sin_theta0
    return _q_normalize(s0 * a + s1 * b)


def _time_parameterize(waypoints: np.ndarray, max_joint_vel: float = 0.35) -> np.ndarray:
    times = [0.0]
    for i in range(1, len(waypoints)):
        dq = float(np.max(np.abs(waypoints[i] - waypoints[i - 1])))
        dt = max(dq / max_joint_vel, 0.05)
        times.append(times[-1] + dt)
    return np.asarray(times, dtype=float)


def _edge_valid_single(
    model: mujoco.MjModel,
    d: mujoco.MjData,
    arm: str,
    q0: np.ndarray,
    q1: np.ndarray,
    *,
    step_rad: float = 0.08,
    ignored_bodies: Iterable[str] = (),
) -> bool:
    dist = float(np.linalg.norm(q1 - q0))
    n_steps = max(2, int(np.ceil(dist / step_rad)))
    for s in np.linspace(0.0, 1.0, n_steps):
        set_arm_q(model, d, arm, (1.0 - s) * q0 + s * q1)
        mujoco.mj_forward(model, d)
        ok, _ = arm_collision_free(model, d, arm, ignored_bodies=ignored_bodies)
        if not ok:
            return False
    return True


def plan_single_arm_rrt(
    model: mujoco.MjModel,
    data_src: mujoco.MjData,
    arm: str,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    *,
    seed: int = 0,
    max_iters: int = 400,
    step_size: float = 0.25,
    max_joint_vel: float = 0.35,
    ignored_bodies: Iterable[str] = (),
) -> ArmTrajectory | None:
    """Bidirectional RRT-Connect in 7-DOF configuration space."""
    d = clone_data(model, data_src)
    q_start = np.asarray(q_start, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)
    ignored = tuple(ignored_bodies)

    if _edge_valid_single(model, d, arm, q_start, q_goal, ignored_bodies=ignored):
        pts = np.vstack([q_start, q_goal])
        return ArmTrajectory(arm, pts, _time_parameterize(pts, max_joint_vel))

    lo, hi = arm_limits(model, arm)
    rng = np.random.default_rng(seed)

    tree_a = [q_start]
    parent_a = [-1]
    tree_b = [q_goal]
    parent_b = [-1]
    swapped = False

    def nearest(tree: list[np.ndarray], q: np.ndarray) -> int:
        dists = [float(np.linalg.norm(node - q)) for node in tree]
        return int(np.argmin(dists))

    def extend(tree: list[np.ndarray], parents: list[int], q_target: np.ndarray) -> tuple[str, int]:
        idx = nearest(tree, q_target)
        q_near = tree[idx]
        diff = q_target - q_near
        dist = float(np.linalg.norm(diff))
        if dist < 1e-6:
            return "reached", idx
        q_new = q_target if dist <= step_size else q_near + (step_size / dist) * diff
        if not _edge_valid_single(model, d, arm, q_near, q_new, ignored_bodies=ignored):
            return "trapped", idx
        tree.append(q_new)
        parents.append(idx)
        return ("reached" if dist <= step_size else "advanced"), len(tree) - 1

    def extract_path(tree: list[np.ndarray], parents: list[int], idx: int) -> list[np.ndarray]:
        out = []
        while idx != -1:
            out.append(tree[idx])
            idx = parents[idx]
        out.reverse()
        return out

    for _ in range(max_iters):
        q_rand = q_goal if rng.random() < 0.15 else rng.uniform(lo, hi)
        status, new_idx = extend(tree_a, parent_a, q_rand)
        if status != "trapped":
            q_new = tree_a[new_idx]
            # Connect tree_b greedily
            while True:
                b_status, b_idx = extend(tree_b, parent_b, q_new)
                if b_status == "reached":
                    pa = extract_path(tree_a, parent_a, new_idx)
                    pb = extract_path(tree_b, parent_b, b_idx)
                    pb.reverse()
                    raw = pa + pb[1:]
                    if swapped:
                        raw.reverse()
                    # Shortcut smoothing
                    path = list(raw)
                    for _ in range(25):
                        if len(path) <= 2:
                            break
                        i = int(rng.integers(0, len(path) - 2))
                        j = int(rng.integers(i + 2, len(path)))
                        if _edge_valid_single(model, d, arm, path[i], path[j], ignored_bodies=ignored):
                            path = path[: i + 1] + path[j:]
                    pts = np.asarray(path, dtype=float)
                    return ArmTrajectory(arm, pts, _time_parameterize(pts, max_joint_vel))
                if b_status == "trapped":
                    break
        tree_a, tree_b = tree_b, tree_a
        parent_a, parent_b = parent_b, parent_a
        swapped = not swapped

    return None


def check_swept_object_collision(
    model: mujoco.MjModel,
    data_src: mujoco.MjData,
    object_name: str,
    poses: list[Pose],
    *,
    ignored_bodies: Iterable[str] = (),
) -> tuple[bool, str]:
    """Check that moving ``object_name`` along ``poses`` avoids obstacle collisions."""
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{object_name}_free")
    if jid < 0:
        return True, ""
    d = clone_data(model, data_src)
    adr = model.jnt_qposadr[jid]
    ignored = set(ignored_bodies) | {
        "table",
        "floor",
        "left_hand",
        "right_hand",
        "left_left_finger",
        "left_right_finger",
        "right_left_finger",
        "right_right_finger",
    }
    for idx, pose in enumerate(poses):
        d.qpos[adr : adr + 3] = pose.position
        d.qpos[adr + 3 : adr + 7] = _q_normalize(pose.quaternion)
        mujoco.mj_forward(model, d)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist >= -0.002:
                continue
            b1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom1]) or ""
            b2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom2]) or ""
            if object_name not in (b1, b2):
                continue
            other = b2 if b1 == object_name else b1
            if other in ignored or other.startswith("left_") or other.startswith("right_"):
                continue
            return False, f"swept_object_collision@{idx}:{object_name}-{other}"
    return True, ""


def plan_dual_arm_carry_trajectory(
    model: mujoco.MjModel,
    data_src: mujoco.MjData,
    object_name: str,
    obj_start: Pose,
    obj_goal: Pose,
    handle_offset_left: np.ndarray,
    handle_offset_right: np.ndarray,
    hand_quat_left: np.ndarray,
    hand_quat_right: np.ndarray,
    *,
    lift_height_m: float = 0.12,
    n_waypoints: int = 28,
    mode: str = "coupled",
    max_speed_m_s: float = 0.040,
    sync_tolerance_ms: float = 20.0,
    seed: int = 0,
    ignored_bodies: Iterable[str] = (),
) -> DualArmTrajectory:
    """Plan synchronized lift -> transport -> place trajectories for co-holding carry."""
    d = clone_data(model, data_src)
    ignored = tuple(set(ignored_bodies) | {object_name})

    p_lift_start = Pose(obj_start.position + np.array([0.0, 0.0, lift_height_m]), obj_start.quaternion)
    p_lift_goal = Pose(obj_goal.position + np.array([0.0, 0.0, lift_height_m]), obj_goal.quaternion)

    obj_poses: list[Pose] = []
    # Phase 1: lift vertically
    for a in np.linspace(0.0, 1.0, max(4, n_waypoints // 3)):
        obj_poses.append(Pose((1.0 - a) * obj_start.position + a * p_lift_start.position, _q_slerp(obj_start.quaternion, p_lift_start.quaternion, float(a))))
    # Phase 2: horizontal transfer
    for a in np.linspace(0.0, 1.0, max(6, n_waypoints // 2))[1:]:
        obj_poses.append(Pose((1.0 - a) * p_lift_start.position + a * p_lift_goal.position, _q_slerp(p_lift_start.quaternion, p_lift_goal.quaternion, float(a))))
    # Phase 3: lower to goal
    for a in np.linspace(0.0, 1.0, max(4, n_waypoints // 3))[1:]:
        obj_poses.append(Pose((1.0 - a) * p_lift_goal.position + a * obj_goal.position, _q_slerp(p_lift_goal.quaternion, obj_goal.quaternion, float(a))))

    # Smooth interior lift/carry/lower corners so desired Cartesian velocity has no 90-degree jump
    # while keeping exact start/goal poses and table clearance.
    if len(obj_poses) >= 6:
        raw_pos = [op.position.copy() for op in obj_poses]
        for _ in range(2):
            nxt = [raw_pos[0].copy()]
            for i in range(1, len(raw_pos) - 1):
                p_sm = 0.25 * raw_pos[i - 1] + 0.50 * raw_pos[i] + 0.25 * raw_pos[i + 1]
                p_sm[2] = max(p_sm[2], float(obj_poses[i].position[2])) if i in (1, len(raw_pos) - 2) else p_sm[2]
                nxt.append(p_sm)
            nxt.append(raw_pos[-1].copy())
            raw_pos = nxt
        obj_poses = [Pose(raw_pos[i], obj_poses[i].quaternion) for i in range(len(obj_poses))]

    ok_sweep, sweep_reason = check_swept_object_collision(model, d, object_name, obj_poses, ignored_bodies=ignored)
    if not ok_sweep:
        return DualArmTrajectory(False, None, None, 0.0, mode, sweep_reason)

    left_qs: list[np.ndarray] = []
    right_qs: list[np.ndarray] = []
    q_l_prev: np.ndarray | None = arm_q_from_data(model, d, "left")
    q_r_prev: np.ndarray | None = arm_q_from_data(model, d, "right")

    for idx, op in enumerate(obj_poses):
        lp = Pose(op.position + _q_rotate(op.quaternion, handle_offset_left), hand_quat_left)
        rp = Pose(op.position + _q_rotate(op.quaternion, handle_offset_right), hand_quat_right)
        if mode == "leader_follower":
            res_l = solve_arm_ik(
                model,
                d,
                "left",
                lp.position,
                lp.quaternion,
                q_init=q_l_prev,
                seed=seed + idx,
                max_restarts=4,
                tol_m=0.004,
                tol_deg=3.0,
                ignored_bodies=ignored,
                min_arm_arm_dist_m=0.0,
            )
            if not res_l.success:
                return DualArmTrajectory(False, None, None, 0.0, mode, f"wp{idx}_left:{res_l.reason}")
            d_tmp = clone_data(model, d)
            set_arm_q(model, d_tmp, "left", res_l.q)
            mujoco.mj_forward(model, d_tmp)
            res_r = solve_arm_ik(
                model,
                d_tmp,
                "right",
                rp.position,
                rp.quaternion,
                q_init=q_r_prev,
                seed=seed + idx + 100,
                max_restarts=4,
                tol_m=0.004,
                tol_deg=3.0,
                ignored_bodies=ignored,
                min_arm_arm_dist_m=0.03,
            )
            if not res_r.success:
                return DualArmTrajectory(False, None, None, 0.0, mode, f"wp{idx}_right:{res_r.reason}")
            ql, qr = res_l.q, res_r.q
        else:
            cc = solve_closed_chain_ik(
                model,
                d,
                lp,
                rp,
                q_left_init=q_l_prev,
                q_right_init=q_r_prev,
                seed=seed + idx,
                max_restarts=6,
                tol_m=0.0025,
                tol_deg=3.0,
                ignored_bodies=ignored,
            )
            if not cc.success:
                cc = solve_closed_chain_ik(
                    model,
                    d,
                    lp,
                    rp,
                    q_left_init=q_l_prev,
                    q_right_init=q_r_prev,
                    seed=seed + idx + 17,
                    max_restarts=6,
                    tol_m=0.005,
                    tol_deg=5.0,
                    ignored_bodies=ignored,
                )
            if not cc.success:
                return DualArmTrajectory(False, None, None, 0.0, mode, f"wp{idx}:{cc.reason}")
            ql, qr = cc.q_left, cc.q_right

        set_arm_q(model, d, "left", ql)
        set_arm_q(model, d, "right", qr)
        mujoco.mj_forward(model, d)
        left_qs.append(ql)
        right_qs.append(qr)
        q_l_prev, q_r_prev = ql, qr

    # Synchronized timestamps honoring true Jacobian Cartesian EE speed & joint speed limits
    times = [0.0]
    d_jac = clone_data(model, d)
    jacp = np.zeros((3, model.nv), dtype=float)
    l_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_hand")
    r_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_hand")
    l_dofs = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"left_joint{j}")] for j in range(1, 8)]
    r_dofs = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"right_joint{j}")] for j in range(1, 8)]
    for i in range(1, len(obj_poses)):
        ds = float(np.linalg.norm(obj_poses[i].position - obj_poses[i - 1].position))
        dql_v = left_qs[i] - left_qs[i - 1]
        dqr_v = right_qs[i] - right_qs[i - 1]
        set_arm_q(model, d_jac, "left", 0.5 * (left_qs[i] + left_qs[i - 1]))
        set_arm_q(model, d_jac, "right", 0.5 * (right_qs[i] + right_qs[i - 1]))
        mujoco.mj_kinematics(model, d_jac)
        mujoco.mj_jacBody(model, d_jac, jacp, None, l_bid)
        ds_ee_l = float(np.linalg.norm(jacp[:, l_dofs] @ dql_v))
        mujoco.mj_jacBody(model, d_jac, jacp, None, r_bid)
        ds_ee_r = float(np.linalg.norm(jacp[:, r_dofs] @ dqr_v))
        dq = max(float(np.max(np.abs(dql_v))), float(np.max(np.abs(dqr_v))))
        dt_step = max(ds / max(max_speed_m_s, 1e-3), max(ds_ee_l, ds_ee_r) / max(max_speed_m_s, 1e-3), dq / 0.65, 0.08)
        times.append(times[-1] + dt_step)
    t_arr = np.asarray(times, dtype=float)
    return DualArmTrajectory(
        success=True,
        left=ArmTrajectory("left", np.asarray(left_qs), t_arr),
        right=ArmTrajectory("right", np.asarray(right_qs), t_arr.copy()),
        sync_error_ms=0.0,
        mode=mode,
    )


def plan_dual_arm_motion(
    model: mujoco.MjModel,
    data_src: mujoco.MjData,
    q_left_start: np.ndarray,
    q_right_start: np.ndarray,
    q_left_goal: np.ndarray,
    q_right_goal: np.ndarray,
    *,
    mode: str = "coupled",
    max_joint_vel: float = 0.35,
    seed: int = 0,
    ignored_bodies: Iterable[str] = (),
) -> DualArmTrajectory:
    """Plan collision-free synchronized motion between two dual-arm joint configurations."""
    d = clone_data(model, data_src)
    ignored = tuple(ignored_bodies)
    set_arm_q(model, d, "left", q_left_start)
    set_arm_q(model, d, "right", q_right_start)
    mujoco.mj_forward(model, d)

    t_l = plan_single_arm_rrt(
        model, d, "left", q_left_start, q_left_goal, seed=seed, max_joint_vel=max_joint_vel, ignored_bodies=ignored
    )
    if t_l is None:
        return DualArmTrajectory(False, None, None, 0.0, mode, "left_rrt_failed")
    # Set left arm at goal while planning right (conservative check along endpoints + check traj-traj)
    d2 = clone_data(model, d)
    set_arm_q(model, d2, "left", q_left_goal)
    mujoco.mj_forward(model, d2)
    t_r = plan_single_arm_rrt(
        model, d2, "right", q_right_start, q_right_goal, seed=seed + 1, max_joint_vel=max_joint_vel, ignored_bodies=ignored
    )
    if t_r is None:
        return DualArmTrajectory(False, None, None, 0.0, mode, "right_rrt_failed")

    # Synchronize durations and verify traj-traj collision along shared timeline
    total_dur = max(t_l.duration_s, t_r.duration_s, 0.2)
    n_samples = max(12, int(np.ceil(total_dur / 0.1)))
    shared_times = np.linspace(0.0, total_dur, n_samples)
    lq_sync = []
    rq_sync = []
    for t in shared_times:
        tl = t * (t_l.duration_s / total_dur) if total_dur > 0 else 0.0
        tr = t * (t_r.duration_s / total_dur) if total_dur > 0 else 0.0
        ql = t_l.sample(tl)
        qr = t_r.sample(tr)
        set_arm_q(model, d, "left", ql)
        set_arm_q(model, d, "right", qr)
        mujoco.mj_forward(model, d)
        ok_l, reason_l = arm_collision_free(model, d, "left", ignored_bodies=ignored)
        ok_r, reason_r = arm_collision_free(model, d, "right", ignored_bodies=ignored)
        if not (ok_l and ok_r):
            return DualArmTrajectory(False, None, None, 0.0, mode, f"traj_traj_collision:{reason_l or reason_r}")
        lq_sync.append(ql)
        rq_sync.append(qr)

    return DualArmTrajectory(
        success=True,
        left=ArmTrajectory("left", np.asarray(lq_sync), shared_times),
        right=ArmTrajectory("right", np.asarray(rq_sync), shared_times.copy()),
        sync_error_ms=0.0,
        mode=mode,
    )
