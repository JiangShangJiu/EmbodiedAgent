"""Conveyor workpiece state estimation, motion prediction, and spatiotemporal intercept planning.

Provides:
1. ``ConveyorStateEstimator``: recursive alpha-beta / Kalman filter tracking
   live workpiece position and belt velocity, robust to noisy measurements and
   conveyor speed changes;
2. ``plan_dynamic_intercept``: spatiotemporal feasibility verifier certifying
   BOTH ``stationary_base`` (robot waits/tracks from optimal belt stance) AND
   ``moving_base`` (robot accelerates along the conveyor at ``v_base == v_belt``
   to intercept fast or downstream workpieces on the fly).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from ...environment.dual_panda import Pose
from ...environment.mobile_dual_panda import BasePose, ConveyorSpec, MobileDualPandaEnv
from ...world_model.mobile_world import MobileWorldModel
from .base_planner import MobileObstacleMap, angle_diff, plan_base_path, sample_base_stances_for_conveyor
from .whole_body_ik import solve_mobile_arm_ik


@dataclass
class WorkpieceEstimate:
    object_name: str
    conveyor_name: str
    timestamp_s: float
    position: np.ndarray        # (3,) estimated world pos
    velocity: np.ndarray        # (3,) estimated world vel
    pos_std_m: float = 0.002
    vel_std_m_s: float = 0.005
    n_updates: int = 0

    def predict_position(self, t_future: float) -> np.ndarray:
        dt = max(0.0, float(t_future) - self.timestamp_s)
        p = self.position + self.velocity * dt
        p[2] = self.position[2]
        return p

    def predict_uncertainty_m(self, t_future: float) -> float:
        dt = max(0.0, float(t_future) - self.timestamp_s)
        return math.hypot(self.pos_std_m, self.vel_std_m_s * dt)


class ConveyorStateEstimator:
    """Alpha-beta / Kalman-like state estimator for moving conveyor workpieces."""

    def __init__(
        self,
        *,
        alpha: float = 0.45,
        beta: float = 0.35,
        vel_blend: float = 0.30,
    ):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.vel_blend = float(vel_blend)
        self._estimates: dict[str, WorkpieceEstimate] = {}

    def update(
        self,
        object_name: str,
        conveyor_name: str,
        measured_pos: np.ndarray,
        timestamp_s: float,
        *,
        measured_vel: np.ndarray | None = None,
        nominal_vel: np.ndarray | None = None,
    ) -> WorkpieceEstimate:
        pos = np.asarray(measured_pos, dtype=float)
        t = float(timestamp_s)
        prev = self._estimates.get(object_name)

        if prev is None or t <= prev.timestamp_s + 1e-6:
            v0 = (
                np.asarray(measured_vel, dtype=float).copy()
                if measured_vel is not None
                else (np.asarray(nominal_vel, dtype=float).copy() if nominal_vel is not None else np.zeros(3))
            )
            v0[2] = 0.0
            est = WorkpieceEstimate(
                object_name=object_name,
                conveyor_name=conveyor_name,
                timestamp_s=t,
                position=pos.copy(),
                velocity=v0.copy(),
                pos_std_m=0.004,
                vel_std_m_s=0.012,
                n_updates=1,
            )
            self._estimates[object_name] = est
            return est

        dt = t - prev.timestamp_s
        p_pred = prev.position + prev.velocity * dt
        resid = pos - p_pred
        p_new = p_pred + self.alpha * resid
        v_ab = prev.velocity + (self.beta / max(dt, 1e-3)) * resid
        if measured_vel is not None:
            v_new = (1.0 - self.vel_blend) * v_ab + self.vel_blend * np.asarray(measured_vel, dtype=float)
        else:
            v_new = v_ab
        # Keep Z velocity zero on horizontal belt
        v_new[2] = 0.0

        est = WorkpieceEstimate(
            object_name=object_name,
            conveyor_name=conveyor_name,
            timestamp_s=t,
            position=p_new,
            velocity=v_new,
            pos_std_m=max(0.0015, 0.85 * prev.pos_std_m),
            vel_std_m_s=max(0.003, 0.85 * prev.vel_std_m_s),
            n_updates=prev.n_updates + 1,
        )
        self._estimates[object_name] = est
        return est

    def sync_from_env(self, env: MobileDualPandaEnv, wm: MobileWorldModel) -> dict[str, WorkpieceEstimate]:
        """Update estimates for all objects currently riding a conveyor belt."""
        t = float(env.data.time)
        active: dict[str, WorkpieceEstimate] = {}
        for obj_name in wm.objects:
            cname = wm.object_conveyor(obj_name)
            if cname is None:
                self._estimates.pop(obj_name, None)
                continue
            conv = env.config.conveyors[cname]
            pos = env.object_pose(obj_name).position
            vel = env.object_velocity(obj_name)[:3]
            nom_v = conv.velocity_world(env.conveyor_speeds[cname])
            # If the object just spawned and hasn't finished accelerating, initialize with nominal belt speed
            if float(np.linalg.norm(vel[:2])) < 0.3 * float(np.linalg.norm(nom_v[:2])):
                vel_obs = nom_v
            else:
                vel_obs = vel
            active[obj_name] = self.update(
                obj_name, cname, pos, t, measured_vel=vel_obs, nominal_vel=nom_v
            )
        return active

    def get(self, object_name: str) -> WorkpieceEstimate | None:
        return self._estimates.get(object_name)


@dataclass(frozen=True)
class InterceptPlan:
    """Spatiotemporally certified dynamic conveyor intercept solution."""

    feasible: bool
    arm: str
    object_name: str
    conveyor_name: str
    mode: str                 # stationary_base | moving_base
    base_pose: BasePose       # stance at start of intercept (or tracking start for moving_base)
    base_end_pose: BasePose   # stance at lift-off (equal to base_pose for stationary_base)
    t_intercept_s: float      # predicted world time of grasp closure
    intercept_pos: np.ndarray # predicted workpiece world pos at t_intercept_s
    hand_pose: Pose           # target hand pose at intercept
    q_arm: np.ndarray         # collision-free 7-DOF arm IK at intercept
    track_vel_xy: np.ndarray  # conveyor velocity matched during grasp
    score: float = 0.0
    reason: str = ""


def _conveyor_s_coord(conv: ConveyorSpec, pos_xy: np.ndarray) -> float:
    return float(np.dot(np.asarray(pos_xy, dtype=float)[:2] - conv.center_xy(), conv.direction_xy()))


def verify_dynamic_intercept(
    env: MobileDualPandaEnv,
    wm: MobileWorldModel,
    obs_map: MobileObstacleMap,
    estimator: ConveyorStateEstimator,
    arm: str,
    object_name: str,
    conveyor_name: str,
    *,
    base_pose_hint: BasePose | None = None,
    allowed_modes: tuple[str, ...] = ("stationary_base", "moving_base"),
    t_now_s: float | None = None,
    arm_approach_time_s: float = 1.05,
    grasp_dwell_s: float = 0.45,
    prefer_moving_speed_threshold: float = 0.145,
    seed: int = 0,
) -> InterceptPlan:
    """Verify spatiotemporal feasibility of dynamically grasping a moving workpiece.

    Checks:
    1. ``stationary_base``: Can the robot reach ``base_pose`` (or stay at current base pose),
       predict ``p(t_pick)`` inside the arm's reachable belt window before the workpiece exits
       the conveyor, and satisfy collision-free IK?
    2. ``moving_base``: If stationary intercept is infeasible (workpiece is already downstream,
       belt speed exceeds stationary tracking threshold, or moving mode is explicitly requested),
       computes a chase-and-match base trajectory along the conveyor corridor with
       ``v_base == v_belt`` and certifies obstacle clearance + moving-frame collision-free IK!
    """
    conv = env.config.conveyors[conveyor_name]
    est = estimator.get(object_name)
    t_now = float(env.data.time) if t_now_s is None else float(t_now_s)
    if est is None:
        pos = env.object_pose(object_name).position
        nom_v = conv.velocity_world(env.conveyor_speeds[conveyor_name])
        est = estimator.update(object_name, conveyor_name, pos, t_now, measured_vel=nom_v, nominal_vel=nom_v)

    v_belt = est.velocity.copy()
    speed_along = float(np.dot(v_belt[:2], conv.direction_xy()))
    half_len = 0.5 * conv.length_m()
    max_s_pick = half_len - 0.25  # keep 25 cm safety margin before conveyor exit
    cur_bp = env.base_pose()

    # Arm natural lateral offset along conveyor direction when facing conveyor (+Y):
    # left arm sits upstream (-0.25 m along belt), right arm sits downstream (+0.25 m along belt).
    arm_belt_offset = -0.22 if arm == "left" else +0.22

    # ------------------------------------------------- Mode 1: stationary_base
    if "stationary_base" in allowed_modes and abs(speed_along) <= prefer_moving_speed_threshold:
        candidate_bps: list[BasePose] = []
        if base_pose_hint is not None:
            candidate_bps.append(base_pose_hint)
        else:
            # Sample predicted stances across short & medium lookaheads so upstream/far targets certify
            s_cur = _conveyor_s_coord(conv, est.position[:2])
            for lookahead_s in (1.6, 3.0, 4.5):
                s_pred_nom = np.clip(
                    s_cur + speed_along * lookahead_s, -half_len + 0.35, max_s_pick - 0.25
                )
                candidate_bps.extend(sample_base_stances_for_conveyor(conv, float(s_pred_nom - arm_belt_offset), obs_map)[:1])
            s_pred_mid = np.clip(s_cur + speed_along * 2.2, -half_len + 0.35, max_s_pick - 0.25)
            candidate_bps.extend(sample_base_stances_for_conveyor(conv, float(s_pred_mid), obs_map)[:1])

        best_plan: InterceptPlan | None = None
        for bp in candidate_bps:
            # Estimate base travel time from current base pose
            if math.hypot(bp.x - cur_bp.x, bp.y - cur_bp.y) < 0.04 and abs(bp.yaw - cur_bp.yaw) < 0.08:
                t_base = 0.0
            else:
                bpath = plan_base_path(cur_bp, bp, obs_map, carrying_crate=False)
                if bpath is None:
                    continue
                t_base = bpath.duration_s

            t_earliest = t_now + t_base + arm_approach_time_s
            # Search intercept times in [t_earliest, t_earliest + 6.0 s]
            bp_s = _conveyor_s_coord(conv, bp.pos_xy())
            arm_sweet_s = bp_s + arm_belt_offset

            t_candidates = []
            if abs(speed_along) > 0.01:
                s_at_earliest = _conveyor_s_coord(conv, est.predict_position(t_earliest)[:2])
                t_sweet = t_earliest + (arm_sweet_s - s_at_earliest) / speed_along
                if t_sweet >= t_earliest:
                    t_candidates.append(t_sweet)
            for dt_add in (0.0, 0.35, 0.75, 1.25, 1.85, 2.60, 3.50, 4.60, 5.80, 7.20, 8.80, 10.40):
                t_candidates.append(t_earliest + dt_add)

            for t_pick in sorted(set(round(x, 3) for x in t_candidates)):
                p_pred = est.predict_position(t_pick)
                s_pick = _conveyor_s_coord(conv, p_pred[:2])
                if s_pick > max_s_pick or s_pick < -half_len + 0.12:
                    continue
                # Check if workpiece is within this arm's comfortable lateral span of the stationary base
                # (keep generous downstream headroom so slight execution latency stays inside workspace)
                s_rel_arm = s_pick - arm_sweet_s
                if s_rel_arm < -0.26 or s_rel_arm > 0.20:
                    continue
                # Also verify workpiece stays reachable through grasp closure dwell
                p_end = est.predict_position(t_pick + grasp_dwell_s)
                if abs(_conveyor_s_coord(conv, p_end[:2]) - arm_sweet_s) > 0.34:
                    continue

                hand_p = wm.single_grasp_hand_pose(
                    arm, object_name, Pose(p_pred, np.array([1.0, 0.0, 0.0, 0.0])), bp.yaw
                )
                ik = solve_mobile_arm_ik(
                    env, bp, arm, hand_p, seed=seed, max_restarts=4, ignored_bodies=(object_name,)
                )
                if not ik.success:
                    continue
                score = abs(s_rel_arm) + 0.25 * (t_pick - t_now) + 0.4 * t_base
                cand = InterceptPlan(
                    feasible=True,
                    arm=arm,
                    object_name=object_name,
                    conveyor_name=conveyor_name,
                    mode="stationary_base",
                    base_pose=bp,
                    base_end_pose=bp,
                    t_intercept_s=float(t_pick),
                    intercept_pos=p_pred.copy(),
                    hand_pose=hand_p,
                    q_arm=ik.q.copy(),
                    track_vel_xy=v_belt[:2].copy(),
                    score=score,
                )
                if best_plan is None or cand.score < best_plan.score:
                    best_plan = cand
                break  # earliest feasible sweet-spot time for this stance

        if best_plan is not None:
            return best_plan

    # ------------------------------------------------- Mode 2: moving_base
    # Mobile base catches up and moves smoothly parallel to the conveyor at v_base == v_belt
    # so the workpiece is quasi-stationary in the robot's base frame during descent & grasp!
    if "moving_base" in allowed_modes:
        # Compute realistic catch-up time for the holonomic base (max chase speed 0.50 m/s)
        chase_speed = 0.48
        # Search generous sync horizons so both far-upstream and fast-downstream workpieces certify!
        for dt_sync in (1.2, 1.8, 2.5, 3.3, 4.2, 5.2, 6.4):
            t_pick = t_now + dt_sync
            p_pick = est.predict_position(t_pick)
            s_pick = _conveyor_s_coord(conv, p_pick[:2])
            s_end = s_pick + speed_along * (grasp_dwell_s + 0.40)
            if s_pick < -half_len + 0.18 or s_end > max_s_pick:
                continue

            # Place robot so arm_sweet_s aligns directly with the moving workpiece at t_pick
            bp_start_list = sample_base_stances_for_conveyor(conv, float(s_pick - arm_belt_offset), obs_map)
            bp_end_list = sample_base_stances_for_conveyor(conv, float(s_end - arm_belt_offset), obs_map)
            if not bp_start_list or not bp_end_list:
                continue
            bp_pick = bp_start_list[0]
            bp_end = bp_end_list[0]

            # Check holonomic base can physically reach bp_pick before t_pick (translation + yaw)
            t_reach = (
                math.hypot(bp_pick.x - cur_bp.x, bp_pick.y - cur_bp.y) / chase_speed
                + abs(angle_diff(bp_pick.yaw, cur_bp.yaw)) / 0.90
            )
            if t_reach > dt_sync * 0.98:
                continue

            ok_seg, _ = obs_map.segment_collision_free(bp_pick, bp_end, carrying_crate=False)
            if not ok_seg:
                continue

            hand_p = wm.single_grasp_hand_pose(
                arm, object_name, Pose(p_pick, np.array([1.0, 0.0, 0.0, 0.0])), bp_pick.yaw
            )
            ik = solve_mobile_arm_ik(
                env, bp_pick, arm, hand_p, seed=seed + 7, max_restarts=5, ignored_bodies=(object_name,)
            )
            if not ik.success:
                continue

            return InterceptPlan(
                feasible=True,
                arm=arm,
                object_name=object_name,
                conveyor_name=conveyor_name,
                mode="moving_base",
                base_pose=bp_pick,
                base_end_pose=bp_end,
                t_intercept_s=float(t_pick),
                intercept_pos=p_pick.copy(),
                hand_pose=hand_p,
                q_arm=ik.q.copy(),
                track_vel_xy=v_belt[:2].copy(),
                score=dt_sync + 0.5,
            )

    return InterceptPlan(
        feasible=False,
        arm=arm,
        object_name=object_name,
        conveyor_name=conveyor_name,
        mode=allowed_modes[0] if allowed_modes else "stationary_base",
        base_pose=cur_bp,
        base_end_pose=cur_bp,
        t_intercept_s=t_now,
        intercept_pos=est.position.copy(),
        hand_pose=Pose(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])),
        q_arm=np.zeros(7),
        track_vel_xy=v_belt[:2].copy(),
        reason="out_of_spatiotemporal_workspace",
    )
