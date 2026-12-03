"""Continuous geometric, kinematic, motion & spatiotemporal stream map for PDDLStream.

Connects the pure symbolic ``mobile-dual-arm-tamp`` domain to our unified
continuous motion planning stack (base stance sampling, obstacle-avoiding SE(2)
A* base planning, grasp sampling, single-arm & closed-chain dual-arm IK,
17-DOF whole-body bimanual transport planning, and dynamic conveyor intercept
verification), instrumented via the existing ``StreamTracker``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ...environment.dual_panda import Pose
from ...environment.mobile_dual_panda import BasePose, MobileDualPandaEnv
from ...world_model.mobile_world import MobileWorldModel
from ..mobile_motion import (
    ConveyorStateEstimator,
    MobileObstacleMap,
    plan_base_path,
    plan_whole_body_bimanual_carry,
    sample_base_stances_for_conveyor,
    sample_base_stances_for_slot,
    solve_mobile_arm_ik,
    solve_mobile_closed_chain_ik,
    verify_dynamic_intercept,
)
from ..tamp.pddlstream_bridge import StreamTracker, ensure_pddlstream_path


def _bp_from_tok(tok: tuple[float, float, float]) -> BasePose:
    return BasePose(float(tok[0]), float(tok[1]), float(tok[2]))


def _bp_to_tok(bp: BasePose) -> tuple[float, float, float]:
    return (round(float(bp.x), 4), round(float(bp.y), 4), round(float(bp.yaw), 4))


def _pose_to_tok(p: Pose) -> tuple[float, ...]:
    return tuple(round(float(x), 5) for x in (*p.position, *p.quaternion))


class StreamHandle:
    """Hashable opaque handle wrapping rich trajectory objects for PDDLStream bindings."""

    __slots__ = ("key", "value")

    def __init__(self, key: str, value: Any):
        self.key = key
        self.value = value

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, StreamHandle) and self.key == other.key

    def __repr__(self) -> str:
        return f"Handle({self.key})"


def build_mobile_stream_map(
    env: MobileDualPandaEnv,
    wm: MobileWorldModel,
    obs_map: MobileObstacleMap,
    *,
    estimator: ConveyorStateEstimator | None = None,
    tracker: StreamTracker | None = None,
    allowed_dynamic_modes: tuple[str, ...] = ("stationary_base", "moving_base"),
    goal_objects: set[str] | None = None,
    force_moving_objects: set[str] | None = None,
    seed: int = 0,
    max_stances_per_slot: int = 1,
) -> dict[str, Any]:
    """Build PDDLStream generators backed by real MuJoCo kinematics, collision & prediction."""
    ensure_pddlstream_path()
    from pddlstream.language.generator import from_gen_fn

    tracker = tracker or StreamTracker()
    estimator = estimator or ConveyorStateEstimator()
    if env.config.conveyors:
        estimator.sync_from_env(env, wm)

    # Pre-compute shared multi-slot fixture stances ONLY for paired single-arm buffer/station tables
    # whose slots are close enough (<= 0.50 m apart) for simultaneous parallel dual-arm placement.
    shared_fixture_stances: dict[str, BasePose] = {}
    for fname, fix in env.config.fixtures.items():
        if len(fix.slots) == 2 and fix.kind == "buffer" and fname == "buffer_table":
            slots_list = list(fix.slots.values())
            mean_x = float(np.mean([s.center[0] for s in slots_list]))
            mean_y = float(np.mean([s.center[1] for s in slots_list]))
            ay = float(slots_list[0].approach_yaw)
            bp_mid = BasePose(
                round(mean_x - 0.68 * math.cos(ay), 4),
                round(mean_y - 0.68 * math.sin(ay), 4),
                round(ay, 4),
            )
            ok, _ = obs_map.pose_collision_free(bp_mid, carrying_crate=False)
            if ok:
                shared_fixture_stances[fname] = bp_mid

    # Memoize expensive geometric checks inside one planning call for snappy solving
    base_motion_cache: dict[tuple[tuple[float, float, float], tuple[float, float, float]], Any] = {}
    wb_carry_cache: dict[tuple[str, tuple[float, float, float], tuple[float, float, float]], Any] = {}
    ik_cache: dict[tuple[Any, ...], Any] = {}

    def _sample_slot_stance(slot_name: str):
        slot = wm.slots.get(slot_name)
        if slot is None:
            yield ("__err__", f"unknown_slot:{slot_name}")
            return
        cands: list[BasePose] = []
        # Include shared multi-slot stance FIRST when fixture has paired buffer/station slots
        if slot.fixture in shared_fixture_stances:
            cands.append(shared_fixture_stances[slot.fixture])
        cands.extend(sample_base_stances_for_slot(slot, obs_map))
        seen: set[tuple[float, float, float]] = set()
        emitted = 0
        for bp in cands:
            tok = _bp_to_tok(bp)
            if tok in seen:
                continue
            seen.add(tok)
            yield (tok,)
            emitted += 1
            if emitted >= max_stances_per_slot:
                break
        if emitted == 0:
            yield ("__err__", f"no_valid_stance:{slot_name}")

    def _sample_base_motion(bp1_tok: tuple[float, float, float], bp2_tok: tuple[float, float, float]):
        if bp1_tok == bp2_tok:
            return
        key = (bp1_tok, bp2_tok)
        if key not in base_motion_cache:
            base_motion_cache[key] = plan_base_path(
                _bp_from_tok(bp1_tok), _bp_from_tok(bp2_tok), obs_map, carrying_crate=False
            )
        traj = base_motion_cache[key]
        if traj is None:
            yield ("__err__", "base_path_blocked")
            return
        yield (StreamHandle(f"bt_{bp1_tok}_{bp2_tok}", traj),)

    def _sample_single_pick_kin(arm: str, obj_name: str, slot_name: str, bp_tok: tuple[float, float, float]):
        if not wm.single_graspable(obj_name):
            yield ("__err__", f"not_single_graspable:{obj_name}")
            return
        bp = _bp_from_tok(bp_tok)
        # Use live object pose if currently on this slot, else nominal slot rest pose
        if wm.object_slot(obj_name) == slot_name:
            obj_pose = wm.object_pose(obj_name)
        else:
            obj_pose = wm.slot_rest_pose(obj_name, slot_name)
        # Check comfortable reachability in base frame before running numeric IK
        p_local = bp.to_base(obj_pose.position)
        arm_y = +0.25 if arm == "left" else -0.25
        if not (0.34 <= p_local[0] <= 0.80 and abs(p_local[1] - arm_y) <= 0.42):
            yield ("__err__", f"single_pick_out_of_arm_zone:{arm}")
            return

        # Movable objects may have relocated by the time this action executes (guaranteed by SlotFree);
        # still strictly check all static fixtures, shelves, pallets, obstacles, chassis, and arm-arm!
        all_movables = tuple(wm.objects.keys())
        ckey = ("single_pick", arm, obj_name, slot_name, bp_tok)
        if ckey not in ik_cache:
            hand_p = wm.single_grasp_hand_pose(arm, obj_name, obj_pose, bp.yaw, axis="y")
            ik = solve_mobile_arm_ik(
                env, bp, arm, hand_p, seed=seed, max_restarts=4, ignored_bodies=all_movables
            )
            ik_cache[ckey] = (ik, hand_p)
        ik, _ = ik_cache[ckey]
        if not ik.success:
            yield ("__err__", ik.reason or "no_ik")
            return
        g_tok = ("single_grasp", arm, obj_name, "y")
        q_tok = StreamHandle(f"q_pick_{arm}_{obj_name}_{slot_name}_{bp_tok}", ik.q.copy())
        yield (g_tok, q_tok)

    def _sample_single_place_kin(
        arm: str, obj_name: str, slot_name: str, bp_tok: tuple[float, float, float], g_tok: tuple[Any, ...]
    ):
        bp = _bp_from_tok(bp_tok)
        obj_pose = wm.slot_rest_pose(obj_name, slot_name)
        p_local = bp.to_base(obj_pose.position)
        arm_y = +0.25 if arm == "left" else -0.25
        # Encourage natural side-matching when placing on multi-slot fixtures (left arm -> +Y_base, right -> -Y_base)
        if not (0.34 <= p_local[0] <= 0.80 and abs(p_local[1] - arm_y) <= 0.42):
            yield ("__err__", f"single_place_out_of_arm_zone:{arm}")
            return

        all_movables = tuple(wm.objects.keys())
        ckey = ("single_place", arm, obj_name, slot_name, bp_tok)
        if ckey not in ik_cache:
            axis = str(g_tok[3]) if isinstance(g_tok, tuple) and len(g_tok) >= 4 else "y"
            hand_p = wm.single_grasp_hand_pose(arm, obj_name, obj_pose, bp.yaw, axis=axis)
            ik = solve_mobile_arm_ik(
                env, bp, arm, hand_p, seed=seed + 1, max_restarts=4, ignored_bodies=all_movables
            )
            ik_cache[ckey] = ik
        ik = ik_cache[ckey]
        if not ik.success:
            yield ("__err__", ik.reason or "no_place_ik")
            return
        yield (StreamHandle(f"q_place_{arm}_{obj_name}_{slot_name}_{bp_tok}", ik.q.copy()),)

    def _sample_bimanual_pick_kin(obj_name: str, slot_name: str, bp_tok: tuple[float, float, float]):
        if not wm.bimanual_capable(obj_name):
            yield ("__err__", f"not_bimanual_capable:{obj_name}")
            return
        bp = _bp_from_tok(bp_tok)
        if wm.object_slot(obj_name) == slot_name:
            obj_pose = wm.object_pose(obj_name)
        else:
            obj_pose = wm.slot_rest_pose(obj_name, slot_name)
        p_local = bp.to_base(obj_pose.position)
        if not (0.38 <= p_local[0] <= 0.78 and abs(p_local[1]) <= 0.22):
            yield ("__err__", "bimanual_pick_uncentered")
            return

        all_movables = tuple(wm.objects.keys())
        ckey = ("bi_pick", obj_name, slot_name, bp_tok)
        if ckey not in ik_cache:
            hl, hr, rel = wm.bimanual_grasp_hand_poses(obj_name, obj_pose, bp.yaw)
            cc = solve_mobile_closed_chain_ik(
                env, bp, hl, hr, rel_pose=rel, seed=seed, max_restarts=5, ignored_bodies=all_movables
            )
            ik_cache[ckey] = (cc, rel)
        cc, rel = ik_cache[ckey]
        if not cc.success:
            yield ("__err__", cc.reason or "closed_chain_infeasible")
            return
        g_l = ("bimanual_grasp", "left", obj_name, "handle")
        g_r = ("bimanual_grasp", "right", obj_name, "handle")
        rel_tok = _pose_to_tok(rel)
        yield (
            g_l,
            g_r,
            rel_tok,
            StreamHandle(f"q_bpick_l_{obj_name}_{slot_name}_{bp_tok}", cc.q_left.copy()),
            StreamHandle(f"q_bpick_r_{obj_name}_{slot_name}_{bp_tok}", cc.q_right.copy()),
        )

    def _sample_bimanual_place_kin(
        obj_name: str,
        slot_name: str,
        bp_tok: tuple[float, float, float],
        g1: tuple[Any, ...],
        g2: tuple[Any, ...],
        rel_tok: tuple[float, ...],
    ):
        bp = _bp_from_tok(bp_tok)
        obj_pose = wm.slot_rest_pose(obj_name, slot_name)
        p_local = bp.to_base(obj_pose.position)
        if not (0.38 <= p_local[0] <= 0.78 and abs(p_local[1]) <= 0.22):
            yield ("__err__", "bimanual_place_uncentered")
            return
        all_movables = tuple(wm.objects.keys())
        ckey = ("bi_place", obj_name, slot_name, bp_tok)
        if ckey not in ik_cache:
            hl, hr, rel = wm.bimanual_grasp_hand_poses(obj_name, obj_pose, bp.yaw)
            cc = solve_mobile_closed_chain_ik(
                env, bp, hl, hr, rel_pose=rel, seed=seed + 3, max_restarts=5, ignored_bodies=all_movables
            )
            ik_cache[ckey] = cc
        cc = ik_cache[ckey]
        if not cc.success:
            yield ("__err__", cc.reason or "closed_chain_place_infeasible")
            return
        yield (
            StreamHandle(f"q_bplace_l_{obj_name}_{slot_name}_{bp_tok}", cc.q_left.copy()),
            StreamHandle(f"q_bplace_r_{obj_name}_{slot_name}_{bp_tok}", cc.q_right.copy()),
        )

    def _sample_whole_body_carry(
        obj_name: str,
        bp1_tok: tuple[float, float, float],
        bp2_tok: tuple[float, float, float],
        g1: tuple[Any, ...],
        g2: tuple[Any, ...],
        rel_tok: tuple[float, ...],
    ):
        if bp1_tok == bp2_tok:
            return
        key = (obj_name, bp1_tok, bp2_tok)
        if key not in wb_carry_cache:
            wb_carry_cache[key] = plan_whole_body_bimanual_carry(
                env,
                wm,
                obs_map,
                obj_name,
                _bp_from_tok(bp1_tok),
                _bp_from_tok(bp2_tok),
                seed=seed,
            )
        wbt = wb_carry_cache[key]
        if not wbt.success:
            yield ("__err__", wbt.reason or "whole_body_carry_infeasible")
            return
        yield (StreamHandle(f"wbt_{obj_name}_{bp1_tok}_{bp2_tok}", wbt),)

    # Pre-select a shared stationary conveyor stance over goal-relevant belt workpieces
    # so both left (upstream) and right (downstream) arms can operate cleanly without redundant moves!
    force_moving = set(force_moving_objects or ())
    shared_conv_stance: dict[str, BasePose] = {}
    for cname, conv in env.config.conveyors.items():
        on_belt = [n for n in wm.objects if wm.object_conveyor(n) == cname]
        if goal_objects:
            goal_on_belt = [n for n in on_belt if n in goal_objects]
            if goal_on_belt:
                on_belt = goal_on_belt
        if on_belt:
            xs = [float(wm.object_pose(n).position[0]) for n in on_belt]
            v_x = float(conv.velocity_world(env.conveyor_speeds[cname])[0])
            if len(xs) >= 2:
                # Anchor shared stance on the most urgent downstream workpiece (+0.22m so left catches
                # lead workpiece first and right catches trailing workpiece at the EXACT same stance!)
                x_lead = max(xs) + v_x * 2.5
                x_center = float(np.clip(x_lead + 0.22, -1.25, 1.25))
            else:
                x_center = float(np.clip(xs[0] + v_x * 3.0, -1.25, 1.25))
            cands = sample_base_stances_for_conveyor(conv, x_center, obs_map)
            if cands:
                shared_conv_stance[cname] = cands[0]

    def _sample_dynamic_stationary(arm: str, obj_name: str, conv_name: str):
        if "stationary_base" not in allowed_dynamic_modes:
            yield ("__err__", "stationary_mode_disabled")
            return
        if obj_name in force_moving:
            yield ("__err__", f"forced_moving_recovery:{obj_name}")
            return
        if wm.object_conveyor(obj_name) != conv_name:
            yield ("__err__", f"not_on_conveyor:{obj_name}")
            return

        # Try shared conveyor stance first (enables dual-arm catching from one stance!), then best custom stance
        hints: list[BasePose | None] = []
        if conv_name in shared_conv_stance:
            hints.append(shared_conv_stance[conv_name])
        hints.append(None)

        emitted: set[tuple[float, float, float]] = set()
        for hint in hints:
            sol = verify_dynamic_intercept(
                env,
                wm,
                obs_map,
                estimator,
                arm,
                obj_name,
                conv_name,
                base_pose_hint=hint,
                allowed_modes=("stationary_base",),
                seed=seed,
            )
            if sol.feasible:
                bp_tok = _bp_to_tok(sol.base_pose)
                if bp_tok in emitted:
                    continue
                emitted.add(bp_tok)
                g_tok = ("single_grasp", arm, obj_name, "y")
                q_tok = StreamHandle(f"q_dstat_{arm}_{obj_name}_{bp_tok}", sol.q_arm.copy())
                t_tok = ("intercept", "stationary_base", round(sol.t_intercept_s, 3), tuple(round(float(v), 4) for v in sol.intercept_pos))
                yield (bp_tok, g_tok, q_tok, t_tok)
                return
        if not emitted:
            yield ("__err__", f"stationary_intercept_infeasible:{arm}:{obj_name}")

    def _sample_dynamic_moving(arm: str, obj_name: str, conv_name: str):
        if "moving_base" not in allowed_dynamic_modes:
            yield ("__err__", "moving_mode_disabled")
            return
        if wm.object_conveyor(obj_name) != conv_name:
            yield ("__err__", f"not_on_conveyor:{obj_name}")
            return
        sol = verify_dynamic_intercept(
            env,
            wm,
            obs_map,
            estimator,
            arm,
            obj_name,
            conv_name,
            allowed_modes=("moving_base",),
            seed=seed + 5,
        )
        if not sol.feasible:
            yield ("__err__", sol.reason or f"moving_intercept_infeasible:{arm}:{obj_name}")
            return
        bp1_tok = _bp_to_tok(sol.base_pose)
        bp2_tok = _bp_to_tok(sol.base_end_pose)
        g_tok = ("single_grasp", arm, obj_name, "y")
        q_tok = StreamHandle(f"q_dmov_{arm}_{obj_name}_{bp1_tok}", sol.q_arm.copy())
        t_tok = ("intercept", "moving_base", round(sol.t_intercept_s, 3), tuple(round(float(v), 4) for v in sol.intercept_pos))
        yield (bp1_tok, bp2_tok, g_tok, q_tok, t_tok)

    def _sample_conveyor_drop(arm: str, obj_name: str, conv_name: str, g_tok: tuple[Any, ...]):
        conv = env.config.conveyors.get(conv_name)
        if conv is None:
            yield ("__err__", f"unknown_conveyor:{conv_name}")
            return
        # Drop near upstream/mid conveyor so outbound workpiece rides visibly along the belt
        c_xy = conv.center_xy()
        drop_x = float(c_xy[0] + (0.35 if arm == "right" else -0.35))
        hz = float(wm.object_half_extents(obj_name)[2])
        drop_pos = np.array([drop_x, float(c_xy[1]), conv.height_z + hz + 0.004], dtype=float)
        stances = sample_base_stances_for_conveyor(conv, drop_x + (0.22 if arm == "left" else -0.22), obs_map)
        for bp in stances[:2]:
            hand_p = wm.single_grasp_hand_pose(
                arm, obj_name, Pose(drop_pos, np.array([1.0, 0.0, 0.0, 0.0])), bp.yaw
            )
            ik = solve_mobile_arm_ik(env, bp, arm, hand_p, seed=seed + 9, max_restarts=4, ignored_bodies=(obj_name,))
            if ik.success:
                p_tok = tuple(round(float(v), 4) for v in drop_pos)
                bp_tok = _bp_to_tok(bp)
                yield (bp_tok, StreamHandle(f"q_cdrop_{arm}_{obj_name}_{bp_tok}", ik.q.copy()), p_tok)
                return
        yield ("__err__", f"conveyor_drop_infeasible:{arm}:{obj_name}")

    return {
        "sample-slot-stance": from_gen_fn(tracker.wrap_gen_fn("sample-slot-stance", _sample_slot_stance)),
        "sample-base-motion": from_gen_fn(tracker.wrap_gen_fn("sample-base-motion", _sample_base_motion)),
        "sample-single-pick-kin": from_gen_fn(tracker.wrap_gen_fn("sample-single-pick-kin", _sample_single_pick_kin)),
        "sample-single-place-kin": from_gen_fn(tracker.wrap_gen_fn("sample-single-place-kin", _sample_single_place_kin)),
        "sample-bimanual-pick-kin": from_gen_fn(tracker.wrap_gen_fn("sample-bimanual-pick-kin", _sample_bimanual_pick_kin)),
        "sample-bimanual-place-kin": from_gen_fn(tracker.wrap_gen_fn("sample-bimanual-place-kin", _sample_bimanual_place_kin)),
        "sample-whole-body-carry": from_gen_fn(tracker.wrap_gen_fn("sample-whole-body-carry", _sample_whole_body_carry)),
        "sample-dynamic-stationary": from_gen_fn(tracker.wrap_gen_fn("sample-dynamic-stationary", _sample_dynamic_stationary)),
        "sample-dynamic-moving": from_gen_fn(tracker.wrap_gen_fn("sample-dynamic-moving", _sample_dynamic_moving)),
        "sample-conveyor-drop": from_gen_fn(tracker.wrap_gen_fn("sample-conveyor-drop", _sample_conveyor_drop)),
    }
