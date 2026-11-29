"""Finite-budget PDDLStream bridge with stream instrumentation and failure evidence."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable

import mujoco
import numpy as np

from ...environment.dual_panda import Pose
from ...world_model.predicates import WorldModel, relative_pose
from ..motion.closed_chain_ik import solve_closed_chain_ik
from ..motion.dual_arm_ik import FINGERTIP_OFFSET_Z, hand_pose_from_grasp_pose, solve_arm_ik
from ..motion.dual_arm_motion import (
    ArmTrajectory,
    DualArmTrajectory,
    plan_dual_arm_carry_trajectory,
    plan_single_arm_rrt,
)
from ..symbolic.domain import SymbolicPlanStep, SymbolicProblem, tag_action_roles
from ..symbolic.reachability import FailureEvidence, ReachabilityReport, diagnose_reachability

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PDDLSTREAM_ROOT = _REPO_ROOT / "third_party" / "pddlstream"


def ensure_pddlstream_path() -> Path:
    if str(_PDDLSTREAM_ROOT) not in sys.path:
        sys.path.insert(0, str(_PDDLSTREAM_ROOT))
    return _PDDLSTREAM_ROOT


@contextmanager
def _temp_cwd():
    prev = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="ea_pddlstream_") as tmp:
        os.chdir(tmp)
        try:
            yield Path(tmp)
        finally:
            os.chdir(prev)


@dataclass
class StreamCallRecord:
    name: str
    inputs_repr: str
    attempts: int = 0
    successes: int = 0
    last_error: str = ""
    elapsed_s: float = 0.0


class StreamTracker:
    """Tracks stream call counts, failures, and enforces a planning time deadline."""

    def __init__(self, deadline_s: float | None = None):
        self.deadline_s = deadline_s
        self._records: dict[tuple[str, str], StreamCallRecord] = {}
        self.timed_out: bool = False

    def wrap_gen_fn(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any):
            if self.deadline_s is not None and time.monotonic() > self.deadline_s:
                self.timed_out = True
                return
            key = (name, _short_repr(args))
            rec = self._records.setdefault(key, StreamCallRecord(name=name, inputs_repr=key[1]))
            t0 = time.perf_counter()
            try:
                gen = fn(*args)
                for item in gen:
                    if self.deadline_s is not None and time.monotonic() > self.deadline_s:
                        self.timed_out = True
                        break
                    rec.attempts += 1
                    if isinstance(item, tuple) and len(item) == 2 and item[0] == "__err__":
                        rec.last_error = str(item[1])
                        continue
                    rec.successes += 1
                    rec.elapsed_s += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    yield item
            except Exception as exc:
                rec.attempts += 1
                rec.last_error = f"{type(exc).__name__}: {exc}"
            finally:
                rec.elapsed_s += time.perf_counter() - t0
                if rec.attempts == 0:
                    rec.attempts = 1
                    if not rec.last_error:
                        rec.last_error = "no_samples"

        return wrapped

    def wrap_test(self, name: str, fn: Callable[..., bool]) -> Callable[..., bool]:
        def wrapped(*args: Any) -> bool:
            key = (name, _short_repr(args))
            rec = self._records.setdefault(key, StreamCallRecord(name=name, inputs_repr=key[1]))
            rec.attempts += 1
            t0 = time.perf_counter()
            try:
                ok = bool(fn(*args))
                if ok:
                    rec.successes += 1
                else:
                    rec.last_error = "test_false"
                return ok
            except Exception as exc:
                rec.last_error = f"{type(exc).__name__}: {exc}"
                return False
            finally:
                rec.elapsed_s += time.perf_counter() - t0

        return wrapped

    def failed_streams(self, limit: int = 8) -> list[dict[str, Any]]:
        failed = [r for r in self._records.values() if r.successes == 0]
        failed.sort(key=lambda r: r.attempts, reverse=True)
        return [
            {
                "name": r.name,
                "inputs": r.inputs_repr,
                "attempts": r.attempts,
                "last_error": r.last_error or "exhausted",
            }
            for r in failed[:limit]
        ]

    def summary(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for r in self._records.values():
            cur = out.setdefault(r.name, {"attempts": 0, "successes": 0})
            cur["attempts"] += r.attempts
            cur["successes"] += r.successes
        return out


@dataclass
class TAMPResult:
    solved: bool
    plan: list[SymbolicPlanStep]
    cost: float
    domain_version: str
    elapsed_s: float
    reachability: ReachabilityReport | None = None
    failure: FailureEvidence | None = None
    stream_stats: dict[str, dict[str, int]] = field(default_factory=dict)


def _short_repr(args: tuple[Any, ...]) -> str:
    parts = []
    for a in args:
        if isinstance(a, tuple) and len(a) > 3 and isinstance(a[0], (int, float)):
            parts.append(f"vec{len(a)}({a[0]:.2f},..)")
        elif isinstance(a, dict) and "kind" in a:
            parts.append(str(a["kind"]))
        else:
            s = str(a)
            parts.append(s if len(s) <= 24 else s[:21] + "...")
    return "[" + ", ".join(parts) + "]"


def _pose_tuple_to_pose(p: tuple[float, ...]) -> Pose:
    arr = np.asarray(p, dtype=float)
    return Pose(arr[:3], arr[3:7])


def _pose_to_tuple(p: Pose) -> tuple[float, ...]:
    return tuple(round(float(x), 6) for x in (*p.position, *p.quaternion))


def _grasp_quat_for_arm(arm: str, axis: str = "y") -> np.ndarray:
    if axis == "x":
        return np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0]) if arm == "left" else np.array([0.0, -np.sqrt(0.5), np.sqrt(0.5), 0.0])
    return np.array([0.0, 1.0, 0.0, 0.0]) if arm == "left" else np.array([0.0, 0.0, 1.0, 0.0])


def build_default_stream_map(
    wm: WorldModel,
    *,
    tracker: StreamTracker | None = None,
    seed: int = 0,
    max_region_samples: int = 6,
    max_grasp_samples: int = 2,
    extra_skill_streams: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create MuJoCo-backed PDDLStream generators/tests wrapped with StreamTracker."""
    ensure_pddlstream_path()
    from pddlstream.language.generator import from_gen_fn, from_test

    tracker = tracker or StreamTracker()
    rng = np.random.default_rng(seed)

    def _sample_region_pose(o: str, r: str):
        if wm.region is None:
            yield ("__err__", "no_region")
            return
        half = wm._object_half_extents(o)
        if o == "tray" and wm.objects[o].handle_spacing_m is not None:
            half = np.array([max(half[0], wm.objects[o].handle_spacing_m / 2.0 + 0.02), half[1], half[2]])
        # Try region center first so deterministic planning is fast & reliable
        z_rest = wm.env.config.table_pos[2] + wm.env.config.table_size[2] + half[2] + 0.001
        cx = 0.5 * (wm.region.x_min + wm.region.x_max)
        cy = 0.5 * (wm.region.y_min + wm.region.y_max)
        margin_x = half[0] + 0.01
        margin_y = half[1] + 0.01
        if wm.region.x_min + margin_x <= wm.region.x_max - margin_x and wm.region.y_min + margin_y <= wm.region.y_max - margin_y:
            candidates = [(cx, cy)]
            for _ in range(max_region_samples - 1):
                px = float(rng.uniform(wm.region.x_min + margin_x, wm.region.x_max - margin_x))
                py = float(rng.uniform(wm.region.y_min + margin_y, wm.region.y_max - margin_y))
                candidates.append((px, py))
            for px, py in candidates:
                yield ((round(px, 5), round(py, 5), round(z_rest, 5), 1.0, 0.0, 0.0, 0.0),)
        else:
            yield ("__err__", "region_too_small")

    def _test_contained(o: str, p: tuple[float, ...], r: str) -> bool:
        if wm.region is None:
            return False
        half = wm._object_half_extents(o)
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        return (
            wm.region.x_min + half[0] <= x <= wm.region.x_max - half[0]
            and wm.region.y_min + half[1] <= y <= wm.region.y_max - half[1]
            and wm.region.z_min <= z <= wm.region.z_max
        )

    def _sample_grasp(arm: str, o: str):
        if not wm.graspable(o):
            yield ("__err__", f"not_graspable:{o}")
            return
        for axis in ("y", "x")[:max_grasp_samples]:
            q_g = _grasp_quat_for_arm(arm, axis=axis)
            yield (("grasp", arm, o, axis, 0.0, 0.0, 0.0, *(round(float(v), 5) for v in q_g)),)

    def _sample_ik(arm: str, o: str, p: tuple[float, ...], g: tuple[Any, ...]):
        obj_pose = _pose_tuple_to_pose(p)
        g_quat = np.asarray(g[7:11], dtype=float)
        # Fingertip at object center
        hand_tgt = hand_pose_from_grasp_pose(obj_pose.position, g_quat)
        res = solve_arm_ik(
            wm.env.model,
            wm.env.data,
            arm,
            hand_tgt.position,
            hand_tgt.quaternion,
            seed=seed,
            max_restarts=8,
            ignored_bodies=(o,),
        )
        if not res.success:
            yield ("__err__", res.reason or "no_ik")
            return
        yield (tuple(round(float(x), 5) for x in res.q),)

    def _sample_motion(arm: str, q1: tuple[float, ...], q2: tuple[float, ...]):
        traj = plan_single_arm_rrt(
            wm.env.model,
            wm.env.data,
            arm,
            np.asarray(q1, dtype=float),
            np.asarray(q2, dtype=float),
            seed=seed,
        )
        if traj is None:
            yield ("__err__", "rrt_failed")
            return
        yield (traj,)

    def _sample_bimanual_carry(
        o: str,
        p1: tuple[float, ...],
        p2: tuple[float, ...],
        *,
        approach: str = "near_side",
        contact_height_ratio: float = 0.5,
        max_segment_m: float = 0.10,
        sync_tolerance_ms: float = 20.0,
    ):
        if not wm.bimanual_graspable(o):
            yield ("__err__", f"not_bimanual_graspable:{o}")
            return
        obj = wm.objects[o]
        hx = (obj.size[0] + 0.02) if obj.kind == "tray" else (obj.handle_spacing_m or 0.30) / 2.0
        z_off = 0.027 if obj.kind == "tray" else 0.0
        off_l_obj = np.array([-hx, 0.0, z_off])
        off_r_obj = np.array([+hx, 0.0, z_off])
        hq_l = _grasp_quat_for_arm("left", axis="x")
        hq_r = _grasp_quat_for_arm("right", axis="x")

        pose1 = _pose_tuple_to_pose(p1)
        pose2 = _pose_tuple_to_pose(p2)
        hl_hand_off = off_l_obj + np.array([0.0, 0.0, FINGERTIP_OFFSET_Z])
        hr_hand_off = off_r_obj + np.array([0.0, 0.0, FINGERTIP_OFFSET_Z])

        hl_start = Pose(pose1.position + hl_hand_off, hq_l)
        hr_start = Pose(pose1.position + hr_hand_off, hq_r)
        rel = relative_pose(hl_start, hr_start)

        cc = solve_closed_chain_ik(
            wm.env.model,
            wm.env.data,
            hl_start,
            hr_start,
            rel_pose=rel,
            seed=seed,
            ignored_bodies=(o,),
        )
        if not cc.success:
            yield ("__err__", cc.reason or "closed_chain_infeasible")
            return

        from ..motion.dual_arm_ik import clone_data, set_arm_q

        d_carry = clone_data(wm.env.model, wm.env.data)
        set_arm_q(wm.env.model, d_carry, "left", cc.q_left)
        set_arm_q(wm.env.model, d_carry, "right", cc.q_right)
        mujoco.mj_forward(wm.env.model, d_carry)
        dual = plan_dual_arm_carry_trajectory(
            wm.env.model,
            d_carry,
            o,
            pose1,
            pose2,
            hl_hand_off,
            hr_hand_off,
            hq_l,
            hq_r,
            sync_tolerance_ms=sync_tolerance_ms,
            seed=seed,
        )
        if not dual.success:
            yield ("__err__", dual.reason or "dual_arm_motion_infeasible")
            return

        g_l = ("bimanual_grasp", "left", o, *off_l_obj.round(4), *hq_l.round(4))
        g_r = ("bimanual_grasp", "right", o, *off_r_obj.round(4), *hq_r.round(4))
        rel_tok = _pose_to_tuple(rel)
        q1_tok = tuple(round(float(x), 5) for x in cc.q_left)
        q2_tok = tuple(round(float(x), 5) for x in cc.q_right)
        yield (g_l, g_r, rel_tok, q1_tok, q2_tok, dual.left, dual.right)

    def _sample_handover(o: str, a_giver: str, a_receiver: str, p: tuple[float, ...], g1: tuple[Any, ...]):
        pose = _pose_tuple_to_pose(p)
        hq_g = np.asarray(g1[7:11], dtype=float)
        hq_r = _grasp_quat_for_arm(a_receiver, axis="y")
        g_pose = hand_pose_from_grasp_pose(pose.position + np.array([-0.03, 0.0, 0.0]), hq_g)
        r_pose = hand_pose_from_grasp_pose(pose.position + np.array([+0.03, 0.0, 0.0]), hq_r)
        rel = relative_pose(g_pose, r_pose)
        left_p, right_p = (g_pose, r_pose) if a_giver == "left" else (r_pose, g_pose)
        cc = solve_closed_chain_ik(wm.env.model, wm.env.data, left_p, right_p, seed=seed, ignored_bodies=(o,))
        if not cc.success:
            yield ("__err__", cc.reason)
            return
        q_g, q_r = (cc.q_left, cc.q_right) if a_giver == "left" else (cc.q_right, cc.q_left)
        yield (
            ("grasp", a_receiver, o, "y", 0.03, 0.0, 0.0, *hq_r.round(4)),
            _pose_to_tuple(rel),
            tuple(round(float(x), 5) for x in q_g),
            tuple(round(float(x), 5) for x in q_r),
        )

    stream_map: dict[str, Any] = {
        "sample-region-pose": from_gen_fn(tracker.wrap_gen_fn("sample-region-pose", _sample_region_pose)),
        "test-contained": from_test(tracker.wrap_test("test-contained", _test_contained)),
        "sample-grasp": from_gen_fn(tracker.wrap_gen_fn("sample-grasp", _sample_grasp)),
        "sample-ik": from_gen_fn(tracker.wrap_gen_fn("sample-ik", _sample_ik)),
        "sample-motion": from_gen_fn(tracker.wrap_gen_fn("sample-motion", _sample_motion)),
        "sample-bimanual-carry": from_gen_fn(tracker.wrap_gen_fn("sample-bimanual-carry", _sample_bimanual_carry)),
        "sample-handover": from_gen_fn(tracker.wrap_gen_fn("sample-handover", _sample_handover)),
    }

    # Bind dynamic streams declared by compiled skills using catalog samplers.
    for sdecl in extra_skill_streams or []:
        sname = sdecl["name"]
        sampler_name = sdecl["sampler"]
        params = dict(sdecl.get("params", {}))
        outputs = list(sdecl.get("outputs", []))
        stream_map[sname] = build_catalog_stream_fn(
            sname,
            sampler_name,
            params,
            outputs,
            wm,
            tracker=tracker,
            seed=seed,
            base_bimanual_fn=_sample_bimanual_carry,
            base_grasp_fn=_sample_grasp,
            base_region_fn=_sample_region_pose,
            base_contained_fn=_test_contained,
            base_ik_fn=_sample_ik,
            base_motion_fn=_sample_motion,
        )
    return stream_map


def build_catalog_stream_fn(
    stream_name: str,
    sampler_name: str,
    params: dict[str, Any],
    outputs: list[str],
    wm: WorldModel,
    *,
    tracker: StreamTracker,
    seed: int,
    base_bimanual_fn: Callable[..., Any],
    base_grasp_fn: Callable[..., Any],
    base_region_fn: Callable[..., Any],
    base_contained_fn: Callable[..., bool],
    base_ik_fn: Callable[..., Any],
    base_motion_fn: Callable[..., Any],
) -> Any:
    """Bind a catalog sampler name from DSL v2 to its MuJoCo-backed stream generator."""
    from pddlstream.language.generator import from_gen_fn, from_test

    if sampler_name == "bimanual_contact_carry":
        def _gen(o: str, p1: tuple[float, ...], p2: tuple[float, ...]):
            if float(np.linalg.norm(np.asarray(p1[:3], dtype=float) - np.asarray(p2[:3], dtype=float))) < 0.02:
                yield ("__err__", "zero_displacement_carry")
                return
            for item in base_bimanual_fn(
                o,
                p1,
                p2,
                approach=params.get("approach", "near_side"),
                contact_height_ratio=float(params.get("contact_height_ratio", 0.5)),
                max_segment_m=float(params.get("max_segment_m", 0.10)),
                sync_tolerance_ms=float(params.get("sync_tolerance_ms", 20.0)),
            ):
                if isinstance(item, tuple) and len(item) == 2 and item[0] == "__err__":
                    yield item
                    continue
                g_l, g_r, rel, q1, q2, t_l, t_r = item
                if len(outputs) == 5:
                    # [g_left, g_right, rel, traj_left, traj_right]
                    yield (g_l, g_r, rel, t_l, t_r)
                else:
                    yield item

        return from_gen_fn(tracker.wrap_gen_fn(stream_name, _gen))
    if sampler_name == "region_pose":
        return from_gen_fn(tracker.wrap_gen_fn(stream_name, base_region_fn))
    if sampler_name == "test_contained":
        return from_test(tracker.wrap_test(stream_name, base_contained_fn))
    if sampler_name == "contact_grasp":
        return from_gen_fn(tracker.wrap_gen_fn(stream_name, base_grasp_fn))
    if sampler_name == "dual_arm_ik":
        def _ik_catalog(*args: Any):
            if len(args) == 4:
                yield from base_ik_fn(*args)
            elif len(args) == 3:
                arm, o, g = args
                p_cur = _pose_to_tuple(wm.object_pose(str(o)))
                yield from base_ik_fn(arm, o, p_cur, g)
            else:
                yield ("__err__", f"dual_arm_ik_bad_arity:{len(args)}")
        return from_gen_fn(tracker.wrap_gen_fn(stream_name, _ik_catalog))
    if sampler_name == "relative_pose":
        def _rel_catalog(g_l: tuple[Any, ...], g_r: tuple[Any, ...]):
            pl = hand_pose_from_grasp_pose(
                wm.object_pose(str(g_l[2])).position + np.asarray(g_l[-7:-4], dtype=float),
                np.asarray(g_l[-4:], dtype=float),
            )
            pr = hand_pose_from_grasp_pose(
                wm.object_pose(str(g_r[2])).position + np.asarray(g_r[-7:-4], dtype=float),
                np.asarray(g_r[-4:], dtype=float),
            )
            yield (_pose_to_tuple(relative_pose(pl, pr)),)
        return from_gen_fn(tracker.wrap_gen_fn(stream_name, _rel_catalog))
    if sampler_name == "closed_chain_ik":
        def _cc_catalog(o: str, g_l: tuple[Any, ...], g_r: tuple[Any, ...], rel_tok: tuple[float, ...]):
            opose = wm.object_pose(str(o))
            hl = hand_pose_from_grasp_pose(opose.position + np.asarray(g_l[-7:-4], dtype=float), np.asarray(g_l[-4:], dtype=float))
            hr = hand_pose_from_grasp_pose(opose.position + np.asarray(g_r[-7:-4], dtype=float), np.asarray(g_r[-4:], dtype=float))
            cc = solve_closed_chain_ik(
                wm.env.model,
                wm.env.data,
                hl,
                hr,
                rel_pose=_pose_tuple_to_pose(rel_tok),
                seed=seed,
                tol_m=float(params.get("tol_m", 0.005)),
                tol_deg=float(params.get("tol_deg", 5.0)),
                ignored_bodies=(str(o),),
            )
            if not cc.success:
                yield ("__err__", cc.reason or "closed_chain_infeasible")
                return
            yield (
                tuple(round(float(x), 5) for x in cc.q_left),
                tuple(round(float(x), 5) for x in cc.q_right),
            )
        return from_gen_fn(tracker.wrap_gen_fn(stream_name, _cc_catalog))
    if sampler_name == "dual_arm_motion":
        def _dmotion(q_l: tuple[float, ...], q_r: tuple[float, ...], p_l: tuple[float, ...], p_r: tuple[float, ...]):
            obj_name = "tray" if "tray" in wm.objects else next(iter(wm.objects))
            p1 = _pose_tuple_to_pose(p_l)
            p2 = _pose_tuple_to_pose(p_r)
            for item in base_bimanual_fn(
                obj_name,
                _pose_to_tuple(p1),
                _pose_to_tuple(p2),
                sync_tolerance_ms=float(params.get("sync_tolerance_ms", 20.0)),
            ):
                if isinstance(item, tuple) and len(item) == 2 and item[0] == "__err__":
                    yield item
                else:
                    yield (item[5], item[6])
        return from_gen_fn(tracker.wrap_gen_fn(stream_name, _dmotion))
    if sampler_name == "contact_displacement":
        def _disp(o, p1, p2):
            yield ("__err__", "sampler_unsupported:contact_displacement_fixture_only")
        return from_gen_fn(tracker.wrap_gen_fn(stream_name, _disp))
    def _unknown(*args):
        yield ("__err__", f"unknown_sampler:{sampler_name}")
    return from_gen_fn(tracker.wrap_gen_fn(stream_name, _unknown))


def solve_tamp(
    problem: SymbolicProblem,
    stream_map: dict[str, Any],
    *,
    tracker: StreamTracker | None = None,
    algorithm: str = "adaptive",
    max_time: float = 15.0,
    max_complexity: int = 5,
    search_sample_ratio: float = 5.0,
    run_fd_reachability: bool = True,
    budgets: dict[str, Any] | None = None,
) -> TAMPResult:
    """Solve a dual-arm TAMP problem with explicit reachability pre-check and finite budget."""
    ensure_pddlstream_path()
    from pddlstream.algorithms.meta import solve
    from pddlstream.language.constants import PDDLProblem

    t0 = time.perf_counter()
    tracker = tracker or StreamTracker(deadline_s=time.monotonic() + max_time)

    # Step 1: independent reachability pre-check (distinguishes symbolic_unreachable / allocation_infeasible)
    report = diagnose_reachability(problem, run_fd=run_fd_reachability)
    if not report.reachable:
        return TAMPResult(
            solved=False,
            plan=[],
            cost=float("inf"),
            domain_version=problem.domain_version,
            elapsed_s=time.perf_counter() - t0,
            reachability=report,
            failure=report.to_failure_evidence(
                scope={"arms": list(problem.enabled_arms)}
            ),
            stream_stats=tracker.summary(),
        )

    # Step 2: run PDDLStream within finite budget
    constant_map = {"left": "left", "right": "right"}
    pddl_problem = PDDLProblem(
        problem.domain_pddl,
        constant_map,
        problem.stream_pddl,
        stream_map,
        problem.init,
        problem.goal,
    )
    with _temp_cwd():
        plan, cost, _evals = solve(
            pddl_problem,
            algorithm=algorithm,
            unit_costs=True,
            max_time=max_time,
            max_complexity=max_complexity,
            search_sample_ratio=search_sample_ratio,
            verbose=False,
        )
    elapsed = time.perf_counter() - t0

    if plan is not None:
        steps = [
            tag_action_roles(act.name, tuple(act.args), problem.action_roles)
            for act in plan
        ]
        return TAMPResult(
            solved=True,
            plan=steps,
            cost=float(cost),
            domain_version=problem.domain_version,
            elapsed_s=elapsed,
            reachability=report,
            failure=None,
            stream_stats=tracker.summary(),
        )

    failed_streams = tracker.failed_streams()
    fail_type = "stream_exhausted" if failed_streams else "timeout"
    failure = FailureEvidence(
        source="planner",
        type=fail_type,
        scope={
            "domain_version": problem.domain_version,
            "arms": list(problem.enabled_arms),
        },
        failed_streams=failed_streams,
        budgets=budgets or {"planner_time_s": max_time},
        evidence_strength="statistical",
        domain_note=f"PDDLStream failed after {elapsed:.2f}s (max_time={max_time}s)",
    )
    return TAMPResult(
        solved=False,
        plan=[],
        cost=float("inf"),
        domain_version=problem.domain_version,
        elapsed_s=elapsed,
        reachability=report,
        failure=failure,
        stream_stats=tracker.summary(),
    )
