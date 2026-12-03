"""Unified PDDLStream TAMP solver, dual-arm parallelizer, and online replanner.

Both Scenario 1 (cooperative logistics transport) and Scenario 2 (dynamic
conveyor tending) solve through this exact ``UnifiedMobileTAMPPlanner`` class,
sharing the unified ``mobile-dual-arm-tamp`` domain, continuous streams, and
Fast Downward / PDDLStream backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np

from ...environment.mobile_dual_panda import BasePose, MobileDualPandaEnv
from ...world_model.mobile_world import MobileWorldModel
from ..mobile_motion import (
    ConveyorStateEstimator,
    MobileObstacleMap,
    plan_base_path,
    plan_parallel_dual_arm_motion,
)
from ..symbolic.domain import SymbolicPlanStep, SymbolicProblem, tag_action_roles
from ..symbolic.reachability import FailureEvidence
from ..tamp.pddlstream_bridge import (
    StreamTracker,
    TAMPResult,
    _temp_cwd,
    ensure_pddlstream_path,
)
from .domain import MOBILE_ACTION_ROLES, MobileGoalSpec, build_mobile_symbolic_problem
from .streams import _bp_to_tok, _pose_to_tok, build_mobile_stream_map


@dataclass
class MobileTAMPPlanSummary:
    """Human-readable & JSON-serializable summary of a generated TAMP plan."""

    solved: bool
    elapsed_s: float
    cost: float
    raw_steps: list[str]
    scheduled_steps: list[str]
    parallelized_pairs: int
    stream_stats: dict[str, dict[str, int]]
    failure_reason: str = ""


def format_plan_step(step: SymbolicPlanStep) -> str:
    """Concise, readable representation of a grounded mobile TAMP action."""
    name = step.name
    a = step.args
    if name == "move_base":
        bp1, _, bp2 = a
        return f"move_base(({bp1[0]:.2f},{bp1[1]:.2f}) -> ({bp2[0]:.2f},{bp2[1]:.2f}))"
    if name == "pick_single":
        return f"pick_single({a[0]}, {a[1]} @ {a[2]})"
    if name == "place_single":
        return f"place_single({a[0]}, {a[1]} -> {a[2]})"
    if name == "bimanual_pick":
        return f"bimanual_pick({a[0]} @ {a[1]})"
    if name == "whole_body_bimanual_transport":
        bp1, bp2 = a[1], a[2]
        return f"wb_bimanual_transport({a[0]}: ({bp1[0]:.2f},{bp1[1]:.2f})->({bp2[0]:.2f},{bp2[1]:.2f}))"
    if name == "bimanual_place":
        return f"bimanual_place({a[0]} -> {a[1]})"
    if name == "dynamic_pick_stationary":
        t_info = a[6]
        t_str = f"t={t_info[2]:.1f}s" if isinstance(t_info, tuple) and len(t_info) >= 3 else ""
        return f"dyn_pick_stat({a[0]}, {a[1]} @ {a[2]}, {t_str})"
    if name == "dynamic_pick_moving":
        t_info = a[7]
        t_str = f"t={t_info[2]:.1f}s" if isinstance(t_info, tuple) and len(t_info) >= 3 else ""
        return f"dyn_pick_moving({a[0]}, {a[1]} @ {a[2]}, {t_str})"
    if name == "load_conveyor":
        return f"load_conveyor({a[0]}, {a[1]} -> {a[2]})"
    if name == "parallel_dual_place":
        s1, s2 = a[0], a[1]
        return f"parallel_dual_place({s1.args[0]}:{s1.args[1]}->{s1.args[2]} || {s2.args[0]}:{s2.args[1]}->{s2.args[2]})"
    if name == "parallel_dual_pick":
        s1, s2 = a[0], a[1]
        return f"parallel_dual_pick({s1.args[0]}:{s1.args[1]}@{s1.args[2]} || {s2.args[0]}:{s2.args[1]}@{s2.args[2]})"
    return f"{name}({', '.join(str(x) for x in a[:4])})"


def parallelize_dual_arm_plan(
    env: MobileDualPandaEnv,
    plan: list[SymbolicPlanStep],
) -> tuple[list[SymbolicPlanStep], int]:
    """Merge adjacent disjoint-arm actions at the same base stance when verified collision-free.

    Inspects consecutive ``(place_single, place_single)`` or ``(pick_single, pick_single)``
    steps on opposite arms (``left`` vs ``right``) sharing the exact same base pose.
    Verifies simultaneous dual-arm motion feasibility via ``plan_parallel_dual_arm_motion``
    (checking arm-arm separation >= 4 cm across the full synchronized trajectory); if
    collision-free, emits a single parallel macro-step; otherwise preserves alternating order.
    """
    scheduled: list[SymbolicPlanStep] = []
    merged_count = 0
    i = 0
    while i < len(plan):
        if i + 1 < len(plan):
            s1, s2 = plan[i], plan[i + 1]
            if (
                s1.name == s2.name
                and s1.name in ("place_single", "pick_single")
                and str(s1.args[0]) != str(s2.args[0])
                and s1.args[3] == s2.args[3]  # identical base stance token
                and str(s1.args[2]) != str(s2.args[2])  # distinct slots
            ):
                bp_tok = s1.args[3]
                bp = BasePose(float(bp_tok[0]), float(bp_tok[1]), float(bp_tok[2]))
                raw_l = s1.args[5] if str(s1.args[0]) == "left" else s2.args[5]
                raw_r = s2.args[5] if str(s2.args[0]) == "right" else s1.args[5]
                q_l = np.asarray(raw_l.value if hasattr(raw_l, "value") else raw_l, dtype=float)
                q_r = np.asarray(raw_r.value if hasattr(raw_r, "value") else raw_r, dtype=float)
                q_l0 = np.asarray(env.config.left_home_pose, dtype=float)
                q_r0 = np.asarray(env.config.right_home_pose, dtype=float)
                dual_traj = plan_parallel_dual_arm_motion(
                    env,
                    bp,
                    q_l0,
                    q_r0,
                    q_l,
                    q_r,
                    ignored_bodies=(str(s1.args[1]), str(s2.args[1])),
                )
                if dual_traj.success:
                    par_name = "parallel_dual_place" if s1.name == "place_single" else "parallel_dual_pick"
                    scheduled.append(
                        SymbolicPlanStep(
                            name=par_name,
                            args=(s1, s2, dual_traj),
                            arms=("left", "right"),
                            roles={"left": s1.name, "right": s2.name},
                        )
                    )
                    merged_count += 1
                    i += 2
                    continue
        scheduled.append(plan[i])
        i += 1
    return scheduled, merged_count


class UnifiedMobileTAMPPlanner:
    """Single unified PDDLStream TAMP planner shared by all mobile dual-arm scenarios."""

    def __init__(
        self,
        env: MobileDualPandaEnv,
        wm: MobileWorldModel,
        *,
        obs_map: MobileObstacleMap | None = None,
        estimator: ConveyorStateEstimator | None = None,
    ):
        self.env = env
        self.wm = wm
        self.obs_map = obs_map or MobileObstacleMap(env.config)
        self.estimator = estimator or ConveyorStateEstimator()

    def build_problem(self, goal_spec: MobileGoalSpec) -> SymbolicProblem:
        """Construct a fresh symbolic problem from live ``MobileWorldModel`` state."""
        if self.env.config.conveyors:
            self.estimator.sync_from_env(self.env, self.wm)

        bp_tok = _bp_to_tok(self.wm.base_pose())
        states = self.wm.snapshot_object_states()
        objects_info: dict[str, dict[str, Any]] = {}
        holding: dict[str, tuple[str, Any] | None] = {"left": None, "right": None}
        coholding: tuple[str, Any, Any, Any] | None = None

        for name, st in states.items():
            objects_info[name] = {
                "single_graspable": st.single_graspable,
                "bimanual_capable": st.bimanual_capable,
                "slot": st.slot,
                "conveyor": st.conveyor,
            }
            if st.held_by == "both":
                hl, hr, rel = self.wm.bimanual_grasp_hand_poses(name, st.pose, self.wm.base_pose().yaw)
                coholding = (
                    name,
                    ("bimanual_grasp", "left", name, "handle"),
                    ("bimanual_grasp", "right", name, "handle"),
                    _pose_to_tok(rel),
                )
            elif st.held_by in ("left", "right"):
                holding[st.held_by] = (name, ("single_grasp", st.held_by, name, "y"))

        hand_empty = {
            arm: (holding[arm] is None and coholding is None) for arm in ("left", "right")
        }
        # Compute downstream-first urgency order on each moving conveyor (purely from live geometry & belt direction)
        conveyor_orders: dict[str, list[str]] = {}
        for cname, conv in self.env.config.conveyors.items():
            d_hat = conv.direction_xy()
            c_xy = conv.center_xy()
            belt_objs = [n for n, st in states.items() if st.conveyor == cname]
            belt_objs.sort(
                key=lambda n: float(np.dot(states[n].pose.position[:2] - c_xy, d_hat)),
                reverse=True,
            )
            conveyor_orders[cname] = belt_objs
        return build_mobile_symbolic_problem(
            base_pose_token=bp_tok,
            slots=list(self.wm.slots.keys()),
            conveyors=list(self.wm.conveyors.keys()),
            objects_info=objects_info,
            hand_empty=hand_empty,
            holding=holding,
            coholding=coholding,
            goal_spec=goal_spec,
            conveyor_orders=conveyor_orders,
        )

    def plan(
        self,
        goal_spec: MobileGoalSpec,
        *,
        max_time: float = 20.0,
        max_complexity: int = 5,
        algorithm: str = "adaptive",
        enable_parallelize: bool = True,
        force_moving_objects: set[str] | None = None,
        seed: int = 0,
    ) -> tuple[TAMPResult, MobileTAMPPlanSummary]:
        """Solve the unified mobile TAMP problem via PDDLStream + Fast Downward."""
        ensure_pddlstream_path()
        from pddlstream.algorithms.meta import solve
        from pddlstream.language.constants import PDDLProblem

        t0 = time.perf_counter()
        problem = self.build_problem(goal_spec)
        tracker = StreamTracker(deadline_s=time.monotonic() + max_time)
        goal_objs = set(goal_spec.object_slots) | set(goal_spec.object_conveyors)
        stream_map = build_mobile_stream_map(
            self.env,
            self.wm,
            self.obs_map,
            estimator=self.estimator,
            tracker=tracker,
            allowed_dynamic_modes=goal_spec.allowed_dynamic_modes,
            goal_objects=goal_objs,
            force_moving_objects=force_moving_objects,
            seed=seed,
        )

        pddl_problem = PDDLProblem(
            problem.domain_pddl,
            {"left": "left", "right": "right", "belt_end": "belt_end"},
            problem.stream_pddl,
            stream_map,
            problem.init,
            problem.goal,
        )
        with _temp_cwd():
            plan, cost, _evals = solve(
                pddl_problem,
                algorithm=algorithm,
                planner="ff-wastar2",
                unit_costs=False,
                max_time=max_time,
                max_complexity=max_complexity,
                search_sample_ratio=0.15,
                verbose=False,
            )
        elapsed = time.perf_counter() - t0

        if plan is not None:
            raw_steps: list[SymbolicPlanStep] = []
            for act in plan:
                if act.name == "complete_conveyor_intake":
                    continue
                step = tag_action_roles(act.name, tuple(act.args), MOBILE_ACTION_ROLES)
                # Coalesce consecutive empty-handed move_base detours (A->B, B->C) into direct A->C
                if step.name == "move_base" and raw_steps and raw_steps[-1].name == "move_base":
                    bp_start_tok = raw_steps[-1].args[0]
                    bp_end_tok = step.args[2]
                    if bp_start_tok == bp_end_tok:
                        raw_steps.pop()
                        continue
                    bt_direct = plan_base_path(
                        BasePose(*bp_start_tok), BasePose(*bp_end_tok), self.obs_map, carrying_crate=False
                    )
                    if bt_direct is not None:
                        from .streams import StreamHandle
                        raw_steps[-1] = tag_action_roles(
                            "move_base",
                            (bp_start_tok, StreamHandle(f"bt_{bp_start_tok}_{bp_end_tok}", bt_direct), bp_end_tok),
                            MOBILE_ACTION_ROLES,
                        )
                        continue
                raw_steps.append(step)
            if enable_parallelize:
                scheduled, n_par = parallelize_dual_arm_plan(self.env, raw_steps)
            else:
                scheduled, n_par = list(raw_steps), 0

            res = TAMPResult(
                solved=True,
                plan=scheduled,
                cost=float(cost),
                domain_version=problem.domain_version,
                elapsed_s=elapsed,
                reachability=None,
                failure=None,
                stream_stats=tracker.summary(),
            )
            summary = MobileTAMPPlanSummary(
                solved=True,
                elapsed_s=elapsed,
                cost=float(cost),
                raw_steps=[format_plan_step(s) for s in raw_steps],
                scheduled_steps=[format_plan_step(s) for s in scheduled],
                parallelized_pairs=n_par,
                stream_stats=tracker.summary(),
            )
            return res, summary

        failed = tracker.failed_streams()
        ftype = "stream_exhausted" if failed else "timeout"
        failure = FailureEvidence(
            source="planner",
            type=ftype,
            scope={"domain_version": problem.domain_version, "arms": ["left", "right"]},
            failed_streams=failed,
            budgets={"planner_time_s": max_time},
            evidence_strength="statistical",
            domain_note=f"mobile PDDLStream failed after {elapsed:.2f}s",
        )
        res = TAMPResult(
            solved=False,
            plan=[],
            cost=float("inf"),
            domain_version=problem.domain_version,
            elapsed_s=elapsed,
            reachability=None,
            failure=failure,
            stream_stats=tracker.summary(),
        )
        summary = MobileTAMPPlanSummary(
            solved=False,
            elapsed_s=elapsed,
            cost=float("inf"),
            raw_steps=[],
            scheduled_steps=[],
            parallelized_pairs=0,
            stream_stats=tracker.summary(),
            failure_reason=f"{ftype}:{failed[:2]}",
        )
        return res, summary

    def replan_online(
        self,
        remaining_goal: MobileGoalSpec,
        *,
        max_time: float = 12.0,
        enable_parallelize: bool = True,
        seed: int = 1,
    ) -> tuple[TAMPResult, MobileTAMPPlanSummary]:
        """Re-observe live world & conveyor estimates and re-solve from current state."""
        return self.plan(
            remaining_goal,
            max_time=max_time,
            enable_parallelize=enable_parallelize,
            seed=seed,
        )
