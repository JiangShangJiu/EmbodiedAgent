"""Macro-action and compiled DSL skill executor with boundary replanning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..environment.dual_panda import Pose
from ..harness.protocols import PrimitiveExecutor
from ..planning.motion.dual_arm_ik import FINGERTIP_OFFSET_Z, hand_pose_from_grasp_pose
from ..planning.motion.dual_arm_motion import ArmTrajectory, DualArmTrajectory, plan_dual_arm_carry_trajectory
from ..planning.symbolic.domain import SymbolicPlanStep
from ..planning.symbolic.reachability import FailureEvidence
from ..skills.compiler import CompiledSkill
from ..world_model.predicates import WorldModel, _q_normalize, _q_rotate, relative_pose
from .primitives import PrimitiveResult


def eval_expr_ast(expr: Any, bindings: dict[str, Any], wm: WorldModel) -> Any:
    """Evaluate a DSL v2 structured expression AST against runtime bindings."""
    if not isinstance(expr, dict) or "op" not in expr:
        if isinstance(expr, str) and expr in bindings:
            return bindings[expr]
        return expr
    op = expr["op"]
    args = [eval_expr_ast(a, bindings, wm) for a in expr.get("args", [])]
    if op == "pre_grasp":
        g = _resolve_pose_or_grasp(args[0], bindings, wm)
        d = float(args[1]) if len(args) > 1 else 0.06
        off = _q_rotate(g.quaternion, np.array([0.0, 0.0, -d]))
        return Pose(g.position + off, g.quaternion)
    if op == "retreat":
        g = _resolve_pose_or_grasp(args[0], bindings, wm)
        d = float(args[1]) if len(args) > 1 else 0.05
        return np.array([0.0, 0.0, d])
    if op == "approach":
        g = _resolve_pose_or_grasp(args[0], bindings, wm)
        d = float(args[1]) if len(args) > 1 else 0.03
        off = _q_rotate(g.quaternion, np.array([0.0, 0.0, d]))
        return Pose(g.position + off, g.quaternion)
    if op == "toward_object":
        obj = str(args[0])
        opose = wm.object_pose(obj)
        return opose.position
    if op == "relative":
        p1 = _resolve_pose_or_grasp(args[0], bindings, wm)
        p2 = _resolve_pose_or_grasp(args[1], bindings, wm)
        return relative_pose(p1, p2)
    if op == "interpolate":
        p1 = _resolve_pose_or_grasp(args[0], bindings, wm)
        p2 = _resolve_pose_or_grasp(args[1], bindings, wm)
        s = float(args[2])
        return Pose((1.0 - s) * p1.position + s * p2.position, p1.quaternion)
    if op == "offset_world":
        p = _resolve_pose_or_grasp(args[0], bindings, wm)
        return Pose(p.position + np.array([float(args[1]), float(args[2]), float(args[3])]), p.quaternion)
    raise ValueError(f"unsupported expression op {op!r}")


def _resolve_pose_or_grasp(val: Any, bindings: dict[str, Any], wm: WorldModel) -> Pose:
    if isinstance(val, Pose):
        return val
    if isinstance(val, tuple) and len(val) >= 10 and val[0] == "bimanual_grasp":
        # ('bimanual_grasp', arm, o, ox, oy, oz, qw, qx, qy, qz)
        obj = str(val[2])
        opose = wm.object_pose(obj)
        off_obj = np.asarray(val[3:6], dtype=float)
        hq = np.asarray(val[6:10], dtype=float)
        tip_pos = opose.position + _q_rotate(opose.quaternion, off_obj)
        return hand_pose_from_grasp_pose(tip_pos, hq)
    if isinstance(val, tuple) and len(val) >= 11 and val[0] == "grasp":
        obj = str(val[2])
        opose = wm.object_pose(obj)
        off_obj = np.asarray(val[4:7], dtype=float)
        hq = np.asarray(val[7:11], dtype=float)
        return hand_pose_from_grasp_pose(opose.position + off_obj, hq)
    if isinstance(val, tuple) and len(val) == 7:
        return Pose(np.asarray(val[:3], dtype=float), np.asarray(val[3:7], dtype=float))
    raise ValueError(f"cannot resolve pose/grasp from {val!r}")


@dataclass
class ExecutionResult:
    success: bool
    steps_executed: int
    per_step: list[dict[str, Any]] = field(default_factory=list)
    replan_required: bool = False
    failure: FailureEvidence | None = None
    coordination: dict[str, Any] = field(default_factory=dict)


class SkillExecutor:
    """Executes TAMP macro-action plans and monitors action-boundary effects."""

    def __init__(self, runner: PrimitiveExecutor, wm: WorldModel):
        self.runner = runner
        self.wm = wm

    def execute_plan(
        self,
        plan: list[SymbolicPlanStep],
        *,
        domain_version: str = "d0001",
        compiled_skills: dict[str, CompiledSkill] | None = None,
        current_domain_version_fn: Any | None = None,
        inject_miss_grasp: bool = False,
        inject_fault_step: int | None = None,
        use_internal_force_control: bool = True,
        use_rel_constraint: bool = True,
    ) -> ExecutionResult:
        compiled_skills = compiled_skills or {}
        per_step: list[dict[str, Any]] = []
        max_rel_m = 0.0
        max_rel_deg = 0.0
        max_tilt = 0.0
        max_f_int = 0.0
        max_force = 0.0
        max_slip = 0.0

        for idx, step in enumerate(plan):
            # Invalidate remaining plan at macro-action boundary if domain updated.
            if current_domain_version_fn is not None:
                latest_ver = current_domain_version_fn()
                if latest_ver != domain_version:
                    return ExecutionResult(
                        success=False,
                        steps_executed=idx,
                        per_step=per_step,
                        replan_required=True,
                        failure=FailureEvidence(
                            source="executor",
                            type="execution_failure",
                            scope={"domain_version": domain_version},
                            step={"action": step.name, "index": idx},
                            domain_note=f"plan invalidated at macro boundary ({domain_version} -> {latest_ver})",
                        ),
                    )

            res = self._execute_step(
                step,
                idx=idx,
                compiled_skills=compiled_skills,
                inject_miss_grasp=inject_miss_grasp,
                inject_fault_step=inject_fault_step,
                use_internal_force_control=use_internal_force_control,
                use_rel_constraint=use_rel_constraint,
            )
            max_rel_m = max(max_rel_m, res.rel_pose_error_m)
            max_rel_deg = max(max_rel_deg, res.rel_ori_error_deg)
            max_tilt = max(max_tilt, res.max_tilt_deg)
            max_f_int = max(max_f_int, res.internal_force_n)
            max_force = max(max_force, res.max_force_n)
            max_slip = max(max_slip, res.slip_m)
            per_step.append(
                {
                    "index": idx,
                    "action": step.name,
                    "arms": list(step.arms),
                    "status": res.status,
                    "max_force_n": res.max_force_n,
                    "rel_pose_error_m": res.rel_pose_error_m,
                    "rel_ori_error_deg": res.rel_ori_error_deg,
                    "internal_force_n": res.internal_force_n,
                    "max_tilt_deg": res.max_tilt_deg,
                    "slip_m": res.slip_m,
                }
            )
            if res.status in ("safety_stop", "guard_triggered", "timeout"):
                ftype = "safety_stop" if res.status == "safety_stop" else "execution_failure"
                return ExecutionResult(
                    success=False,
                    steps_executed=idx + 1,
                    per_step=per_step,
                    replan_required=(ftype == "execution_failure"),
                    failure=FailureEvidence(
                        source="safety_monitor" if ftype == "safety_stop" else "executor",
                        type=ftype,
                        scope={"domain_version": domain_version, "arms": list(step.arms)},
                        step={"action": step.name, "primitive": res.primitive, "index": idx},
                        coordination={
                            "rel_pose_error_m": max_rel_m,
                            "rel_ori_error_deg": max_rel_deg,
                            "internal_force_n": max_f_int,
                            "slip_m": max_slip,
                            "sync_error_ms": res.sync_error_ms,
                            "load_share": res.load_share,
                        },
                        measured={
                            "max_force_n": max_force,
                            "max_tilt_deg": max_tilt,
                            "slip_m": max_slip,
                        },
                        evidence_strength="measured",
                        domain_note=res.message,
                    ),
                    coordination={
                        "rel_pose_error_m": max_rel_m,
                        "rel_ori_error_deg": max_rel_deg,
                        "internal_force_n": max_f_int,
                        "max_tilt_deg": max_tilt,
                        "slip_m": max_slip,
                    },
                )

        return ExecutionResult(
            success=True,
            steps_executed=len(plan),
            per_step=per_step,
            coordination={
                "rel_pose_error_m": max_rel_m,
                "rel_ori_error_deg": max_rel_deg,
                "internal_force_n": max_f_int,
                "max_tilt_deg": max_tilt,
                "slip_m": max_slip,
            },
        )

    def _execute_step(
        self,
        step: SymbolicPlanStep,
        *,
        idx: int,
        compiled_skills: dict[str, CompiledSkill],
        inject_miss_grasp: bool,
        inject_fault_step: int | None,
        use_internal_force_control: bool,
        use_rel_constraint: bool,
    ) -> PrimitiveResult:
        name = step.name
        args = step.args

        if name == "move_arm":
            arm, _q1, traj, _q2 = args
            return self.runner.move_to_pose(str(arm), traj, timeout_s=8.0)

        if name == "pick":
            arm, obj, _p, g, _q = args
            arm_s = str(arm)
            obj_s = str(obj)
            if inject_miss_grasp:
                # Offset slightly above object so fingers close in air; WorldModel.holding stays False!
                g_pose = _resolve_pose_or_grasp(g, {}, self.wm)
                miss_pose = Pose(g_pose.position + np.array([0.0, 0.0, 0.08]), g_pose.quaternion)
                mv = self.runner.move_to_pose(arm_s, miss_pose, use_rrt=False, ignored_bodies=(obj_s,))
                if mv.status != "success":
                    return mv
                return self.runner.grasp(arm_s, obj_s)
            g_pose = _resolve_pose_or_grasp(g, {}, self.wm)
            mv = self.runner.move_to_pose(arm_s, g_pose, use_rrt=False, ignored_bodies=(obj_s,))
            if mv.status != "success":
                return mv
            gr = self.runner.grasp(arm_s, obj_s)
            if gr.status != "success":
                return gr
            # Lift slightly above table before transport
            return self.runner.move_relative(arm_s, np.array([0.0, 0.0, 0.06]), timeout_s=3.0)

        if name == "place":
            arm, obj, p, g, _q = args
            arm_s = str(arm)
            obj_s = str(obj)
            p_pose = _resolve_pose_or_grasp(p, {}, self.wm)
            hq = np.asarray(g[7:11], dtype=float)
            hand_tgt = hand_pose_from_grasp_pose(p_pose.position + np.array([0.0, 0.0, 0.01]), hq)
            mv = self.runner.move_to_pose(arm_s, hand_tgt, use_rrt=False, ignored_bodies=(obj_s,))
            if mv.status != "success":
                return mv
            rel = self.runner.release((arm_s,))
            if rel.status != "success":
                return rel
            return self.runner.move_relative(arm_s, np.array([0.0, 0.0, 0.08]), timeout_s=3.0)

        if name == "cohold":
            obj, a1, a2, g1, g2, rel, _q1, _q2 = args
            hl = _resolve_pose_or_grasp(g1 if str(a1) == "left" else g2, {}, self.wm)
            hr = _resolve_pose_or_grasp(g2 if str(a2) == "right" else g1, {}, self.wm)
            rel_p = _resolve_pose_or_grasp(rel, {}, self.wm)
            return self.runner.cohold(str(obj), hl, hr, rel_pose=rel_p)

        if name == "coupled_move":
            obj, _a1, _a2, _p1, _p2, _g1, _g2, rel, t1, t2 = args
            rel_p = _resolve_pose_or_grasp(rel, {}, self.wm)
            return self.runner.bimanual_move(
                str(obj),
                t1,
                t2,
                rel_pose=rel_p,
                inject_fault_step=inject_fault_step,
                use_internal_force_control=use_internal_force_control,
                use_rel_constraint=use_rel_constraint,
            )

        if name == "release_both":
            _obj, a1, a2, _g1, _g2 = args
            return self.runner.release((str(a1), str(a2)))

        if name == "release_one":
            arm, _obj, _a1, _a2, _g1, _g2 = args
            return self.runner.release((str(arm),))

        if name == "handover":
            obj, a_giver, a_receiver, _p, _g1, g2, _rel, _q1, _q2 = args
            hr = _resolve_pose_or_grasp(g2, {}, self.wm)
            return self.runner.handover(str(obj), str(a_giver), str(a_receiver), hr)

        if name in compiled_skills:
            return self._execute_compiled_skill(
                compiled_skills[name],
                args,
                inject_fault_step=inject_fault_step,
                use_internal_force_control=use_internal_force_control,
                use_rel_constraint=use_rel_constraint,
            )

        return PrimitiveResult(
            status="guard_triggered",
            primitive=name,
            arms=step.arms or ("left",),
            message=f"unknown_action:{name}",
        )

    def _execute_compiled_skill(
        self,
        compiled: CompiledSkill,
        args: tuple[Any, ...],
        *,
        inject_fault_step: int | None = None,
        use_internal_force_control: bool = True,
        use_rel_constraint: bool = True,
    ) -> PrimitiveResult:
        bindings = {p.name: val for p, val in zip(compiled.skill.parameters, args)}
        obj_name = next((str(bindings[p.name]) for p in compiled.skill.parameters if p.type == "movable"), None)
        last_res = PrimitiveResult(status="success", primitive=compiled.skill.name, arms=("left", "right"))
        agg_force = 0.0
        agg_rel_m = 0.0
        agg_rel_deg = 0.0
        agg_tilt = 0.0
        agg_f_int = 0.0
        agg_slip = 0.0
        agg_sync = 0.0

        for call in compiled.execution:
            prim = call["primitive"]
            arms = tuple(call["arms"])
            frame = call["frame"]
            timeout_s = float(call["timeout_s"])

            if prim == "MoveToPose":
                raw_target = call.get("target")
                tgt = eval_expr_ast(raw_target, bindings, self.wm)
                if not isinstance(tgt, Pose):
                    tgt = _resolve_pose_or_grasp(tgt, bindings, self.wm)
                is_pre_or_retreat = isinstance(raw_target, dict) and raw_target.get("op") in ("pre_grasp", "retreat")
                ignored = () if is_pre_or_retreat else ((obj_name,) if obj_name else ())
                last_res = self.runner.move_to_pose(
                    arms[0], tgt, frame=frame, timeout_s=timeout_s, ignored_bodies=ignored
                )
            elif prim == "MoveRelative":
                off = eval_expr_ast(call.get("offset") or call.get("target"), bindings, self.wm)
                last_res = self.runner.move_relative(arms[0], np.asarray(off, dtype=float), frame=frame, timeout_s=timeout_s)
            elif prim == "MoveJoint":
                q_t = eval_expr_ast(call.get("target"), bindings, self.wm)
                last_res = self.runner.move_joint(arms[0], np.asarray(q_t, dtype=float), frame=frame, timeout_s=timeout_s)
            elif prim == "Grasp":
                last_res = self.runner.grasp(arms[0], obj_name or "", frame=frame, timeout_s=timeout_s)
            elif prim == "Release":
                last_res = self.runner.release(arms, frame=frame, timeout_s=timeout_s)
            elif prim == "Cohold":
                tgts = call.get("targets", {})
                hl = _resolve_pose_or_grasp(eval_expr_ast(tgts.get("left"), bindings, self.wm), bindings, self.wm)
                hr = _resolve_pose_or_grasp(eval_expr_ast(tgts.get("right"), bindings, self.wm), bindings, self.wm)
                rel_p = _resolve_pose_or_grasp(eval_expr_ast(call.get("relative_pose"), bindings, self.wm), bindings, self.wm)
                f_int = float(call.get("internal_force_n") if call.get("internal_force_n") is not None else 35.0)
                last_res = self.runner.cohold(obj_name or "tray", hl, hr, rel_pose=rel_p, internal_force_n=f_int, frame=frame, timeout_s=timeout_s)
            elif prim == "BimanualMove":
                tgts = call.get("targets", {})
                tl = eval_expr_ast(tgts.get("left"), bindings, self.wm)
                tr = eval_expr_ast(tgts.get("right"), bindings, self.wm)
                rel_v = call.get("maintain", {}).get("value") if isinstance(call.get("maintain"), dict) else call.get("relative_pose")
                rel_p = _resolve_pose_or_grasp(eval_expr_ast(rel_v, bindings, self.wm), bindings, self.wm) if rel_v else None
                last_res = self.runner.bimanual_move(
                    obj_name or "tray",
                    tl,
                    tr,
                    rel_pose=rel_p,
                    frame=frame,
                    timeout_s=timeout_s,
                    inject_fault_step=inject_fault_step,
                    use_internal_force_control=use_internal_force_control,
                    use_rel_constraint=use_rel_constraint,
                )
            elif prim == "MaintainRelativePose":
                rel_p = _resolve_pose_or_grasp(eval_expr_ast(call.get("target"), bindings, self.wm), bindings, self.wm)
                dur_s = float(call.get("duration_s") if call.get("duration_s") is not None else 0.3)
                last_res = self.runner.maintain_relative_pose(rel_p, duration_s=dur_s, frame=frame, timeout_s=timeout_s)
            elif prim == "EstablishContact":
                direction = eval_expr_ast(call.get("direction"), bindings, self.wm)
                f_thr = float(call.get("force_threshold") if call.get("force_threshold") is not None else 0.4)
                last_res = self.runner.establish_contact(arms[0], np.asarray(direction, dtype=float), force_threshold_n=f_thr, frame=frame, timeout_s=timeout_s)
            elif prim == "CompliantMove":
                tgt = _resolve_pose_or_grasp(eval_expr_ast(call.get("target"), bindings, self.wm), bindings, self.wm)
                max_fn = float(call.get("max_force_n") if call.get("max_force_n") is not None else 20.0)
                last_res = self.runner.compliant_move(arms[0], tgt.position, tgt.quaternion, max_force_n=max_fn, frame=frame, timeout_s=timeout_s)
            elif prim == "ApplyWrench":
                last_res = self.runner.apply_wrench(arms, str(call.get("mode") or "internal"), np.asarray(call.get("wrench") or [0]*6, dtype=float), frame=frame, timeout_s=timeout_s)
            elif prim == "MaintainConstraint":
                last_res = self.runner.maintain_constraint(str(call.get("constraint") or "relative_pose"), frame=frame, timeout_s=timeout_s)
            elif prim == "Handover":
                giver = str(arms[0]) if len(arms) >= 1 else "left"
                receiver = str(arms[1]) if len(arms) >= 2 else "right"
                tgt = _resolve_pose_or_grasp(eval_expr_ast(call.get("target"), bindings, self.wm), bindings, self.wm)
                last_res = self.runner.handover(obj_name or "peg", giver, receiver, tgt, frame=frame, timeout_s=timeout_s)
            elif prim == "Wait":
                dur_w = float(call.get("duration_s") if call.get("duration_s") is not None else 0.3)
                last_res = self.runner.wait(arms, duration_s=dur_w, frame=frame, timeout_s=timeout_s)
            elif prim == "Observe":
                last_res = self.runner.observe(arms, frame=frame, timeout_s=timeout_s)
            else:
                return PrimitiveResult(status="guard_triggered", primitive=prim, arms=arms, message=f"unknown_primitive:{prim}")

            agg_force = max(agg_force, last_res.max_force_n)
            if prim in ("BimanualMove", "MaintainRelativePose", "MaintainConstraint", "Handover"):
                agg_rel_m = max(agg_rel_m, last_res.rel_pose_error_m)
                agg_rel_deg = max(agg_rel_deg, last_res.rel_ori_error_deg)
                agg_tilt = max(agg_tilt, last_res.max_tilt_deg)
                agg_slip = max(agg_slip, last_res.slip_m)
                agg_sync = max(agg_sync, last_res.sync_error_ms)
            if last_res.internal_force_n > 0.0:
                agg_f_int = last_res.internal_force_n

            if last_res.status not in ("success", "guard_triggered") or (prim != "EstablishContact" and last_res.status != "success"):
                last_res.max_force_n = agg_force
                last_res.rel_pose_error_m = agg_rel_m
                last_res.rel_ori_error_deg = agg_rel_deg
                last_res.max_tilt_deg = agg_tilt
                last_res.internal_force_n = agg_f_int
                last_res.slip_m = agg_slip
                return last_res

        last_res.max_force_n = agg_force
        last_res.rel_pose_error_m = agg_rel_m
        last_res.rel_ori_error_deg = agg_rel_deg
        last_res.max_tilt_deg = agg_tilt
        last_res.internal_force_n = agg_f_int
        last_res.slip_m = agg_slip
        last_res.sync_error_ms = agg_sync
        return last_res
