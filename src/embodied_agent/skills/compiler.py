"""Static compiler / L0 checks for skill candidates.

This is intentionally a *static* layer: it does not execute the skill.  It checks
schema-level semantics that the Pydantic models cannot express (predicate kinds,
stream certification, target connectivity, arm roles, load sharing, limits).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from ..config import GlobalLimits
from ..world_model.predicates import (
    NON_EFFECTABLE,
    POSITIVE_ONLY,
    PREDICATE_SPECS,
    PredicateKind,
    _q_angle,
    _q_conj,
    _q_mul,
    _q_normalize,
)
from .schema import (
    ALL_PRIMITIVES,
    CONTACT_PRIMITIVES,
    COORDINATED_PRIMITIVES,
    SkillSpec,
    validate_expr_ast,
)


@dataclass(frozen=True)
class Diagnostic:
    severity: str  # "error" | "warning"
    code: str
    message: str
    path: str = ""


@dataclass
class CompiledSkill:
    skill: SkillSpec
    pddl_action: str
    streams: list[dict[str, Any]]
    execution: list[dict[str, Any]]
    validation: dict[str, Any]
    diagnostics: list[Diagnostic] = field(default_factory=list)
    pddlstream_action: str = ""
    pddlstream_streams: str = ""


class CompileError(ValueError):
    def __init__(self, diagnostics: list[Diagnostic]):
        self.diagnostics = diagnostics
        super().__init__("; ".join(d.message for d in diagnostics))


REQUIRED_STATIC = {"schema", "types", "predicates", "arms_bound", "sync_declared"}
REQUIRED_GEOMETRIC = {"ik_both", "closed_chain_ik", "arm_arm_collision"}


class StaticCompiler:
    def __init__(
        self,
        limits: GlobalLimits | None = None,
        sampler_catalog: dict[str, dict[str, Any]] | None = None,
    ):
        self.limits = limits
        self.sampler_catalog = sampler_catalog or {}

    # -------------------------------------------------------------- public
    def validate(self, skill: SkillSpec) -> list[Diagnostic]:
        out: list[Diagnostic] = []

        # Predicate kinds / polarity / effectability.
        for atom in skill.effects.add + skill.effects.del_:
            spec = PREDICATE_SPECS[atom.pred]
            if atom.pred in NON_EFFECTABLE:
                out.append(
                    Diagnostic("error", "non_effectable", f"{atom.pred} cannot appear in effects")
                )
            if spec.kind in (PredicateKind.STREAM_CERTIFIED, PredicateKind.DERIVED):
                out.append(
                    Diagnostic("error", "kind_effect", f"{atom.pred} ({spec.kind.value}) cannot be effected")
                )

        certified_by_skill = {
            a.pred for stream in skill.streams for a in stream.certified
        }
        for atom in skill.preconditions:
            spec = PREDICATE_SPECS[atom.pred]
            if spec.kind == PredicateKind.STREAM_CERTIFIED and atom.pred not in certified_by_skill:
                out.append(
                    Diagnostic(
                        "error",
                        "uncertified_precondition",
                        f"{atom.pred} is stream-certified but no stream in the skill certifies it",
                    )
                )

        # Every certified predicate binds exactly one stream, and no certified
        # predicate is used in a negative/effect position (effects checked above).
        for stream in skill.streams:
            seen = set()
            for atom in stream.certified:
                if atom.pred in seen:
                    out.append(
                        Diagnostic("error", "duplicate_cert", f"{stream.name}: duplicate {atom.pred}")
                    )
                seen.add(atom.pred)

        # Target connectivity: every stream param and action atom arg must be declared,
        # every continuous param in effects/execution must have a producer, and every
        # AST expression must use allowed ops and bound params.
        params = {p.name for p in skill.parameters}
        param_types = {p.name: p.type for p in skill.parameters}
        known_syms = params | {"left", "right"}
        for ctx, atoms in (
            ("preconditions", skill.preconditions),
            ("effects.add", skill.effects.add),
            ("effects.del", skill.effects.del_),
        ):
            for atom in atoms:
                for a in atom.args:
                    if a not in known_syms:
                        out.append(
                            Diagnostic("error", "unbound_param", f"{ctx}: {a!r} is not a declared parameter")
                        )
        for stream in skill.streams:
            for name in [*stream.inputs, *stream.outputs]:
                if name not in params:
                    out.append(
                        Diagnostic(
                            "error",
                            "unknown_stream_param",
                            f"{stream.name}: {name!r} is not a declared parameter",
                        )
                    )
            for atom in [*stream.domain, *stream.certified]:
                for a in atom.args:
                    if a not in known_syms:
                        out.append(
                            Diagnostic("error", "unbound_param", f"stream {stream.name}: {a!r} is unbound")
                        )
            stream_scope = set(stream.inputs) | set(stream.outputs) | {"left", "right"}
            for atom in stream.domain:
                spec = PREDICATE_SPECS.get(atom.pred)
                if spec is not None and spec.kind in (
                    PredicateKind.FLUENT,
                    PredicateKind.STREAM_CERTIFIED,
                ):
                    out.append(
                        Diagnostic(
                            "error",
                            "stream_domain_kind",
                            f"stream {stream.name}: domain predicate {atom.pred!r} "
                            "must be a static type fact (Pose/Movable/BimanualCapable/"
                            "Grasp/Region/Arm), not a fluent or certified fact",
                        )
                    )
                for a in atom.args:
                    if a not in stream_scope:
                        out.append(
                            Diagnostic(
                                "error",
                                "stream_domain_unbound",
                                f"stream {stream.name}: domain variable {a!r} is not in "
                                "inputs/outputs",
                            )
                        )

        pre_args = {a for atom in skill.preconditions for a in atom.args if a in params}
        stream_out_args = {a for s in skill.streams for a in s.outputs}
        stream_in_args = {a for s in skill.streams for a in s.inputs}
        stream_domain_args = {a for s in skill.streams for atom in s.domain for a in atom.args}
        continuous_types = {
            "pose",
            "grasp",
            "joint_config",
            "relative_pose",
            "cartesian_path",
            "trajectory",
            "contact",
        }
        produced = pre_args | stream_out_args | stream_domain_args | stream_in_args

        # Execution validation: primitives, AST ops/symbols, sync, speed, stiffness.
        used_exec_syms: set[str] = set()
        for i, call in enumerate(skill.execution):
            if call.primitive not in ALL_PRIMITIVES:
                out.append(Diagnostic("error", "unknown_primitive", f"execution[{i}]: unknown primitive {call.primitive!r}"))
            if call.primitive in CONTACT_PRIMITIVES and call.stiffness is None:
                out.append(Diagnostic("error", "contact_stiffness", f"execution[{i}] missing stiffness"))
            if call.max_speed_m_s is not None and self.limits is not None:
                if float(call.max_speed_m_s) > self.limits.max_ee_speed_free_m_s + 1e-12:
                    out.append(
                        Diagnostic(
                            "error",
                            "speed_limit",
                            f"execution[{i}] max_speed_m_s {call.max_speed_m_s} > {self.limits.max_ee_speed_free_m_s}",
                        )
                    )
            if call.primitive == "BimanualMove" and call.maintain is None and call.relative_pose is None:
                out.append(
                    Diagnostic("error", "unsynced_bimanual", f"execution[{i}] BimanualMove requires maintain or relative_pose")
                )
            if call.primitive in ("Cohold", "BimanualMove"):
                targets = call.targets if isinstance(call.targets, dict) else {}
                if not (targets.get("left") and targets.get("right")):
                    out.append(
                        Diagnostic(
                            "error",
                            "primitive_missing_field",
                            f"execution[{i}] {call.primitive} requires targets {{left, right}}",
                        )
                    )
            if call.primitive == "Cohold" and call.relative_pose is None:
                out.append(
                    Diagnostic(
                        "error",
                        "primitive_missing_field",
                        f"execution[{i}] Cohold requires relative_pose: rel",
                    )
                )
            if call.primitive == "BimanualMove" and isinstance(call.maintain, dict):
                if "rel" in call.maintain and "value" not in call.maintain:
                    out.append(
                        Diagnostic(
                            "error",
                            "primitive_missing_field",
                            f"execution[{i}] BimanualMove maintain must use "
                            "{{constraint: relative_pose, value: rel, tol: ...}}",
                        )
                    )
            for field_name in ("target", "targets", "offset", "relative_pose", "maintain", "direction"):
                val = getattr(call, field_name, None)
                if val is None:
                    continue
                for err in validate_expr_ast(val, params):
                    code = "unknown_ast_op" if err.startswith("unknown_ast_op:") else "unbound_param"
                    out.append(Diagnostic("error", code, f"execution[{i}].{field_name}: {err}"))
                _collect_symbols(val, params, used_exec_syms)

        used_total = pre_args | {a for atom in skill.effects.add + skill.effects.del_ for a in atom.args if a in params} | used_exec_syms
        for pname in used_total:
            if param_types.get(pname) in continuous_types and pname not in produced:
                out.append(
                    Diagnostic(
                        "error",
                        "target_connectivity",
                        f"continuous parameter {pname!r} has no precondition or stream producer",
                    )
                )
        for atom in skill.effects.add:
            for a in atom.args:
                if a in params and param_types.get(a) in continuous_types and a not in (pre_args | stream_out_args | stream_in_args):
                    out.append(
                        Diagnostic(
                            "error",
                            "target_connectivity",
                            f"effect parameter {a!r} in {atom.pred} is disconnected from preconditions/streams",
                        )
                    )
        for sout in stream_out_args:
            if sout not in used_total:
                out.append(
                    Diagnostic("error", "disconnected_stream_output", f"stream output {sout!r} is unused by action/execution")
                )

        # Arms & dual-arm synchronization check.
        used_arms = {a for call in skill.execution for a in call.arms}
        if skill.arms.mode == "both":
            if used_arms != {"left", "right"}:
                out.append(
                    Diagnostic("error", "arms_not_used", "arms.mode=both but execution does not use both arms")
                )
            has_coord = any(
                call.primitive in COORDINATED_PRIMITIVES and len(call.arms) == 2
                for call in skill.execution
            )
            has_explicit_sync = skill.sync is not None or any(call.sync is not None for call in skill.execution)
            if not (has_coord or has_explicit_sync):
                out.append(
                    Diagnostic(
                        "error",
                        "unsynced_bimanual",
                        "arms.mode=both requires a synchronized two-arm primitive or explicit sync declaration",
                    )
                )
        if skill.arms.mode in ("left", "right") and used_arms != {skill.arms.mode}:
            out.append(
                Diagnostic(
                    "error",
                    "arms_mismatch",
                    f"arms.mode={skill.arms.mode} but execution uses {sorted(used_arms)}",
                )
            )

        # Validation clauses.
        static = set(skill.validation.static)
        req_static = REQUIRED_STATIC if skill.arms.mode == "both" else (REQUIRED_STATIC - {"sync_declared"})
        missing = req_static - static
        if missing:
            out.append(Diagnostic("error", "missing_static", f"missing static checks {sorted(missing)}"))
        geometric = set(skill.validation.geometric)
        if skill.arms.mode == "both":
            missing_geo = REQUIRED_GEOMETRIC - geometric
            if missing_geo:
                out.append(Diagnostic("error", "missing_geometric", f"missing geometric checks {sorted(missing_geo)}"))
        else:
            if not (geometric & {"ik_both", "ik_single", "ik"}):
                out.append(Diagnostic("error", "missing_geometric", "missing single-arm ik geometric check"))

        # Effect coverage / tolerance.
        checked = {c.pred for c in skill.validation.effect.checks}
        effected = {a.pred for a in [*skill.effects.add, *skill.effects.del_]}
        missing = effected - checked - set(skill.validation.effect.coverage)
        if missing:
            out.append(Diagnostic("error", "effect_uncovered", f"unchecked effects {sorted(missing)}"))

        # Limits.
        if self.limits is not None:
            if skill.validation.physical.max_force_n > self.limits.max_contact_force_n:
                out.append(
                    Diagnostic(
                        "error",
                        "force_limit",
                        f"max_force_n {skill.validation.physical.max_force_n} > global {self.limits.max_contact_force_n}",
                    )
                )
            if_band = skill.validation.physical.internal_force_n
            if if_band is not None:
                lo_i = float(if_band.get("min", 0.0))
                hi_i = float(if_band.get("max", lo_i))
                if lo_i < 0.0 or hi_i < lo_i or hi_i > self.limits.max_contact_force_n:
                    out.append(
                        Diagnostic(
                            "error",
                            "internal_force_limit",
                            f"internal_force_n [{lo_i}, {hi_i}] outside [0, {self.limits.max_contact_force_n}]",
                        )
                    )
                for idx_c, call in enumerate(skill.execution):
                    if call.primitive == "Cohold" and call.internal_force_n is not None:
                        val = float(call.internal_force_n)
                        if not (lo_i <= val <= hi_i):
                            out.append(
                                Diagnostic(
                                    "error",
                                    "internal_force_limit",
                                    f"execution[{idx_c}] internal_force_n {val} outside [{lo_i}, {hi_i}]",
                                )
                            )

        # Load sharing must sum to one when declared (streams, skill, or calls).
        for tag, ls in [
            *[(s.name, s.params.get("load_share")) for s in skill.streams],
            ("skill", skill.load_share),
            *[(f"execution[{i}]", c.load_share) for i, c in enumerate(skill.execution)],
        ]:
            if ls is not None:
                try:
                    total = sum(float(v) for v in ls.values())
                except Exception:
                    out.append(Diagnostic("error", "load_share_shape", f"{tag}: bad load_share"))
                else:
                    if abs(total - 1.0) > 1e-6:
                        out.append(
                            Diagnostic("error", "load_share_sum", f"{tag}: load_share sums to {total}")
                        )

        # Sampler catalog: enum/range/default validation when provided.
        for stream in skill.streams:
            spec = self.sampler_catalog.get(stream.sampler)
            if spec is None:
                if self.sampler_catalog:
                    out.append(
                        Diagnostic("error", "unknown_sampler", f"unknown sampler {stream.sampler!r}")
                    )
                continue
            for pname, pvalue in stream.params.items():
                pspec = spec.get("params", {}).get(pname)
                if pspec is None:
                    out.append(
                        Diagnostic("warning", "unknown_sampler_param", f"{stream.sampler}.{pname} not in catalog")
                    )
                    continue
                enum = pspec.get("enum")
                if enum is not None and pvalue not in enum:
                    out.append(
                        Diagnostic("error", "sampler_enum", f"{stream.sampler}.{pname}={pvalue!r} not in {enum}")
                    )
                lo, hi = pspec.get("min"), pspec.get("max")
                if isinstance(pvalue, (int, float)):
                    if lo is not None and pvalue < lo:
                        out.append(Diagnostic("error", "sampler_range", f"{stream.sampler}.{pname} < {lo}"))
                    if hi is not None and pvalue > hi:
                        out.append(Diagnostic("error", "sampler_range", f"{stream.sampler}.{pname} > {hi}"))

        return out

    def compile(self, skill: SkillSpec) -> CompiledSkill:
        diagnostics = self.validate(skill)
        errors = [d for d in diagnostics if d.severity == "error"]
        if errors:
            raise CompileError(errors)
        compiled = CompiledSkill(
            skill=skill,
            pddl_action=self._pddl_action(skill),
            streams=[
                {
                    "name": s.name,
                    "domain": [a.model_dump() for a in s.domain],
                    "inputs": s.inputs,
                    "outputs": s.outputs,
                    "certified": [a.model_dump() for a in s.certified],
                    "sampler": s.sampler,
                    "params": s.params,
                }
                for s in skill.streams
            ],
            execution=[call.model_dump(by_alias=True) for call in skill.execution],
            validation=skill.validation.model_dump(),
            diagnostics=diagnostics,
        )
        pddl_act, pddl_st = _render_pddlstream(compiled)
        compiled.pddlstream_action = pddl_act
        compiled.pddlstream_streams = pddl_st
        return compiled

    # ------------------------------------------------------------- helpers
    def _pddl_action(self, skill: SkillSpec) -> str:
        params = " ".join(f"?{p.name} - {_pddl_type(p.type)}" for p in skill.parameters)
        pre = " ".join(_pddl_atom(a) for a in skill.preconditions) or "(and)"
        adds = " ".join(_pddl_atom(a) for a in skill.effects.add)
        dels = " ".join(f"(not {_pddl_atom(a)})" for a in skill.effects.del_)
        eff = f"(and {dels} {adds})".replace("  ", " ").strip()
        return (
            f"(:action {skill.name}\n"
            f"  :parameters ({params})\n"
            f"  :precondition (and {pre})\n"
            f"  :effect {eff})"
        )


def _collect_symbols(expr: Any, declared: set[str], out_syms: set[str]) -> None:
    if isinstance(expr, dict):
        if "op" in expr:
            for a in expr.get("args", []):
                _collect_symbols(a, declared, out_syms)
        else:
            for v in expr.values():
                _collect_symbols(v, declared, out_syms)
    elif isinstance(expr, list):
        for item in expr:
            _collect_symbols(item, declared, out_syms)
    elif isinstance(expr, str) and expr in declared:
        out_syms.add(expr)


def _render_pddlstream(compiled: CompiledSkill) -> tuple[str, str]:
    skill = compiled.skill
    param_names = {p.name for p in skill.parameters}
    params = " ".join(f"?{p.name}" for p in skill.parameters)
    obj_param = next((p.name for p in skill.parameters if p.type == "movable"), "o")
    guards: list[str] = []
    for p in skill.parameters:
        t = p.type
        if t == "movable":
            guards.append(f"(Movable ?{p.name})")
        elif t == "region":
            guards.append(f"(Region ?{p.name})")
        elif t == "surface":
            guards.append(f"(Surface ?{p.name})")
        elif t == "arm":
            guards.append(f"(Arm ?{p.name})")
        elif t == "pose":
            guards.append(f"(Pose ?{obj_param} ?{p.name})")
        elif t == "relative_pose":
            guards.append(f"(RelPose ?{p.name})")
        elif t in ("cartesian_path", "trajectory"):
            guards.append(f"(Traj ?{p.name})")
        elif t == "contact":
            guards.append(f"(Contact ?{obj_param} ?{p.name})")
        elif t == "grasp":
            arm_guess = "left" if "left" in p.name else ("right" if "right" in p.name else "left")
            if any(pp.type == "arm" for pp in skill.parameters):
                arm_var = "?" + next(pp.name for pp in skill.parameters if pp.type == "arm")
                guards.append(f"(Grasp {arm_var} ?{obj_param} ?{p.name})")
            else:
                guards.append(f"(Grasp {arm_guess} ?{obj_param} ?{p.name})")
        elif t == "joint_config":
            arm_guess = "left" if "left" in p.name else ("right" if "right" in p.name else "left")
            if any(pp.type == "arm" for pp in skill.parameters):
                arm_var = "?" + next(pp.name for pp in skill.parameters if pp.type == "arm")
                guards.append(f"(Conf {arm_var} ?{p.name})")
            else:
                guards.append(f"(Conf {arm_guess} ?{p.name})")

    def _uatom(pred: str, args: list[str]) -> str:
        toks = [f"?{a}" if a in param_names else a for a in args]
        return f"({pred} {' '.join(toks)})" if toks else f"({pred})"

    all_pre = guards + [_uatom(a.pred, a.args) for a in skill.preconditions]
    eff_atoms = (
        [f"(not {_uatom(a.pred, a.args)})" for a in skill.effects.del_]
        + [_uatom(a.pred, a.args) for a in skill.effects.add]
        + ["(increase (total-cost) 1)"]
    )
    stream_link_preds: list[str] = []
    st_blocks: list[str] = []
    for s in skill.streams:
        dom = [_uatom(a.pred, a.args) for a in s.domain]
        for inp in s.inputs:
            ptype = next((p.type for p in skill.parameters if p.name == inp), None)
            if ptype == "movable" and f"(Movable ?{inp})" not in dom:
                dom.insert(0, f"(Movable ?{inp})")
            elif ptype == "region" and f"(Region ?{inp})" not in dom:
                dom.insert(0, f"(Region ?{inp})")
            elif ptype == "arm" and f"(Arm ?{inp})" not in dom:
                dom.insert(0, f"(Arm ?{inp})")
        cert = [_uatom(a.pred, a.args) for a in s.certified]
        for out_name in s.outputs:
            ptype = next((p.type for p in skill.parameters if p.name == out_name), None)
            if ptype == "pose":
                cert.append(f"(Pose ?{obj_param} ?{out_name})")
            elif ptype == "grasp":
                arm_guess = "left" if "left" in out_name else ("right" if "right" in out_name else "left")
                cert.append(f"(Grasp {arm_guess} ?{obj_param} ?{out_name})")
            elif ptype == "relative_pose":
                cert.append(f"(RelPose ?{out_name})")
            elif ptype in ("cartesian_path", "trajectory"):
                cert.append(f"(Traj ?{out_name})")
            elif ptype == "joint_config":
                arm_guess = "left" if "left" in out_name else ("right" if "right" in out_name else "left")
                cert.append(f"(Conf {arm_guess} ?{out_name})")
        if s.inputs and s.outputs:
            safe_sname = s.name.replace("-", "_")
            link_atom = f"(StreamBind_{safe_sname} {' '.join(f'?{x}' for x in [*s.inputs, *s.outputs])})"
            cert.append(link_atom)
            stream_link_preds.append(link_atom)
        in_str = " ".join(f"?{x}" for x in s.inputs)
        out_str = " ".join(f"?{x}" for x in s.outputs)
        dom_str = f"(and {' '.join(dom)})" if len(dom) > 1 else (dom[0] if dom else "(and)")
        cert_str = f"(and {' '.join(cert)})" if len(cert) > 1 else (cert[0] if cert else "(and)")
        st_blocks.append(
            f"  (:stream {s.name}\n"
            f"    :inputs ({in_str})\n"
            f"    :domain {dom_str}\n"
            f"    :outputs ({out_str})\n"
            f"    :certified {cert_str})\n"
        )
    all_pre.extend(stream_link_preds)
    action_pddl = (
        f"  (:action {skill.name}\n"
        f"    :parameters ({params})\n"
        f"    :precondition (and {' '.join(all_pre)})\n"
        f"    :effect (and {' '.join(eff_atoms)}))\n"
    )
    return action_pddl, "\n".join(st_blocks)


def canonicalize_plan(
    plan: list[Any],
    *,
    alias_map: dict[str, str] | None = None,
) -> list[tuple[str, tuple[Any, ...]]]:
    """Normalize grounded symbolic steps to ``[(action_name, args_tuple), ...]``."""
    aliases = alias_map or {}
    out: list[tuple[str, tuple[Any, ...]]] = []
    for step in plan:
        if hasattr(step, "name") and hasattr(step, "args"):
            name = str(step.name)
            args = tuple(step.args)
        elif isinstance(step, (tuple, list)) and len(step) >= 2:
            name = str(step[0])
            args = tuple(step[1])
        else:
            raise ValueError(f"unsupported step format: {step!r}")
        name = aliases.get(name, name)
        out.append((name, args))
    return out


def _arg_equivalent(
    a: Any,
    b: Any,
    *,
    pos_tol_m: float,
    ori_tol_deg: float,
    q_tol_rad: float,
) -> tuple[bool, str]:
    if type(a) is not type(b) and not (
        isinstance(a, (int, float)) and isinstance(b, (int, float))
    ):
        # Handle Pose/trajectory objects or tuples uniformly when matching types
        pass
    if isinstance(a, str) or isinstance(b, str):
        return (a == b, "" if a == b else f"{a!r}!={b!r}")
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        ok = abs(float(a) - float(b)) <= pos_tol_m
        return (ok, "" if ok else f"{a}!={b}")
    if hasattr(a, "waypoints") and hasattr(b, "waypoints"):
        wa = np.asarray(a.waypoints, dtype=float)
        wb = np.asarray(b.waypoints, dtype=float)
        err = max(float(np.max(np.abs(wa[0] - wb[0]))), float(np.max(np.abs(wa[-1] - wb[-1]))))
        return (err <= q_tol_rad, "" if err <= q_tol_rad else f"traj_err={err:.4f}")
    if isinstance(a, tuple) and isinstance(b, tuple):
        if len(a) != len(b):
            return False, f"len {len(a)}!={len(b)}"
        if a and isinstance(a[0], str):
            for idx in range(len(a)):
                if isinstance(a[idx], str) or isinstance(b[idx], str):
                    if a[idx] != b[idx]:
                        return False, f"tag {a[idx]}!={b[idx]}"
                elif abs(float(a[idx]) - float(b[idx])) > max(pos_tol_m, q_tol_rad):
                    return False, f"num {a[idx]}!={b[idx]}"
            return True, ""
        # Pure numeric tuple: 7-DOF joint config vs 7D Pose (x,y,z,qw,qx,qy,qz)
        va = np.asarray(a, dtype=float)
        vb = np.asarray(b, dtype=float)
        if len(va) == 7 and abs(float(np.linalg.norm(va[3:])) - 1.0) < 1e-2 and abs(float(np.linalg.norm(vb[3:])) - 1.0) < 1e-2:
            dp = float(np.linalg.norm(va[:3] - vb[:3]))
            qa = _q_normalize(va[3:])
            qb = _q_normalize(vb[3:])
            if float(np.dot(qa, qb)) < 0.0:
                qb = -qb
            da = float(np.degrees(_q_angle(_q_mul(qa, _q_conj(qb)))))
            if dp <= pos_tol_m and da <= ori_tol_deg:
                return True, ""
            return False, f"pose_diff=({dp:.4f}m,{da:.2f}deg)"
        err = float(np.max(np.abs(va - vb))) if va.size else 0.0
        return (err <= q_tol_rad, "" if err <= q_tol_rad else f"vec_err={err:.4f}")
    return (a == b, "" if a == b else f"{a!r}!={b!r}")


def plan_equivalent(
    plan_a: list[Any],
    plan_b: list[Any],
    *,
    pos_tol_m: float = 0.005,
    ori_tol_deg: float = 5.0,
    q_tol_rad: float = 0.08,
    alias_map: dict[str, str] | None = None,
) -> tuple[bool, str]:
    """Check canonical grounded plan equivalence within continuous tolerances."""
    ca = canonicalize_plan(plan_a, alias_map=alias_map)
    cb = canonicalize_plan(plan_b, alias_map=alias_map)
    if len(ca) != len(cb):
        return False, f"length_mismatch:{len(ca)}!={len(cb)}"
    for idx, ((na, aa), (nb, ab)) in enumerate(zip(ca, cb)):
        if na != nb:
            return False, f"step[{idx}]_action:{na}!={nb}"
        if len(aa) != len(ab):
            return False, f"step[{idx}]_arity:{len(aa)}!={len(ab)}"
        for j, (va, vb) in enumerate(zip(aa, ab)):
            ok, msg = _arg_equivalent(
                va, vb, pos_tol_m=pos_tol_m, ori_tol_deg=ori_tol_deg, q_tol_rad=q_tol_rad
            )
            if not ok:
                return False, f"step[{idx}].arg[{j}]:{msg}"
    return True, ""


def _pddl_type(dsl_type: str) -> str:
    mapping = {
        "movable": "movable",
        "fixture": "fixture",
        "surface": "surface",
        "region": "region",
        "pose": "pose",
        "grasp": "grasp",
        "joint_config": "conf",
        "relative_pose": "relpose",
        "cartesian_path": "traj",
        "trajectory": "traj",
        "contact": "contact",
        "arm": "arm",
        "role": "role",
        "float": "float",
        "int": "int",
        "bool": "bool",
    }
    return mapping.get(dsl_type, dsl_type)


def _pddl_atom(atom: Any) -> str:
    args = " ".join(f"?{a}" for a in atom.args)
    return f"({atom.pred} {args})".replace(" )", ")")
