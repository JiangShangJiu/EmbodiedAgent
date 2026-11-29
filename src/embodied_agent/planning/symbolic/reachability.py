"""Independent symbolic reachability & failure diagnoser.

Stock ``pddlstream.solve()`` returns ``(None, INF, ...)`` on unsolvable tasks
without exposing Fast Downward's exit code or which precondition leaf failed.
This module independently:
1. Parses PDDL actions, derived axioms, streams, initial facts, and goals.
2. Expands an optimistic static+stream closure (keeping static geometric facts
   such as ``Graspable`` and platform facts such as ``Arm`` strictly grounded
   from ``init``—never synthesized by streams).
3. Runs Fast Downward in an isolated temp directory on the optimistic problem
   and parses its exit codes (10/11 = proved unsolvable, 12 = incomplete,
   20..24 = timeout/OOM).
4. Performs backward reachability from unsatisfied goal literals to extract
   missing static/domain leaves and a human/LLM-readable ``proof_chain``.

Any ``symbolic_unreachable`` conclusion is strictly scoped to the current
domain version ("unsolvable within current domain <domain_version>").
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any
import zlib

from .domain import SymbolicProblem

_REPO_ROOT = Path(__file__).resolve().parents[4]
_FD_DIR = _REPO_ROOT / "third_party" / "pddlstream" / "downward"
_FD_PY = _FD_DIR / "fast-downward.py"


@dataclass
class FailureEvidence:
    source: str  # planner | executor | validator | safety_monitor
    type: str
    scope: dict[str, Any] = field(default_factory=dict)
    unsatisfied: list[str] = field(default_factory=list)
    proof_chain: list[str] = field(default_factory=list)
    failed_streams: list[dict[str, Any]] = field(default_factory=list)
    step: dict[str, Any] = field(default_factory=dict)
    collision_pair: list[str] = field(default_factory=list)
    coordination: dict[str, Any] = field(default_factory=dict)
    measured: dict[str, Any] = field(default_factory=dict)
    budgets: dict[str, Any] = field(default_factory=dict)
    evidence_strength: str = "proof"  # proof | statistical | measured
    domain_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "type": self.type,
            "scope": self.scope,
            "unsatisfied": self.unsatisfied,
            "proof_chain": self.proof_chain,
            "failed_streams": self.failed_streams,
            "step": self.step,
            "collision_pair": self.collision_pair,
            "coordination": self.coordination,
            "measured": self.measured,
            "budgets": self.budgets,
            "evidence_strength": self.evidence_strength,
            "domain_note": self.domain_note,
        }


@dataclass
class ReachabilityReport:
    reachable: bool
    fd_exit_code: int | None
    fd_classification: str
    failure_type: str | None
    unsatisfied: list[str]
    proof_chain: list[str]
    evidence_strength: str
    domain_version: str
    note: str
    optimistic_facts_count: int = 0

    def to_failure_evidence(self, *, scope: dict[str, Any] | None = None) -> FailureEvidence | None:
        if self.reachable:
            return None
        return FailureEvidence(
            source="planner",
            type=self.failure_type or "symbolic_unreachable",
            scope={"domain_version": self.domain_version, **(scope or {})},
            unsatisfied=list(self.unsatisfied),
            proof_chain=list(self.proof_chain),
            evidence_strength=self.evidence_strength,
            domain_note=self.note,
        )


def parse_fd_exit_code(code: int | None) -> tuple[str, str | None, str]:
    """Map Fast Downward exit code to (classification, failure_type, strength)."""
    if code is None:
        return "fd_not_run", None, "statistical"
    if code in (0, 1, 2, 3):
        return "solvable", None, "proof"
    if code in (10, 11):
        return "unsolvable_proved", "symbolic_unreachable", "proof"
    if code == 12:
        return "unsolvable_incomplete", "symbolic_unreachable", "statistical"
    if code in (20, 21, 22, 23, 24):
        return "resource_limit", "timeout", "statistical"
    return f"fd_error_{code}", "model_error", "measured"


# ------------------------------------------------------------------ S-exp parser
def _tokenize(text: str) -> list[str]:
    lines = []
    for raw in text.splitlines():
        idx = raw.find(";")
        lines.append(raw[:idx] if idx >= 0 else raw)
    cleaned = "\n".join(lines)
    cleaned = cleaned.replace("(", " ( ").replace(")", " ) ")
    return cleaned.split()


def _parse_sexps(text: str) -> list[Any]:
    tokens = _tokenize(text)
    stack: list[list[Any]] = [[]]
    for tok in tokens:
        if tok == "(":
            lst: list[Any] = []
            stack[-1].append(lst)
            stack.append(lst)
        elif tok == ")":
            if len(stack) == 1:
                raise ValueError("unbalanced ')' in PDDL")
            stack.pop()
        else:
            stack[-1].append(tok)
    return stack[0]


def _extract_conjuncts(expr: Any) -> list[tuple[bool, tuple[str, ...]]]:
    """Extract positive/negative atomic literals from a PDDL condition/effect."""
    if not isinstance(expr, list) or not expr:
        return []
    head = expr[0]
    if head == "and":
        out: list[tuple[bool, tuple[str, ...]]] = []
        for sub in expr[1:]:
            out.extend(_extract_conjuncts(sub))
        return out
    if head == "exists":
        # (exists (?p ...) body)
        return _extract_conjuncts(expr[2])
    if head == "not":
        inner = expr[1]
        if isinstance(inner, list) and inner:
            return [(False, tuple(str(x) for x in inner))]
        return []
    if head in ("increase", "assign"):
        return []
    return [(True, tuple(str(x) for x in expr))]


@dataclass
class _ActionSchema:
    name: str
    params: list[str]
    preconditions: list[tuple[bool, tuple[str, ...]]]
    add_effects: list[tuple[str, ...]]
    del_effects: list[tuple[str, ...]]


@dataclass
class _AxiomSchema:
    head: tuple[str, ...]
    body: list[tuple[bool, tuple[str, ...]]]


@dataclass
class _StreamSchema:
    name: str
    inputs: list[str]
    domain: list[tuple[bool, tuple[str, ...]]]
    outputs: list[str]
    certified: list[tuple[str, ...]]


def _parse_domain_and_streams(
    domain_pddl: str, stream_pddl: str
) -> tuple[list[_ActionSchema], list[_AxiomSchema], list[_StreamSchema]]:
    actions: list[_ActionSchema] = []
    axioms: list[_AxiomSchema] = []
    streams: list[_StreamSchema] = []

    for top in _parse_sexps(domain_pddl):
        if not isinstance(top, list) or not top or top[0] != "define":
            continue
        for item in top[1:]:
            if not isinstance(item, list) or not item:
                continue
            tag = item[0]
            if tag == ":action":
                name = str(item[1])
                kv = _kv_sections(item[2:])
                params = [str(x) for x in kv.get(":parameters", []) if not str(x).startswith("-")]
                pre = _extract_conjuncts(kv.get(":precondition", []))
                effs = _extract_conjuncts(kv.get(":effect", []))
                adds = [lit for pos, lit in effs if pos]
                dels = [lit for pos, lit in effs if not pos]
                actions.append(_ActionSchema(name, params, pre, adds, dels))
            elif tag == ":derived":
                head = tuple(str(x) for x in item[1])
                body = _extract_conjuncts(item[2])
                axioms.append(_AxiomSchema(head, body))

    for top in _parse_sexps(stream_pddl):
        if not isinstance(top, list) or not top or top[0] != "define":
            continue
        for item in top[1:]:
            if not isinstance(item, list) or not item or item[0] != ":stream":
                continue
            name = str(item[1])
            kv = _kv_sections(item[2:])
            inputs = [str(x) for x in kv.get(":inputs", [])]
            domain = _extract_conjuncts(kv.get(":domain", []))
            outputs = [str(x) for x in kv.get(":outputs", [])]
            cert = [lit for pos, lit in _extract_conjuncts(kv.get(":certified", [])) if pos]
            streams.append(_StreamSchema(name, inputs, domain, outputs, cert))
    return actions, axioms, streams


def _kv_sections(items: list[Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    i = 0
    while i < len(items):
        key = str(items[i])
        if key.startswith(":") and i + 1 < len(items):
            out[key] = items[i + 1]
            i += 2
        else:
            i += 1
    return out


# ------------------------------------------------------------------ closure & grounding
def _safe_sym(val: Any) -> str:
    if isinstance(val, tuple):
        raw = "_".join(str(x) for x in val)
    else:
        raw = str(val)
    tok = re.sub(r"[^a-zA-Z0-9_-]", "_", raw)
    if not tok or not tok[0].isalpha():
        tok = f"v_{tok}"
    return tok.lower()


def _atom_to_tuple(atom: tuple[Any, ...]) -> tuple[str, ...]:
    return (str(atom[0]), *(_safe_sym(a) for a in atom[1:]))


def _match_atoms(
    patterns: list[tuple[bool, tuple[str, ...]]],
    facts_by_pred: dict[str, set[tuple[str, ...]]],
    bindings: dict[str, str],
) -> list[dict[str, str]]:
    pos = [pat for ok, pat in patterns if ok]
    if not pos:
        return [dict(bindings)]

    def backtrack(idx: int, env: dict[str, str]) -> list[dict[str, str]]:
        if idx == len(pos):
            return [env]
        pat = pos[idx]
        pred, args = pat[0], pat[1:]
        candidates = facts_by_pred.get(pred, set())
        results: list[dict[str, str]] = []
        for fact in candidates:
            if len(fact) - 1 != len(args):
                continue
            new_env = dict(env)
            ok = True
            for p_arg, f_arg in zip(args, fact[1:]):
                if p_arg.startswith("?"):
                    if p_arg in new_env and new_env[p_arg] != f_arg:
                        ok = False
                        break
                    new_env[p_arg] = f_arg
                elif p_arg != f_arg:
                    ok = False
                    break
            if ok:
                results.extend(backtrack(idx + 1, new_env))
                if len(results) >= 1024:
                    break
        return results

    return backtrack(0, bindings)


def _subst(atom: tuple[str, ...], env: dict[str, str]) -> tuple[str, ...]:
    return (atom[0], *(env.get(a, a) for a in atom[1:]))


def compute_optimistic_closure(
    problem: SymbolicProblem,
    *,
    max_rounds: int = 3,
    max_facts: int = 2000,
) -> tuple[set[tuple[str, ...]], list[_ActionSchema], list[_AxiomSchema], list[_StreamSchema]]:
    actions, axioms, streams = _parse_domain_and_streams(problem.domain_pddl, problem.stream_pddl)
    facts: set[tuple[str, ...]] = {_atom_to_tuple(a) for a in problem.init}
    by_pred: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for f in facts:
        by_pred[f[0]].add(f)

    opt_counter = 0
    for _ in range(max_rounds):
        added = 0
        for st in streams:
            # Test streams (no outputs) certify existing concrete values geometrically;
            # they must never blindly stamp optimistic truth onto arbitrary initial poses.
            if not st.outputs:
                continue
            matches = _match_atoms(st.domain, by_pred, {})
            if st.name == "sample-motion":
                # Put edges starting from init AtConf first so large Conf sets never starve.
                init_confs = {f[2] for f in facts if f[0] == "AtConf"}
                prioritized = [e for e in matches if e.get("?q1") in init_confs and e.get("?q2") != e.get("?q1")]
                others = [e for e in matches if e.get("?q1") not in init_confs and e.get("?q2") != e.get("?q1")]
                matches = prioritized + others
            for env in matches[:1024]:
                # Reuse deterministic optimistic symbol per (stream, input tuple)
                inp_key = "_".join(env.get(f"?{x}", env.get(x, "x")) for x in st.inputs)
                h_tag = zlib.crc32(inp_key.encode("utf-8")) % 100000
                out_env = dict(env)
                for out in st.outputs:
                    var = out if out.startswith("?") else f"?{out}"
                    if var not in out_env:
                        opt_counter += 1
                        out_env[var] = f"opt_{_safe_sym(st.name)}_{_safe_sym(out)}_{h_tag}"
                for cert in st.certified:
                    g_atom = _subst(cert, out_env)
                    if g_atom not in facts:
                        facts.add(g_atom)
                        by_pred[g_atom[0]].add(g_atom)
                        added += 1
                        if len(facts) >= max_facts:
                            return facts, actions, axioms, streams
        if added == 0:
            break
    return facts, actions, axioms, streams


# ------------------------------------------------------------------ FD runner
def _goal_to_pddl(goal: tuple[Any, ...]) -> str:
    if goal[0] == "and":
        parts = [_goal_to_pddl(g) for g in goal[1:]]
        return f"(and {' '.join(parts)})"
    tup = _atom_to_tuple(goal)
    return f"({' '.join(tup)})"


def _run_fd_optimistic(
    problem: SymbolicProblem,
    optimistic_facts: set[tuple[str, ...]],
    *,
    timeout_s: float = 10.0,
) -> int | None:
    if not _FD_PY.exists():
        return None
    objs = sorted({arg for fact in optimistic_facts for arg in fact[1:]} - {"left", "right"})
    init_lines = [f"    ({' '.join(f)})" for f in sorted(optimistic_facts)]
    goal_str = _goal_to_pddl(problem.goal)
    prob_pddl = (
        "(define (problem optimistic-reachability)\n"
        "  (:domain dual-arm-tamp)\n"
        f"  (:objects {' '.join(objs)})\n"
        "  (:init\n"
        + "\n".join(init_lines)
        + "\n    (= (total-cost) 0)\n  )\n"
        f"  (:goal {goal_str})\n"
        "  (:metric minimize (total-cost))\n"
        ")\n"
    )
    with tempfile.TemporaryDirectory(prefix="ea_fd_") as tmpdir:
        tmp = Path(tmpdir)
        d_path = tmp / "domain.pddl"
        p_path = tmp / "problem.pddl"
        d_path.write_text(problem.domain_pddl, encoding="utf-8")
        p_path.write_text(prob_pddl, encoding="utf-8")
        cmd = [
            sys.executable,
            str(_FD_PY),
            "--build",
            "release",
            "--search-time-limit",
            f"{max(1, int(timeout_s))}s",
            str(d_path),
            str(p_path),
            "--search",
            "astar(blind())",
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=tmp,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_s + 5.0,
                check=False,
            )
            return int(proc.returncode)
        except subprocess.TimeoutExpired:
            return 23


# ------------------------------------------------------------------ backward reachability
def _format_atom(atom: tuple[str, ...]) -> str:
    return f"{atom[0]}({', '.join(atom[1:])})"


def _backward_diagnose(
    goal: tuple[Any, ...],
    init_facts: set[tuple[str, ...]],
    opt_facts: set[tuple[str, ...]],
    actions: list[_ActionSchema],
    axioms: list[_AxiomSchema],
    streams: list[_StreamSchema],
    enabled_arms: tuple[str, ...],
) -> tuple[list[str], list[str], str]:
    """Trace goal backward to unsatisfied leaves and build proof_chain."""
    goals = [_atom_to_tuple(g) for g in (goal[1:] if goal[0] == "and" else [goal])]
    stream_preds = {c[0] for st in streams for c in st.certified}
    axiom_by_pred: dict[str, list[_AxiomSchema]] = defaultdict(list)
    for ax in axioms:
        axiom_by_pred[ax.head[0]].append(ax)
    achievers_by_pred: dict[str, list[_ActionSchema]] = defaultdict(list)
    for act in actions:
        for add in act.add_effects:
            achievers_by_pred[add[0]].append(act)

    unsatisfied: list[str] = []
    proof_chain: list[str] = []
    saw_arm_missing = False

    def explore(atom: tuple[str, ...], visited: set[str], depth: int) -> bool:
        nonlocal saw_arm_missing
        pred = atom[0]
        if pred in visited or depth > 6:
            return False
        # Check if already satisfied in initial facts or stream-certified optimistic closure.
        if atom in init_facts:
            return True
        if pred in stream_preds:
            # Check if any grounded version with matching concrete args exists in opt_facts.
            for f in opt_facts:
                if f[0] == pred and _compatible(atom, f):
                    return True
            proof_chain.append(f"{_format_atom(atom)} is stream-certified but its stream domain preconditions failed")
            return False

        # Derived axioms (e.g. InRegion -> AtPose & Contained)
        if pred in axiom_by_pred:
            ax = axiom_by_pred[pred][0]
            sub = _bind_head(ax.head, atom)
            body_atoms = [_subst(b, sub) for pos, b in ax.body if pos and not _is_type_guard(b[0])]
            proof_chain.append(
                f"Goal/Derived {_format_atom(atom)} expands via axiom to ["
                + ", ".join(_format_atom(x) for x in body_atoms)
                + "]"
            )
            ok = True
            for b in body_atoms:
                if not explore(b, visited | {pred}, depth + 1):
                    ok = False
            return ok

        # Action achievers
        acts = achievers_by_pred.get(pred, [])
        if not acts:
            label = _format_atom(atom)
            if pred == "Arm" and len(atom) > 1 and atom[1] not in enabled_arms:
                saw_arm_missing = True
                proof_chain.append(f"{label} is disabled (enabled_arms={list(enabled_arms)})")
            elif pred == "HandEmpty" and len(atom) > 1 and atom[1] not in enabled_arms:
                saw_arm_missing = True
                proof_chain.append(f"{label} unavailable because arm {atom[1]} is masked/disabled")
            else:
                proof_chain.append(f"{label} is false in initial state and has no achiever in domain")
            if label not in unsatisfied:
                unsatisfied.append(label)
            return False

        act_names = [a.name for a in acts]
        proof_chain.append(f"{_format_atom(atom)} achievers in current domain: {act_names}")
        # Explore achievers; if ANY achiever has all preconditions reachable, return True.
        any_ok = False
        all_branch_unsat: list[str] = []
        all_branch_proof: list[str] = []
        for act in acts:
            branch_unsat: list[str] = []
            branch_proof: list[str] = []
            eff_pat = next(a for a in act.add_effects if a[0] == pred)
            sub = _bind_head(eff_pat, atom)
            pres = [
                _subst(p, sub)
                for pos, p in act.preconditions
                if pos and (not _is_type_guard(p[0]) or p[0] in ("Arm", "ArmDiff"))
            ]
            static_pres = [p for p in pres if p[0] in ("Graspable", "BimanualCapable", "Arm", "ArmDiff", "HandEmpty")]
            other_pres = [p for p in pres if p not in static_pres]
            ordered = static_pres + other_pres
            branch_proof.append(f"  action {act.name} requires [" + ", ".join(_format_atom(p) for p in ordered) + "]")
            act_ok = True
            for p in ordered:
                if p[0] == pred and pred in visited:
                    continue
                if p[0] == "AtConf":
                    if any(f[0] == "AtConf" and _compatible(p, f) for f in init_facts):
                        continue
                if p[0] == "HandEmpty":
                    if any(f[0] == "HandEmpty" and _compatible(p, f) for f in init_facts):
                        continue
                if p[0] == "Arm":
                    if any(f[0] == "Arm" and _compatible(p, f) for f in init_facts):
                        continue
                if p[0] == "ArmDiff":
                    if any(f[0] == "ArmDiff" and _compatible(p, f) for f in init_facts):
                        continue
                    lbl = _format_atom(p)
                    if lbl not in branch_unsat:
                        branch_unsat.append(lbl)
                    branch_proof.append(f"  {lbl} unavailable (only {list(enabled_arms)} enabled)")
                    saw_arm_missing = True
                    act_ok = False
                    continue
                if p[0] in ("Graspable", "BimanualCapable"):
                    if p in init_facts:
                        continue
                    lbl = _format_atom(p)
                    if lbl not in branch_unsat:
                        branch_unsat.append(lbl)
                    branch_proof.append(f"  {lbl} is false in initial state (static geometric predicate)")
                    act_ok = False
                    continue
                if not explore(p, visited | {pred}, depth + 1):
                    act_ok = False
            all_branch_proof.extend(branch_proof)
            all_branch_unsat.extend(u for u in branch_unsat if u not in all_branch_unsat)
            if act_ok:
                any_ok = True
                break
        proof_chain.extend(all_branch_proof)
        if not any_ok:
            for u in all_branch_unsat:
                if u not in unsatisfied:
                    unsatisfied.append(u)
        return any_ok

    for g in goals:
        explore(g, set(), 0)

    failure_type = "symbolic_unreachable"
    if saw_arm_missing and not any("Graspable" in u for u in unsatisfied):
        failure_type = "allocation_infeasible"
    return unsatisfied, proof_chain, failure_type


def _is_type_guard(pred: str) -> bool:
    return pred in ("Movable", "Region", "Surface", "Pose", "Grasp", "Conf", "RelPose", "Traj", "Contact")


def _bind_head(pattern: tuple[str, ...], concrete: tuple[str, ...]) -> dict[str, str]:
    env: dict[str, str] = {}
    for p_arg, c_arg in zip(pattern[1:], concrete[1:]):
        if p_arg.startswith("?") and not c_arg.startswith("?"):
            env[p_arg] = c_arg
    return env


def _compatible(pat: tuple[str, ...], fact: tuple[str, ...]) -> bool:
    if len(pat) != len(fact) or pat[0] != fact[0]:
        return False
    for a, b in zip(pat[1:], fact[1:]):
        if not a.startswith("?") and not b.startswith("?") and a != b:
            return False
    return True


def diagnose_reachability(
    problem: SymbolicProblem,
    *,
    run_fd: bool = True,
    fd_timeout_s: float = 10.0,
) -> ReachabilityReport:
    """Run independent optimistic closure + FD exit-code check + backward reachability."""
    init_facts = {_atom_to_tuple(a) for a in problem.init}
    opt_facts, actions, axioms, streams = compute_optimistic_closure(problem)
    fd_code = _run_fd_optimistic(problem, opt_facts, timeout_s=fd_timeout_s) if run_fd else None
    fd_class, fd_fail_type, strength = parse_fd_exit_code(fd_code)

    # Even if FD wasn't run, backward reachability checks symbolic reachability.
    unsat, proof_chain, back_fail_type = _backward_diagnose(
        problem.goal,
        init_facts,
        opt_facts,
        actions,
        axioms,
        streams,
        problem.enabled_arms,
    )

    if fd_code is not None:
        reachable = fd_class == "solvable"
        if reachable:
            return ReachabilityReport(
                reachable=True,
                fd_exit_code=fd_code,
                fd_classification=fd_class,
                failure_type=None,
                unsatisfied=[],
                proof_chain=[],
                evidence_strength="proof",
                domain_version=problem.domain_version,
                note=f"optimistic problem solvable in domain {problem.domain_version}",
                optimistic_facts_count=len(opt_facts),
            )
        failure_type = fd_fail_type or back_fail_type
        if back_fail_type == "allocation_infeasible":
            failure_type = "allocation_infeasible"
        return ReachabilityReport(
            reachable=False,
            fd_exit_code=fd_code,
            fd_classification=fd_class,
            failure_type=failure_type,
            unsatisfied=unsat,
            proof_chain=proof_chain,
            evidence_strength=strength,
            domain_version=problem.domain_version,
            note=f"unsolvable within current domain {problem.domain_version} (does not prove physical impossibility)",
            optimistic_facts_count=len(opt_facts),
        )

    reachable = len(unsat) == 0
    return ReachabilityReport(
        reachable=reachable,
        fd_exit_code=None,
        fd_classification="backward_only",
        failure_type=None if reachable else back_fail_type,
        unsatisfied=unsat,
        proof_chain=proof_chain,
        evidence_strength="statistical",
        domain_version=problem.domain_version,
        note=f"backward reachability within domain {problem.domain_version}",
        optimistic_facts_count=len(opt_facts),
    )
