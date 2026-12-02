"""Deterministic failure diagnosis for the LLM-Modulo agent (TASKS.md §3.1).

The LLM explains evidence and proposes candidates; this module alone decides
whether a failure is a skill gap, a resampling/replanning problem, an arm
allocation problem, or a control/safety recovery problem.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Diagnosis:
    failure_type: str
    category: str  # skill_gap | sampler_inadequate | resample | replan | reallocate | change_coordination | recover | revise_candidate | fix_model
    needs_skill_generation: bool
    action: str
    explanation: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_type": self.failure_type,
            "category": self.category,
            "needs_skill_generation": self.needs_skill_generation,
            "action": self.action,
            "explanation": self.explanation,
            "evidence": self.evidence,
        }


def _failure_dict(failure: Any) -> dict[str, Any]:
    if isinstance(failure, dict):
        return failure
    if hasattr(failure, "to_dict"):
        return failure.to_dict()
    return {"type": str(failure)}


def _exhausted(failure: dict[str, Any]) -> bool:
    if bool(failure.get("expanded_budget")) or int(failure.get("repeat_count", 1)) >= 2:
        return True
    budgets = failure.get("budgets") or {}
    streams = failure.get("failed_streams") or []
    return bool(streams) and any(
        int(s.get("attempts", 0)) >= int(budgets.get("stream_attempts", 10**9))
        for s in streams
    )


def _is_sampler_gap(code: str) -> bool:
    return any(
        code == tag or code.startswith(f"{tag}:")
        for tag in ("sampler_unsupported", "sampler_inadequate")
    )


def _apply_primary_precedence(failure: dict[str, Any]) -> tuple[str, list[str]]:
    """Enforce §3.1 primary cause priority: safety_stop > execution_failure > planner."""
    ftype = str(failure.get("type", "unknown"))
    secondary_raw = list(failure.get("secondary_types") or failure.get("secondary_failures") or [])
    secondary = [str(x.get("type") if isinstance(x, dict) else x) for x in secondary_raw]
    if failure.get("safety_stopped") and ftype != "safety_stop":
        secondary.append("safety_stop")

    all_types = [ftype, *secondary]
    if "safety_stop" in all_types and ftype != "safety_stop":
        kept = [t for t in all_types if t != "safety_stop"]
        return "safety_stop", kept
    if "execution_failure" in all_types and ftype not in ("safety_stop", "execution_failure"):
        kept = [t for t in all_types if t != "execution_failure"]
        return "execution_failure", kept
    return ftype, secondary


def classify_failure(failure: Any) -> Diagnosis:
    """Classify one mutually-exclusive primary failure according to §3.1."""
    f = _failure_dict(failure)
    ftype, secondary = _apply_primary_precedence(f)
    proof = list(f.get("proof_chain") or [])
    unsatisfied = list(f.get("unsatisfied") or [])
    streams = list(f.get("failed_streams") or [])
    codes = [str(s.get("last_error", "")) for s in streams]

    if ftype == "symbolic_unreachable" and proof:
        return Diagnosis(
            ftype,
            "skill_gap",
            True,
            "generate_skill",
            "The goal is unreachable in the current domain and the reachability "
            "proof chain identifies the missing predicate/operator leaf.",
            {"proof_chain": proof, "unsatisfied": unsatisfied, "secondary": secondary},
        )

    if ftype == "symbolic_unreachable":
        return Diagnosis(
            ftype,
            "replan",
            False,
            "replan",
            "Symbolic unreachable without a proof chain is not a certified skill "
            "gap; re-check the domain/init and replan.",
            {"unsatisfied": unsatisfied, "secondary": secondary},
        )

    if ftype == "stream_exhausted":
        if any(_is_sampler_gap(c) for c in codes):
            return Diagnosis(
                ftype,
                "sampler_inadequate",
                False,
                "report_sampler_gap",
                "The failed stream's last_error indicates the sampler capability "
                "is the bottleneck; do not burn the correction budget.",
                {"failed_streams": streams, "secondary": secondary},
            )
        if _exhausted(f):
            return Diagnosis(
                ftype,
                "skill_gap",
                True,
                "generate_skill",
                "The same stream instance exhausted an expanded sampling budget, "
                "so the gap is in the action model rather than the sampler.",
                {"failed_streams": streams, "secondary": secondary},
            )
        return Diagnosis(
            ftype,
            "resample",
            False,
            "resample",
            "Sampling budget was exhausted once; resample/expand budget before "
            "declaring a skill gap.",
            {"failed_streams": streams, "secondary": secondary},
        )

    if ftype == "timeout":
        return Diagnosis(
            ftype,
            "resample",
            False,
            "replan_with_more_budget",
            "Planner timeout does not distinguish infeasible from not-found; "
            "retry with an expanded planner budget.",
            {"budgets": f.get("budgets") or {}},
        )

    if ftype in {"allocation_infeasible", "arm_conflict"}:
        return Diagnosis(
            ftype,
            "reallocate",
            False,
            "reassign_arms",
            "Arm assignment is infeasible or conflicting; swap arms/roles before "
            "generating a new skill.",
            {"coordination": f.get("coordination") or {}},
        )

    if ftype in {
        "coordination_infeasible",
        "dual_arm_motion_infeasible",
        "schedule_deadlock",
        "coordination_violation",
        "handover_drop",
    }:
        return Diagnosis(
            ftype,
            "change_coordination",
            False,
            "change_coordination_mode",
            "The coordination mode/order is wrong; change it before generating a "
            "new skill.",
            {"coordination": f.get("coordination") or {}},
        )

    if ftype in {"execution_failure", "safety_stop"}:
        return Diagnosis(
            ftype,
            "recover",
            False,
            "recover_and_replan",
            "Observed execution/safety failure: recover to a safe state, update "
            "the world model, then replan from the measured state.",
            {"measured": f.get("measured") or {}, "step": f.get("step") or {}},
        )

    if ftype == "validation_failed":
        return Diagnosis(
            ftype,
            "revise_candidate",
            False,
            "revise_candidate",
            "A candidate failed validation; return the structured diagnostics to "
            "the generator for a bounded revision.",
            {"validation": f.get("validation") or {}},
        )

    if ftype == "model_error":
        return Diagnosis(
            ftype,
            "fix_model",
            False,
            "fix_model",
            "The model/domain is invalid; repair the domain/init rather than "
            "resampling or generating a skill.",
            {"domain_note": f.get("domain_note", "")},
        )

    return Diagnosis(
        ftype,
        "replan",
        False,
        "replan",
        "Unclassified failure; update state and replan within budget.",
        {"failure": f},
    )
