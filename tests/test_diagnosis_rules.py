from __future__ import annotations

from embodied_agent.agent.diagnosis import classify_failure


def test_symbolic_unreachable_with_proof_is_skill_gap() -> None:
    d = classify_failure(
        {
            "type": "symbolic_unreachable",
            "proof_chain": ["Goal InRegion(tray,r)", "Graspable(tray) has no achiever"],
            "unsatisfied": ["Graspable(tray)"],
        }
    )
    assert d.category == "skill_gap"
    assert d.needs_skill_generation is True
    assert d.action == "generate_skill"


def test_symbolic_unreachable_without_proof_replans() -> None:
    d = classify_failure({"type": "symbolic_unreachable"})
    assert d.category == "replan"
    assert d.needs_skill_generation is False


def test_sampler_inadequate_is_not_a_skill_gap() -> None:
    d = classify_failure(
        {
            "type": "stream_exhausted",
            "failed_streams": [{"name": "sample-ik", "attempts": 40, "last_error": "sampler_unsupported"}],
            "budgets": {"stream_attempts": 40},
        }
    )
    assert d.category == "sampler_inadequate"
    assert d.needs_skill_generation is False


def test_exhausted_stream_becomes_skill_gap() -> None:
    d = classify_failure(
        {
            "type": "stream_exhausted",
            "failed_streams": [{"name": "sample-carry", "attempts": 40, "last_error": "no_ik"}],
            "budgets": {"stream_attempts": 40},
        }
    )
    assert d.category == "skill_gap"
    assert d.needs_skill_generation is True


def test_timeout_resamples() -> None:
    d = classify_failure({"type": "timeout"})
    assert d.category == "resample"
    assert d.action == "replan_with_more_budget"


def test_allocation_and_coordination_do_not_generate() -> None:
    assert classify_failure({"type": "allocation_infeasible"}).action == "reassign_arms"
    assert classify_failure({"type": "arm_conflict"}).category == "reallocate"
    assert classify_failure({"type": "coordinating_infeasible"}).category == "replan"
    assert classify_failure({"type": "coordination_infeasible"}).action == "change_coordination_mode"
    assert classify_failure({"type": "dual_arm_motion_infeasible"}).category == "change_coordination"


def test_execution_safety_and_validation_rules() -> None:
    assert classify_failure({"type": "execution_failure"}).action == "recover_and_replan"
    assert classify_failure({"type": "safety_stop"}).category == "recover"
    assert classify_failure({"type": "validation_failed"}).action == "revise_candidate"
    assert classify_failure({"type": "model_error"}).action == "fix_model"
