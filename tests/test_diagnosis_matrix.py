from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from embodied_agent.agent.diagnosis import classify_failure
from eval_diagnosis import DEFAULT_CORPUS, evaluate_corpus


def test_diagnosis_corpus_confusion_matrix_and_precedence() -> None:
    res = evaluate_corpus(DEFAULT_CORPUS)
    assert res["n_cases"] >= 40
    assert set(res["labels"]) == {
        "change_coordination",
        "fix_model",
        "reallocate",
        "recover",
        "replan",
        "resample",
        "revise_candidate",
        "sampler_inadequate",
        "skill_gap",
    }
    assert res["accuracy"] == 1.0, res["misclassified"]
    assert res["macro_f1"] == 1.0
    assert res["skill_gap_binary"]["fp"] == 0
    assert res["skill_gap_binary"]["fn"] == 0

    # Regression check for PDDLStream's suffixed sampler_unsupported error code
    d = classify_failure(
        {
            "type": "stream_exhausted",
            "failed_streams": [
                {"name": "plan-pull", "attempts": 1, "last_error": "sampler_unsupported:contact_displacement_fixture_only"}
            ],
            "budgets": {"stream_attempts": 1},
        }
    )
    assert d.category == "sampler_inadequate"
    assert d.needs_skill_generation is False
