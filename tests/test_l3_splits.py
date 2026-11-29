from __future__ import annotations

from pathlib import Path

from embodied_agent.config import GlobalLimits, SceneConfig
from embodied_agent.environment.dual_panda import DualPandaConfig
from embodied_agent.skills.compiler import StaticCompiler
from embodied_agent.skills.loader import load_skill
from embodied_agent.validation.l3_distribution import generate_perturbations, validate_l3_distribution
from embodied_agent.validation.stats import (
    clopper_pearson_upper,
    holm_bonferroni,
    mcnemar_exact,
    sprt_exact_dp,
    wilson_ci,
)

ROOT = Path(__file__).resolve().parents[1]
VALID_CARRY = ROOT / "tests" / "fixtures" / "skills" / "dsl_v2" / "valid_bimanual_carry.yaml"


def test_statistical_helpers_exact_properties() -> None:
    lo, hi = wilson_ci(18, 20)
    assert 0.68 <= lo <= 0.72 and 0.96 <= hi <= 0.99
    assert abs(clopper_pearson_upper(0, 20, alpha=0.05) - 0.1391) < 1e-3
    assert abs(clopper_pearson_upper(0, 30, alpha=0.05) - 0.0950) < 1e-3
    dp90 = sprt_exact_dp(0.90, max_n=100)
    assert dp90["prob_accept_h1"] >= 0.78
    assert mcnemar_exact(6, 0) < 0.05
    adj = holm_bonferroni([0.01, 0.04, 0.03])
    assert abs(adj[0] - 0.03) < 1e-9 and abs(adj[2] - 0.06) < 1e-9


def test_l3_feedback_confirmation_splits_disjoint_and_validate_carry(
    limits: GlobalLimits,
    scene: SceneConfig,
    compiler: StaticCompiler,
) -> None:
    fb_specs = generate_perturbations(10, seed=42, split="feedback", scene=scene)
    cf_specs = generate_perturbations(20, seed=42, split="confirmation", scene=scene)
    assert {s.seed for s in fb_specs}.isdisjoint({s.seed for s in cf_specs})
    assert {s.scene_id for s in fb_specs}.isdisjoint({s.scene_id for s in cf_specs})

    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    compiled = compiler.compile(load_skill(VALID_CARRY))

    # Feedback split (4 fast representative episodes for unit test speed; L3 uses 10 in M5/M6)
    fb = validate_l3_distribution(
        compiled, cfg, limits, scene, mode="feedback", n_feedback=4, seed=42
    )
    assert fb.passed is True, fb.episodes
    assert fb.safety_stops == 0
    assert fb.n_episodes == 4

    # Confirmation split with min_pass_rate check
    cf = validate_l3_distribution(
        compiled,
        cfg,
        limits,
        scene,
        mode="confirmation",
        max_confirmation=4,
        use_sprt=False,
        seed=42,
    )
    assert cf.passed is True, cf.episodes
    assert cf.safety_stops == 0
