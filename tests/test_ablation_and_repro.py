from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from embodied_agent.config import GlobalLimits, SceneConfig
from embodied_agent.environment.dual_panda import DualPandaConfig, DualPandaEnv
from embodied_agent.skills.compiler import StaticCompiler
from embodied_agent.skills.loader import load_skill_text
from embodied_agent.validation.ablation_baselines import (
    make_no_l3_nominal_candidate,
    run_random_grid_dsl_search,
    run_symbolic_unavailable_episode,
)
from embodied_agent.validation.l2_rollout import ScenePerturbation
from eval_diagnosis import evaluate_corpus

VALID_CARRY = ROOT / "tests" / "fixtures" / "skills" / "dsl_v2" / "valid_bimanual_carry.yaml"


def test_ablation_set_sealed_and_disjoint_from_holdout() -> None:
    ab_scenes = ROOT / "benchmarks" / "ablation" / "ablation_scenes.jsonl"
    ho_scenes = ROOT / "benchmarks" / "holdout" / "holdout_scenes.jsonl"
    assert ab_scenes.exists() and ho_scenes.exists()
    ab_seeds = {json.loads(line)["seed"] for line in ab_scenes.read_text(encoding="utf-8").splitlines() if line.strip()}
    ho_seeds = {json.loads(line)["seed"] for line in ho_scenes.read_text(encoding="utf-8").splitlines() if line.strip()}
    assert len(ab_seeds) >= 50
    assert ab_seeds.isdisjoint(ho_seeds)


def test_ablation_helpers_and_repro_bundle(
    fresh_env: DualPandaEnv,
    limits: GlobalLimits,
    scene: SceneConfig,
    compiler: StaticCompiler,
) -> None:
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    no_l3_yaml = make_no_l3_nominal_candidate(VALID_CARRY.read_text(encoding="utf-8"))
    compiled = compiler.compile(load_skill_text(no_l3_yaml))
    assert ":action bimanual_tray_carry_no_l3" in compiled.pddl_action

    # Symbolic-unavailable baselines fail cleanly on T1 tray
    r_np = run_symbolic_unavailable_episode(fresh_env, limits, scene, ScenePerturbation(), mode="no_persistence")
    assert r_np["passed"] is False

    # Random/grid search executes cleanly under bounded budget
    rg = run_random_grid_dsl_search(cfg, limits, scene, budget=2, seed=1)
    assert rg["trials_used"] == 2

    # Diagnosis confusion matrix stays 100% accurate on labelled corpus
    diag = evaluate_corpus()
    assert diag["accuracy"] == 1.0
