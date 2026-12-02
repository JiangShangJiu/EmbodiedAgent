from __future__ import annotations

from pathlib import Path

from embodied_agent.config import GlobalLimits, SceneConfig
from embodied_agent.environment.dual_panda import DualPandaConfig
from embodied_agent.skills.compiler import StaticCompiler
from embodied_agent.skills.loader import load_skill
from embodied_agent.validation.push_regression import run_single_arm_push_oracle

ROOT = Path(__file__).resolve().parents[1]
PUSH_ORACLE = ROOT / "benchmarks" / "oracle_skills" / "single_arm_push.yaml"


def test_single_arm_push_oracle_compiles_and_moves_non_graspable_disk(
    limits: GlobalLimits,
    scene: SceneConfig,
    compiler: StaticCompiler,
) -> None:
    skill = load_skill(PUSH_ORACLE)
    compiled = compiler.compile(skill)
    assert ":action oracle_push" in compiled.pddl_action
    assert skill.arms.mode == "left"

    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    res = run_single_arm_push_oracle(cfg, limits, scene)
    assert res.graspable is False
    assert res.start_in_region is False
    assert res.passed is True, res
    assert res.end_in_region is True
    assert res.displacement_m >= 0.20
    assert res.max_force_n <= limits.object_contact_force_limits_n["disk"]
    assert res.safety_stopped is False
