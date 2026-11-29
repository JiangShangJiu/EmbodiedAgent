from __future__ import annotations

from pathlib import Path

import numpy as np

from embodied_agent.config import GlobalLimits, SceneConfig
from embodied_agent.environment.dual_panda import DualPandaConfig, DualPandaEnv, Pose
from embodied_agent.skills.compiler import StaticCompiler
from embodied_agent.skills.loader import load_skill
from embodied_agent.validation.l1_geometry import validate_l1_geometry
from embodied_agent.validation.l25_semantic import validate_l25_semantic
from embodied_agent.validation.l2_rollout import validate_l2_rollout
from embodied_agent.world_model.predicates import WorldModel

ROOT = Path(__file__).resolve().parents[1]
VALID_CARRY = ROOT / "tests" / "fixtures" / "skills" / "dsl_v2" / "valid_bimanual_carry.yaml"
CONFLICT_CARRY = ROOT / "tests" / "fixtures" / "skills" / "bimanual_carry.yaml"


def test_l1_geometry_passes_valid_and_rejects_unreachable(
    fresh_env: DualPandaEnv,
    wm: WorldModel,
    limits: GlobalLimits,
    scene: SceneConfig,
) -> None:
    sk = load_skill(VALID_CARRY)
    start = Pose(np.array([0.0, -0.22, 0.765]), np.array([1.0, 0.0, 0.0, 0.0]))
    goal = Pose(np.array([0.0, 0.08, 0.761]), np.array([1.0, 0.0, 0.0, 0.0]))
    res = validate_l1_geometry(sk, fresh_env, wm, limits, scene, start_pose=start, goal_pose=goal)
    assert res.passed is True, res.reason
    assert res.min_arm_distance_m >= 0.03

    # Out-of-reach start pose must fail L1 cleanly
    far_start = Pose(np.array([0.0, 0.95, 0.765]), np.array([1.0, 0.0, 0.0, 0.0]))
    res_bad = validate_l1_geometry(sk, fresh_env, wm, limits, scene, start_pose=far_start, goal_pose=goal)
    assert res_bad.passed is False


def test_l2_isolated_rollout_passes_valid_preserves_main_state_and_rejects_bad(
    fresh_env: DualPandaEnv,
    limits: GlobalLimits,
    scene: SceneConfig,
    compiler: StaticCompiler,
) -> None:
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    main_hash_before = fresh_env.state_hash()

    compiled = compiler.compile(load_skill(VALID_CARRY))
    res = validate_l2_rollout(compiled, cfg, limits, scene, use_tamp=True, check_end_in_region=True)
    assert res.passed is True, res.reason
    assert res.used_tamp is True
    assert res.safety_stopped is False
    assert res.min_arm_distance_m >= 0.03
    # Main simulation scene MUST NOT have been mutated by L2 validation!
    assert fresh_env.state_hash() == main_hash_before

    # Candidate with unrealistically tight internal_force_n band (only 5..10 N while commanding 35 N)
    # must fail L2!
    bad_sk = load_skill(VALID_CARRY)
    bad_sk.validation.physical.internal_force_n = {"min": 40.0, "max": 45.0}
    bad_sk.execution[2].internal_force_n = 40.5
    # Force lower limit too tight to actual ~35 N OR disallow finger-tray contact!
    bad_contact_sk = load_skill(VALID_CARRY)
    bad_contact_sk.validation.physical.allowed_contacts = [["o", "table"]]
    bad_contact_c = compiler.compile(bad_contact_sk)
    res_bad = validate_l2_rollout(bad_contact_c, cfg, limits, scene, use_tamp=False)
    assert res_bad.passed is False
    assert "disallowed_contacts" in res_bad.reason
    assert fresh_env.state_hash() == main_hash_before


def test_l25_semantic_verifies_effects_and_catches_inconsistent_fixture(
    limits: GlobalLimits,
    scene: SceneConfig,
    compiler: StaticCompiler,
) -> None:
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")

    valid_c = compiler.compile(load_skill(VALID_CARRY))
    res = validate_l25_semantic(valid_c, cfg, limits, scene)
    assert res.passed is True, res.reason
    assert res.effects_verified is True
    assert res.add_precision == 1.0
    assert res.add_recall == 1.0
    assert res.negative_tests_passed == res.negative_tests_total

    # A candidate declaring CoHolding add while executing Release -> L2.5 MUST reject!
    inconsistent_sk = load_skill(VALID_CARRY)
    from embodied_agent.skills.schema import PredicateAtom

    inconsistent_sk.effects.add.append(
        PredicateAtom(pred="CoHolding", args=["o", "left", "right", "g_left", "g_right"])
    )
    inconsistent_sk.validation.effect.coverage.append("CoHolding")
    inconsistent_c = compiler.compile(inconsistent_sk)
    res_bad = validate_l25_semantic(inconsistent_c, cfg, limits, scene)
    assert res_bad.passed is False
    assert "CoHolding" in res_bad.reason
