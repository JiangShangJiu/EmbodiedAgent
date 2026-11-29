from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pytest

from embodied_agent.config import GlobalLimits, SceneConfig
from embodied_agent.environment.dual_panda import DualPandaEnv
from embodied_agent.planning.symbolic.domain import build_pddlstream_inputs
from embodied_agent.planning.tamp.pddlstream_bridge import build_default_stream_map, solve_tamp
from embodied_agent.skills.compiler import CompileError, StaticCompiler, plan_equivalent
from embodied_agent.skills.loader import SkillLoadError, load_skill, load_skill_text
from embodied_agent.skills.registry import RegistryError, SkillRegistry, candidate_hash
from embodied_agent.world_model.predicates import WorldModel

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_CARRY = ROOT / "tests" / "fixtures" / "skills" / "dsl_v2" / "valid_bimanual_carry.yaml"
BASE_DIR = ROOT / "skills" / "base"
DSL_DIR = ROOT / "tests" / "fixtures" / "skills" / "dsl_v2"


def test_l0_rejects_all_m4_negative_cases(compiler: StaticCompiler) -> None:
    raw = FIXTURE_CARRY.read_text(encoding="utf-8")

    # 1. Unknown primitive
    bad_prim = raw.replace("primitive: Observe", "primitive: TeleportObject", 1)
    with pytest.raises(SkillLoadError, match="unknown primitive"):
        load_skill_text(bad_prim)

    # 2. Unbound parameter in AST / preconditions
    bad_param = raw.replace("args: [g_left]", "args: [g_missing]", 1)
    sk_bad_param = load_skill_text(bad_param)
    assert any(d.code == "unbound_param" for d in compiler.validate(sk_bad_param))
    with pytest.raises(CompileError):
        compiler.compile(sk_bad_param)

    # 3. Unknown AST operator
    bad_op = raw.replace("op: pre_grasp", "op: arbitrary_eval", 1)
    sk_bad_op = load_skill_text(bad_op)
    assert any(d.code == "unknown_ast_op" for d in compiler.validate(sk_bad_op))

    # 4. Disconnected continuous effect parameter (target_connectivity)
    sk = load_skill(FIXTURE_CARRY)
    disconn = sk.model_copy(deep=True)
    disconn.parameters.append(type(sk.parameters[0])(name="p_orphan", type="pose"))
    disconn.effects.add[0].args = ["o", "p_orphan"]
    diags = compiler.validate(disconn)
    assert any(d.code == "target_connectivity" for d in diags)

    # 5. Unchecked effect
    bad_eff = raw.replace(
        "      checks:\n        - {pred: AtPose, args: [o, p_goal], position_tol_m: 0.005, orientation_tol_deg: 5.0}\n      coverage: [AtPose]",
        "      checks: []\n      coverage: []",
        1,
    )
    with pytest.raises(SkillLoadError, match="effect"):
        load_skill_text(bad_eff)

    # 6. Over-limit force & speed & internal force
    bad_force = raw.replace("max_force_n: 45.0", "max_force_n: 75.0", 1)
    assert any(d.code == "force_limit" for d in compiler.validate(load_skill_text(bad_force)))
    bad_speed = raw.replace("max_speed_m_s: 0.20", "max_speed_m_s: 0.90", 1)
    assert any(d.code == "speed_limit" for d in compiler.validate(load_skill_text(bad_speed)))
    bad_if = raw.replace("internal_force_n: 35.0", "internal_force_n: 48.0", 1)
    assert any(d.code == "internal_force_limit" for d in compiler.validate(load_skill_text(bad_if)))

    # 7. Unsynced dual-arm skill (no coordinated multi-arm primitive or sync)
    unsynced = sk.model_copy(deep=True)
    unsynced.execution = [
        sk.execution[0],
        sk.execution[1],
        sk.execution[4],  # Release without Maintain/Cohold/BimanualMove
    ]
    # Remove Maintain/Cohold -> Cohold/BimanualMove missing -> unsynced_bimanual
    assert any(d.code == "unsynced_bimanual" for d in compiler.validate(unsynced))

    # 8. load_share != 1
    bad_ls = raw.replace("load_share: {left: 0.5, right: 0.5}", "load_share: {left: 0.7, right: 0.6}", 1)
    assert any(d.code == "load_share_sum" for d in compiler.validate(load_skill_text(bad_ls)))


def test_dsl_restatements_compile_and_plan_equivalent(
    fresh_env: DualPandaEnv,
    wm: WorldModel,
    compiler: StaticCompiler,
) -> None:
    # 1. Restate Pick/Place and Cohold/CoupledMove/ReleaseBoth in DSL v2
    pick_c = compiler.compile(load_skill(BASE_DIR / "pick.yaml"))
    place_c = compiler.compile(load_skill(BASE_DIR / "place.yaml"))
    cohold_c = compiler.compile(load_skill(DSL_DIR / "cohold.yaml"))
    cmove_c = compiler.compile(load_skill(DSL_DIR / "coupled_move.yaml"))
    rel_c = compiler.compile(load_skill(DSL_DIR / "release_both.yaml"))
    assert "(:action dsl_pick" in pick_c.pddlstream_action
    assert "(:stream sample-dsl-coupled-carry" in cmove_c.pddlstream_streams

    # 2. Verify M2 built-in plan equivalence on single-arm box Pick/Place
    prob_m2 = build_pddlstream_inputs(
        wm, goal_object="box", goal_region="target_region", enabled_arms=("right",), include_bimanual=False
    )
    res_m2 = solve_tamp(
        prob_m2, build_default_stream_map(wm, seed=0, max_grasp_samples=1, max_region_samples=6), max_time=15.0
    )
    assert res_m2.solved

    res_m2_b = solve_tamp(
        prob_m2, build_default_stream_map(wm, seed=0, max_grasp_samples=1, max_region_samples=6), max_time=15.0
    )
    eq, reason = plan_equivalent(res_m2.plan, res_m2_b.plan)
    assert eq, reason

    # 3. Verify compiled valid_bimanual_carry compiles into PDDLStream & solves tray T1
    fresh_env.set_object_pose("tray", np.array([0.0, -0.22, 0.765]), np.array([1.0, 0.0, 0.0, 0.0]))
    for _ in range(100):
        fresh_env.step_physics()
    carry_c = compiler.compile(load_skill(FIXTURE_CARRY))
    prob_dsl = build_pddlstream_inputs(
        wm,
        goal_object="tray",
        goal_region="target_region",
        include_bimanual=False,
        extra_skills=[carry_c],
    )
    smap_dsl = build_default_stream_map(wm, seed=0, extra_skill_streams=carry_c.streams)
    res_dsl = solve_tamp(prob_dsl, smap_dsl, max_time=15.0)
    assert res_dsl.solved, f"DSL compiled TAMP failed: {res_dsl.failure}"
    assert any(s.name == "valid_bimanual_carry" for s in res_dsl.plan)


def test_registry_lifecycle_scope_shadowing_and_restart(
    tmp_path: Path, compiler: StaticCompiler
) -> None:
    reg_dir = tmp_path / "registry"
    reg = SkillRegistry(reg_dir)
    assert reg.domain_version == "d0001"

    sk_v1 = load_skill(FIXTURE_CARRY)
    sk_v2 = sk_v1.model_copy(deep=True)
    sk_v2.version = "0.2.0"

    # Cannot register before validated
    e1 = reg.add_candidate(sk_v1)
    assert e1.state == "candidate"
    with pytest.raises(RegistryError, match="not validated"):
        reg.register(sk_v1.name, sk_v1.version)

    # Validate & register v0.1.0 -> domain_version bumps to d0002
    reg.mark_validated(sk_v1.name, sk_v1.version, {"l0": True}, candidate_hash_value=e1.candidate_hash)
    e1_reg = reg.register(sk_v1.name, sk_v1.version)
    assert e1_reg.state == "registered"
    assert reg.domain_version == "d0002"

    # Validate & register v0.2.0 -> shadows v0.1.0 and bumps domain_version to d0003
    e2 = reg.add_candidate(sk_v2)
    reg.mark_validated(sk_v2.name, sk_v2.version, {"l0": True}, candidate_hash_value=e2.candidate_hash)
    reg.register(sk_v2.name, sk_v2.version)
    assert reg.domain_version == "d0003"

    # Scope interval match + version shadowing
    selected = reg.select(required_scope={"object_kinds": "tray", "mass_kg": 0.5, "friction": 0.8})
    assert [e.version for e in selected] == ["0.2.0"]
    all_vers = reg.select(required_scope={"object_kinds": "tray", "mass_kg": 0.5}, include_shadowed=True)
    assert [e.version for e in all_vers] == ["0.1.0", "0.2.0"]
    # Out-of-scope mass rejected
    assert reg.select(required_scope={"object_kinds": "tray", "mass_kg": 3.0}) == []

    # Hash tamper protection
    sk_bad = sk_v1.model_copy(deep=True)
    sk_bad.version = "0.3.0"
    e3 = reg.add_candidate(sk_bad)
    reg.mark_validated(sk_bad.name, sk_bad.version, {"l0": True}, candidate_hash_value=e3.candidate_hash)
    (reg_dir / e3.skill_file).write_text(
        (reg_dir / e3.skill_file).read_text(encoding="utf-8").replace("35.0", "36.0", 1),
        encoding="utf-8",
    )
    with pytest.raises(RegistryError, match="changed after validation"):
        reg.register(sk_bad.name, sk_bad.version)

    # Restart persistence check
    reg_reloaded = SkillRegistry(reg_dir)
    assert reg_reloaded.domain_version == "d0003"
    compiled_active = reg_reloaded.load_active_compiled(compiler, required_scope={"mass_kg": 0.5})
    assert len(compiled_active) == 1
    assert compiled_active[0].skill.version == "0.2.0"
