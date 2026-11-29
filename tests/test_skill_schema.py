from __future__ import annotations

from pathlib import Path

import pytest

from embodied_agent.skills.compiler import CompileError, StaticCompiler
from embodied_agent.skills.loader import SkillLoadError, load_skill, load_skill_text
from embodied_agent.skills.schema import SkillSpec

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "skills" / "bimanual_carry.yaml"


def _text() -> str:
    return FIXTURE.read_text(encoding="utf-8")


def test_valid_fixture_loads_and_compiles(compiler: StaticCompiler) -> None:
    skill = load_skill(FIXTURE)
    assert isinstance(skill, SkillSpec)
    compiled = compiler.compile(skill)
    assert ":action bimanual_carry" in compiled.pddl_action
    assert len(compiled.streams) == 1
    assert len(compiled.execution) == 6


def test_duplicate_yaml_key_rejected() -> None:
    text = _text().replace("  name: bimanual_carry\n", "  name: bimanual_carry\n  name: bimanual_carry\n", 1)
    with pytest.raises(SkillLoadError, match="duplicate"):
        load_skill_text(text)


def test_nan_rejected() -> None:
    text = _text().replace("contact_height_ratio: 0.5", "contact_height_ratio: .nan", 1)
    with pytest.raises(SkillLoadError, match="NaN|finite"):
        load_skill_text(text)


def test_effect_tolerance_cannot_exceed_atpose() -> None:
    text = _text().replace("position_tol_m: 0.005", "position_tol_m: 0.01", 1)
    with pytest.raises(SkillLoadError, match="5 mm|position_tol"):
        load_skill_text(text)


def test_missing_frame_rejected() -> None:
    text = _text().replace(
        "      frame: world\n      target: {op: pre_grasp, args: [g_left]}\n",
        "      target: {op: pre_grasp, args: [g_left]}\n",
        1,
    )
    with pytest.raises(SkillLoadError, match="frame"):
        load_skill_text(text)


def test_unknown_predicate_rejected() -> None:
    text = _text().replace(
        "- {pred: AtPose, args: [o, p_start]}",
        "- {pred: NotAPred, args: [o, p_start]}",
        1,
    )
    with pytest.raises(SkillLoadError, match="unknown predicate"):
        load_skill_text(text)


def test_non_effectable_predicate_rejected() -> None:
    text = _text().replace(
        "      - {pred: AtPose, args: [o, p_goal]}\n",
        "      - {pred: AtPose, args: [o, p_goal]}\n      - {pred: Graspable, args: [o]}\n",
        1,
    )
    with pytest.raises(SkillLoadError, match="not effectable"):
        load_skill_text(text)


def test_contact_primitive_requires_rotation_stiffness() -> None:
    text = _text().replace(
        "      stiffness: {translation: [800, 800, 400], rotation: [50, 50, 50]}\n      timeout_s: 10.0",
        "      timeout_s: 10.0",
        1,
    )
    with pytest.raises(SkillLoadError, match="stiffness"):
        load_skill_text(text)


def test_load_share_must_sum_to_one(compiler: StaticCompiler) -> None:
    text = _text().replace(
        "        sync_tolerance_ms: 20\n",
        "        sync_tolerance_ms: 20\n        load_share: {left: 0.6, right: 0.6}\n",
        1,
    )
    skill = load_skill_text(text)
    diags = compiler.validate(skill)
    assert any(d.code == "load_share_sum" for d in diags)


def test_effect_coverage_required() -> None:
    text = _text().replace(
        "coverage: [AtPose, CoHolding, HandEmpty]",
        "coverage: [AtPose, CoHolding]",
        1,
    )
    with pytest.raises(SkillLoadError, match="effect predicates not checked|effect"):
        load_skill_text(text)


def test_missing_geometric_check_is_compile_error(compiler: StaticCompiler) -> None:
    skill = load_skill(FIXTURE)
    bad = skill.model_copy(deep=True)
    bad.validation.geometric = ["ik_both"]
    diags = compiler.validate(bad)
    assert any(d.code == "missing_geometric" for d in diags)
    with pytest.raises(CompileError):
        compiler.compile(bad)


def test_force_above_global_is_compile_error(compiler: StaticCompiler) -> None:
    skill = load_skill(FIXTURE)
    bad = skill.model_copy(deep=True)
    bad.validation.physical.max_force_n = 60.0
    diags = compiler.validate(bad)
    assert any(d.code == "force_limit" for d in diags)


def test_sampler_enum_is_checked(compiler: StaticCompiler) -> None:
    skill = load_skill(FIXTURE)
    bad = skill.model_copy(deep=True)
    bad.streams[0].params["approach"] = "sideways"
    diags = compiler.validate(bad)
    assert any(d.code == "sampler_enum" for d in diags)
