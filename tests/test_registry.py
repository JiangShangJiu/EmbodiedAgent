from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from embodied_agent.skills.loader import load_skill
from embodied_agent.skills.registry import RegistryError, SkillRegistry, candidate_hash

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "skills" / "bimanual_carry.yaml"


def test_lifecycle(tmp_path: Path) -> None:
    skill = load_skill(FIXTURE)
    reg = SkillRegistry(tmp_path)
    entry = reg.add_candidate(skill, scope={"mass_ratio": [0.8, 1.2]})
    assert entry.state == "candidate"
    with pytest.raises(RegistryError, match="not validated"):
        reg.register(skill.name, skill.version)
    reg.mark_validated(
        skill.name,
        skill.version,
        {"l3_confirmation": {"successes": 55, "trials": 60}},
        candidate_hash_value=candidate_hash(skill),
    )
    entry = reg.register(skill.name, skill.version)
    assert entry.state == "registered"
    loaded = reg.load(skill.name, skill.version)
    assert loaded.name == skill.name
    assert reg.select(coordination_scope="bimanual")
    assert reg.select(required_scope={"mass_ratio": [0.8, 1.2]})
    assert not reg.select(required_scope={"mass_ratio": [1.0, 2.0]})


def test_duplicate_candidate_rejected(tmp_path: Path) -> None:
    skill = load_skill(FIXTURE)
    reg = SkillRegistry(tmp_path)
    reg.add_candidate(skill)
    with pytest.raises(RegistryError, match="already exists"):
        reg.add_candidate(skill)


def test_tampered_file_refuses_registration(tmp_path: Path) -> None:
    skill = load_skill(FIXTURE)
    reg = SkillRegistry(tmp_path)
    entry = reg.add_candidate(skill)
    reg.mark_validated(skill.name, skill.version, {"ok": True})
    path = tmp_path / entry.skill_file
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["skill"]["description"] = "tampered after validation"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    with pytest.raises(RegistryError, match="changed after validation"):
        reg.register(skill.name, skill.version)


def test_path_traversal_name_is_rejected(tmp_path: Path) -> None:
    reg = SkillRegistry(tmp_path)
    with pytest.raises(RegistryError):
        reg._skill_path("../evil", "0.1.0")
    with pytest.raises(RegistryError):
        reg._skill_path("good", "../../1.0.0")


def test_registered_skill_is_persisted_across_instances(tmp_path: Path) -> None:
    skill = load_skill(FIXTURE)
    reg = SkillRegistry(tmp_path)
    reg.add_candidate(skill)
    reg.mark_validated(skill.name, skill.version, {"ok": True})
    reg.register(skill.name, skill.version)
    reg2 = SkillRegistry(tmp_path)
    assert reg2.get(skill.name, skill.version).state == "registered"
    assert reg2.load(skill.name, skill.version).name == skill.name
