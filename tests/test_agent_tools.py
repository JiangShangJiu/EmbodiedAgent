from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from embodied_agent.agent.tools import AgentTools
from embodied_agent.config import GlobalLimits, SceneConfig
from embodied_agent.environment.dual_panda import DualPandaConfig, DualPandaEnv
from embodied_agent.skills.compiler import StaticCompiler
from embodied_agent.skills.loader import load_skill
from embodied_agent.skills.registry import SkillRegistry
from embodied_agent.skills.samplers import SAMPLER_CATALOG
from embodied_agent.world_model.predicates import WorldModel

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "skills" / "dsl_v2" / "valid_bimanual_carry.yaml"


def _tools(
    tmp_path: Path,
    env: DualPandaEnv,
    limits: GlobalLimits,
    scene: SceneConfig,
) -> tuple[AgentTools, SkillRegistry]:
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    env.set_object_pose("tray", np.array([0.0, -0.22, 0.765]), np.array([1.0, 0.0, 0.0, 0.0]))
    mujoco.mj_forward(env.model, env.data)
    wm = WorldModel(env, limits, region=scene.target_region)
    compiler = StaticCompiler(limits, SAMPLER_CATALOG)
    registry = SkillRegistry(tmp_path / "registry")
    tools = AgentTools(
        env,
        wm,
        limits,
        scene,
        cfg,
        compiler,
        registry,
        require_full_validation=False,
        default_levels=("L0",),
        seed=77,
    )
    assert tools.seed == 77
    return tools, registry


def test_initial_plan_is_a_symbolic_skill_gap(
    tmp_path: Path,
    fresh_env: DualPandaEnv,
    limits: GlobalLimits,
    scene: SceneConfig,
) -> None:
    tools, _ = _tools(tmp_path, fresh_env, limits, scene)
    assert [s["name"] for s in tools.get_available_skills()["builtin"]] == ["pick", "place"]
    plan = tools.plan_task("tray", max_time=10.0)
    assert plan["solved"] is False
    failure = plan["failure"]
    assert failure["type"] == "symbolic_unreachable"
    assert any("Graspable(tray)" in item for item in failure["unsatisfied"])
    assert failure["proof_chain"]
    diag = tools.diagnose_failure()
    assert diag["diagnosis"]["category"] == "skill_gap"
    assert diag["diagnosis"]["needs_skill_generation"] is True


def test_generate_validate_register_and_replan(
    tmp_path: Path,
    fresh_env: DualPandaEnv,
    limits: GlobalLimits,
    scene: SceneConfig,
) -> None:
    tools, registry = _tools(tmp_path, fresh_env, limits, scene)
    spec = load_skill(FIXTURE)
    gen = tools.generate_skill(FIXTURE.read_text(encoding="utf-8"))
    assert gen["ok"] is True, gen
    assert gen["candidate"]["state"] == "candidate"

    before = tools.register_skill(spec.name, spec.version)
    assert before["ok"] is False
    assert "not validated" in before["error"]

    val = tools.validate_skill(spec.name, spec.version, levels=["L0"], allow_partial=True)
    assert val["ok"] is True, val
    assert val["marked_validated"] is True
    assert val["state_hash_unchanged"] is True

    reg = tools.register_skill(spec.name, spec.version)
    assert reg["ok"] is True, reg
    assert reg["domain_version"] != "d0001"
    assert registry.domain_version == reg["domain_version"]

    plan = tools.plan_task("tray", max_time=20.0)
    assert plan["solved"] is True, plan["failure"]
    assert any(step["name"] == spec.name for step in plan["plan"])


def test_invalid_candidates_are_rejected_at_the_right_stage(
    tmp_path: Path,
    fresh_env: DualPandaEnv,
    limits: GlobalLimits,
    scene: SceneConfig,
) -> None:
    tools, _ = _tools(tmp_path, fresh_env, limits, scene)
    raw = FIXTURE.read_text(encoding="utf-8")
    over_force = raw.replace("max_force_n: 45.0", "max_force_n: 75.0", 1)
    gen = tools.generate_skill(over_force)
    assert gen["ok"] is False
    assert gen["stage"] == "L0"
    assert any(d["code"] == "force_limit" for d in gen["diagnostics"])

    bad_primitive = raw.replace("primitive: Observe", "primitive: TeleportObject", 1)
    gen2 = tools.generate_skill(bad_primitive)
    assert gen2["ok"] is False
    assert gen2["stage"] == "load"

    missing = tools.register_skill("does_not_exist", "0.1.0")
    assert missing["ok"] is False
