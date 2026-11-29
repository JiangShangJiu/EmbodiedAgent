from __future__ import annotations

from pathlib import Path

import pytest

from embodied_agent.config import GlobalLimits, SceneConfig
from embodied_agent.environment.dual_panda import DualPandaConfig, DualPandaEnv
from embodied_agent.safety.monitor import SafetyMonitor
from embodied_agent.skills.compiler import StaticCompiler
from embodied_agent.skills.samplers import SAMPLER_CATALOG
from embodied_agent.world_model.predicates import WorldModel

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def limits() -> GlobalLimits:
    return GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")


@pytest.fixture(scope="session")
def scene() -> SceneConfig:
    return SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")


@pytest.fixture(scope="session")
def env() -> DualPandaEnv:
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    return DualPandaEnv(cfg)


@pytest.fixture()
def fresh_env(env: DualPandaEnv) -> DualPandaEnv:
    env.reset()
    return env


@pytest.fixture()
def wm(fresh_env: DualPandaEnv, limits: GlobalLimits, scene: SceneConfig) -> WorldModel:
    return WorldModel(fresh_env, limits, region=scene.target_region)


@pytest.fixture()
def monitor(limits: GlobalLimits) -> SafetyMonitor:
    return SafetyMonitor(limits)


@pytest.fixture()
def compiler(limits: GlobalLimits) -> StaticCompiler:
    return StaticCompiler(limits, SAMPLER_CATALOG)
