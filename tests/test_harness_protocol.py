"""Backend-boundary conformance tests (Phase 1)."""

from __future__ import annotations

from pathlib import Path

from embodied_agent.environment.dual_panda import DualPandaEnv
from embodied_agent.environment.mobile_dual_panda import (
    MobileDualPandaConfig,
    MobileDualPandaEnv,
    MobileObservation,
)
from embodied_agent.harness.mujoco import MujocoHarness
from embodied_agent.harness.protocols import (
    PrimitiveExecutor,
    RobotHarness,
    RobotObservation,
)

ROOT = Path(__file__).resolve().parents[1]


def test_mujoco_harness_satisfies_protocols(
    fresh_env: DualPandaEnv,
    limits,
    wm,
    monitor,
) -> None:
    harness = MujocoHarness(fresh_env, limits)

    assert isinstance(harness, RobotHarness)
    assert isinstance(harness.observation, RobotObservation)
    assert isinstance(harness.make_executor(wm, monitor), PrimitiveExecutor)

    assert harness.observation is fresh_env
    assert harness.config is fresh_env.config
    assert harness.observation.state_id() == fresh_env.state_hash()


def test_state_id_is_stable_alias_for_state_hash(fresh_env: DualPandaEnv) -> None:
    before = fresh_env.state_id()
    assert before == fresh_env.state_hash()
    assert fresh_env.state_id() == before


def test_mobile_env_satisfies_observation_protocol() -> None:
    cfg = MobileDualPandaConfig.from_yaml(ROOT / "configs" / "scene_mobile_logistics.yaml")
    env = MobileDualPandaEnv(cfg)

    assert isinstance(env, RobotObservation)
    obs = env.observe()
    assert isinstance(obs, MobileObservation)
    assert set(obs.ee) == {"left", "right"}
    assert env.reset().time >= 0.0
