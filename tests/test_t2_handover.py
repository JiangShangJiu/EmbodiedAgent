from __future__ import annotations

from pathlib import Path

from embodied_agent.config import GlobalLimits, SceneConfig
from embodied_agent.environment.dual_panda import DualPandaConfig
from embodied_agent.validation.t2_handover import run_t2_hold_and_insert

ROOT = Path(__file__).resolve().parents[1]


def _run(**kwargs: object):
    limits = GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t2_handover.yaml")
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_t2_handover.yaml")
    return run_t2_hold_and_insert(cfg, limits, scene, **kwargs)  # type: ignore[arg-type]


def test_t2_hold_and_insert_passes() -> None:
    res = _run()
    assert res.passed, res.reason
    assert res.insertion_depth_m >= 0.015
    assert res.lateral_err_m <= 0.015
    assert res.slot_height_above_table_m >= 0.08
    assert res.jammed is False
    assert res.safety_stopped is False


def test_t2_without_maintain_constraint_aborts() -> None:
    """Releasing the suspended slot (no MaintainConstraint) must not succeed."""
    res = _run(use_maintain_constraint=False)
    assert res.passed is False
