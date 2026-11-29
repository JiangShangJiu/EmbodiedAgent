from __future__ import annotations

import mujoco
import numpy as np

from embodied_agent.environment.dual_panda import DualPandaEnv
from embodied_agent.planning.symbolic.domain import build_pddlstream_inputs
from embodied_agent.planning.symbolic.reachability import diagnose_reachability, parse_fd_exit_code
from embodied_agent.world_model.predicates import WorldModel


def test_parse_fd_exit_codes() -> None:
    assert parse_fd_exit_code(0) == ("solvable", None, "proof")
    assert parse_fd_exit_code(11) == ("unsolvable_proved", "symbolic_unreachable", "proof")
    assert parse_fd_exit_code(12) == ("unsolvable_incomplete", "symbolic_unreachable", "statistical")
    assert parse_fd_exit_code(23) == ("resource_limit", "timeout", "statistical")


def test_disk_gap_returns_symbolic_unreachable(fresh_env: DualPandaEnv, wm: WorldModel) -> None:
    assert wm.graspable("disk") is False
    prob = build_pddlstream_inputs(wm, goal_object="disk", include_bimanual=True)
    report = diagnose_reachability(prob, run_fd=True)
    assert report.reachable is False
    assert report.fd_exit_code in (10, 11, 12)
    assert report.failure_type == "symbolic_unreachable"
    assert any("Graspable(disk)" in item for item in report.unsatisfied)
    assert len(report.proof_chain) > 0
    assert "d0001" in report.note


def test_tray_single_arm_only_domain_is_unreachable(fresh_env: DualPandaEnv, wm: WorldModel) -> None:
    fresh_env.set_object_pose("tray", np.array([0.0, -0.22, 0.765]), np.array([1.0, 0.0, 0.0, 0.0]))
    mujoco.mj_forward(fresh_env.model, fresh_env.data)
    prob = build_pddlstream_inputs(wm, goal_object="tray", include_bimanual=False)
    report = diagnose_reachability(prob, run_fd=True)
    assert report.reachable is False
    assert report.failure_type == "symbolic_unreachable"
    assert any("Graspable(tray)" in item for item in report.unsatisfied)
    assert len(report.proof_chain) > 0


def test_box_is_symbolically_reachable(wm: WorldModel) -> None:
    prob = build_pddlstream_inputs(wm, goal_object="box", include_bimanual=True)
    report = diagnose_reachability(prob, run_fd=True)
    assert report.reachable is True
    assert report.fd_exit_code == 0
    assert report.failure_type is None
