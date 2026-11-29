from __future__ import annotations

import mujoco
import numpy as np

from embodied_agent.environment.dual_panda import DualPandaEnv
from embodied_agent.planning.symbolic.domain import build_pddlstream_inputs
from embodied_agent.planning.tamp.pddlstream_bridge import (
    StreamTracker,
    build_default_stream_map,
    ensure_pddlstream_path,
    solve_tamp,
)
from embodied_agent.world_model.predicates import WorldModel


def test_box_goal_solves_with_arm_and_role_tags(wm: WorldModel) -> None:
    prob = build_pddlstream_inputs(wm, goal_object="box", include_bimanual=True)
    tracker = StreamTracker()
    smap = build_default_stream_map(wm, tracker=tracker)
    res = solve_tamp(prob, smap, tracker=tracker, max_time=12.0)
    assert res.solved is True, res.failure
    assert len(res.plan) >= 2
    for step in res.plan:
        assert len(step.arms) >= 1
        assert all(arm in ("left", "right") for arm in step.arms)
        assert len(step.roles) >= 1


def test_tray_dual_arm_tamp_solves(fresh_env: DualPandaEnv, wm: WorldModel) -> None:
    fresh_env.set_object_pose("tray", np.array([0.0, -0.22, 0.765]), np.array([1.0, 0.0, 0.0, 0.0]))
    mujoco.mj_forward(fresh_env.model, fresh_env.data)
    prob = build_pddlstream_inputs(wm, goal_object="tray", include_bimanual=True)
    tracker = StreamTracker()
    smap = build_default_stream_map(wm, tracker=tracker)
    res = solve_tamp(prob, smap, tracker=tracker, max_time=15.0)
    assert res.solved is True, res.failure
    names = [s.name for s in res.plan]
    assert "cohold" in names
    assert "coupled_move" in names
    cohold_step = next(s for s in res.plan if s.name == "cohold")
    assert set(cohold_step.arms) == {"left", "right"}
    assert "cohold" in prob.domain_pddl
    assert "(HandEmpty ?a1) (HandEmpty ?a2)" in prob.domain_pddl


def test_failing_stream_records_attempts_and_last_error(wm: WorldModel) -> None:
    ensure_pddlstream_path()
    from pddlstream.language.generator import from_gen_fn

    prob = build_pddlstream_inputs(wm, goal_object="box", include_bimanual=False)
    tracker = StreamTracker()
    smap = build_default_stream_map(wm, tracker=tracker)

    def broken_ik(arm, o, p, g):
        yield ("__err__", "no_ik_test_failure")
        return

    smap["sample-ik"] = from_gen_fn(tracker.wrap_gen_fn("sample-ik", broken_ik))
    res = solve_tamp(prob, smap, tracker=tracker, max_time=2.5)
    assert res.solved is False
    assert res.failure is not None
    assert res.failure.type in ("stream_exhausted", "timeout")
    assert any(fs["name"] == "sample-ik" and fs["attempts"] >= 1 for fs in res.failure.failed_streams)
