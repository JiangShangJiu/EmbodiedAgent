"""Comprehensive test suite for the Unified Mobile Dual-Arm TAMP System.

Verifies:
1. Unified mobile dual-arm MuJoCo platform compilation, zero home collisions,
   deterministic mjSTATE_INTEGRATION snapshot/restore replay, and moving conveyor traction;
2. Strict architectural decoupling across Task Planning, Motion Planning, and 500 Hz Control;
3. Obstacle-avoiding SE(2) mobile base path planning;
4. Single-arm, closed-chain dual-arm, and 17-DOF whole-body IK + 500 Hz DAQP QP latency;
5. Conveyor workpiece state estimation and stationary/moving-base intercept verification;
6. Genuine PDDLStream TAMP autonomy (distinct plans under modified initial states/goals);
7. Full 500 Hz physics end-to-end execution of Scenario 1 (Cooperative Transport);
8. Full 500 Hz physics end-to-end execution of Scenario 2 (Stationary dynamic catching,
   simultaneous parallel dual-arm placement, inter-station transfer, belt-surge & grasp-miss
   anomalies -> online TAMP replanning -> moving-base chasing grasp & outbound conveyor load).
"""

from __future__ import annotations

import ast
from pathlib import Path

import mujoco
import numpy as np
import pytest

from embodied_agent.config import GlobalLimits
from embodied_agent.control.mobile_whole_body import WholeBodyQPCoordinator
from embodied_agent.environment.dual_panda import Pose
from embodied_agent.environment.mobile_dual_panda import (
    BasePose,
    MobileDualPandaConfig,
    MobileDualPandaEnv,
)
from embodied_agent.execution.mobile_executor import MobileTAMPRunner
from embodied_agent.planning.mobile_motion import (
    ConveyorStateEstimator,
    MobileObstacleMap,
    plan_base_path,
    solve_mobile_arm_ik,
    solve_mobile_closed_chain_ik,
    solve_whole_body_ik,
    verify_dynamic_intercept,
)
from embodied_agent.planning.mobile_tamp import (
    MOBILE_DUAL_ARM_DOMAIN,
    MobileGoalSpec,
    UnifiedMobileTAMPPlanner,
)
from embodied_agent.world_model.mobile_world import MobileWorldModel

ROOT = Path(__file__).resolve().parents[1]
LIMITS_YAML = ROOT / "configs" / "global_limits.yaml"
LOGISTICS_YAML = ROOT / "configs" / "scene_mobile_logistics.yaml"
CONVEYOR_YAML = ROOT / "configs" / "scene_mobile_conveyor.yaml"


# ---------------------------------------------------------------------------
# 1. Unified Platform, Determinism & Conveyor Physics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scene_yaml", [LOGISTICS_YAML, CONVEYOR_YAML])
def test_unified_platform_and_snapshot_replay(scene_yaml: Path) -> None:
    cfg = MobileDualPandaConfig.from_yaml(scene_yaml)
    env = MobileDualPandaEnv(cfg)

    # Home pose must be free of any robot self-collision or fixture contact
    robot_contacts = [
        c
        for c in env.contacts()
        if any(
            b.startswith(("left_", "right_", "mobile_base"))
            for b in (c.body1, c.body2)
        )
    ]
    assert len(robot_contacts) == 0, f"Unexpected home contacts: {robot_contacts}"
    assert env.arm_arm_min_distance() > 0.08

    # Exact mjSTATE_INTEGRATION snapshot/restore replay determinism
    snap = env.snapshot()
    for _ in range(100):
        env.advance_conveyors(cfg.timestep_s)
        mujoco.mj_step1(env.model, env.data)
        env.apply_conveyor_forces()
        mujoco.mj_step2(env.model, env.data)
    h1 = env.state_hash()

    env.restore(snap)
    for _ in range(100):
        env.advance_conveyors(cfg.timestep_s)
        mujoco.mj_step1(env.model, env.data)
        env.apply_conveyor_forces()
        mujoco.mj_step2(env.model, env.data)
    h2 = env.state_hash()
    assert h1 == h2


def test_conveyor_physics_and_state_estimator() -> None:
    cfg = MobileDualPandaConfig.from_yaml(CONVEYOR_YAML)
    env = MobileDualPandaEnv(cfg)
    limits = GlobalLimits.from_yaml(LIMITS_YAML)
    wm = MobileWorldModel(env, limits)
    est = ConveyorStateEstimator()

    x0 = float(env.object_pose("wp_red").position[0])
    for k in range(500):  # 1.0 s of 500 Hz physics
        env.advance_conveyors(cfg.timestep_s)
        mujoco.mj_step1(env.model, env.data)
        env.apply_conveyor_forces()
        mujoco.mj_step2(env.model, env.data)
        if k % 20 == 0:
            est.sync_from_env(env, wm)

    x1 = float(env.object_pose("wp_red").position[0])
    v_meas = env.object_velocity("wp_red")[:3]
    e = est.get("wp_red")
    assert e is not None
    assert abs((x1 - x0) - 0.10) < 0.015
    assert abs(float(v_meas[0]) - 0.10) < 0.008
    assert abs(float(e.velocity[0]) - 0.10) < 0.008
    assert abs(float(e.velocity[2])) < 1e-6


# ---------------------------------------------------------------------------
# 2. Architectural Decoupling Verification (AST)
# ---------------------------------------------------------------------------


def _imported_modules(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mods.add(node.module)
    return mods


def test_layer_decoupling_imports() -> None:
    domain_py = ROOT / "src" / "embodied_agent" / "planning" / "mobile_tamp" / "domain.py"
    control_py = ROOT / "src" / "embodied_agent" / "control" / "mobile_whole_body.py"

    domain_imports = _imported_modules(domain_py)
    assert "mujoco" not in domain_imports
    assert not any("control" in m or "execution" in m for m in domain_imports)

    control_imports = _imported_modules(control_py)
    assert not any("planning" in m or "execution" in m for m in control_imports)

    # Unified domain contains both cooperative transport and dynamic conveyor actions
    for action_name in (
        "move_base",
        "pick_single",
        "place_single",
        "bimanual_pick",
        "whole_body_bimanual_transport",
        "bimanual_place",
        "dynamic_pick_stationary",
        "dynamic_pick_moving",
        "load_conveyor",
    ):
        assert f"(:action {action_name}" in MOBILE_DUAL_ARM_DOMAIN


# ---------------------------------------------------------------------------
# 3. Obstacle-Avoiding Base Planner, Whole-Body IK & 500 Hz DAQP QP
# ---------------------------------------------------------------------------


def test_obstacle_avoiding_base_planner() -> None:
    cfg = MobileDualPandaConfig.from_yaml(LOGISTICS_YAML)
    obs = MobileObstacleMap(cfg)

    start = BasePose(-0.98, 0.85, np.pi)
    goal = BasePose(0.94, 0.85, 0.0)
    # Straight line passes directly through central obstacle_pillar_north
    ok_straight, _ = obs.segment_collision_free(start, goal, carrying_crate=True)
    assert not ok_straight

    traj = plan_base_path(start, goal, obs, carrying_crate=True)
    assert traj is not None
    assert traj.length_m > np.hypot(goal.x - start.x, goal.y - start.y) + 0.25

    for t in np.linspace(0.0, traj.duration_s, 80):
        bp, _ = traj.sample(float(t))
        ok, reason = obs.pose_collision_free(bp, carrying_crate=False)
        assert ok, f"Collision at t={t:.2f}: {reason}"


def test_whole_body_ik_and_qp_latency() -> None:
    cfg = MobileDualPandaConfig.from_yaml(LOGISTICS_YAML)
    env = MobileDualPandaEnv(cfg)
    limits = GlobalLimits.from_yaml(LIMITS_YAML)
    wm = MobileWorldModel(env, limits)
    obs = MobileObstacleMap(cfg)

    # Single-arm IK
    bp_p = BasePose(-0.98, 0.05, np.pi)
    hp = wm.single_grasp_hand_pose("left", "parcel_green", wm.object_pose("parcel_green"), bp_p.yaw)
    ik_s = solve_mobile_arm_ik(env, bp_p, "left", hp, ignored_bodies=("parcel_green",))
    assert ik_s.success and ik_s.pos_error_m < 0.003

    # Closed-chain dual-arm IK
    bp_c = BasePose(-0.98, 0.85, np.pi)
    hl, hr, rel = wm.bimanual_grasp_hand_poses("crate_blue", wm.object_pose("crate_blue"), bp_c.yaw)
    ik_cc = solve_mobile_closed_chain_ik(env, bp_c, hl, hr, rel_pose=rel, ignored_bodies=("crate_blue",))
    assert ik_cc.success and ik_cc.rel_pos_error_m < 0.003

    # 17-DOF joint base + dual-arm whole-body IK from perturbed base seed
    wb = solve_whole_body_ik(
        env,
        hl,
        hr,
        obs,
        base_init=BasePose(-0.88, 0.92, np.pi - 0.12),
        rel_pose=rel,
        ignored_bodies=("crate_blue",),
    )
    assert wb.success and wb.left_pos_err_m < 0.004 and wb.rel_pos_err_m < 0.003

    # 17-DOF whole-body DAQP QP real-time latency (< 2.0 ms p99 budget for 500 Hz)
    qp = WholeBodyQPCoordinator(dt=cfg.timestep_s)
    for _ in range(40):
        out = qp.solve_step(
            env,
            np.zeros(12),
            np.zeros(6),
            v_base_des=np.array([0.2, 0.0, 0.1]),
            enforce_rel=True,
        )
        assert out.success
        assert out.v_base.shape == (3,)
        assert out.dq_left.shape == (7,) and out.dq_right.shape == (7,)
    assert qp.p99_ms() < 2.0


def test_dynamic_intercept_stationary_vs_moving_selection() -> None:
    cfg = MobileDualPandaConfig.from_yaml(CONVEYOR_YAML)
    env = MobileDualPandaEnv(cfg)
    limits = GlobalLimits.from_yaml(LIMITS_YAML)
    wm = MobileWorldModel(env, limits)
    obs = MobileObstacleMap(cfg)
    est = ConveyorStateEstimator()

    for _ in range(100):
        env.advance_conveyors(cfg.timestep_s)
        mujoco.mj_step1(env.model, env.data)
        env.apply_conveyor_forces()
        mujoco.mj_step2(env.model, env.data)
    est.sync_from_env(env, wm)

    sol_stat = verify_dynamic_intercept(
        env, wm, obs, est, "left", "wp_blue", "conveyor_main", allowed_modes=("stationary_base",)
    )
    assert sol_stat.feasible and sol_stat.mode == "stationary_base"

    # Under elevated conveyor speed (0.17 m/s > stationary threshold 0.145 m/s),
    # stationary_base rejects and moving_base certifies spatiotemporally!
    env.set_conveyor_speed("conveyor_main", 0.17)
    for k in range(300):
        env.advance_conveyors(cfg.timestep_s)
        mujoco.mj_step1(env.model, env.data)
        env.apply_conveyor_forces()
        mujoco.mj_step2(env.model, env.data)
        if k % 20 == 0:
            est.sync_from_env(env, wm)
    est.sync_from_env(env, wm)

    sol_stat_fast = verify_dynamic_intercept(
        env, wm, obs, est, "left", "wp_amber", "conveyor_main", allowed_modes=("stationary_base",)
    )
    assert not sol_stat_fast.feasible

    sol_mov_fast = verify_dynamic_intercept(
        env, wm, obs, est, "left", "wp_amber", "conveyor_main", allowed_modes=("moving_base",)
    )
    assert sol_mov_fast.feasible and sol_mov_fast.mode == "moving_base"


# ---------------------------------------------------------------------------
# 4. TAMP Autonomy: Distinct Plans Generated Dynamically From Initial State & Goals
# ---------------------------------------------------------------------------


def test_tamp_autonomy_plan_adaptation() -> None:
    limits = GlobalLimits.from_yaml(LIMITS_YAML)

    # Scenario 1: Goal A (blocking crate_orange on pallet_slot_1) vs Goal B (different targets)
    cfg1 = MobileDualPandaConfig.from_yaml(LOGISTICS_YAML)
    env1 = MobileDualPandaEnv(cfg1)
    wm1 = MobileWorldModel(env1, limits)
    planner1 = UnifiedMobileTAMPPlanner(env1, wm1)

    res_a, sum_a = planner1.plan(
        MobileGoalSpec(
            object_slots={
                "crate_blue": "pallet_slot_1",
                "crate_orange": "pallet_slot_2",
                "parcel_green": "staging_slot_2",
            }
        )
    )
    assert res_a.solved
    # Blocking crate_orange MUST be picked before crate_blue is placed on pallet_slot_1
    idx_pick_orange = next(
        i for i, s in enumerate(res_a.plan) if s.name == "bimanual_pick" and s.args[0] == "crate_orange"
    )
    idx_place_blue = next(
        i for i, s in enumerate(res_a.plan) if s.name == "bimanual_place" and s.args[0] == "crate_blue"
    )
    assert idx_pick_orange < idx_place_blue
    # Single-arm mode automatically selected for compact parcel_green, bimanual for wide crates
    assert any(s.name == "pick_single" and s.args[1] == "parcel_green" for s in res_a.plan)

    res_b, sum_b = planner1.plan(
        MobileGoalSpec(
            object_slots={
                "crate_blue": "staging_slot_1",
                "parcel_green": "pallet_slot_2",
            }
        )
    )
    assert res_b.solved
    assert sum_a.scheduled_steps != sum_b.scheduled_steps
    assert not any("crate_orange" in s for s in sum_b.scheduled_steps)

    # Scenario 2: Same unified planner adapts from stationary_base to moving_base when belt speeds up
    cfg2 = MobileDualPandaConfig.from_yaml(CONVEYOR_YAML)
    env2 = MobileDualPandaEnv(cfg2)
    wm2 = MobileWorldModel(env2, limits)
    planner2 = UnifiedMobileTAMPPlanner(env2, wm2)
    for _ in range(120):
        env2.advance_conveyors(cfg2.timestep_s)
        mujoco.mj_step1(env2.model, env2.data)
        env2.apply_conveyor_forces()
        mujoco.mj_step2(env2.model, env2.data)

    res_slow, sum_slow = planner2.plan(
        MobileGoalSpec(object_slots={"wp_amber": "station_a_slot"}, object_conveyors={"wp_teal": "conveyor_main"})
    )
    assert res_slow.solved
    assert any(s.name == "dynamic_pick_stationary" for s in res_slow.plan)

    env2.set_conveyor_speed("conveyor_main", 0.17)
    for _ in range(200):
        env2.advance_conveyors(cfg2.timestep_s)
        mujoco.mj_step1(env2.model, env2.data)
        env2.apply_conveyor_forces()
        mujoco.mj_step2(env2.model, env2.data)
    planner2.estimator.sync_from_env(env2, wm2)

    res_fast, sum_fast = planner2.plan(
        MobileGoalSpec(object_slots={"wp_amber": "station_a_slot"}, object_conveyors={"wp_teal": "conveyor_main"})
    )
    assert res_fast.solved
    assert any(s.name == "dynamic_pick_moving" for s in res_fast.plan)
    assert sum_slow.scheduled_steps != sum_fast.scheduled_steps


# ---------------------------------------------------------------------------
# 5. Full 500 Hz End-to-End Physics Execution: Scenario 1 & Scenario 2
# ---------------------------------------------------------------------------


def test_scenario1_cooperative_transport_e2e() -> None:
    cfg = MobileDualPandaConfig.from_yaml(LOGISTICS_YAML)
    env = MobileDualPandaEnv(cfg)
    limits = GlobalLimits.from_yaml(LIMITS_YAML)
    runner = MobileTAMPRunner(env, limits)

    goal = MobileGoalSpec(
        object_slots={
            "crate_blue": "pallet_slot_1",
            "crate_orange": "pallet_slot_2",
            "parcel_green": "staging_slot_2",
        }
    )
    rep = runner.run(goal)
    assert rep.success and rep.goal_satisfied
    assert rep.safety_stops == 0
    assert rep.max_crate_tilt_deg < 5.0
    assert rep.max_rel_err_m < 0.010
    assert rep.qp_p99_ms < 2.0
    assert rep.final_facts["objects"]["crate_blue"]["slot"] == "pallet_slot_1"
    assert rep.final_facts["objects"]["crate_orange"]["slot"] == "pallet_slot_2"
    assert rep.final_facts["objects"]["parcel_green"]["slot"] == "staging_slot_2"


def test_scenario2_stationary_parallel_and_transfer_e2e() -> None:
    cfg = MobileDualPandaConfig.from_yaml(CONVEYOR_YAML)
    env = MobileDualPandaEnv(cfg)
    limits = GlobalLimits.from_yaml(LIMITS_YAML)
    runner = MobileTAMPRunner(env, limits)

    goal = MobileGoalSpec(
        object_slots={
            "wp_red": "buffer_slot_1",
            "wp_blue": "buffer_slot_2",
            "wp_teal": "station_b_slot",
        }
    )
    rep = runner.run(goal)
    assert rep.success and rep.goal_satisfied
    assert rep.safety_stops == 0
    actions = [r.action for r in rep.step_results]
    assert "dynamic_pick_stationary_base" in actions
    assert "parallel_dual_place" in actions
    assert rep.final_facts["objects"]["wp_red"]["slot"] == "buffer_slot_1"
    assert rep.final_facts["objects"]["wp_blue"]["slot"] == "buffer_slot_2"
    assert rep.final_facts["objects"]["wp_teal"]["slot"] == "station_b_slot"


def test_scenario2_anomaly_replan_moving_base_and_outbound_e2e() -> None:
    cfg = MobileDualPandaConfig.from_yaml(CONVEYOR_YAML)
    env = MobileDualPandaEnv(cfg)
    limits = GlobalLimits.from_yaml(LIMITS_YAML)
    runner = MobileTAMPRunner(env, limits)
    # Inject mid-execution conveyor speed surge -> forces genuine online TAMP replanning
    runner.executor.inject_belt_surge_on_target["wp_amber"] = 0.165

    goal = MobileGoalSpec(
        object_slots={"wp_amber": "station_a_slot"},
        object_conveyors={"wp_teal": "conveyor_main"},
    )
    rep = runner.run(goal)
    assert rep.success and rep.goal_satisfied
    assert rep.safety_stops == 0
    assert len(rep.replan_events) >= 1
    assert any(r.action == "dynamic_pick_moving_base" and r.status == "success" for r in rep.step_results)
    assert any(r.action == "load_conveyor" and r.status == "success" for r in rep.step_results)
    assert rep.final_facts["objects"]["wp_amber"]["slot"] == "station_a_slot"
    assert rep.final_facts["objects"]["wp_teal"]["conveyor"] == "conveyor_main"


def test_scenario2_grasp_miss_replan_e2e() -> None:
    cfg = MobileDualPandaConfig.from_yaml(CONVEYOR_YAML)
    env = MobileDualPandaEnv(cfg)
    limits = GlobalLimits.from_yaml(LIMITS_YAML)
    runner = MobileTAMPRunner(env, limits)
    # Inject a physical grasp failure on wp_amber -> verify closed-loop detection & replan recovery
    runner.executor.inject_grasp_miss_targets.add("wp_amber")

    goal = MobileGoalSpec(object_slots={"wp_amber": "buffer_slot_1"})
    rep = runner.run(goal)
    assert rep.success and rep.goal_satisfied
    assert rep.safety_stops == 0
    assert len(rep.replan_events) >= 1
    assert any("grasp_failed_on_conveyor" in ev["reason"] for ev in rep.replan_events)
    assert rep.final_facts["objects"]["wp_amber"]["slot"] == "buffer_slot_1"
