from __future__ import annotations

import mujoco
import numpy as np

from embodied_agent.config import GlobalLimits, SceneConfig
from embodied_agent.control.qp import HQPLiteCoordinator
from embodied_agent.environment.dual_panda import DualPandaEnv
from embodied_agent.execution.primitives import PrimitiveRunner
from embodied_agent.planning.motion.closed_chain_ik import solve_closed_chain_ik
from embodied_agent.planning.motion.dual_arm_ik import FINGERTIP_OFFSET_Z, hand_pose_from_grasp_pose
from embodied_agent.planning.motion.dual_arm_motion import plan_dual_arm_carry_trajectory, plan_dual_arm_motion
from embodied_agent.safety.monitor import SafetyMonitor
from embodied_agent.world_model.predicates import WorldModel, relative_pose


def test_qp_500hz_timing(fresh_env: DualPandaEnv) -> None:
    qp = HQPLiteCoordinator(dt=0.002)
    for _ in range(200):
        res = qp.solve_step(fresh_env.model, fresh_env.data, np.zeros(12), np.zeros(6))
        assert res.success is True
    assert qp.p99_ms() < 2.0  # 500 Hz hard requirement


def test_scripted_bimanual_carry_meets_m3_criteria(
    fresh_env: DualPandaEnv,
    wm: WorldModel,
    limits: GlobalLimits,
    monitor: SafetyMonitor,
    scene: SceneConfig,
) -> None:
    monitor.reset_state()
    fresh_env.set_object_pose("tray", np.array([0.0, -0.22, 0.765]), np.array([1.0, 0.0, 0.0, 0.0]))
    for _ in range(150):
        fresh_env.step_physics()

    p_start = fresh_env.object_pose("tray")
    p_goal = fresh_env.object_pose("tray")
    p_goal = type(p_goal)(np.array([0.0, 0.08, 0.761]), np.array([1.0, 0.0, 0.0, 0.0]))

    hq_l = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
    hq_r = np.array([0.0, -np.sqrt(0.5), np.sqrt(0.5), 0.0])
    hl = hand_pose_from_grasp_pose(p_start.position + np.array([-0.17, 0.0, 0.02]), hq_l)
    hr = hand_pose_from_grasp_pose(p_start.position + np.array([+0.17, 0.0, 0.02]), hq_r)
    rel = relative_pose(hl, hr)
    hl_pre = type(hl)(hl.position + np.array([0.0, 0.0, 0.08]), hl.quaternion)
    hr_pre = type(hr)(hr.position + np.array([0.0, 0.0, 0.08]), hr.quaternion)

    cc_pre = solve_closed_chain_ik(fresh_env.model, fresh_env.data, hl_pre, hr_pre)
    assert cc_pre.success

    runner = PrimitiveRunner(fresh_env, wm, limits, monitor)
    q_l0 = np.array([fresh_env.data.qpos[fresh_env.model.jnt_qposadr[fresh_env.joint_ids[f"left_joint{i}"]]] for i in range(1, 8)])
    q_r0 = np.array([fresh_env.data.qpos[fresh_env.model.jnt_qposadr[fresh_env.joint_ids[f"right_joint{i}"]]] for i in range(1, 8)])
    approach = plan_dual_arm_motion(fresh_env.model, fresh_env.data, q_l0, q_r0, cc_pre.q_left, cc_pre.q_right)
    assert approach.success

    # Move both arms to handle pre-grasp, descend to grasp, cohold, carry, release
    r1 = runner.move_to_pose("left", approach.left)
    r2 = runner.move_to_pose("right", approach.right)
    assert r1.status == "success" and r2.status == "success"
    d1 = runner.move_relative("left", np.array([0.0, 0.0, -0.08]), max_speed_m_s=0.06)
    d2 = runner.move_relative("right", np.array([0.0, 0.0, -0.08]), max_speed_m_s=0.06)
    assert d1.status == "success" and d2.status == "success"

    rc = runner.cohold("tray", hl, hr, rel_pose=rel, internal_force_n=35.0)
    assert rc.status == "success"
    rel_held = relative_pose(fresh_env.ee_pose("left"), fresh_env.ee_pose("right"))

    carry = plan_dual_arm_carry_trajectory(
        fresh_env.model,
        fresh_env.data,
        "tray",
        p_start,
        p_goal,
        fresh_env.ee_pose("left").position - p_start.position,
        fresh_env.ee_pose("right").position - p_start.position,
        hq_l,
        hq_r,
    )
    assert carry.success
    rm = runner.bimanual_move("tray", carry.left, carry.right, rel_pose=rel_held, internal_force_n=35.0)
    assert rm.status == "success"
    assert rm.max_tilt_deg < 5.0
    assert rm.rel_pose_error_m <= 0.010
    assert rm.rel_ori_error_deg <= 5.0
    assert 0.0 < rm.slip_m <= 0.005
    assert 30.0 <= rm.internal_force_n <= 45.0

    rr = runner.release(("left", "right"))
    assert rr.status == "success"
    # Settle for 1s and verify InRegion
    for _ in range(500):
        fresh_env.step_physics()
    assert wm.in_region("tray", region=scene.target_region)
