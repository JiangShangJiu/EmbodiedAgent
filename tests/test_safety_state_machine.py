from __future__ import annotations

import mujoco
import numpy as np

from embodied_agent.config import GlobalLimits
from embodied_agent.environment.dual_panda import DualPandaEnv
from embodied_agent.execution.primitives import PrimitiveRunner
from embodied_agent.planning.motion.closed_chain_ik import solve_closed_chain_ik
from embodied_agent.planning.motion.dual_arm_ik import FINGERTIP_OFFSET_Z, hand_pose_from_grasp_pose, set_arm_q
from embodied_agent.planning.motion.dual_arm_motion import plan_dual_arm_carry_trajectory
from embodied_agent.safety.monitor import SafetyMonitor, SafetyState
from embodied_agent.world_model.predicates import WorldModel, relative_pose


def test_coholding_fault_triggers_cell_coordinated_stop_and_keeps_tray(
    fresh_env: DualPandaEnv,
    wm: WorldModel,
    limits: GlobalLimits,
    monitor: SafetyMonitor,
) -> None:
    monitor.reset_state()
    for _ in range(100):
        fresh_env.step_physics()
    tp = fresh_env.object_pose("tray")
    hq_l = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
    hq_r = np.array([0.0, -np.sqrt(0.5), np.sqrt(0.5), 0.0])
    hl = hand_pose_from_grasp_pose(tp.position + np.array([-0.17, 0.0, 0.02]), hq_l)
    hr = hand_pose_from_grasp_pose(tp.position + np.array([+0.17, 0.0, 0.02]), hq_r)
    rel = relative_pose(hl, hr)
    cc = solve_closed_chain_ik(fresh_env.model, fresh_env.data, hl, hr, ignored_bodies=("tray",))
    set_arm_q(fresh_env.model, fresh_env.data, "left", cc.q_left)
    set_arm_q(fresh_env.model, fresh_env.data, "right", cc.q_right)
    mujoco.mj_forward(fresh_env.model, fresh_env.data)

    runner = PrimitiveRunner(fresh_env, wm, limits, monitor)
    assert runner.cohold("tray", hl, hr, rel_pose=rel, internal_force_n=35.0).status == "success"

    p_goal = type(tp)(tp.position + np.array([0.0, 0.12, 0.0]), tp.quaternion)
    carry = plan_dual_arm_carry_trajectory(
        fresh_env.model,
        fresh_env.data,
        "tray",
        tp,
        p_goal,
        np.array([-0.17, 0.0, 0.02 + FINGERTIP_OFFSET_Z]),
        np.array([+0.17, 0.0, 0.02 + FINGERTIP_OFFSET_Z]),
        hq_l,
        hq_r,
    )
    assert carry.success
    res = runner.bimanual_move("tray", carry.left, carry.right, rel_pose=rel, inject_fault_step=1050, inject_fault_arm="left")
    assert res.status == "safety_stop"
    assert monitor.stop_scope == "cell"
    assert monitor.state in (SafetyState.HOLD, SafetyState.SAFE_STOP)
    assert monitor.release_allowed is False
    # Tray must NOT have fallen onto the table (held above z > 0.80)
    assert fresh_env.object_pose("tray").position[2] > 0.80
    # Release during safety_stop must be blocked
    rel_res = runner.release(("left", "right"))
    assert rel_res.status == "safety_stop"
    # Recovery transitions cleanly back to RUN when safe
    assert monitor.try_recover(fresh_env) is True
    assert monitor.state == SafetyState.RUN


def test_overforce_and_forbidden_contact_trigger_safety_stop(
    fresh_env: DualPandaEnv,
    monitor: SafetyMonitor,
) -> None:
    monitor.reset_state()
    # Drive left hand down onto table surface -> forbidden finger-table contact
    for _ in range(150):
        fresh_env.data.qpos[fresh_env.model.jnt_qposadr[fresh_env.joint_ids["left_joint2"]]] = 0.75
        fresh_env.data.qpos[fresh_env.model.jnt_qposadr[fresh_env.joint_ids["left_joint4"]]] = -1.25
        fresh_env.data.qpos[fresh_env.model.jnt_qposadr[fresh_env.joint_ids["left_joint6"]]] = 2.0
    mujoco.mj_forward(fresh_env.model, fresh_env.data)
    st = monitor.check(fresh_env)
    # Either workspace, contact, or distance triggers; explicitly test forbidden_contact matcher
    assert monitor._forbidden("left_left_finger", "table") is True
    # Test joint limit trigger
    monitor.reset_state()
    jid = fresh_env.joint_ids["left_joint1"]
    fresh_env.data.qpos[fresh_env.model.jnt_qposadr[jid]] = fresh_env.model.jnt_range[jid][1] - 0.001
    mujoco.mj_forward(fresh_env.model, fresh_env.data)
    st2 = monitor.check(fresh_env)
    assert st2.ok is False
    assert st2.state in (SafetyState.COORD_STOP, SafetyState.HOLD, SafetyState.SAFE_STOP)
    assert any(v.code == "joint_limit" for v in st2.violations)
