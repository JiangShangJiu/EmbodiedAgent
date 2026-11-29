from __future__ import annotations

import mujoco
import numpy as np

from embodied_agent.config import GlobalLimits, SceneConfig
from embodied_agent.environment.dual_panda import DualPandaEnv
from embodied_agent.execution.primitives import PrimitiveRunner
from embodied_agent.planning.motion.dual_arm_ik import hand_pose_from_grasp_pose, solve_arm_ik
from embodied_agent.planning.symbolic.domain import build_pddlstream_inputs
from embodied_agent.planning.symbolic.reachability import diagnose_reachability
from embodied_agent.planning.tamp.pddlstream_bridge import StreamTracker, build_default_stream_map, solve_tamp
from embodied_agent.safety.monitor import SafetyMonitor
from embodied_agent.world_model.predicates import WorldModel


def test_single_arm_counterfactual_fails_t1_while_dual_arm_succeeds(
    fresh_env: DualPandaEnv,
    wm: WorldModel,
    limits: GlobalLimits,
    monitor: SafetyMonitor,
    scene: SceneConfig,
) -> None:
    fresh_env.set_object_pose("tray", np.array([0.0, -0.22, 0.765]), np.array([1.0, 0.0, 0.0, 0.0]))
    mujoco.mj_forward(fresh_env.model, fresh_env.data)

    # 1. Symbolic single-arm counterfactual (right arm masked)
    prob_single = build_pddlstream_inputs(
        wm, goal_object="tray", enabled_arms=("left",), include_bimanual=True
    )
    rep_single = diagnose_reachability(prob_single, run_fd=True)
    assert rep_single.reachable is False

    # 2. Physical single-arm counterfactual: left arm grasps one tray handle and tries to lift 12 cm.
    # Because handle is offset 0.17 m from CoM, single-arm lift tilts/fails Upright(<5 deg) and InRegion.
    monitor.reset_state()
    hq_l = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
    tp = fresh_env.object_pose("tray")
    hl = hand_pose_from_grasp_pose(tp.position + np.array([-0.17, 0.0, 0.02]), hq_l)
    ik = solve_arm_ik(fresh_env.model, fresh_env.data, "left", hl.position, hl.quaternion, ignored_bodies=("tray",))
    assert ik.success

    runner = PrimitiveRunner(fresh_env, wm, limits, monitor)
    # 0.4 rad/s keeps the EE under the 0.25 m/s safety limit; the default
    # 1.2 rad/s would trip ee_speed before the baseline attempt happens.
    assert runner.move_joint("left", ik.q, max_joint_vel=0.4).status == "success"
    assert runner.grasp("left", "tray").status == "success"
    assert runner.move_relative("left", np.array([0.0, 0.0, 0.14])).status == "success"
    assert runner.move_relative("left", np.array([0.0, 0.25, 0.0])).status == "success"
    tp_after = fresh_env.object_pose("tray")
    R_t = np.empty(9)
    mujoco.mju_quat2Mat(R_t, tp_after.quaternion)
    tilt_deg = float(np.degrees(np.arccos(np.clip(R_t.reshape(3, 3)[2, 2], -1.0, 1.0))))
    in_reg = wm.in_region("tray", region=scene.target_region)
    # Single-arm counterfactual cannot keep tray both upright (<5 deg) and moved into region!
    assert (not in_reg) or (tilt_deg > 5.0) or (tp_after.position[2] < 0.77)

    # 3. Dual-arm TAMP plans cleanly on the same task
    fresh_env.reset()
    fresh_env.set_object_pose("tray", np.array([0.0, -0.22, 0.765]), np.array([1.0, 0.0, 0.0, 0.0]))
    mujoco.mj_forward(fresh_env.model, fresh_env.data)
    prob_dual = build_pddlstream_inputs(wm, goal_object="tray", include_bimanual=True)
    tr = StreamTracker()
    smap = build_default_stream_map(wm, tracker=tr)
    res_dual = solve_tamp(prob_dual, smap, tracker=tr, max_time=15.0)
    assert res_dual.solved is True
