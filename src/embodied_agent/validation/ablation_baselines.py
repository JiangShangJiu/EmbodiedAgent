"""Realistic baseline & ablation runners for M7 evaluation (TASKS.md §9.3)."""

from __future__ import annotations

from dataclasses import asdict
import random
import time
from typing import Any

import mujoco
import numpy as np
import yaml

from ..config import GlobalLimits, SceneConfig
from ..environment.dual_panda import DualPandaConfig, DualPandaEnv, Pose
from ..execution.primitives import PrimitiveRunner
from ..planning.motion.dual_arm_ik import arm_q_from_data, hand_pose_from_grasp_pose, solve_arm_ik
from ..planning.symbolic.domain import build_pddlstream_inputs
from ..planning.tamp.pddlstream_bridge import StreamTracker, build_default_stream_map, solve_tamp
from ..safety.monitor import SafetyMonitor
from ..skills.compiler import CompileError, CompiledSkill, StaticCompiler
from ..skills.loader import SkillLoadError, load_skill_text
from ..skills.samplers import SAMPLER_CATALOG
from ..world_model.predicates import WorldModel, relative_pose
from .l1_geometry import validate_l1_geometry
from .l25_semantic import validate_l25_semantic
from .l2_rollout import L2Result, ScenePerturbation, apply_scene_perturbation, validate_l2_rollout
from .l3_distribution import validate_l3_distribution
from .t2_handover import T2Result, run_t2_hold_and_insert


def _tray_tilt_deg(env: DualPandaEnv, obj: str = "tray") -> float:
    r = np.empty(9)
    mujoco.mju_quat2Mat(r, env.object_pose(obj).quaternion)
    return float(np.degrees(np.arccos(np.clip(r.reshape(3, 3)[2, 2], -1.0, 1.0))))


def run_sequential_dual_arm_episode(
    env: DualPandaEnv,
    limits: GlobalLimits,
    scene: SceneConfig,
    spec: ScenePerturbation,
) -> dict[str, Any]:
    """Sequential arm-by-arm baseline (left acts before right; no simultaneous Cohold/Move)."""
    t0 = time.perf_counter()
    start, goal = apply_scene_perturbation(env, scene, spec, target_object="tray")
    wm = WorldModel(env, limits, region=scene.target_region)
    monitor = SafetyMonitor(limits)
    runner = PrimitiveRunner(env, wm, limits, monitor)

    hq_l = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
    hl = hand_pose_from_grasp_pose(start.position + np.array([-0.17, 0.0, 0.02]), hq_l)
    ik = solve_arm_ik(env.model, env.data, "left", hl.position, hl.quaternion, seed=spec.seed, ignored_bodies=("tray",))

    reason = ""
    if not ik.success:
        reason = f"ik_failed:{ik.reason}"
    else:
        r1 = runner.move_joint("left", ik.q, max_joint_vel=0.35, timeout_s=8.0)
        if r1.status != "success":
            reason = f"left_approach:{r1.status}"
        else:
            r2 = runner.grasp("left", "tray", timeout_s=2.0)
            if r2.status != "success":
                reason = f"sequential_single_grasp:{r2.message or r2.status}"
            else:
                r3 = runner.move_relative("left", np.array([0.0, 0.0, 0.12]), max_speed_m_s=0.06, timeout_s=4.0)
                if r3.status != "success":
                    reason = f"sequential_lift:{r3.status}"
                else:
                    delta = goal.position[:2] - start.position[:2]
                    r4 = runner.move_relative(
                        "left", np.array([float(delta[0]), float(delta[1]), 0.0]), max_speed_m_s=0.06, timeout_s=8.0
                    )
                    reason = f"sequential_move:{r4.status}" if r4.status != "success" else ""

    for _ in range(250):
        env.step_physics(runner._assemble_ctrl())

    tilt = _tray_tilt_deg(env)
    in_reg = bool(wm.in_region("tray", region=scene.target_region, vel_tol=0.01))
    both_empty = bool(wm.hand_empty("left") and wm.hand_empty("right"))
    safety = monitor.safety_stop_count > 0
    passed = bool(in_reg and tilt < 5.0 and not safety and env.object_pose("tray").position[2] > 0.74 and both_empty)
    if not passed and not reason:
        if safety:
            reason = "safety_stop"
        elif tilt >= 5.0:
            reason = f"tilt_exceeded:{tilt:.2f}deg"
        elif not in_reg:
            reason = "end_not_in_region"
        else:
            reason = "arms_not_released"
    return {
        "scene_id": spec.scene_id,
        "seed": spec.seed,
        "mirror": bool(spec.mirror),
        "passed": passed,
        "reason": reason,
        "safety_stopped": safety,
        "max_tilt_deg": round(tilt, 3),
        "internal_force_n": 0.0,
        "rel_pose_error_m": 0.0,
        "slip_m": 0.0,
        "min_arm_distance_m": round(float(env.arm_arm_min_distance()), 4),
        "both_arms_released": both_empty,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_code_as_policies_episode(
    env: DualPandaEnv,
    limits: GlobalLimits,
    scene: SceneConfig,
    spec: ScenePerturbation,
) -> dict[str, Any]:
    """Code-as-Policies baseline: direct PrimitiveRunner scripting without TAMP/DSL/Cohold-HQP."""
    t0 = time.perf_counter()
    start, goal = apply_scene_perturbation(env, scene, spec, target_object="tray")
    wm = WorldModel(env, limits, region=scene.target_region)
    monitor = SafetyMonitor(limits)
    runner = PrimitiveRunner(env, wm, limits, monitor)

    hq_l = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
    hq_r = np.array([0.0, -np.sqrt(0.5), np.sqrt(0.5), 0.0])
    hl = hand_pose_from_grasp_pose(start.position + np.array([-0.17, 0.0, 0.025]), hq_l)
    hr = hand_pose_from_grasp_pose(start.position + np.array([+0.17, 0.0, 0.025]), hq_r)
    hl_pre = Pose(hl.position + np.array([0.0, 0.0, 0.06]), hl.quaternion)
    hr_pre = Pose(hr.position + np.array([0.0, 0.0, 0.06]), hr.quaternion)

    reason = ""
    # Naive imperative Code-as-Policies sequence: approach pre-grasp, descend, grasp each arm,
    # lift/translate sequentially via MoveRelative without closed-chain IK or Cohold internal force.
    for arm, tgt in (("left", hl_pre), ("right", hr_pre)):
        r = runner.move_to_pose(arm, tgt, max_joint_vel=0.35, timeout_s=8.0)
        if r.status != "success":
            reason = f"cap_pre_{arm}:{r.status}:{r.message}"
            break
    if not reason:
        for arm in ("left", "right"):
            r = runner.move_relative(arm, np.array([0.0, 0.0, -0.06]), max_speed_m_s=0.05, timeout_s=4.0)
            if r.status != "success":
                reason = f"cap_descend_{arm}:{r.status}"
                break
    if not reason:
        for arm in ("left", "right"):
            runner._gripper_cmd[arm] = 0.0
        for _ in range(150):
            env.step_physics(runner._assemble_ctrl())
        # Lift and transport without coupled relative-pose maintenance or Cohold internal force
        delta = goal.position[:2] - start.position[:2]
        steps = [
            ("left", np.array([0.0, 0.0, 0.12])),
            ("right", np.array([0.0, 0.0, 0.12])),
            ("left", np.array([float(delta[0]), float(delta[1]), 0.0])),
            ("right", np.array([float(delta[0]), float(delta[1]), 0.0])),
            ("left", np.array([0.0, 0.0, -0.11])),
            ("right", np.array([0.0, 0.0, -0.11])),
        ]
        for arm, off in steps:
            r = runner.move_relative(arm, off, max_speed_m_s=0.04, timeout_s=8.0)
            if r.status != "success":
                reason = f"cap_move_{arm}:{r.status}:{r.message}"
                break
    if not reason and monitor.release_allowed:
        runner.release(("left", "right"), timeout_s=3.0)

    for _ in range(250):
        env.step_physics(runner._assemble_ctrl())

    tilt = _tray_tilt_deg(env)
    in_reg = bool(wm.in_region("tray", region=scene.target_region, vel_tol=0.01))
    both_empty = bool(wm.hand_empty("left") and wm.hand_empty("right"))
    safety = monitor.safety_stop_count > 0
    passed = bool(in_reg and tilt < 5.0 and not safety and both_empty)
    if not passed and not reason:
        if safety:
            reason = "safety_stop"
        elif tilt >= 5.0:
            reason = f"tilt_exceeded:{tilt:.2f}deg"
        elif not in_reg:
            reason = "end_not_in_region"
        else:
            reason = "arms_not_released"
    return {
        "scene_id": spec.scene_id,
        "seed": spec.seed,
        "mirror": bool(spec.mirror),
        "passed": passed,
        "reason": reason,
        "safety_stopped": safety,
        "max_tilt_deg": round(tilt, 3),
        "internal_force_n": 0.0,
        "rel_pose_error_m": 0.0,
        "slip_m": 0.0,
        "min_arm_distance_m": round(float(env.arm_arm_min_distance()), 4),
        "both_arms_released": both_empty,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_symbolic_unavailable_episode(
    env: DualPandaEnv,
    limits: GlobalLimits,
    scene: SceneConfig,
    spec: ScenePerturbation,
    *,
    mode: str,
    push_skill: CompiledSkill | None = None,
) -> dict[str, Any]:
    """Evaluate no_persistence (empty library) or retrieval_only (fixed pick/place/push)."""
    t0 = time.perf_counter()
    apply_scene_perturbation(env, scene, spec, target_object="tray")
    wm = WorldModel(env, limits, region=scene.target_region)
    extras: list[CompiledSkill] = []
    if mode == "retrieval_only" and push_skill is not None:
        # Scope filtering keeps non-tray skills (cylinder/box push) out of tray planning.
        obj_kinds = push_skill.skill.scope.get("object_kinds", [])
        if not obj_kinds or "tray" in obj_kinds:
            extras.append(push_skill)
    prob = build_pddlstream_inputs(
        wm,
        goal_object="tray",
        goal_region="target_region",
        include_bimanual=False,
        extra_skills=extras,
    )
    extra_streams = [s for sk in extras for s in sk.streams] or None
    res = solve_tamp(
        prob,
        build_default_stream_map(wm, seed=spec.seed, extra_skill_streams=extra_streams),
        max_time=4.0,
    )
    reason = res.failure.type if res.failure else ("unsolved" if not res.solved else "")
    return {
        "scene_id": spec.scene_id,
        "seed": spec.seed,
        "mirror": bool(spec.mirror),
        "passed": bool(res.solved),
        "reason": f"{mode}:{reason}",
        "safety_stopped": False,
        "max_tilt_deg": 0.0,
        "internal_force_n": 0.0,
        "rel_pose_error_m": 0.0,
        "slip_m": 0.0,
        "min_arm_distance_m": round(float(env.arm_arm_min_distance()), 4),
        "both_arms_released": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def make_no_l3_nominal_candidate(base_release_skill_yaml: str) -> str:
    """Create a candidate that passes nominal L0–L2.5 yet skips L3 perturbation screening.

    Over-tight nominal physical bounds (max_force_n=18 N vs nominal ~10.7 N, band
    [28, 45] N) pass single-scene nominal L0–L2.5 cleanly, then fail on perturbed
    mirror/mass/friction episodes that L3 would have caught before registration.
    """
    data = yaml.safe_load(base_release_skill_yaml)
    sk = data["skill"]
    sk["name"] = "bimanual_tray_carry_no_l3"
    sk["version"] = "0.1.0"
    for step in sk["execution"]:
        if step["primitive"] == "Cohold":
            step["internal_force_n"] = 32.0
    sk["validation"]["physical"]["internal_force_n"] = {"min": 28.0, "max": 45.0}
    sk["validation"]["physical"]["max_force_n"] = 18.0
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def run_random_grid_dsl_search(
    config: DualPandaConfig,
    limits: GlobalLimits,
    scene: SceneConfig,
    *,
    budget: int = 25,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Random/grid DSL v2 search baseline without LLM guidance under bounded budget."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    compiler = StaticCompiler(limits, SAMPLER_CATALOG)
    env = DualPandaEnv(config)
    env.set_object_pose("tray", np.array([0.0, -0.22, 0.765]), np.array([1.0, 0.0, 0.0, 0.0]))
    mujoco.mj_forward(env.model, env.data)
    wm = WorldModel(env, limits, region=scene.target_region)
    start_p = env.object_pose("tray")
    goal_p = Pose(np.array([0.0, 0.0, start_p.position[2]]), np.array([1.0, 0.0, 0.0, 0.0]))

    # Combinatorial grid/random space over structured DSL v2 fields
    arm_modes = ["left", "both"]
    pre_grasps = [False, True]
    samplers = ["contact_grasp", "bimanual_contact_carry"]
    exec_tails = [["Observe"], ["Release", "Observe"]]
    effect_modes = ["atpose_and_coholding", "atpose_only"]
    force_levels = [15.0, 35.0, 65.0]
    streams_domains = ["fluent", "static"]

    l0_valid = 0
    l1_valid = 0
    l2_valid = 0
    best_compiled: CompiledSkill | None = None
    best_yaml = ""
    trials_log: list[dict[str, Any]] = []

    for i in range(budget):
        arms_mode = rng.choice(arm_modes)
        has_pre = rng.choice(pre_grasps)
        sampler = rng.choice(samplers)
        tail = rng.choice(exec_tails)
        eff_mode = rng.choice(effect_modes)
        f_int = rng.choice(force_levels)
        dom_mode = rng.choice(streams_domains)

        pre_steps = (
            [
                {
                    "primitive": "MoveToPose",
                    "arms": ["left"],
                    "frame": "world",
                    "target": {"op": "pre_grasp", "args": ["g_left"]},
                    "clearance_m": 0.03,
                    "stiffness": {"translation": [800, 800, 400], "rotation": [50, 50, 50]},
                    "timeout_s": 8.0,
                },
                {
                    "primitive": "MoveToPose",
                    "arms": ["right"],
                    "frame": "world",
                    "target": {"op": "pre_grasp", "args": ["g_right"]},
                    "clearance_m": 0.03,
                    "stiffness": {"translation": [800, 800, 400], "rotation": [50, 50, 50]},
                    "timeout_s": 8.0,
                },
            ]
            if has_pre
            else []
        )
        steps = [
            *pre_steps,
            {
                "primitive": "Cohold",
                "arms": ["left", "right"],
                "frame": "world",
                "targets": {"left": "g_left", "right": "g_right"},
                "relative_pose": "rel",
                "internal_force_n": f_int,
                "stiffness": {"translation": [800, 800, 400], "rotation": [50, 50, 50]},
                "timeout_s": 10.0,
            },
            {
                "primitive": "BimanualMove",
                "arms": ["left", "right"],
                "frame": "world",
                "targets": {"left": "traj_left", "right": "traj_right"},
                "maintain": {"constraint": "relative_pose", "value": "rel", "tol": {"position_m": 0.01, "orientation_deg": 5.0}},
                "max_speed_m_s": 0.15,
                "stiffness": {"translation": [150, 900, 900], "rotation": [60, 60, 60]},
                "timeout_s": 20.0,
            },
        ]
        for tname in tail:
            if tname == "Release":
                steps.append({"primitive": "Release", "arms": ["left", "right"], "frame": "world", "timeout_s": 3.0})
            else:
                steps.append({"primitive": "Observe", "arms": ["left", "right"], "frame": "world", "timeout_s": 2.0})

        dom = (
            [{"pred": "AtPose", "args": ["o", "p_start"]}, {"pred": "Pose", "args": ["o", "p_goal"]}]
            if dom_mode == "fluent"
            else [
                {"pred": "Movable", "args": ["o"]},
                {"pred": "BimanualCapable", "args": ["o"]},
                {"pred": "Pose", "args": ["o", "p_start"]},
                {"pred": "Pose", "args": ["o", "p_goal"]},
            ]
        )
        add_eff = [{"pred": "AtPose", "args": ["o", "p_goal"]}]
        checks = [{"pred": "AtPose", "args": ["o", "p_goal"], "position_tol_m": 0.005, "orientation_tol_deg": 5.0}]
        cov = ["AtPose"]
        if eff_mode == "atpose_and_coholding":
            add_eff.append({"pred": "CoHolding", "args": ["o", "left", "right", "g_left", "g_right"]})
            checks.append({"pred": "CoHolding", "args": ["o", "left", "right", "g_left", "g_right"]})
            cov.append("CoHolding")

        cand = {
            "skill": {
                "schema_version": "2.0",
                "name": f"rand_dsl_{i:02d}",
                "version": "0.1.0",
                "description": "Random/grid DSL search candidate.",
                "scope": {"object_kinds": ["tray"], "arms": ["left", "right"]},
                "arms": {"mode": arms_mode, "roles": {"left": "holder", "right": "holder"}},
                "load_share": {"left": 0.5, "right": 0.5},
                "parameters": [
                    {"name": "o", "type": "movable"},
                    {"name": "p_start", "type": "pose"},
                    {"name": "p_goal", "type": "pose"},
                    {"name": "g_left", "type": "grasp"},
                    {"name": "g_right", "type": "grasp"},
                    {"name": "rel", "type": "relative_pose"},
                    {"name": "traj_left", "type": "trajectory"},
                    {"name": "traj_right", "type": "trajectory"},
                ],
                "preconditions": [
                    {"pred": "Movable", "args": ["o"]},
                    {"pred": "BimanualCapable", "args": ["o"]},
                    {"pred": "AtPose", "args": ["o", "p_start"]},
                    {"pred": "HandEmpty", "args": ["left"]},
                    {"pred": "HandEmpty", "args": ["right"]},
                    {"pred": "BimanualGraspable", "args": ["o", "g_left", "g_right"]},
                    {"pred": "CoholdFeasible", "args": ["o", "g_left", "g_right", "rel"]},
                    {"pred": "DualArmMotion", "args": ["traj_left", "traj_right"]},
                ],
                "effects": {"add": add_eff, "del": [{"pred": "AtPose", "args": ["o", "p_start"]}]},
                "streams": [
                    {
                        "name": "plan-bimanual-carry",
                        "domain": dom,
                        "inputs": ["o", "p_start", "p_goal"],
                        "outputs": ["g_left", "g_right", "rel", "traj_left", "traj_right"],
                        "certified": [
                            {"pred": "BimanualGraspable", "args": ["o", "g_left", "g_right"]},
                            {"pred": "CoholdFeasible", "args": ["o", "g_left", "g_right", "rel"]},
                            {"pred": "DualArmMotion", "args": ["traj_left", "traj_right"]},
                        ],
                        "sampler": sampler,
                    }
                ],
                "execution": steps,
                "validation": {
                    "static": [
                        "schema", "types", "predicates", "arms_bound", "sync_declared",
                        "load_share_sums_to_one", "limits_within_global",
                    ],
                    "geometric": [
                        "ik_both", "closed_chain_ik", "arm_arm_collision",
                        "path_collision", "swept_object_collision", "allowed_contacts",
                    ],
                    "physical": {
                        "allowed_contacts": [["left_finger", "o"], ["right_finger", "o"], ["o", "table"]],
                        "max_force_n": 45.0,
                        "sync_tolerance_ms": 20.0,
                        "internal_force_n": {"min": 25.0, "max": 45.0},
                    },
                    "effect": {"checks": checks, "coverage": cov},
                },
            }
        }
        yaml_text = yaml.safe_dump(cand, sort_keys=False)
        stage = "L0"
        passed = False
        try:
            sk = load_skill_text(yaml_text)
            comp = compiler.compile(sk)
            l0_valid += 1
            stage = "L1"
            r1 = validate_l1_geometry(sk, env, wm, limits, scene, start_pose=start_p, goal_pose=goal_p)
            if r1.passed:
                l1_valid += 1
                stage = "L2"
                r2 = validate_l2_rollout(comp, config, limits, scene, use_tamp=False, check_end_in_region=True)
                if r2.passed:
                    l2_valid += 1
                    stage = "L2.5"
                    r25 = validate_l25_semantic(comp, config, limits, scene)
                    if r25.passed:
                        best_compiled = comp
                        best_yaml = yaml_text
                        passed = True
                        stage = "PASS"
                        trials_log.append({"trial": i, "stage": stage, "passed": True})
                        break
        except (SkillLoadError, CompileError):
            pass
        trials_log.append({"trial": i, "stage": stage, "passed": passed})

    return {
        "budget": budget,
        "trials_used": len(trials_log),
        "found_valid_skill": best_compiled is not None,
        "l0_valid_count": l0_valid,
        "l1_valid_count": l1_valid,
        "l2_valid_count": l2_valid,
        "best_skill_yaml": best_yaml,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "trials": trials_log,
    }


def eval_t2_maintain_ablation(
    t2_config: DualPandaConfig,
    limits: GlobalLimits,
    scene_t2: SceneConfig,
    *,
    n: int = 20,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Evaluate T2 hold-and-insert with MaintainConstraint ON vs OFF across perturbed scenes."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    noise_max = float(scene_t2.distribution.get("pose_noise_m", 0.003))
    perts = [
        (
            float(rng.uniform(0.8, 1.2)),
            float(rng.uniform(0.7, 1.3)),
            (float(rng.uniform(-noise_max, noise_max)), float(rng.uniform(-noise_max, noise_max))),
        )
        for _ in range(n)
    ]
    rows_on: list[dict[str, Any]] = []
    rows_off: list[dict[str, Any]] = []
    for idx, (ms, fs, pn) in enumerate(perts):
        r_on = run_t2_hold_and_insert(
            t2_config, limits, scene_t2, seed=seed + idx, mass_scale=ms, friction_scale=fs, pose_noise_xy_m=pn,
            use_maintain_constraint=True,
        )
        r_off = run_t2_hold_and_insert(
            t2_config, limits, scene_t2, seed=seed + idx, mass_scale=ms, friction_scale=fs, pose_noise_xy_m=pn,
            use_maintain_constraint=False,
        )
        rows_on.append(asdict(r_on))
        rows_off.append(asdict(r_off))
    return {
        "n": n,
        "maintain_on_success": sum(1 for r in rows_on if r["passed"]),
        "maintain_off_success": sum(1 for r in rows_off if r["passed"]),
        "on_episodes": rows_on,
        "off_episodes": rows_off,
    }
