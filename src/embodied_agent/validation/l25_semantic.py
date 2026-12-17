"""L2.5 semantic validation: positive effect check, near-miss negative tests, and delta P/R."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import GlobalLimits, SceneConfig
from ..environment.dual_panda import DualPandaConfig, DualPandaEnv, Pose
from ..execution.executor import SkillExecutor, _resolve_pose_or_grasp
from ..execution.primitives import PrimitiveRunner
from ..planning.symbolic.domain import SymbolicPlanStep, build_pddlstream_inputs
from ..planning.tamp.pddlstream_bridge import build_default_stream_map, solve_tamp
from ..safety.monitor import SafetyMonitor
from ..skills.compiler import CompiledSkill
from ..skills.schema import FRAMES
from ..world_model.predicates import WorldModel, pose_error
from .l1_geometry import validate_l1_geometry
from .l2_rollout import (
    ScenePerturbation,
    _ground_bimanual_args,
    _ground_single_arm_args,
    apply_scene_perturbation,
)


@dataclass
class L25Result:
    passed: bool
    reason: str = ""
    effects_verified: bool = False
    add_precision: float = 0.0
    add_recall: float = 0.0
    del_precision: float = 0.0
    del_recall: float = 0.0
    negative_tests_passed: int = 0
    negative_tests_total: int = 0
    frame_ok: bool = False
    details: dict[str, Any] = field(default_factory=dict)


def _check_frame_sanity(compiled: CompiledSkill, limits: GlobalLimits) -> bool:
    for c in compiled.skill.execution:
        if c.frame not in FRAMES:
            return False
    ws = limits.workspace
    return bool(ws["x_min"] < ws["x_max"] and ws["y_min"] < ws["y_max"] and ws["z_min"] < ws["z_max"])


def validate_l25_semantic(
    compiled: CompiledSkill,
    config: DualPandaConfig,
    limits: GlobalLimits,
    scene: SceneConfig,
    *,
    env: DualPandaEnv | None = None,
    target_object: str | None = None,
    seed: int = 0,
) -> L25Result:
    """Verify declared add/del effects physically + run per-precondition near-miss negatives."""
    frame_ok = _check_frame_sanity(compiled, limits)
    if not frame_ok:
        return L25Result(False, reason="frame_check_failed", frame_ok=False)

    target_obj = target_object or ("tray" if compiled.skill.arms.mode == "both" else "box")
    isolated_env = env if env is not None else DualPandaEnv(config)
    start_pose, goal_pose = apply_scene_perturbation(
        isolated_env, scene, ScenePerturbation(seed=seed), target_object=target_obj
    )

    wm = WorldModel(isolated_env, limits, region=scene.target_region)
    monitor = SafetyMonitor(limits)
    runner = PrimitiveRunner(isolated_env, wm, limits, monitor)
    executor = SkillExecutor(runner, wm)

    facts_before = wm.current_facts()
    pose_before = wm.object_pose(target_obj)

    # Plan via PDDLStream if possible, else sampler grounding
    plan_steps: list[SymbolicPlanStep] = []
    prob = build_pddlstream_inputs(
        wm,
        goal_object=target_obj,
        goal_region="target_region",
        include_bimanual=False,
        extra_skills=[compiled],
    )
    smap = build_default_stream_map(wm, seed=seed, extra_skill_streams=compiled.streams)
    tamp_res = solve_tamp(prob, smap, max_time=10.0)
    if tamp_res.solved and any(s.name == compiled.skill.name for s in tamp_res.plan):
        plan_steps = tamp_res.plan
        pose_indices = [
            i for i, p in enumerate(compiled.skill.parameters)
            if p.type == "pose" and ("goal" in p.name or "p2" in p.name or "end" in p.name)
        ]
        if not pose_indices:
            pose_indices = [i for i, p in enumerate(compiled.skill.parameters) if p.type == "pose"]
        for stp in plan_steps:
            if stp.name == compiled.skill.name:
                for pi in pose_indices:
                    if pi < len(stp.args) and isinstance(stp.args[pi], tuple) and len(stp.args[pi]) == 7:
                        cand = Pose(np.asarray(stp.args[pi][:3], dtype=float), np.asarray(stp.args[pi][3:7], dtype=float))
                        if float(np.linalg.norm(cand.position - start_pose.position)) > 0.02:
                            goal_pose = cand
                            break
    else:
        if compiled.skill.arms.mode == "both":
            args, err = _ground_bimanual_args(compiled, isolated_env, wm, start_pose, goal_pose, target_obj, seed=seed)
        else:
            args, err = _ground_single_arm_args(compiled, isolated_env, start_pose, goal_pose, target_obj, seed=seed)
        if args is None:
            return L25Result(False, reason=f"positive_grounding_failed:{err}", frame_ok=True)
        plan_steps = [
            SymbolicPlanStep(
                compiled.skill.name,
                args,
                arms=tuple(compiled.skill.execution[0].arms),
                roles=dict(compiled.skill.arms.roles),
            )
        ]

    exec_res = executor.execute_plan(plan_steps, compiled_skills={compiled.skill.name: compiled})
    for _ in range(250):
        isolated_env.step_physics(runner._assemble_ctrl())
    if not exec_res.success:
        return L25Result(False, reason=f"positive_exec_failed:{exec_res.failure.type if exec_res.failure else ''}", frame_ok=True)

    facts_after = wm.current_facts()
    pose_after = wm.object_pose(target_obj)

    # 1. Verify declared effects add/del against real physical state
    check_tol_map = {c.pred: (c.position_tol_m, c.orientation_tol_deg) for c in compiled.skill.validation.effect.checks}
    declared_add_preds: set[str] = set()
    declared_del_preds: set[str] = set()

    # Use lenient physical settle tolerance <= declared check tol (plus tiny table-drop 2mm settle)
    for atom in compiled.skill.effects.add:
        declared_add_preds.add(atom.pred)
        if atom.pred == "AtPose":
            pos_tol, ori_tol = check_tol_map.get("AtPose", (0.005, 5.0))
            dp, da = pose_error(pose_after, goal_pose.position, goal_pose.quaternion)
            # Table settling at target x,y is primary physical AtPose accuracy; allow tiny vertical z settle if on table
            dp_xy = float(np.linalg.norm(pose_after.position[:2] - goal_pose.position[:2]))
            if dp_xy > pos_tol or abs(pose_after.position[2] - goal_pose.position[2]) > pos_tol + 0.002 or np.degrees(da) > ori_tol:
                return L25Result(
                    False,
                    reason=f"effect_AtPose_mismatch:dp={dp:.4f}m,xy={dp_xy:.4f}m,deg={np.degrees(da):.2f}",
                    frame_ok=True,
                )
        elif atom.pred == "CoHolding":
            if not facts_after["CoHolding"][target_obj]:
                return L25Result(
                    False,
                    reason="effect_CoHolding_false_after_execution",
                    frame_ok=True,
                )
        elif atom.pred == "Holding":
            arm = compiled.skill.arms.mode if compiled.skill.arms.mode in ("left", "right") else "left"
            if not facts_after["Holding"][(arm, target_obj)]:
                return L25Result(False, reason=f"effect_Holding_false_for_{arm}", frame_ok=True)
        elif atom.pred == "HandEmpty":
            for arg in atom.args:
                if arg in ("left", "right") and not facts_after["HandEmpty"][arg]:
                    return L25Result(False, reason=f"effect_HandEmpty_false_for_{arg}", frame_ok=True)

    for atom in compiled.skill.effects.del_:
        declared_del_preds.add(atom.pred)
        if atom.pred == "AtPose":
            dp0, _ = pose_error(pose_after, pose_before.position, pose_before.quaternion)
            if dp0 < 0.01:
                return L25Result(False, reason="effect_del_AtPose_object_did_not_move", frame_ok=True)
        elif atom.pred == "HandEmpty":
            for a_arm in ("left", "right"):
                if a_arm in atom.args or compiled.skill.arms.mode == "both" or compiled.skill.arms.mode == a_arm:
                    if facts_after["HandEmpty"][a_arm]:
                        return L25Result(False, reason=f"effect_del_HandEmpty_still_true_{a_arm}", frame_ok=True)

    # 2. Compute observation add/del precision and recall on monitored predicates
    real_added: set[str] = set()
    real_deleted: set[str] = set()
    dp_moved, _ = pose_error(pose_after, pose_before.position, pose_before.quaternion)
    if dp_moved > 0.01:
        real_added.add("AtPose")
        real_deleted.add("AtPose")
    for arm in ("left", "right"):
        if not facts_before["HandEmpty"][arm] and facts_after["HandEmpty"][arm]:
            real_added.add("HandEmpty")
        if facts_before["HandEmpty"][arm] and not facts_after["HandEmpty"][arm]:
            real_deleted.add("HandEmpty")
        if not facts_before["Holding"][(arm, target_obj)] and facts_after["Holding"][(arm, target_obj)]:
            real_added.add("Holding")
        if facts_before["Holding"][(arm, target_obj)] and not facts_after["Holding"][(arm, target_obj)]:
            real_deleted.add("Holding")
    if not facts_before["CoHolding"][target_obj] and facts_after["CoHolding"][target_obj]:
        real_added.add("CoHolding")
    if facts_before["CoHolding"][target_obj] and not facts_after["CoHolding"][target_obj]:
        real_deleted.add("CoHolding")

    add_tp = len(declared_add_preds & real_added)
    add_prec = add_tp / len(declared_add_preds) if declared_add_preds else 1.0
    add_rec = add_tp / len(real_added) if real_added else 1.0
    del_tp = len(declared_del_preds & real_deleted)
    del_prec = del_tp / len(declared_del_preds) if declared_del_preds else 1.0
    del_rec = del_tp / len(real_deleted) if real_deleted else 1.0

    # 3. Per-precondition near-miss negative tests on isolated env
    neg_passed = 0
    neg_total = 0

    # Negative 1: Near-miss out-of-reach object placement (must be rejected by L1/IK)
    neg_total += 1
    isolated_env.reset()
    out_of_reach_pose = Pose(np.array([0.0, 0.88, start_pose.position[2]]), start_pose.quaternion)
    l1_neg = validate_l1_geometry(
        compiled.skill,
        isolated_env,
        wm,
        limits,
        scene,
        target_object=target_obj,
        start_pose=out_of_reach_pose,
        goal_pose=goal_pose,
    )
    if not l1_neg.passed:
        neg_passed += 1

    # Negative 2: Precondition missing / single-arm forced for bimanual skill or ungraspable mass
    neg_total += 1
    isolated_env.reset()
    apply_scene_perturbation(isolated_env, scene, ScenePerturbation(seed=seed, mass_scale=12.0), target_object=target_obj)
    # Force WM object mass high so BimanualGraspable/Graspable or TAMP fails cleanly without false success
    from dataclasses import replace as dc_replace

    orig_mass = wm.objects[target_obj].mass_kg
    wm.objects[target_obj] = dc_replace(wm.objects[target_obj], mass_kg=orig_mass * 12.0)
    prob_neg = build_pddlstream_inputs(
        wm,
        goal_object=target_obj,
        goal_region="target_region",
        include_bimanual=False,
        extra_skills=[compiled],
        enabled_arms=("left",) if compiled.skill.arms.mode == "both" else ("left", "right"),
    )
    smap_neg = build_default_stream_map(wm, seed=seed, extra_skill_streams=compiled.streams)
    neg_res = solve_tamp(prob_neg, smap_neg, max_time=4.0)
    if not neg_res.solved:
        neg_passed += 1

    ok = (
        add_prec >= 1.0
        and add_rec >= 1.0
        and del_prec >= 1.0
        and del_rec >= 1.0
        and neg_passed == neg_total
    )
    return L25Result(
        passed=ok,
        reason="" if ok else f"delta_or_neg_failed:add=({add_prec:.2f},{add_rec:.2f}),del=({del_prec:.2f},{del_rec:.2f}),neg={neg_passed}/{neg_total}",
        effects_verified=True,
        add_precision=add_prec,
        add_recall=add_rec,
        del_precision=del_prec,
        del_recall=del_rec,
        negative_tests_passed=neg_passed,
        negative_tests_total=neg_total,
        frame_ok=frame_ok,
        details={
            "real_added": sorted(real_added),
            "real_deleted": sorted(real_deleted),
            "declared_add": sorted(declared_add_preds),
            "declared_del": sorted(declared_del_preds),
        },
    )
