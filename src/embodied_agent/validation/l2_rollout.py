"""L2 physical rollout validation in an isolated MuJoCo simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable

import mujoco
import numpy as np

from ..config import GlobalLimits, SceneConfig, SceneRegion
from ..environment.dual_panda import DualPandaConfig, DualPandaEnv, Pose
from ..execution.executor import SkillExecutor
from ..execution.primitives import PrimitiveRunner
from ..planning.motion.closed_chain_ik import solve_closed_chain_ik
from ..planning.motion.dual_arm_ik import FINGERTIP_OFFSET_Z, arm_q_from_data, hand_pose_from_grasp_pose, solve_arm_ik
from ..planning.motion.dual_arm_motion import plan_dual_arm_carry_trajectory, plan_dual_arm_motion
from ..planning.symbolic.domain import SymbolicPlanStep, build_dual_arm_domain, build_pddlstream_inputs
from ..planning.tamp.pddlstream_bridge import build_default_stream_map, solve_tamp
from ..safety.monitor import SafetyMonitor
from ..skills.compiler import CompiledSkill
from ..world_model.predicates import WorldModel, relative_pose


@dataclass(frozen=True)
class ScenePerturbation:
    scene_id: str = "nominal"
    seed: int = 0
    mass_scale: float = 1.0
    friction_scale: float = 1.0
    pose_noise_xy_m: tuple[float, float] = (0.0, 0.0)
    mirror: bool = False
    control_delay_steps: int = 0
    start_xy: tuple[float, float] | None = None
    goal_xy: tuple[float, float] | None = None


@dataclass
class L2Result:
    passed: bool
    reason: str = ""
    max_force_n: float = 0.0
    internal_force_n: float = 0.0
    rel_pose_error_m: float = 0.0
    rel_ori_error_deg: float = 0.0
    max_tilt_deg: float = 0.0
    slip_m: float = 0.0
    sync_error_ms: float = 0.0
    min_arm_distance_m: float = 0.20
    safety_stopped: bool = False
    disallowed_contacts: list[tuple[str, str]] = field(default_factory=list)
    used_tamp: bool = False
    elapsed_s: float = 0.0
    goal_pose: Pose | None = None


def _ensure_base_physics(env: DualPandaEnv) -> None:
    if not hasattr(env, "_base_body_mass"):
        env._base_body_mass = env.model.body_mass.copy()  # type: ignore[attr-defined]
        env._base_body_inertia = env.model.body_inertia.copy()  # type: ignore[attr-defined]
        env._base_geom_friction = env.model.geom_friction.copy()  # type: ignore[attr-defined]
        env._base_pair_friction = env.model.pair_friction.copy()  # type: ignore[attr-defined]


def restore_base_physics(env: DualPandaEnv) -> None:
    _ensure_base_physics(env)
    env.model.body_mass[:] = env._base_body_mass  # type: ignore[attr-defined]
    env.model.body_inertia[:] = env._base_body_inertia  # type: ignore[attr-defined]
    env.model.geom_friction[:] = env._base_geom_friction  # type: ignore[attr-defined]
    env.model.pair_friction[:] = env._base_pair_friction  # type: ignore[attr-defined]


def apply_scene_perturbation(
    env: DualPandaEnv,
    scene: SceneConfig,
    spec: ScenePerturbation,
    *,
    target_object: str = "tray",
) -> tuple[Pose, Pose]:
    """Reset ``env`` and apply deterministic mass/friction/layout perturbations."""
    env.reset()
    restore_base_physics(env)

    # Mass scaling
    if target_object in env.body_ids and abs(spec.mass_scale - 1.0) > 1e-6:
        bid = env.body_ids[target_object]
        env.model.body_mass[bid] = env._base_body_mass[bid] * float(spec.mass_scale)  # type: ignore[attr-defined]
        env.model.body_inertia[bid] = env._base_body_inertia[bid] * float(spec.mass_scale)  # type: ignore[attr-defined]

    # Friction scaling on object geoms, finger pad geoms, and explicit object-table pairs
    if abs(spec.friction_scale - 1.0) > 1e-6:
        scale = float(spec.friction_scale)
        finger_bodies = {
            env.body_ids[b]
            for b in ("left_left_finger", "left_right_finger", "right_left_finger", "right_right_finger")
            if b in env.body_ids
        }
        obj_bid = env.body_ids.get(target_object, -1)
        for gid in range(env.model.ngeom):
            gb = int(env.model.geom_bodyid[gid])
            if gb == obj_bid or gb in finger_bodies:
                env.model.geom_friction[gid, 0] = env._base_geom_friction[gid, 0] * scale  # type: ignore[attr-defined]
        for pid in range(env.model.npair):
            g1 = int(env.model.pair_geom1[pid])
            g2 = int(env.model.pair_geom2[pid])
            if int(env.model.geom_bodyid[g1]) == obj_bid or int(env.model.geom_bodyid[g2]) == obj_bid:
                env.model.pair_friction[pid, :2] = env._base_pair_friction[pid, :2] * scale  # type: ignore[attr-defined]

    # Compute start and goal coordinates cleanly within Panda workspace
    if spec.start_xy is not None:
        sx, sy = spec.start_xy
    elif spec.mirror:
        sx, sy = 0.04, 0.22
    else:
        sx, sy = 0.0, -0.22

    if spec.goal_xy is not None:
        gx, gy = spec.goal_xy
    elif spec.mirror:
        gx, gy = -0.02, -0.06
    else:
        gx, gy = 0.0, 0.08

    sx += float(spec.pose_noise_xy_m[0])
    sy += float(spec.pose_noise_xy_m[1])

    if spec.mirror:
        for aux in ("box", "disk"):
            if aux in env.object_joint_ids:
                ap = env.object_pose(aux)
                env.set_object_pose(aux, np.array([ap.position[0], -ap.position[1], ap.position[2]]), ap.quaternion)

    nominal_pose = env.object_pose(target_object)
    start_pos = np.array([sx, sy, nominal_pose.position[2]], dtype=float)
    env.set_object_pose(target_object, start_pos, nominal_pose.quaternion)
    for _ in range(150):
        env.step_physics()
    settled_start = env.object_pose(target_object)
    goal_pose = Pose(np.array([gx, gy, settled_start.position[2] + 0.001], dtype=float), np.array([1.0, 0.0, 0.0, 0.0]))
    return settled_start, goal_pose


def _expand_contact_tokens(token: str, target_object: str) -> set[str]:
    if token in ("o", "obj", target_object):
        return {target_object}
    if token == "left_finger":
        return {"left_left_finger", "left_right_finger"}
    if token == "right_finger":
        return {"right_left_finger", "right_right_finger"}
    if token == "left_arm":
        return {"left_hand", "left_left_finger", "left_right_finger"}
    if token == "right_arm":
        return {"right_hand", "right_left_finger", "right_right_finger"}
    return {token}


def check_allowed_contacts(
    contacts: list[tuple[str, str]],
    allowed_patterns: list[list[str]],
    target_object: str,
) -> list[tuple[str, str]]:
    """Return contacts involving robot arms or target_object that are not allowed."""
    if not allowed_patterns:
        return []
    expanded = [
        (_expand_contact_tokens(pair[0], target_object), _expand_contact_tokens(pair[1], target_object))
        for pair in allowed_patterns
        if len(pair) == 2
    ]
    bad: list[tuple[str, str]] = []
    for b1, b2 in contacts:
        involves_active = (
            b1 == target_object
            or b2 == target_object
            or b1.startswith("left_")
            or b1.startswith("right_")
            or b2.startswith("left_")
            or b2.startswith("right_")
        )
        if not involves_active:
            continue
        ok = any((b1 in s1 and b2 in s2) or (b1 in s2 and b2 in s1) for s1, s2 in expanded)
        if not ok:
            bad.append((b1, b2))
    return bad


def _grasp_quat(arm: str, axis: str = "x") -> np.ndarray:
    if axis == "x":
        return (
            np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
            if arm == "left"
            else np.array([0.0, -np.sqrt(0.5), np.sqrt(0.5), 0.0])
        )
    return np.array([0.0, 1.0, 0.0, 0.0]) if arm == "left" else np.array([0.0, 0.0, 1.0, 0.0])


def _ground_bimanual_args(
    compiled: CompiledSkill,
    env: DualPandaEnv,
    wm: WorldModel,
    start_pose: Pose,
    goal_pose: Pose,
    target_object: str,
    seed: int = 0,
) -> tuple[tuple[Any, ...] | None, str]:
    obj = wm.objects[target_object]
    hx = (obj.size[0] + 0.02) if obj.kind == "tray" else (obj.handle_spacing_m or 0.30) / 2.0
    z_off = 0.027 if obj.kind == "tray" else 0.0
    off_l = np.array([-hx, 0.0, z_off])
    off_r = np.array([+hx, 0.0, z_off])
    hq_l = _grasp_quat("left", axis="x")
    hq_r = _grasp_quat("right", axis="x")

    hl_hand_off = off_l + np.array([0.0, 0.0, FINGERTIP_OFFSET_Z])
    hr_hand_off = off_r + np.array([0.0, 0.0, FINGERTIP_OFFSET_Z])
    hl = Pose(start_pose.position + hl_hand_off, hq_l)
    hr = Pose(start_pose.position + hr_hand_off, hq_r)
    rel = relative_pose(hl, hr)

    g_l = ("bimanual_grasp", "left", target_object, *off_l.round(4), *hq_l.round(4))
    g_r = ("bimanual_grasp", "right", target_object, *off_r.round(4), *hq_r.round(4))
    p1_tok = tuple(round(float(x), 5) for x in (*start_pose.position, *start_pose.quaternion))
    p2_tok = tuple(round(float(x), 5) for x in (*goal_pose.position, *goal_pose.quaternion))
    rel_tok = tuple(round(float(x), 6) for x in (*rel.position, *rel.quaternion))

    cc = solve_closed_chain_ik(
        env.model, env.data, hl, hr, rel_pose=rel, seed=seed, ignored_bodies=(target_object,)
    )
    if not cc.success:
        return None, f"closed_chain_ik:{cc.reason}"

    need_carry = any(p.type in ("cartesian_path", "trajectory") for p in compiled.skill.parameters)
    dual = None
    if need_carry:
        dual = plan_dual_arm_carry_trajectory(
            env.model,
            env.data,
            target_object,
            start_pose,
            goal_pose,
            hl_hand_off,
            hr_hand_off,
            hq_l,
            hq_r,
            seed=seed,
        )
        if not dual.success:
            return None, dual.reason

    vals: list[Any] = []
    for p in compiled.skill.parameters:
        pname = p.name.lower()
        if p.type == "movable":
            vals.append(target_object)
        elif p.type == "pose":
            vals.append(p2_tok if ("goal" in pname or "p2" in pname or "end" in pname) else p1_tok)
        elif p.type == "grasp":
            vals.append(g_l if ("l" in pname and "r" not in pname) or pname.endswith("1") else g_r)
        elif p.type == "relative_pose":
            vals.append(rel_tok)
        elif p.type in ("cartesian_path", "trajectory"):
            assert dual is not None
            vals.append(dual.left if ("l" in pname or pname.endswith("1")) else dual.right)
        elif p.type == "joint_config":
            vals.append(
                tuple(round(float(x), 5) for x in (cc.q_left if "l" in pname or pname.endswith("1") else cc.q_right))
            )
        elif p.type == "arm":
            vals.append("left" if "l" in pname or pname.endswith("1") else "right")
        else:
            vals.append(None)
    return tuple(vals), ""


def _ground_single_arm_args(
    compiled: CompiledSkill,
    env: DualPandaEnv,
    start_pose: Pose,
    goal_pose: Pose,
    target_object: str,
    seed: int = 0,
) -> tuple[tuple[Any, ...] | None, str]:
    arm = compiled.skill.arms.mode if compiled.skill.arms.mode in ("left", "right") else "left"
    hq = _grasp_quat(arm, axis="y")
    g_tok = ("grasp", arm, target_object, "y", 0.0, 0.0, 0.0, *(round(float(v), 5) for v in hq))
    p_tok = tuple(round(float(x), 5) for x in (*start_pose.position, *start_pose.quaternion))
    p_goal_tok = tuple(round(float(x), 5) for x in (*goal_pose.position, *goal_pose.quaternion))
    target_hand = hand_pose_from_grasp_pose(
        goal_pose.position if "place" in compiled.skill.name else start_pose.position, hq
    )
    ik = solve_arm_ik(
        env.model, env.data, arm, target_hand.position, target_hand.quaternion, seed=seed, ignored_bodies=(target_object,)
    )
    if not ik.success:
        return None, ik.reason
    q_tok = tuple(round(float(x), 5) for x in ik.q)
    vals: list[Any] = []
    for p in compiled.skill.parameters:
        pname = p.name.lower()
        if p.type == "movable":
            vals.append(target_object)
        elif p.type == "arm":
            vals.append(arm)
        elif p.type == "pose":
            vals.append(p_goal_tok if ("goal" in pname or "place" in compiled.skill.name) else p_tok)
        elif p.type == "grasp":
            vals.append(g_tok)
        elif p.type == "joint_config":
            vals.append(q_tok)
        else:
            vals.append(None)
    return tuple(vals), ""


def validate_l2_rollout(
    compiled: CompiledSkill,
    config: DualPandaConfig,
    limits: GlobalLimits,
    scene: SceneConfig,
    *,
    env: DualPandaEnv | None = None,
    target_object: str | None = None,
    perturbation: ScenePerturbation | None = None,
    use_tamp: bool = True,
    inject_fault_step: int | None = None,
    check_end_in_region: bool = False,
    use_internal_force_control: bool = True,
    use_rel_constraint: bool = True,
    step_callback: Callable[[DualPandaEnv, dict[str, Any]], None] | None = None,
) -> L2Result:
    """Execute compiled skill on an isolated MuJoCo env and verify physical limits & contacts."""
    t0 = time.perf_counter()
    isolated_env = env if env is not None else DualPandaEnv(config)
    spec = perturbation or ScenePerturbation()
    target_obj = target_object or ("tray" if compiled.skill.arms.mode == "both" else "box")

    start_pose, goal_pose = apply_scene_perturbation(isolated_env, scene, spec, target_object=target_obj)
    monitor = SafetyMonitor(limits)
    wm = WorldModel(isolated_env, limits, region=scene.target_region)
    runner = PrimitiveRunner(isolated_env, wm, limits, monitor)
    executor = SkillExecutor(runner, wm)

    # Track minimum arm-arm separation and all contact pairs observed during rollout
    min_arm_dist = 0.20
    observed_contacts: list[tuple[str, str]] = []
    max_step_force = 0.0
    if_samples: list[float] = []

    def _obs_cb(e: DualPandaEnv, info: dict[str, Any]) -> None:
        nonlocal min_arm_dist, max_step_force
        d_arm = e.arm_arm_min_distance(distmax=0.20)
        min_arm_dist = min(min_arm_dist, d_arm)
        for c in e.contacts():
            observed_contacts.append((c.body1, c.body2))
            max_step_force = max(max_step_force, float(np.linalg.norm(c.force[:3])))
        if "f_int" in info:
            if_samples.append(float(info["f_int"]))
        if step_callback is not None:
            step_callback(e, info)

    runner.step_callback = _obs_cb

    used_tamp = False
    plan_steps: list[SymbolicPlanStep] = []
    if use_tamp:
        prob = build_pddlstream_inputs(
            wm,
            goal_object=target_obj,
            goal_region="target_region",
            include_bimanual=False,
            extra_skills=[compiled],
        )
        smap = build_default_stream_map(wm, seed=spec.seed, extra_skill_streams=compiled.streams)
        tamp_res = solve_tamp(prob, smap, max_time=10.0)
        if tamp_res.solved and any(s.name == compiled.skill.name for s in tamp_res.plan):
            plan_steps = tamp_res.plan
            used_tamp = True

    if not plan_steps:
        if compiled.skill.arms.mode == "both":
            args, err = _ground_bimanual_args(
                compiled, isolated_env, wm, start_pose, goal_pose, target_obj, seed=spec.seed
            )
        else:
            args, err = _ground_single_arm_args(
                compiled, isolated_env, start_pose, goal_pose, target_obj, seed=spec.seed
            )
        if args is None:
            return L2Result(False, reason=f"grounding_failed:{err}", elapsed_s=time.perf_counter() - t0)
        plan_steps = [
            SymbolicPlanStep(
                compiled.skill.name,
                args,
                arms=tuple(compiled.skill.execution[0].arms),
                roles=dict(compiled.skill.arms.roles),
            )
        ]

    # Extract planned goal pose if TAMP grounded p_goal dynamically (skip rel_pose!)
    if used_tamp and plan_steps:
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
                        p_cand = Pose(np.asarray(stp.args[pi][:3], dtype=float), np.asarray(stp.args[pi][3:7], dtype=float))
                        if float(np.linalg.norm(p_cand.position - start_pose.position)) > 0.02:
                            goal_pose = p_cand
                            break

    # Execute skill (apply optional actuator command delay if requested)
    if spec.control_delay_steps > 0:
        from collections import deque

        orig_assemble = runner._assemble_ctrl
        delay_q: deque[np.ndarray] = deque(maxlen=spec.control_delay_steps + 1)

        def _delayed_assemble(*args: Any, **kwargs: Any) -> np.ndarray:
            ctrl_now = orig_assemble(*args, **kwargs)
            if not delay_q:
                for _ in range(spec.control_delay_steps):
                    delay_q.append(ctrl_now.copy())
            delay_q.append(ctrl_now.copy())
            return delay_q.popleft()

        runner._assemble_ctrl = _delayed_assemble  # type: ignore[method-assign]

    exec_res = executor.execute_plan(
        plan_steps,
        compiled_skills={compiled.skill.name: compiled},
        inject_fault_step=inject_fault_step,
        use_internal_force_control=use_internal_force_control,
        use_rel_constraint=use_rel_constraint,
    )
    # Also allow settling after final release/observe when testing end placement
    for _ in range(250):
        isolated_env.step_physics(runner._assemble_ctrl())

    if not exec_res.success:
        f_type = exec_res.failure.type if exec_res.failure else "execution_failure"
        return L2Result(
            False,
            reason=f"{f_type}:{exec_res.failure.domain_note if exec_res.failure else ''}",
            max_force_n=max(max_step_force, exec_res.failure.measured.get("max_force_n", 0.0) if exec_res.failure else 0.0),
            internal_force_n=float(exec_res.coordination.get("internal_force_n", 0.0)),
            rel_pose_error_m=float(exec_res.coordination.get("rel_pose_error_m", 0.0)),
            rel_ori_error_deg=float(exec_res.coordination.get("rel_ori_error_deg", 0.0)),
            max_tilt_deg=float(exec_res.coordination.get("max_tilt_deg", 0.0)),
            slip_m=float(exec_res.coordination.get("slip_m", 0.0)),
            min_arm_distance_m=min_arm_dist,
            safety_stopped=(f_type == "safety_stop" or monitor.safety_stop_count > 0),
            used_tamp=used_tamp,
            elapsed_s=time.perf_counter() - t0,
            goal_pose=goal_pose,
        )

    coord = exec_res.coordination
    slip_val = float(coord.get("slip_m", 0.0))
    max_f = max(max_step_force, max((s.get("max_force_n", 0.0) for s in exec_res.per_step), default=0.0))
    obj_lim = float(limits.object_contact_force_limits_n.get(target_obj, limits.max_contact_force_n))
    max_allowed_f = min(float(compiled.skill.validation.physical.max_force_n), obj_lim)
    if max_f > max_allowed_f + 1e-6:
        return L2Result(
            False,
            reason=f"force_limit_exceeded:{max_f:.2f}>{max_allowed_f:.2f}",
            max_force_n=max_f,
            internal_force_n=float(coord.get("internal_force_n", 0.0)),
            rel_pose_error_m=float(coord.get("rel_pose_error_m", 0.0)),
            rel_ori_error_deg=float(coord.get("rel_ori_error_deg", 0.0)),
            max_tilt_deg=float(coord.get("max_tilt_deg", 0.0)),
            slip_m=slip_val,
            min_arm_distance_m=min_arm_dist,
            used_tamp=used_tamp,
            elapsed_s=time.perf_counter() - t0,
            goal_pose=goal_pose,
        )

    if_band = compiled.skill.validation.physical.internal_force_n
    if compiled.skill.arms.mode == "both" and if_band is not None:
        lo_i = float(if_band.get("min", 0.0))
        hi_i = float(if_band.get("max", 50.0))
        measured_if = float(np.mean(if_samples)) if if_samples else float(coord.get("internal_force_n", 0.0))
        if measured_if < lo_i - 3.0 or float(coord.get("internal_force_n", 0.0)) > hi_i + 3.0:
            return L2Result(
                False,
                reason=f"internal_force_out_of_band:{measured_if:.2f} vs [{lo_i},{hi_i}]",
                max_force_n=max_f,
                internal_force_n=measured_if,
                rel_pose_error_m=float(coord.get("rel_pose_error_m", 0.0)),
                rel_ori_error_deg=float(coord.get("rel_ori_error_deg", 0.0)),
                max_tilt_deg=float(coord.get("max_tilt_deg", 0.0)),
                slip_m=slip_val,
                min_arm_distance_m=min_arm_dist,
                used_tamp=used_tamp,
                elapsed_s=time.perf_counter() - t0,
                goal_pose=goal_pose,
            )

    if compiled.skill.arms.mode == "both":
        rel_m = float(coord.get("rel_pose_error_m", 0.0))
        rel_deg = float(coord.get("rel_ori_error_deg", 0.0))
        tilt_deg = float(coord.get("max_tilt_deg", 0.0))
        if rel_m > 0.012 or rel_deg > 6.0:
            return L2Result(
                False,
                reason=f"rel_pose_violation:({rel_m:.4f}m,{rel_deg:.2f}deg)",
                max_force_n=max_f,
                internal_force_n=float(np.mean(if_samples)) if if_samples else float(coord.get("internal_force_n", 0.0)),
                rel_pose_error_m=rel_m,
                rel_ori_error_deg=rel_deg,
                max_tilt_deg=tilt_deg,
                slip_m=slip_val,
                min_arm_distance_m=min_arm_dist,
                used_tamp=used_tamp,
                elapsed_s=time.perf_counter() - t0,
                goal_pose=goal_pose,
            )
        if tilt_deg >= 5.0:
            return L2Result(
                False,
                reason=f"tilt_exceeded:{tilt_deg:.2f}deg",
                max_force_n=max_f,
                internal_force_n=float(np.mean(if_samples)) if if_samples else float(coord.get("internal_force_n", 0.0)),
                rel_pose_error_m=rel_m,
                rel_ori_error_deg=rel_deg,
                max_tilt_deg=tilt_deg,
                slip_m=slip_val,
                min_arm_distance_m=min_arm_dist,
                used_tamp=used_tamp,
                elapsed_s=time.perf_counter() - t0,
                goal_pose=goal_pose,
            )

    disallowed = check_allowed_contacts(
        list(dict.fromkeys(observed_contacts)),
        compiled.skill.validation.physical.allowed_contacts,
        target_obj,
    )
    if disallowed:
        return L2Result(
            False,
            reason=f"disallowed_contacts:{disallowed[:3]}",
            max_force_n=max_f,
            internal_force_n=float(np.mean(if_samples)) if if_samples else float(coord.get("internal_force_n", 0.0)),
            rel_pose_error_m=float(coord.get("rel_pose_error_m", 0.0)),
            rel_ori_error_deg=float(coord.get("rel_ori_error_deg", 0.0)),
            max_tilt_deg=float(coord.get("max_tilt_deg", 0.0)),
            slip_m=slip_val,
            min_arm_distance_m=min_arm_dist,
            disallowed_contacts=disallowed,
            used_tamp=used_tamp,
            elapsed_s=time.perf_counter() - t0,
            goal_pose=goal_pose,
        )

    if check_end_in_region and not wm.in_region(target_obj, region=scene.target_region, vel_tol=0.01):
        return L2Result(
            False,
            reason="end_not_in_region",
            max_force_n=max_f,
            internal_force_n=float(np.mean(if_samples)) if if_samples else float(coord.get("internal_force_n", 0.0)),
            rel_pose_error_m=float(coord.get("rel_pose_error_m", 0.0)),
            rel_ori_error_deg=float(coord.get("rel_ori_error_deg", 0.0)),
            max_tilt_deg=float(coord.get("max_tilt_deg", 0.0)),
            slip_m=slip_val,
            min_arm_distance_m=min_arm_dist,
            used_tamp=used_tamp,
            elapsed_s=time.perf_counter() - t0,
            goal_pose=goal_pose,
        )

    return L2Result(
        True,
        max_force_n=max_f,
        internal_force_n=float(np.mean(if_samples)) if if_samples else float(coord.get("internal_force_n", 0.0)),
        rel_pose_error_m=float(coord.get("rel_pose_error_m", 0.0)),
        rel_ori_error_deg=float(coord.get("rel_ori_error_deg", 0.0)),
        max_tilt_deg=float(coord.get("max_tilt_deg", 0.0)),
        slip_m=slip_val,
        min_arm_distance_m=min_arm_dist,
        safety_stopped=(monitor.safety_stop_count > 0),
        used_tamp=used_tamp,
        elapsed_s=time.perf_counter() - t0,
        goal_pose=goal_pose,
    )
