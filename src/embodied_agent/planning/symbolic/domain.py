"""Arm-indexed PDDL domain and problem builder for dual-arm TAMP.

Note on PDDLStream compatibility: PDDLStream 2c7d6f5 explicitly raises
``NotImplementedError('Types are not currently supported')`` when `:typing` is
used in a PDDL domain.  All type constraints are therefore represented as
unary/binary type-guard predicates (e.g. ``(Arm ?arm)``, ``(Movable ?o)``,
``(Pose ?o ?p)``), following PDDLStream's continuous-TAMP convention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ...skills.compiler import CompiledSkill
from ...world_model.predicates import PREDICATE_SPECS, WorldModel


@dataclass(frozen=True)
class ArmAssignment:
    arms: tuple[str, ...]
    roles: dict[str, str]


@dataclass(frozen=True)
class SymbolicPlanStep:
    name: str
    args: tuple[Any, ...]
    arms: tuple[str, ...]
    roles: dict[str, str]


@dataclass
class SymbolicProblem:
    domain_pddl: str
    stream_pddl: str
    init: list[Any]
    goal: tuple[Any, ...]
    domain_version: str = "d0001"
    enabled_arms: tuple[str, ...] = ("left", "right")
    action_roles: dict[str, dict[str, str]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


BASE_PREDICATES: list[str] = [
    "; Static type and domain predicates",
    "(Arm ?arm)",
    "(ArmDiff ?a1 ?a2)",
    "(Movable ?o)",
    "(Region ?r)",
    "(Surface ?s)",
    "(Pose ?o ?p)",
    "(Grasp ?arm ?o ?g)",
    "(Conf ?arm ?q)",
    "(RelPose ?rel)",
    "(Traj ?t)",
    "(Contact ?o ?c)",
    "(Graspable ?o)",
    "(BimanualCapable ?o)",
    "(RelativePose ?rel ?g1 ?g2)",
    "; Stream-certified predicates",
    "(Contained ?o ?p ?r)",
    "(Kin ?arm ?o ?p ?g ?q)",
    "(Reachable ?arm ?o ?g)",
    "(Motion ?arm ?q1 ?t ?q2)",
    "(BimanualGraspable ?o ?g1 ?g2)",
    "(CoholdFeasible ?o ?g1 ?g2 ?rel)",
    "(DualArmMotion ?t1 ?t2)",
    "(ClosedChainConf ?q1 ?q2)",
    "(HandoverFeasible ?o ?a1 ?a2 ?p ?g1 ?g2 ?rel)",
    "(PullFeasible ?o ?p1 ?p2 ?c ?traj)",
    "(UnsafeTraj ?t)",
    "; Fluent predicates",
    "(AtPose ?o ?p)",
    "(AtConf ?arm ?q)",
    "(HandEmpty ?arm)",
    "(Holding ?arm ?o ?g)",
    "(CoHolding ?o ?a1 ?a2 ?g1 ?g2)",
    "; Derived predicates",
    "(InRegion ?o ?r)",
    "(ArmFree ?arm)",
    "(Supported ?o ?s)",
]


PICK_PLACE_ACTIONS: str = """
  (:action move_arm
    :parameters (?arm ?q1 ?t ?q2)
    :precondition (and (Arm ?arm) (Conf ?arm ?q1) (Conf ?arm ?q2) (Traj ?t)
                       (AtConf ?arm ?q1) (Motion ?arm ?q1 ?t ?q2))
    :effect (and (AtConf ?arm ?q2)
                 (not (AtConf ?arm ?q1))
                 (increase (total-cost) 1)))

  (:action pick
    :parameters (?arm ?o ?p ?g ?q)
    :precondition (and (Arm ?arm) (Movable ?o) (Pose ?o ?p)
                       (Grasp ?arm ?o ?g) (Conf ?arm ?q)
                       (Graspable ?o)
                       (AtPose ?o ?p) (HandEmpty ?arm) (AtConf ?arm ?q)
                       (Reachable ?arm ?o ?g) (Kin ?arm ?o ?p ?g ?q))
    :effect (and (Holding ?arm ?o ?g)
                 (not (AtPose ?o ?p))
                 (not (HandEmpty ?arm))
                 (increase (total-cost) 1)))

  (:action place
    :parameters (?arm ?o ?p ?g ?q)
    :precondition (and (Arm ?arm) (Movable ?o) (Pose ?o ?p)
                       (Grasp ?arm ?o ?g) (Conf ?arm ?q)
                       (Holding ?arm ?o ?g) (AtConf ?arm ?q)
                       (Kin ?arm ?o ?p ?g ?q))
    :effect (and (AtPose ?o ?p)
                 (HandEmpty ?arm)
                 (not (Holding ?arm ?o ?g))
                 (increase (total-cost) 1)))
"""


BIMANUAL_ACTIONS: str = """
  (:action cohold
    :parameters (?o ?a1 ?a2 ?g1 ?g2 ?rel ?q1 ?q2)
    :precondition (and (Movable ?o) (Arm ?a1) (Arm ?a2) (ArmDiff ?a1 ?a2)
                       (BimanualCapable ?o)
                       (Grasp ?a1 ?o ?g1) (Grasp ?a2 ?o ?g2) (RelPose ?rel)
                       (Conf ?a1 ?q1) (Conf ?a2 ?q2)
                       (HandEmpty ?a1) (HandEmpty ?a2)
                       (AtConf ?a1 ?q1) (AtConf ?a2 ?q2)
                       (BimanualGraspable ?o ?g1 ?g2)
                       (CoholdFeasible ?o ?g1 ?g2 ?rel)
                       (ClosedChainConf ?q1 ?q2))
    :effect (and (CoHolding ?o ?a1 ?a2 ?g1 ?g2)
                 (not (HandEmpty ?a1))
                 (not (HandEmpty ?a2))
                 (increase (total-cost) 1)))

  (:action coupled_move
    :parameters (?o ?a1 ?a2 ?p1 ?p2 ?g1 ?g2 ?rel ?t1 ?t2)
    :precondition (and (Movable ?o) (Arm ?a1) (Arm ?a2) (ArmDiff ?a1 ?a2)
                       (Pose ?o ?p1) (Pose ?o ?p2)
                       (Grasp ?a1 ?o ?g1) (Grasp ?a2 ?o ?g2) (RelPose ?rel)
                       (Traj ?t1) (Traj ?t2)
                       (AtPose ?o ?p1)
                       (CoHolding ?o ?a1 ?a2 ?g1 ?g2)
                       (CoholdFeasible ?o ?g1 ?g2 ?rel)
                       (DualArmMotion ?t1 ?t2))
    :effect (and (AtPose ?o ?p2)
                 (not (AtPose ?o ?p1))
                 (increase (total-cost) 1)))

  (:action release_one
    :parameters (?arm ?o ?a1 ?a2 ?g1 ?g2)
    :precondition (and (Arm ?arm) (Arm ?a1) (Arm ?a2) (ArmDiff ?a1 ?a2)
                       (Movable ?o) (Grasp ?a1 ?o ?g1) (Grasp ?a2 ?o ?g2)
                       (CoHolding ?o ?a1 ?a2 ?g1 ?g2))
    :effect (and (HandEmpty ?arm)
                 (not (CoHolding ?o ?a1 ?a2 ?g1 ?g2))
                 (increase (total-cost) 1)))

  (:action release_both
    :parameters (?o ?a1 ?a2 ?g1 ?g2)
    :precondition (and (Movable ?o) (Arm ?a1) (Arm ?a2) (ArmDiff ?a1 ?a2)
                       (Grasp ?a1 ?o ?g1) (Grasp ?a2 ?o ?g2)
                       (CoHolding ?o ?a1 ?a2 ?g1 ?g2))
    :effect (and (HandEmpty ?a1)
                 (HandEmpty ?a2)
                 (not (CoHolding ?o ?a1 ?a2 ?g1 ?g2))
                 (increase (total-cost) 1)))

  (:action handover
    :parameters (?o ?a_giver ?a_receiver ?p_handoff ?g1 ?g2 ?rel ?q1 ?q2)
    :precondition (and (Movable ?o) (Arm ?a_giver) (Arm ?a_receiver) (ArmDiff ?a_giver ?a_receiver)
                       (Pose ?o ?p_handoff)
                       (Grasp ?a_giver ?o ?g1) (Grasp ?a_receiver ?o ?g2) (RelPose ?rel)
                       (Conf ?a_giver ?q1) (Conf ?a_receiver ?q2)
                       (Holding ?a_giver ?o ?g1) (HandEmpty ?a_receiver)
                       (AtConf ?a_giver ?q1) (AtConf ?a_receiver ?q2)
                       (HandoverFeasible ?o ?a_giver ?a_receiver ?p_handoff ?g1 ?g2 ?rel)
                       (ClosedChainConf ?q1 ?q2))
    :effect (and (Holding ?a_receiver ?o ?g2)
                 (HandEmpty ?a_giver)
                 (not (Holding ?a_giver ?o ?g1))
                 (not (HandEmpty ?a_receiver))
                 (increase (total-cost) 1)))
"""


BASE_DERIVED: str = """
  (:derived (InRegion ?o ?r)
    (exists (?p) (and (Movable ?o) (Region ?r) (Pose ?o ?p)
                      (AtPose ?o ?p) (Contained ?o ?p ?r))))

  (:derived (ArmFree ?arm)
    (and (Arm ?arm) (HandEmpty ?arm)))
"""


BASE_STREAMS: str = """
  (:stream sample-region-pose
    :inputs (?o ?r)
    :domain (and (Movable ?o) (Region ?r))
    :outputs (?p)
    :certified (and (Contained ?o ?p ?r) (Pose ?o ?p)))

  (:stream test-contained
    :inputs (?o ?p ?r)
    :domain (and (Movable ?o) (Pose ?o ?p) (Region ?r))
    :certified (Contained ?o ?p ?r))

  (:stream sample-grasp
    :inputs (?arm ?o)
    :domain (and (Arm ?arm) (Movable ?o) (Graspable ?o))
    :outputs (?g)
    :certified (and (Grasp ?arm ?o ?g) (Reachable ?arm ?o ?g)))

  (:stream sample-ik
    :inputs (?arm ?o ?p ?g)
    :domain (and (Arm ?arm) (Movable ?o) (Pose ?o ?p) (Grasp ?arm ?o ?g))
    :outputs (?q)
    :certified (and (Kin ?arm ?o ?p ?g ?q) (Conf ?arm ?q) (Reachable ?arm ?o ?g)))

  (:stream sample-motion
    :inputs (?arm ?q1 ?q2)
    :domain (and (Arm ?arm) (Conf ?arm ?q1) (Conf ?arm ?q2))
    :outputs (?t)
    :certified (and (Motion ?arm ?q1 ?t ?q2) (Traj ?t)))
"""


BIMANUAL_STREAMS: str = """
  (:stream sample-bimanual-carry
    :inputs (?o ?p1 ?p2)
    :domain (and (Movable ?o) (BimanualCapable ?o) (Pose ?o ?p1) (Pose ?o ?p2))
    :outputs (?g1 ?g2 ?rel ?q1 ?q2 ?t1 ?t2)
    :certified (and (Grasp left ?o ?g1) (Grasp right ?o ?g2) (RelPose ?rel)
                    (Conf left ?q1) (Conf right ?q2) (Traj ?t1) (Traj ?t2)
                    (BimanualGraspable ?o ?g1 ?g2)
                    (CoholdFeasible ?o ?g1 ?g2 ?rel)
                    (ClosedChainConf ?q1 ?q2)
                    (DualArmMotion ?t1 ?t2)))

  (:stream sample-handover
    :inputs (?o ?a_giver ?a_receiver ?p ?g1)
    :domain (and (Movable ?o) (Graspable ?o) (Arm ?a_giver) (Arm ?a_receiver)
                 (ArmDiff ?a_giver ?a_receiver) (Pose ?o ?p) (Grasp ?a_giver ?o ?g1))
    :outputs (?g2 ?rel ?q1 ?q2)
    :certified (and (Grasp ?a_receiver ?o ?g2)
                    (RelPose ?rel) (Conf ?a_giver ?q1) (Conf ?a_receiver ?q2)
                    (HandoverFeasible ?o ?a_giver ?a_receiver ?p ?g1 ?g2 ?rel)
                    (ClosedChainConf ?q1 ?q2)))
"""


def _type_guard_atoms(skill: CompiledSkill) -> list[str]:
    """Emit untyped PDDLStream guard atoms for every parameter in a compiled skill."""
    guards: list[str] = []
    # Map pose/grasp/conf parameters to object/arm if present in preconditions/effects.
    obj_param = next((p.name for p in skill.skill.parameters if p.type == "movable"), "o")
    for p in skill.skill.parameters:
        t = p.type
        if t == "movable":
            guards.append(f"(Movable ?{p.name})")
        elif t == "region":
            guards.append(f"(Region ?{p.name})")
        elif t == "surface":
            guards.append(f"(Surface ?{p.name})")
        elif t == "arm":
            guards.append(f"(Arm ?{p.name})")
        elif t == "pose":
            guards.append(f"(Pose ?{obj_param} ?{p.name})")
        elif t == "relative_pose":
            guards.append(f"(RelPose ?{p.name})")
        elif t in ("cartesian_path", "trajectory"):
            guards.append(f"(Traj ?{p.name})")
        elif t == "contact":
            guards.append(f"(Contact ?{obj_param} ?{p.name})")
        elif t == "grasp":
            arm_guess = "left" if "left" in p.name else ("right" if "right" in p.name else "left")
            if any(pp.type == "arm" for pp in skill.skill.parameters):
                arm_var = "?" + next(pp.name for pp in skill.skill.parameters if pp.type == "arm")
                guards.append(f"(Grasp {arm_var} ?{obj_param} ?{p.name})")
            else:
                guards.append(f"(Grasp {arm_guess} ?{obj_param} ?{p.name})")
        elif t == "joint_config":
            arm_guess = "left" if "left" in p.name else ("right" if "right" in p.name else "left")
            guards.append(f"(Conf {arm_guess} ?{p.name})")
    return guards


def _pddl_atom_str(pred: str, args: list[str], param_names: set[str]) -> str:
    rendered = [f"?{a}" if a in param_names else a for a in args]
    return f"({pred} {' '.join(rendered)})" if rendered else f"({pred})"


def render_compiled_skill_pddl(compiled: CompiledSkill) -> tuple[str, str]:
    """Render an untyped PDDLStream (:action ...) and (:stream ...) blocks for a CompiledSkill."""
    from ...skills.compiler import _render_pddlstream

    return _render_pddlstream(compiled)


def build_dual_arm_domain(
    *,
    include_bimanual: bool = True,
    extra_skills: list[CompiledSkill] | None = None,
    extra_predicates: list[str] | None = None,
) -> tuple[str, str, dict[str, dict[str, str]]]:
    """Build (domain_pddl, stream_pddl, action_roles) for PDDLStream."""
    preds = list(BASE_PREDICATES)
    if extra_predicates:
        preds.extend(extra_predicates)
    for compiled in extra_skills or []:
        for s in compiled.skill.streams:
            if s.inputs and s.outputs:
                safe_sname = s.name.replace("-", "_")
                vars_decl = " ".join(f"?v{i}" for i in range(len(s.inputs) + len(s.outputs)))
                decl = f"(StreamBind_{safe_sname} {vars_decl})"
                if decl not in preds:
                    preds.append(decl)

    actions = [PICK_PLACE_ACTIONS]
    streams = [BASE_STREAMS]
    action_roles: dict[str, dict[str, str]] = {
        "move_arm": {"arm_arg": "0", "role": "mover"},
        "pick": {"arm_arg": "0", "role": "picker"},
        "place": {"arm_arg": "0", "role": "placer"},
    }

    if include_bimanual:
        actions.append(BIMANUAL_ACTIONS)
        streams.append(BIMANUAL_STREAMS)
        action_roles.update(
            {
                "cohold": {"arms_args": "1,2", "role": "holder"},
                "coupled_move": {"arms_args": "1,2", "role": "holder"},
                "release_one": {"arm_arg": "0", "role": "releaser"},
                "release_both": {"arms_args": "1,2", "role": "releaser"},
                "handover": {"giver_arg": "1", "receiver_arg": "2", "role": "handover"},
            }
        )

    for compiled in extra_skills or []:
        act_str, st_str = render_compiled_skill_pddl(compiled)
        actions.append(act_str)
        if st_str.strip():
            streams.append(st_str)
        action_roles[compiled.skill.name] = {
            "mode": compiled.skill.arms.mode,
            "roles": dict(compiled.skill.arms.roles),
        }

    pred_block = "\n    ".join(preds)
    domain_pddl = (
        "(define (domain dual-arm-tamp)\n"
        "  (:requirements :strips :equality)\n"
        "  (:constants left right)\n"
        f"  (:predicates\n    {pred_block}\n  )\n"
        "  (:functions (total-cost))\n"
        + "\n".join(actions)
        + BASE_DERIVED
        + ")\n"
    )
    stream_pddl = "(define (stream dual-arm-tamp)\n" + "\n".join(streams) + ")\n"
    return domain_pddl, stream_pddl, action_roles


def build_pddlstream_inputs(
    wm: WorldModel,
    *,
    goal_object: str,
    goal_region: str = "target_region",
    enabled_arms: tuple[str, ...] = ("left", "right"),
    include_bimanual: bool = True,
    extra_skills: list[CompiledSkill] | None = None,
    domain_version: str = "d0001",
    pose_cache: dict[str, tuple[float, ...]] | None = None,
    conf_cache: dict[str, tuple[float, ...]] | None = None,
) -> SymbolicProblem:
    """Construct PDDLStream domain, stream, initial facts and goal from WorldModel."""
    domain_pddl, stream_pddl, action_roles = build_dual_arm_domain(
        include_bimanual=include_bimanual,
        extra_skills=extra_skills,
    )

    init: list[Any] = [
        ("Region", goal_region),
        ("Surface", "table"),
    ]
    for arm in enabled_arms:
        init.append(("Arm", arm))
        q = _current_arm_q(wm, arm)
        if conf_cache is not None:
            conf_cache[f"q_{arm}_init"] = q
        q_sym = q if conf_cache is None else q
        init.append(("Conf", arm, q_sym))
        init.append(("AtConf", arm, q_sym))
        if wm.hand_empty(arm):
            init.append(("HandEmpty", arm))
    if len(enabled_arms) == 2:
        a0, a1 = enabled_arms
        init.append(("ArmDiff", a0, a1))
        init.append(("ArmDiff", a1, a0))

    for obj_name in wm.objects:
        init.append(("Movable", obj_name))
        pose = wm.object_pose(obj_name)
        p_val = tuple(round(float(x), 6) for x in (*pose.position, *pose.quaternion))
        if pose_cache is not None:
            pose_cache[f"p_{obj_name}_init"] = p_val
        init.append(("Pose", obj_name, p_val))
        init.append(("AtPose", obj_name, p_val))
        if wm.graspable(obj_name):
            init.append(("Graspable", obj_name))
        if wm.bimanual_graspable(obj_name):
            init.append(("BimanualCapable", obj_name))
        if wm.supported(obj_name):
            init.append(("Supported", obj_name, "table"))
        if wm.region is not None:
            half = wm._object_half_extents(obj_name)
            x, y, z = pose.position
            if (
                wm.region.x_min + half[0] <= x <= wm.region.x_max - half[0]
                and wm.region.y_min + half[1] <= y <= wm.region.y_max - half[1]
                and wm.region.z_min <= z <= wm.region.z_max
            ):
                init.append(("Contained", obj_name, p_val, goal_region))

    goal = ("and", ("InRegion", goal_object, goal_region))
    return SymbolicProblem(
        domain_pddl=domain_pddl,
        stream_pddl=stream_pddl,
        init=init,
        goal=goal,
        domain_version=domain_version,
        enabled_arms=enabled_arms,
        action_roles=action_roles,
        metadata={
            "goal_object": goal_object,
            "goal_region": goal_region,
            "graspable": {n: wm.graspable(n) for n in wm.objects},
            "bimanual_graspable": {n: wm.bimanual_graspable(n) for n in wm.objects},
        },
    )


def _current_arm_q(wm: WorldModel, arm: str) -> tuple[float, ...]:
    env = wm.env
    vals = []
    for i in range(1, 8):
        jid = env.joint_ids[f"{arm}_joint{i}"]
        vals.append(round(float(env.data.qpos[env.model.jnt_qposadr[jid]]), 6))
    return tuple(vals)


def tag_action_roles(
    action_name: str,
    args: tuple[Any, ...],
    action_roles: dict[str, dict[str, str]],
) -> SymbolicPlanStep:
    """Attach explicit arm and role annotations to a grounded PDDL action."""
    meta = action_roles.get(action_name, {})
    arms: list[str] = []
    roles: dict[str, str] = {}
    if "arm_arg" in meta:
        idx = int(meta["arm_arg"])
        if 0 <= idx < len(args):
            arm = str(args[idx])
            arms.append(arm)
            roles[arm] = meta.get("role", "actor")
    elif "arms_args" in meta:
        for raw_idx in meta["arms_args"].split(","):
            idx = int(raw_idx)
            if 0 <= idx < len(args):
                arm = str(args[idx])
                arms.append(arm)
                roles[arm] = meta.get("role", "holder")
    elif "giver_arg" in meta and "receiver_arg" in meta:
        g_idx = int(meta["giver_arg"])
        r_idx = int(meta["receiver_arg"])
        if g_idx < len(args):
            arms.append(str(args[g_idx]))
            roles[str(args[g_idx])] = "giver"
        if r_idx < len(args):
            arms.append(str(args[r_idx]))
            roles[str(args[r_idx])] = "receiver"
    elif "roles" in meta:
        for arm, role in meta["roles"].items():
            arms.append(arm)
            roles[arm] = role
    return SymbolicPlanStep(
        name=action_name,
        args=args,
        arms=tuple(arms),
        roles=roles,
    )
