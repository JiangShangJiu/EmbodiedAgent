"""Unified PDDLStream symbolic domain for the mobile dual-arm platform.

Strictly decoupled from MuJoCo and real-time control: contains ONLY symbolic
PDDL predicates, actions, stream declarations, and plan step dataclasses.
Shared verbatim across both Scenario 1 (cooperative logistics transport) and
Scenario 2 (dynamic conveyor tending & workstation material transfer).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..symbolic.domain import SymbolicPlanStep, SymbolicProblem


MOBILE_DUAL_ARM_DOMAIN: str = """(define (domain mobile-dual-arm-tamp)
  (:requirements :strips :equality)
  (:constants left right belt_end)
  (:predicates
    ; Static type & geometric capability guards
    (Arm ?arm)
    (ArmDiff ?a1 ?a2)
    (Movable ?o)
    (Slot ?r)
    (Conveyor ?c)
    (BasePose ?bp)
    (BaseTraj ?bt)
    (Grasp ?arm ?o ?g)
    (Conf ?arm ?q)
    (RelPose ?rel)
    (WholeBodyTraj ?wbt)
    (TimeStamp ?t)
    (DropPose ?p)
    (SingleGraspable ?o)
    (BimanualCapable ?o)

    ; Temporal deadline ordering along moving conveyor belts (downstream-first urgency)
    (BeltReady ?o ?c)
    (BeltNext ?o1 ?o2 ?c)
    (StaticWorkEnabled)

    ; Stream-certified geometric, kinematic, motion & spatiotemporal facts
    (SlotStance ?r ?bp)
    (BaseMotion ?bp1 ?bt ?bp2)
    (SinglePickKin ?arm ?o ?r ?bp ?g ?q)
    (SinglePlaceKin ?arm ?o ?r ?bp ?g ?q)
    (BimanualPickKin ?o ?r ?bp ?g1 ?g2 ?rel ?q1 ?q2)
    (BimanualPlaceKin ?o ?r ?bp ?g1 ?g2 ?rel ?q1 ?q2)
    (WholeBodyCarry ?o ?bp1 ?bp2 ?g1 ?g2 ?rel ?wbt)
    (DynamicStationaryKin ?arm ?o ?c ?bp ?g ?q ?t)
    (DynamicMovingKin ?arm ?o ?c ?bp1 ?bp2 ?g ?q ?t)
    (ConveyorDropKin ?arm ?o ?c ?bp ?g ?q ?p)

    ; Dynamic fluent world state
    (AtBase ?bp)
    (AtSlot ?o ?r)
    (SlotFree ?r)
    (OnConveyor ?o ?c)
    (HandEmpty ?arm)
    (Holding ?arm ?o ?g)
    (CoHolding ?o ?a1 ?a2 ?g1 ?g2 ?rel)
    (NotCoHolding)
  )
  (:functions (total-cost))

  (:action move_base
    :parameters (?bp1 ?bt ?bp2)
    :precondition (and (BasePose ?bp1) (BasePose ?bp2) (BaseTraj ?bt)
                       (AtBase ?bp1) (NotCoHolding)
                       (BaseMotion ?bp1 ?bt ?bp2))
    :effect (and (AtBase ?bp2)
                 (not (AtBase ?bp1))
                 (increase (total-cost) 3)))

  (:action pick_single
    :parameters (?arm ?o ?r ?bp ?g ?q)
    :precondition (and (Arm ?arm) (Movable ?o) (Slot ?r) (BasePose ?bp)
                       (Grasp ?arm ?o ?g) (Conf ?arm ?q)
                       (SingleGraspable ?o)
                       (StaticWorkEnabled)
                       (AtBase ?bp) (AtSlot ?o ?r) (HandEmpty ?arm) (NotCoHolding)
                       (SinglePickKin ?arm ?o ?r ?bp ?g ?q))
    :effect (and (Holding ?arm ?o ?g)
                 (SlotFree ?r)
                 (not (AtSlot ?o ?r))
                 (not (HandEmpty ?arm))
                 (increase (total-cost) 3)))

  (:action place_single
    :parameters (?arm ?o ?r ?bp ?g ?q)
    :precondition (and (Arm ?arm) (Movable ?o) (Slot ?r) (BasePose ?bp)
                       (Grasp ?arm ?o ?g) (Conf ?arm ?q)
                       (StaticWorkEnabled)
                       (AtBase ?bp) (Holding ?arm ?o ?g) (SlotFree ?r) (NotCoHolding)
                       (SinglePlaceKin ?arm ?o ?r ?bp ?g ?q))
    :effect (and (AtSlot ?o ?r)
                 (HandEmpty ?arm)
                 (not (Holding ?arm ?o ?g))
                 (not (SlotFree ?r))
                 (increase (total-cost) 2)))

  (:action bimanual_pick
    :parameters (?o ?r ?bp ?g1 ?g2 ?rel ?q1 ?q2)
    :precondition (and (Movable ?o) (Slot ?r) (BasePose ?bp)
                       (Grasp left ?o ?g1) (Grasp right ?o ?g2) (RelPose ?rel)
                       (Conf left ?q1) (Conf right ?q2)
                       (BimanualCapable ?o)
                       (AtBase ?bp) (AtSlot ?o ?r)
                       (HandEmpty left) (HandEmpty right) (NotCoHolding)
                       (BimanualPickKin ?o ?r ?bp ?g1 ?g2 ?rel ?q1 ?q2))
    :effect (and (CoHolding ?o left right ?g1 ?g2 ?rel)
                 (SlotFree ?r)
                 (not (AtSlot ?o ?r))
                 (not (HandEmpty left))
                 (not (HandEmpty right))
                 (not (NotCoHolding))
                 (increase (total-cost) 3)))

  (:action whole_body_bimanual_transport
    :parameters (?o ?bp1 ?bp2 ?g1 ?g2 ?rel ?wbt)
    :precondition (and (Movable ?o) (BasePose ?bp1) (BasePose ?bp2)
                       (Grasp left ?o ?g1) (Grasp right ?o ?g2) (RelPose ?rel)
                       (WholeBodyTraj ?wbt)
                       (AtBase ?bp1)
                       (CoHolding ?o left right ?g1 ?g2 ?rel)
                       (WholeBodyCarry ?o ?bp1 ?bp2 ?g1 ?g2 ?rel ?wbt))
    :effect (and (AtBase ?bp2)
                 (not (AtBase ?bp1))
                 (increase (total-cost) 4)))

  (:action bimanual_place
    :parameters (?o ?r ?bp ?g1 ?g2 ?rel ?q1 ?q2)
    :precondition (and (Movable ?o) (Slot ?r) (BasePose ?bp)
                       (Grasp left ?o ?g1) (Grasp right ?o ?g2) (RelPose ?rel)
                       (Conf left ?q1) (Conf right ?q2)
                       (AtBase ?bp) (SlotFree ?r)
                       (CoHolding ?o left right ?g1 ?g2 ?rel)
                       (BimanualPlaceKin ?o ?r ?bp ?g1 ?g2 ?rel ?q1 ?q2))
    :effect (and (AtSlot ?o ?r)
                 (HandEmpty left)
                 (HandEmpty right)
                 (NotCoHolding)
                 (not (CoHolding ?o left right ?g1 ?g2 ?rel))
                 (not (SlotFree ?r))
                 (increase (total-cost) 3)))

  (:action dynamic_pick_stationary
    :parameters (?arm ?o ?c ?bp ?g ?q ?t ?o_next)
    :precondition (and (Arm ?arm) (Movable ?o) (Conveyor ?c) (BasePose ?bp)
                       (Grasp ?arm ?o ?g) (Conf ?arm ?q) (TimeStamp ?t)
                       (SingleGraspable ?o)
                       (AtBase ?bp) (OnConveyor ?o ?c) (HandEmpty ?arm) (NotCoHolding)
                       (BeltReady ?o ?c) (BeltNext ?o ?o_next ?c)
                       (DynamicStationaryKin ?arm ?o ?c ?bp ?g ?q ?t))
    :effect (and (Holding ?arm ?o ?g)
                 (BeltReady ?o_next ?c)
                 (not (BeltReady ?o ?c))
                 (not (OnConveyor ?o ?c))
                 (not (HandEmpty ?arm))
                 (increase (total-cost) 1)))

  (:action dynamic_pick_moving
    :parameters (?arm ?o ?c ?bp1 ?bp2 ?g ?q ?t ?o_next)
    :precondition (and (Arm ?arm) (Movable ?o) (Conveyor ?c)
                       (BasePose ?bp1) (BasePose ?bp2)
                       (Grasp ?arm ?o ?g) (Conf ?arm ?q) (TimeStamp ?t)
                       (SingleGraspable ?o)
                       (AtBase ?bp1) (OnConveyor ?o ?c) (HandEmpty ?arm) (NotCoHolding)
                       (BeltReady ?o ?c) (BeltNext ?o ?o_next ?c)
                       (DynamicMovingKin ?arm ?o ?c ?bp1 ?bp2 ?g ?q ?t))
    :effect (and (Holding ?arm ?o ?g)
                 (AtBase ?bp2)
                 (BeltReady ?o_next ?c)
                 (not (BeltReady ?o ?c))
                 (not (AtBase ?bp1))
                 (not (OnConveyor ?o ?c))
                 (not (HandEmpty ?arm))
                 (increase (total-cost) 3)))

  (:action load_conveyor
    :parameters (?arm ?o ?c ?bp ?g ?q ?p)
    :precondition (and (Arm ?arm) (Movable ?o) (Conveyor ?c) (BasePose ?bp)
                       (Grasp ?arm ?o ?g) (Conf ?arm ?q) (DropPose ?p)
                       (AtBase ?bp) (Holding ?arm ?o ?g) (NotCoHolding)
                       (ConveyorDropKin ?arm ?o ?c ?bp ?g ?q ?p))
    :effect (and (OnConveyor ?o ?c)
                 (HandEmpty ?arm)
                 (not (Holding ?arm ?o ?g))
                 (increase (total-cost) 2)))

  (:action complete_conveyor_intake
    :parameters (?c)
    :precondition (and (Conveyor ?c) (BeltReady belt_end ?c))
    :effect (and (StaticWorkEnabled)
                 (increase (total-cost) 0)))
)
"""


MOBILE_DUAL_ARM_STREAMS: str = """(define (stream mobile-dual-arm-tamp)
  (:stream sample-slot-stance
    :inputs (?r)
    :domain (Slot ?r)
    :outputs (?bp)
    :certified (and (BasePose ?bp) (SlotStance ?r ?bp)))

  (:stream sample-base-motion
    :inputs (?bp1 ?bp2)
    :domain (and (BasePose ?bp1) (BasePose ?bp2))
    :outputs (?bt)
    :certified (and (BaseTraj ?bt) (BaseMotion ?bp1 ?bt ?bp2)))

  (:stream sample-single-pick-kin
    :inputs (?arm ?o ?r ?bp)
    :domain (and (Arm ?arm) (Movable ?o) (SingleGraspable ?o) (Slot ?r) (SlotStance ?r ?bp))
    :outputs (?g ?q)
    :certified (and (Grasp ?arm ?o ?g) (Conf ?arm ?q) (SinglePickKin ?arm ?o ?r ?bp ?g ?q)))

  (:stream sample-single-place-kin
    :inputs (?arm ?o ?r ?bp ?g)
    :domain (and (Arm ?arm) (Movable ?o) (SingleGraspable ?o) (Slot ?r) (SlotStance ?r ?bp) (Grasp ?arm ?o ?g))
    :outputs (?q)
    :certified (and (Conf ?arm ?q) (SinglePlaceKin ?arm ?o ?r ?bp ?g ?q)))

  (:stream sample-bimanual-pick-kin
    :inputs (?o ?r ?bp)
    :domain (and (Movable ?o) (BimanualCapable ?o) (Slot ?r) (SlotStance ?r ?bp))
    :outputs (?g1 ?g2 ?rel ?q1 ?q2)
    :certified (and (Grasp left ?o ?g1) (Grasp right ?o ?g2) (RelPose ?rel)
                    (Conf left ?q1) (Conf right ?q2)
                    (BimanualPickKin ?o ?r ?bp ?g1 ?g2 ?rel ?q1 ?q2)))

  (:stream sample-bimanual-place-kin
    :inputs (?o ?r ?bp ?g1 ?g2 ?rel)
    :domain (and (Movable ?o) (BimanualCapable ?o) (Slot ?r) (SlotStance ?r ?bp)
                 (Grasp left ?o ?g1) (Grasp right ?o ?g2) (RelPose ?rel))
    :outputs (?q1 ?q2)
    :certified (and (Conf left ?q1) (Conf right ?q2)
                    (BimanualPlaceKin ?o ?r ?bp ?g1 ?g2 ?rel ?q1 ?q2)))

  (:stream sample-whole-body-carry
    :inputs (?o ?bp1 ?bp2 ?g1 ?g2 ?rel)
    :domain (and (Movable ?o) (BimanualCapable ?o) (BasePose ?bp1) (BasePose ?bp2)
                 (Grasp left ?o ?g1) (Grasp right ?o ?g2) (RelPose ?rel))
    :outputs (?wbt)
    :certified (and (WholeBodyTraj ?wbt) (WholeBodyCarry ?o ?bp1 ?bp2 ?g1 ?g2 ?rel ?wbt)))

  (:stream sample-dynamic-stationary
    :inputs (?arm ?o ?c)
    :domain (and (Arm ?arm) (Movable ?o) (SingleGraspable ?o) (Conveyor ?c))
    :outputs (?bp ?g ?q ?t)
    :certified (and (BasePose ?bp) (Grasp ?arm ?o ?g) (Conf ?arm ?q) (TimeStamp ?t)
                    (DynamicStationaryKin ?arm ?o ?c ?bp ?g ?q ?t)))

  (:stream sample-dynamic-moving
    :inputs (?arm ?o ?c)
    :domain (and (Arm ?arm) (Movable ?o) (SingleGraspable ?o) (Conveyor ?c))
    :outputs (?bp1 ?bp2 ?g ?q ?t)
    :certified (and (BasePose ?bp1) (BasePose ?bp2) (Grasp ?arm ?o ?g) (Conf ?arm ?q) (TimeStamp ?t)
                    (DynamicMovingKin ?arm ?o ?c ?bp1 ?bp2 ?g ?q ?t)))

  (:stream sample-conveyor-drop
    :inputs (?arm ?o ?c ?g)
    :domain (and (Arm ?arm) (Movable ?o) (SingleGraspable ?o) (Conveyor ?c) (Grasp ?arm ?o ?g))
    :outputs (?bp ?q ?p)
    :certified (and (BasePose ?bp) (Conf ?arm ?q) (DropPose ?p)
                    (ConveyorDropKin ?arm ?o ?c ?bp ?g ?q ?p)))
)
"""


MOBILE_ACTION_ROLES: dict[str, dict[str, Any]] = {
    "move_base": {"roles": {"base": "navigator"}},
    "pick_single": {"arm_arg": "0", "role": "picker"},
    "place_single": {"arm_arg": "0", "role": "placer"},
    "place_single_batch": {"arm_arg": "0", "role": "placer"},
    "bimanual_pick": {"roles": {"left": "co_picker", "right": "co_picker"}},
    "whole_body_bimanual_transport": {"roles": {"base": "carrier", "left": "co_holder", "right": "co_holder"}},
    "bimanual_place": {"roles": {"left": "co_placer", "right": "co_placer"}},
    "dynamic_pick_stationary": {"arm_arg": "0", "role": "dynamic_catcher"},
    "dynamic_pick_moving": {"arm_arg": "0", "role": "moving_catcher"},
    "load_conveyor": {"arm_arg": "0", "role": "conveyor_loader"},
    "parallel_dual_place": {"roles": {"left": "placer", "right": "placer"}},
    "parallel_dual_pick": {"roles": {"left": "picker", "right": "picker"}},
}


@dataclass(frozen=True)
class MobileGoalSpec:
    """Declarative symbolic goal specification for any mobile dual-arm scenario."""

    object_slots: dict[str, str] = field(default_factory=dict)
    object_conveyors: dict[str, str] = field(default_factory=dict)
    allowed_dynamic_modes: tuple[str, ...] = ("stationary_base", "moving_base")
    require_hands_empty: bool = False

    def to_pddl_goal(self) -> tuple[Any, ...]:
        atoms: list[Any] = []
        for obj, slot in self.object_slots.items():
            atoms.append(("AtSlot", obj, slot))
        for obj, conv in self.object_conveyors.items():
            atoms.append(("OnConveyor", obj, conv))
        if self.require_hands_empty:
            atoms.append(("HandEmpty", "left"))
            atoms.append(("HandEmpty", "right"))
        if not atoms:
            return ("and",)
        if len(atoms) == 1:
            return atoms[0]
        return ("and", *atoms)


def build_mobile_symbolic_problem(
    *,
    base_pose_token: tuple[float, float, float],
    slots: list[str],
    conveyors: list[str],
    objects_info: dict[str, dict[str, Any]],
    hand_empty: dict[str, bool],
    holding: dict[str, tuple[str, Any] | None],
    coholding: tuple[str, Any, Any, Any] | None,
    goal_spec: MobileGoalSpec,
    conveyor_orders: dict[str, list[str]] | None = None,
    domain_version: str = "mobile-v1",
) -> SymbolicProblem:
    """Assemble a pure symbolic PDDLStream problem (no MuJoCo dependency)."""
    init: list[Any] = [
        ("Arm", "left"),
        ("Arm", "right"),
        ("ArmDiff", "left", "right"),
        ("ArmDiff", "right", "left"),
        ("BasePose", base_pose_token),
        ("AtBase", base_pose_token),
    ]

    occupied_slots: set[str] = set()
    for s in slots:
        init.append(("Slot", s))
    for c in conveyors:
        init.append(("Conveyor", c))

    for obj_name, info in objects_info.items():
        init.append(("Movable", obj_name))
        if info.get("single_graspable", False):
            init.append(("SingleGraspable", obj_name))
        if info.get("bimanual_capable", False):
            init.append(("BimanualCapable", obj_name))
        if info.get("slot") is not None:
            sl = str(info["slot"])
            init.append(("AtSlot", obj_name, sl))
            occupied_slots.add(sl)
        if info.get("conveyor") is not None:
            init.append(("OnConveyor", obj_name, str(info["conveyor"])))

    for s in slots:
        if s not in occupied_slots:
            init.append(("SlotFree", s))

    # Downstream-first temporal deadline chain for goal objects on moving conveyors
    goal_objs = set(goal_spec.object_slots) | set(goal_spec.object_conveyors)
    chained_objs: set[str] = set()
    any_urgent_belt = False
    if conveyor_orders:
        for cname in conveyors:
            ordered = [
                o
                for o in conveyor_orders.get(cname, [])
                if o in goal_objs and objects_info.get(o, {}).get("conveyor") == cname
            ]
            if ordered:
                any_urgent_belt = True
                init.append(("BeltReady", ordered[0], cname))
                for idx_o, o_cur in enumerate(ordered):
                    o_nxt = ordered[idx_o + 1] if idx_o + 1 < len(ordered) else "belt_end"
                    init.append(("BeltNext", o_cur, o_nxt, cname))
                    chained_objs.add(o_cur)
    if not any_urgent_belt:
        init.append(("StaticWorkEnabled",))
        for obj_name, info in objects_info.items():
            if info.get("conveyor") is not None and obj_name not in chained_objs:
                cname = str(info["conveyor"])
                init.append(("BeltReady", obj_name, cname))
                init.append(("BeltNext", obj_name, "belt_end", cname))

    if coholding is not None:
        obj_c, g1, g2, rel = coholding
        init.append(("Grasp", "left", obj_c, g1))
        init.append(("Grasp", "right", obj_c, g2))
        init.append(("RelPose", rel))
        init.append(("CoHolding", obj_c, "left", "right", g1, g2, rel))
    else:
        init.append(("NotCoHolding",))
        for arm in ("left", "right"):
            h = holding.get(arm)
            if h is not None:
                h_obj, h_g = h
                init.append(("Grasp", arm, h_obj, h_g))
                init.append(("Holding", arm, h_obj, h_g))
            elif hand_empty.get(arm, True):
                init.append(("HandEmpty", arm))

    return SymbolicProblem(
        domain_pddl=MOBILE_DUAL_ARM_DOMAIN,
        stream_pddl=MOBILE_DUAL_ARM_STREAMS,
        init=init,
        goal=goal_spec.to_pddl_goal(),
        domain_version=domain_version,
        enabled_arms=("left", "right"),
        action_roles=dict(MOBILE_ACTION_ROLES),
        metadata={
            "goal_slots": dict(goal_spec.object_slots),
            "goal_conveyors": dict(goal_spec.object_conveyors),
            "allowed_dynamic_modes": list(goal_spec.allowed_dynamic_modes),
        },
    )
