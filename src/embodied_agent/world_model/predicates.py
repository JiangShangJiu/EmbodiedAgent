"""Arm-indexed predicates and their executable checkers.

Predicate kinds follow TASKS.md Appendix A:
- fluent: mutable state with a runtime checker, can be added/deleted by effects;
- static: geometric fact, never affected;
- stream_certified: only produced by a stream, positive preconditions only;
- derived: computed from other facts, never affected.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from ..config import GlobalLimits, SceneRegion
from ..environment.dual_panda import DualPandaEnv, ObjectSpec, Pose


class PredicateKind(str, Enum):
    FLUENT = "fluent"
    STATIC = "static"
    STREAM_CERTIFIED = "stream_certified"
    DERIVED = "derived"


@dataclass(frozen=True)
class PredicateSpec:
    name: str
    arity: int
    kind: PredicateKind
    effectable: bool
    description: str


PREDICATE_SPECS: dict[str, PredicateSpec] = {
    # PDDLStream domain/type facts.  These are static certificates that make
    # stream inputs well-typed; they are never effected.
    "Pose": PredicateSpec("Pose", 2, PredicateKind.STATIC, False, "object-pose typing fact"),
    "Conf": PredicateSpec("Conf", 2, PredicateKind.STATIC, False, "arm-configuration typing fact"),
    "Grasp": PredicateSpec("Grasp", 3, PredicateKind.STATIC, False, "arm-object-grasp typing fact"),
    "Traj": PredicateSpec("Traj", 1, PredicateKind.STATIC, False, "trajectory typing fact"),
    "Motion": PredicateSpec("Motion", 3, PredicateKind.STATIC, False, "motion typing fact"),
    "CFree": PredicateSpec("CFree", 3, PredicateKind.STATIC, False, "collision-free motion certificate"),
    "Kin": PredicateSpec("Kin", 4, PredicateKind.STATIC, False, "IK certificate"),
    "AtPose": PredicateSpec("AtPose", 2, PredicateKind.FLUENT, True, "object pose within 5 mm / 5 deg"),
    "AtConf": PredicateSpec("AtConf", 2, PredicateKind.FLUENT, True, "arm joint configuration"),
    "HandEmpty": PredicateSpec("HandEmpty", 1, PredicateKind.FLUENT, True, "arm holds no object"),
    "Holding": PredicateSpec("Holding", 3, PredicateKind.FLUENT, True, "arm holds object with grasp"),
    "CoHolding": PredicateSpec("CoHolding", 5, PredicateKind.FLUENT, True, "both arms co-hold object"),
    "RelativePose": PredicateSpec("RelativePose", 3, PredicateKind.STATIC, False, "relative pose certificate"),
    "Graspable": PredicateSpec("Graspable", 1, PredicateKind.STATIC, False, "single-arm geometric graspability"),
    "BimanualCapable": PredicateSpec("BimanualCapable", 1, PredicateKind.STATIC, False, "two-arm geometric capability"),
    "Arm": PredicateSpec("Arm", 1, PredicateKind.STATIC, False, "arm type guard"),
    "Movable": PredicateSpec("Movable", 1, PredicateKind.STATIC, False, "movable object type guard"),
    "Region": PredicateSpec("Region", 1, PredicateKind.STATIC, False, "region type guard"),
    "Surface": PredicateSpec("Surface", 1, PredicateKind.STATIC, False, "surface type guard"),
    "RelPose": PredicateSpec("RelPose", 1, PredicateKind.STATIC, False, "relative pose type guard"),
    "BimanualGraspable": PredicateSpec("BimanualGraspable", 3, PredicateKind.STREAM_CERTIFIED, False, "bimanual grasp certificate"),
    "Contained": PredicateSpec("Contained", 3, PredicateKind.STREAM_CERTIFIED, False, "pose contained in region"),
    "InRegion": PredicateSpec("InRegion", 2, PredicateKind.DERIVED, False, "AtPose + Contained"),
    "Supported": PredicateSpec("Supported", 2, PredicateKind.DERIVED, False, "supported by surface"),
    "ArmFree": PredicateSpec("ArmFree", 1, PredicateKind.DERIVED, False, "HandEmpty and not Holding"),
    "Reachable": PredicateSpec("Reachable", 3, PredicateKind.STREAM_CERTIFIED, False, "IK reachability"),
    "CoholdFeasible": PredicateSpec("CoholdFeasible", 4, PredicateKind.STREAM_CERTIFIED, False, "closed-chain co-hold certificate"),
    "DualArmMotion": PredicateSpec("DualArmMotion", 2, PredicateKind.STREAM_CERTIFIED, False, "collision-free dual-arm motion"),
    "ClosedChainConf": PredicateSpec("ClosedChainConf", 2, PredicateKind.STREAM_CERTIFIED, False, "closed-chain joint configuration"),
    "HandoverFeasible": PredicateSpec("HandoverFeasible", 7, PredicateKind.STREAM_CERTIFIED, False, "handover transfer certificate"),
    "PullFeasible": PredicateSpec("PullFeasible", 5, PredicateKind.STREAM_CERTIFIED, False, "legacy pull certificate (fixture only)"),
    "UnsafeTraj": PredicateSpec("UnsafeTraj", 1, PredicateKind.STREAM_CERTIFIED, False, "collision test stream"),
}

# Predicates that must never be negated or placed in effects.
NON_EFFECTABLE = {name for name, spec in PREDICATE_SPECS.items() if not spec.effectable}
# Predicates that may only appear as positive preconditions or certificates.
POSITIVE_ONLY = {
    name for name, spec in PREDICATE_SPECS.items()
    if spec.kind in (PredicateKind.STREAM_CERTIFIED, PredicateKind.DERIVED)
}


# ----------------------------------------------------------------- quaternion helpers
def _q_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if n < 1e-12:
        raise ValueError("zero quaternion")
    return q / n


def _q_conj(q: np.ndarray) -> np.ndarray:
    q = _q_normalize(q)
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = _q_normalize(a)
    bw, bx, by, bz = _q_normalize(b)
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def _q_angle(q: np.ndarray) -> float:
    q = _q_normalize(q)
    return float(2.0 * np.arccos(np.clip(abs(q[0]), -1.0, 1.0)))


def _q_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = _q_normalize(q)
    v = np.asarray(v, dtype=float)
    # Rodrigues formula using unit quaternion q = (w, u):
    # v' = v + 2 * w * (u x v) + 2 * (u x (u x v))
    w = q[0]
    u = q[1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def relative_pose(left: Pose, right: Pose) -> Pose:
    """Pose of ``right`` in the frame of ``left``."""
    ql_inv = _q_conj(left.quaternion)
    p = _q_rotate(ql_inv, right.position - left.position)
    q = _q_mul(ql_inv, right.quaternion)
    return Pose(p, _q_normalize(q))


def pose_error(current: Pose, target_pos: np.ndarray, target_quat: np.ndarray) -> tuple[float, float]:
    dp = float(np.linalg.norm(current.position - np.asarray(target_pos, dtype=float)))
    q_err = _q_mul(_q_conj(np.asarray(target_quat, dtype=float)), current.quaternion)
    return dp, _q_angle(q_err)


# ----------------------------------------------------------------- world model
class WorldModel:
    def __init__(
        self,
        env: DualPandaEnv,
        limits: GlobalLimits,
        region: SceneRegion | None = None,
    ):
        self.env = env
        self.limits = limits
        self.region = region
        self.objects: dict[str, ObjectSpec] = dict(env.config.objects)
        self._region_timer: dict[str, float] = {}

    # ------------------------------------------------------------ geometry
    def _object_half_extents(self, name: str) -> np.ndarray:
        obj = self.objects[name]
        if obj.kind == "box":
            return np.asarray(obj.size, dtype=float)
        if obj.kind == "cylinder":
            r, hh = obj.size
            return np.asarray([r, r, hh], dtype=float)
        if obj.kind == "tray":
            return np.asarray(obj.size, dtype=float)
        if obj.kind == "slot":
            sx, sy, sz = obj.size
            return np.asarray([sx + 0.008, sy + 0.008, sz], dtype=float)
        raise ValueError(obj.kind)

    def graspable(self, name: str) -> bool:
        """Conservative single-arm graspability.

        For a parallel-jaw grasp the relevant width is the object's width along
        the closing direction at grasp height.  A box uses its smaller horizontal
        side; a cylinder uses its diameter; a tray has no single-arm grasp.
        """
        obj = self.objects[name]
        if obj.kind == "box":
            width = min(2.0 * obj.size[0], 2.0 * obj.size[1])
            height = 2.0 * obj.size[2]
        elif obj.kind == "cylinder":
            width = 2.0 * obj.size[0]
            height = 2.0 * obj.size[1]
        else:
            return False
        if width > self.limits.effective_opening_m():
            return False
        # The lower finger must fit between the object and the table.
        if height < 2.0 * self.limits.min_finger_table_clearance_m():
            return False
        return True

    def bimanual_graspable(self, name: str) -> bool:
        """Conservative bimanual graspability for a two-handle tray.

        Also checks the *simulation* finger-force scale: the Menagerie gripper is
        much weaker than the real Franka Hand, so a 4.5 kg tray is not graspable
        in this model.  The config carries a lighter simulation proxy mass.
        """
        obj = self.objects[name]
        if obj.kind != "tray" or obj.handle_spacing_m is None:
            return False
        spacing = float(obj.handle_spacing_m)
        if spacing <= self.limits.gripper.get("max_opening_m", 0.08):
            return False
        if spacing > 1.20:  # each arm must reach its handle
            return False
        # Friction/force feasibility, per arm: two fingers, mu from the object.
        mu = float(obj.friction[0])
        max_tangential_per_arm = 2.0 * self.limits.sim_max_finger_force_n() * mu
        required_per_arm = float(obj.mass_kg) * 9.81 / 2.0
        return required_per_arm <= max_tangential_per_arm

    def object_pose(self, name: str) -> Pose:
        return self.env.object_pose(name)

    def ee_pose(self, arm: str) -> Pose:
        return self.env.ee_pose(arm)

    def at_pose(
        self,
        name: str,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
        tol_m: float = 0.005,
        tol_deg: float = 5.0,
    ) -> bool:
        dp, da = pose_error(self.object_pose(name), target_pos, target_quat)
        return dp <= tol_m and np.degrees(da) <= tol_deg

    # ------------------------------------------------------------- contacts
    def _finger_bodies(self, arm: str) -> tuple[str, str]:
        return (f"{arm}_left_finger", f"{arm}_right_finger")

    def _arm_object_contacts(self, arm: str, name: str) -> list[Any]:
        fingers = set(self._finger_bodies(arm))
        out = []
        for c in self.env.contacts():
            if c.body1 in fingers and c.body2 == name:
                out.append(c)
            elif c.body2 in fingers and c.body1 == name:
                out.append(c)
        return out

    def holding(self, arm: str, name: str) -> bool:
        if self.env.gripper_width(arm) <= 0.002:
            return False
        fingers = set(self._finger_bodies(arm))
        contacted = set()
        for c in self._arm_object_contacts(arm, name):
            if c.body1 in fingers:
                contacted.add(c.body1)
            if c.body2 in fingers:
                contacted.add(c.body2)
        return fingers.issubset(contacted)

    def hand_empty(self, arm: str) -> bool:
        return not any(
            self.holding(arm, name) or self.co_holding(name)
            for name in self.objects
        )

    def co_holding(
        self,
        name: str,
        rel_target: Pose | None = None,
        tol_m: float = 0.010,
        tol_deg: float = 5.0,
        internal_force_band_n: tuple[float, float] | None = None,
    ) -> bool:
        if not (
            self._arm_object_contacts("left", name)
            and self._arm_object_contacts("right", name)
        ):
            return False
        if rel_target is not None:
            rel = relative_pose(self.ee_pose("left"), self.ee_pose("right"))
            dp = float(np.linalg.norm(rel.position - rel_target.position))
            dq = _q_angle(_q_mul(_q_conj(rel_target.quaternion), rel.quaternion))
            if dp > tol_m or np.degrees(dq) > tol_deg:
                return False
        if internal_force_band_n is not None:
            from ..control.internal_force import estimate_bimanual_internal_force

            est = estimate_bimanual_internal_force(self.env, name)
            lo, hi = internal_force_band_n
            if not (lo <= est.internal_force_n <= hi):
                return False
        return True

    def supported(self, name: str) -> bool:
        for c in self.env.contacts():
            pair = {c.body1, c.body2}
            if name in pair and "table" in pair:
                return True
        return False

    def arm_free(self, arm: str) -> bool:
        return self.hand_empty(arm)

    # -------------------------------------------------------------- region
    def in_region(
        self,
        name: str,
        region: SceneRegion | None = None,
        vel_tol: float = 0.001,
    ) -> bool:
        region = region or self.region
        if region is None:
            raise ValueError("no region configured")
        pose = self.object_pose(name)
        half = self._object_half_extents(name)
        # Projection of the body's axis-aligned half extents (conservative;
        # orientation-aware projection is a later milestone).
        x, y, z = pose.position
        if not (
            region.x_min + half[0] <= x <= region.x_max - half[0]
            and region.y_min + half[1] <= y <= region.y_max - half[1]
            and region.z_min <= z <= region.z_max
        ):
            return False
        vel = self.env.object_velocity(name)
        return float(np.linalg.norm(vel[:3])) < vel_tol

    def update_region_timer(self, name: str, dt: float, region: SceneRegion | None = None) -> bool:
        if self.in_region(name, region=region):
            self._region_timer[name] = self._region_timer.get(name, 0.0) + dt
        else:
            self._region_timer[name] = 0.0
        return self._region_timer[name] >= 1.0

    def reset_region_timer(self, name: str) -> None:
        self._region_timer[name] = 0.0

    # -------------------------------------------------------------- facts
    def current_facts(self) -> dict[str, Any]:
        holding = {
            (arm, name): self.holding(arm, name)
            for arm in ("left", "right")
            for name in self.objects
        }
        facts: dict[str, Any] = {
            "Graspable": {name: self.graspable(name) for name in self.objects},
            "BimanualGraspable": {name: self.bimanual_graspable(name) for name in self.objects},
            "HandEmpty": {arm: self.hand_empty(arm) for arm in ("left", "right")},
            "Holding": holding,
            "CoHolding": {name: self.co_holding(name) for name in self.objects},
            "Supported": {name: self.supported(name) for name in self.objects},
        }
        if self.region is not None:
            facts["InRegion"] = {name: self.in_region(name) for name in self.objects}
        return facts
