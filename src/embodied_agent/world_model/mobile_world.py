"""Unified world model and grasp geometry helpers for the mobile dual-arm platform.

Extends the geometric & symbolic predicate semantics of ``world_model/predicates.py``
to multi-fixture industrial environments with shelves, pallets, workstations,
buffers, obstacles, and moving conveyor belts.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from ..config import GlobalLimits
from ..environment.dual_panda import Pose
from ..environment.mobile_dual_panda import (
    BasePose,
    ConveyorSpec,
    MobileDualPandaEnv,
    MobileObjectSpec,
    SupportSlotSpec,
)
from ..planning.motion.dual_arm_ik import FINGERTIP_OFFSET_Z, hand_pose_from_grasp_pose
from .predicates import (
    _q_angle,
    _q_conj,
    _q_mul,
    _q_normalize,
    _q_rotate,
    relative_pose,
)


def yaw_to_quat(yaw: float) -> np.ndarray:
    """Return unit quaternion ``[w, 0, 0, z]`` for pure Z rotation by ``yaw`` rad."""
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=float)


def top_down_hand_quat(yaw_world: float) -> np.ndarray:
    """Top-down Panda hand quaternion (+Z pointing straight down -Z_world, jaw axis at ``yaw_world``).

    At ``yaw_world = 0``, hand +X = (+1, 0, 0) and jaw closing axis +Y = (0, -1, 0),
    matching the dual-arm AGV facing +X grasping crate handles spaced along +/-Y.
    """
    q_flip = np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
    return _q_normalize(_q_mul(yaw_to_quat(yaw_world), q_flip))


@dataclass(frozen=True)
class ObjectSymbolicState:
    name: str
    pose: Pose
    velocity: np.ndarray
    single_graspable: bool
    bimanual_capable: bool
    slot: str | None
    conveyor: str | None
    held_by: str | None  # "left" | "right" | "both" | None


class MobileWorldModel:
    """Geometric & symbolic world state tracker shared by all mobile TAMP scenarios."""

    SINGLE_ARM_MAX_MASS_KG: float = 0.40

    def __init__(self, env: MobileDualPandaEnv, limits: GlobalLimits):
        self.env = env
        self.limits = limits
        self.objects: dict[str, MobileObjectSpec] = dict(env.config.objects)
        self.slots: dict[str, SupportSlotSpec] = env.config.all_slots()
        self.conveyors: dict[str, ConveyorSpec] = dict(env.config.conveyors)
        self._logical_holding: dict[str, str | None] = {"left": None, "right": None}
        self._logical_coholding: str | None = None

    # ------------------------------------------------------------ geometry
    def object_half_extents(self, name: str) -> np.ndarray:
        obj = self.objects[name]
        if obj.kind in ("box", "workpiece", "crate"):
            return np.asarray(obj.size, dtype=float)
        if obj.kind == "cylinder":
            r, hh = obj.size
            return np.asarray([r, r, hh], dtype=float)
        raise ValueError(f"unsupported object kind {obj.kind!r}")

    def single_graspable(self, name: str) -> bool:
        """Geometrically & dynamically determine if one arm can grasp ``name``."""
        obj = self.objects[name]
        if obj.kind == "crate":
            return False
        if obj.mass_kg > self.SINGLE_ARM_MAX_MASS_KG:
            return False
        if obj.kind in ("box", "workpiece"):
            width = min(2.0 * obj.size[0], 2.0 * obj.size[1])
            height = 2.0 * obj.size[2]
        elif obj.kind == "cylinder":
            width = 2.0 * obj.size[0]
            height = 2.0 * obj.size[1]
        else:
            return False
        if width > self.limits.effective_opening_m():
            return False
        if height < 2.0 * self.limits.min_finger_table_clearance_m():
            return False
        return True

    def bimanual_capable(self, name: str) -> bool:
        """Geometrically determine whether ``name`` supports dual-arm cooperative transport."""
        obj = self.objects[name]
        if obj.kind == "crate":
            spacing = float(obj.handle_spacing_m or (2.0 * (obj.size[1] + 0.030)))
            return 0.14 <= spacing <= 0.72
        if obj.kind in ("box", "workpiece"):
            width = max(2.0 * obj.size[0], 2.0 * obj.size[1])
            return 0.16 <= width <= 0.65
        return False

    def graspable(self, name: str) -> bool:
        return self.single_graspable(name)

    def bimanual_graspable(self, name: str) -> bool:
        return self.bimanual_capable(name)

    def object_pose(self, name: str) -> Pose:
        return self.env.object_pose(name)

    def ee_pose(self, arm: str) -> Pose:
        return self.env.ee_pose(arm)

    def base_pose(self) -> BasePose:
        return self.env.base_pose()

    # ------------------------------------------------------- grasp geometry
    def single_grasp_hand_pose(
        self,
        arm: str,
        object_name: str,
        obj_pose: Pose,
        base_yaw: float,
        *,
        axis: str = "y",
    ) -> Pose:
        """Compute top-down single-arm Panda hand body pose to grasp ``object_name``."""
        hz = float(self.object_half_extents(object_name)[2])
        grasp_z = float(obj_pose.position[2]) + min(0.004, 0.12 * hz)
        tip_pos = np.array([obj_pose.position[0], obj_pose.position[1], grasp_z], dtype=float)
        yaw_off = 0.0 if axis == "y" else (math.pi / 2.0)
        hq = top_down_hand_quat(base_yaw + yaw_off)
        return hand_pose_from_grasp_pose(tip_pos, hq, pad_offset_z=FINGERTIP_OFFSET_Z)

    def bimanual_grasp_hand_poses(
        self,
        object_name: str,
        obj_pose: Pose,
        base_yaw: float,
    ) -> tuple[Pose, Pose, Pose]:
        """Compute paired ``(left_hand_pose, right_hand_pose, rel_pose)`` for bimanual crate carry.

        Automatically maps whichever handle sits on the robot's ``+Y_base`` side to
        ``left`` and ``-Y_base`` side to ``right`` so the robot can approach from any heading.
        """
        obj = self.objects[object_name]
        hx, hy, hz = obj.size[:3]
        slot_gap = 0.048
        handle_z = hz - 0.012
        if obj.handle_axis == "y":
            off_a = np.array([0.0, +(hy + slot_gap), handle_z], dtype=float)
            off_b = np.array([0.0, -(hy + slot_gap), handle_z], dtype=float)
        else:
            off_a = np.array([-(hx + slot_gap), 0.0, handle_z], dtype=float)
            off_b = np.array([+(hx + slot_gap), 0.0, handle_z], dtype=float)

        pa = obj_pose.position + _q_rotate(obj_pose.quaternion, off_a)
        pb = obj_pose.position + _q_rotate(obj_pose.quaternion, off_b)

        # Project handle vector onto robot +Y_base = (-sin(yaw), cos(yaw))
        left_dir = np.array([-math.sin(base_yaw), math.cos(base_yaw)], dtype=float)
        if float(np.dot((pa - pb)[:2], left_dir)) >= 0.0:
            pl_tip, pr_tip = pa, pb
        else:
            pl_tip, pr_tip = pb, pa

        # Align gripper closing axis (+Y_hand) with inter-handle vector so jaws straddle handle bar
        axis_lr = pl_tip - pr_tip
        handle_yaw = math.atan2(axis_lr[1], axis_lr[0]) - math.pi / 2.0
        hq = top_down_hand_quat(handle_yaw)
        hl = hand_pose_from_grasp_pose(pl_tip, hq, pad_offset_z=FINGERTIP_OFFSET_Z)
        hr = hand_pose_from_grasp_pose(pr_tip, hq, pad_offset_z=FINGERTIP_OFFSET_Z)
        return hl, hr, relative_pose(hl, hr)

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

    def holding_physical(self, arm: str, name: str) -> bool:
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

    def holding(self, arm: str, name: str) -> bool:
        if self._logical_coholding == name:
            return False
        if self.holding_physical(arm, name):
            return True
        if self._logical_holding.get(arm) == name:
            ee_p = self.env.ee_pose(arm).position
            obj_p = self.env.object_pose(name).position
            return float(np.linalg.norm(ee_p - obj_p)) < 0.16 and self.env.gripper_width(arm) < 0.072
        return False

    def co_holding(
        self,
        name: str,
        rel_target: Pose | None = None,
        tol_m: float = 0.015,
        tol_deg: float = 8.0,
    ) -> bool:
        left_c = self._arm_object_contacts("left", name)
        right_c = self._arm_object_contacts("right", name)
        if not (left_c and right_c):
            return False
        if rel_target is not None:
            rel = relative_pose(self.ee_pose("left"), self.ee_pose("right"))
            dp = float(np.linalg.norm(rel.position - rel_target.position))
            dq = _q_angle(_q_mul(_q_conj(rel_target.quaternion), rel.quaternion))
            if dp > tol_m or np.degrees(dq) > tol_deg:
                return False
        return True

    def hand_empty(self, arm: str) -> bool:
        return not any(self.holding(arm, n) or self.co_holding(n) for n in self.objects)

    def set_logical_holding(self, arm: str, obj_name: str | None) -> None:
        self._logical_holding[arm] = obj_name

    def set_logical_coholding(self, obj_name: str | None) -> None:
        self._logical_coholding = obj_name

    # ---------------------------------------------------- slots & conveyors
    def object_conveyor(self, name: str) -> str | None:
        if self.co_holding(name) or self.holding("left", name) or self.holding("right", name):
            return None
        pose = self.object_pose(name)
        hz = float(self.object_half_extents(name)[2])
        for cname, conv in self.conveyors.items():
            c_xy = conv.center_xy()
            d_hat = conv.direction_xy()
            n_hat = np.array([-d_hat[1], d_hat[0]], dtype=float)
            rel = pose.position[:2] - c_xy
            along = float(np.dot(rel, d_hat))
            across = float(np.dot(rel, n_hat))
            half_l = 0.5 * conv.length_m() + 0.05
            half_w = 0.5 * conv.width_m + 0.04
            z_expected = conv.height_z + hz
            if abs(along) <= half_l and abs(across) <= half_w and abs(pose.position[2] - z_expected) <= 0.06:
                return cname
        return None

    def object_on_conveyor(self, name: str) -> str | None:
        return self.object_conveyor(name)

    def object_slot(self, name: str) -> str | None:
        if self.co_holding(name) or self.holding("left", name) or self.holding("right", name):
            return None
        if self.object_conveyor(name) is not None:
            return None
        pose = self.object_pose(name)
        hz = float(self.object_half_extents(name)[2])
        best_slot: str | None = None
        best_dist = float("inf")
        for sname, slot in self.slots.items():
            dx = abs(float(pose.position[0]) - slot.center[0])
            dy = abs(float(pose.position[1]) - slot.center[1])
            dz = abs(float(pose.position[2]) - (slot.center[2] + hz))
            if dx <= slot.size[0] + 0.05 and dy <= slot.size[1] + 0.05 and dz <= 0.07:
                dist = float(np.hypot(dx, dy))
                if dist < best_dist:
                    best_dist = dist
                    best_slot = sname
        return best_slot

    def slot_occupant(self, slot_name: str) -> str | None:
        for obj_name in self.objects:
            if self.object_slot(obj_name) == slot_name:
                return obj_name
        return None

    def slot_free(self, slot_name: str) -> bool:
        return self.slot_occupant(slot_name) is None

    def slot_rest_pose(self, obj_name: str, slot_name: str, yaw: float | None = None) -> Pose:
        """Compute resting world pose for ``obj_name`` centered on ``slot_name``."""
        slot = self.slots[slot_name]
        hz = float(self.object_half_extents(obj_name)[2])
        pos = np.array([slot.center[0], slot.center[1], slot.center[2] + hz + 0.001], dtype=float)
        if yaw is None:
            ay = float(slot.approach_yaw)
            if abs(abs(ay) - math.pi) < 0.25 or abs(ay) < 0.25:
                yaw = 0.0
            else:
                yaw = ay
        return Pose(pos, yaw_to_quat(yaw))

    def object_tilt_deg(self, name: str) -> float:
        q = _q_normalize(self.object_pose(name).quaternion)
        z_world = _q_rotate(q, np.array([0.0, 0.0, 1.0]))
        return float(np.degrees(np.arccos(np.clip(z_world[2], -1.0, 1.0))))

    def snapshot_object_states(self) -> dict[str, ObjectSymbolicState]:
        out: dict[str, ObjectSymbolicState] = {}
        for name in self.objects:
            held_by: str | None = None
            if self.co_holding(name):
                held_by = "both"
            elif self.holding("left", name):
                held_by = "left"
            elif self.holding("right", name):
                held_by = "right"
            out[name] = ObjectSymbolicState(
                name=name,
                pose=self.object_pose(name),
                velocity=self.env.object_velocity(name),
                single_graspable=self.single_graspable(name),
                bimanual_capable=self.bimanual_capable(name),
                slot=self.object_slot(name),
                conveyor=self.object_conveyor(name),
                held_by=held_by,
            )
        return out

    def current_facts(self) -> dict[str, Any]:
        states = self.snapshot_object_states()
        return {
            "base_pose": self.base_pose().to_tuple(),
            "hand_empty": {a: self.hand_empty(a) for a in ("left", "right")},
            "slot_free": {s: self.slot_free(s) for s in self.slots},
            "objects": {
                n: {
                    "single_graspable": st.single_graspable,
                    "bimanual_capable": st.bimanual_capable,
                    "slot": st.slot,
                    "conveyor": st.conveyor,
                    "held_by": st.held_by,
                    "pos": [round(float(v), 4) for v in st.pose.position],
                }
                for n, st in states.items()
            },
        }
