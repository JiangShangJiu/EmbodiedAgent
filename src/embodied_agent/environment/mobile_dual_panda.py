"""Unified mobile dual-arm Franka Panda MuJoCo platform and industrial scene builder.

Mounts two MuJoCo Menagerie Franka Emika Panda torque-controlled arms onto a
3-DOF holonomic omnidirectional industrial AGV mobile base (``base_x``,
``base_y``, ``base_yaw``).  Both industrial scenarios (cooperative logistics
transport and dynamic conveyor tending) share this exact robot model, actuator
interface, snapshot/restore mechanism, and contact telemetry.

Reuses actuator conversion, gripper force scaling, ``Pose``/``ContactInfo``,
and ``mjSTATE_INTEGRATION`` snapshot/restore directly from ``dual_panda.py``
and ``state.py`` so existing kinematics, IK, control, and TAMP modules operate
transparently on the mobile dual-arm robot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from .dual_panda import (
    ContactInfo,
    Pose,
    _convert_arm_actuators_to_torque,
    _scale_gripper_force,
    resolve_panda_xml,
)
from .state import (
    StateSnapshot,
    make_snapshot,
    restore_snapshot,
    state_hash as compute_state_hash,
)


def _fmt(values: tuple[float, ...] | list[float] | np.ndarray) -> str:
    return " ".join(f"{float(v):.8g}" for v in values)


@dataclass(frozen=True)
class BasePose:
    """SE(2) mobile base pose in world coordinates."""

    x: float
    y: float
    yaw: float

    def to_tuple(self) -> tuple[float, float, float]:
        return (round(float(self.x), 5), round(float(self.y), 5), round(float(self.yaw), 5))

    def pos_xy(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)

    def heading_vec(self) -> np.ndarray:
        return np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0], dtype=float)

    def rot_matrix(self) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)

    def to_world(self, p_local: np.ndarray) -> np.ndarray:
        p = np.asarray(p_local, dtype=float)
        return np.array([self.x, self.y, 0.0], dtype=float) + self.rot_matrix() @ p

    def to_base(self, p_world: np.ndarray) -> np.ndarray:
        p = np.asarray(p_world, dtype=float)
        dp = p - np.array([self.x, self.y, 0.0], dtype=float)
        return self.rot_matrix().T @ dp


@dataclass
class MobileObservation:
    """Observation bundle for the mobile dual-arm platform."""

    time: float
    base: BasePose
    base_velocity: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    objects: dict[str, Pose]
    ee: dict[str, Pose]
    gripper_width: dict[str, float]
    contacts: list[ContactInfo]


@dataclass(frozen=True)
class SupportSlotSpec:
    """Named placement/pickup slot on a shelf, pallet, station, or buffer."""

    name: str
    fixture: str
    center: tuple[float, float, float]  # (x, y, z_surface_top)
    size: tuple[float, float]           # half-extents (hx, hy)
    approach_yaw: float                 # preferred robot facing yaw when tending this slot
    headroom_m: float = 1.5
    kind: str = "station"               # shelf | pallet | staging | station | buffer

    @classmethod
    def from_dict(cls, name: str, fixture: str, d: dict[str, Any]) -> "SupportSlotSpec":
        return cls(
            name=name,
            fixture=fixture,
            center=tuple(float(v) for v in d["center"]),
            size=tuple(float(v) for v in d.get("size", (0.20, 0.20))),
            approach_yaw=float(d.get("approach_yaw", 0.0)),
            headroom_m=float(d.get("headroom_m", 1.5)),
            kind=str(d.get("kind", "station")),
        )


@dataclass
class FixtureSpec:
    """Static industrial fixture (shelf, pallet, workstation, buffer, obstacle)."""

    name: str
    kind: str  # shelf | pallet | station | buffer | obstacle
    pos: tuple[float, float, float]
    size: tuple[float, float, float]  # half-extents (hx, hy, hz)
    color: tuple[float, float, float, float] = (0.45, 0.48, 0.52, 1.0)
    surface_z: float | None = None
    upper_deck_z: float | None = None
    slots: dict[str, SupportSlotSpec] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, name: str, d: dict[str, Any]) -> "FixtureSpec":
        pos = tuple(float(v) for v in d["pos"])
        size = tuple(float(v) for v in d["size"])
        slots = {
            sname: SupportSlotSpec.from_dict(sname, name, sd)
            for sname, sd in d.get("slots", {}).items()
        }
        return cls(
            name=name,
            kind=str(d["kind"]),
            pos=pos,
            size=size,
            color=tuple(float(v) for v in d.get("color", (0.45, 0.48, 0.52, 1.0))),
            surface_z=float(d["surface_z"]) if d.get("surface_z") is not None else (pos[2] + size[2]),
            upper_deck_z=float(d["upper_deck_z"]) if d.get("upper_deck_z") is not None else None,
            slots=slots,
        )

    def footprint_aabb_2d(self) -> tuple[float, float, float, float]:
        return (
            self.pos[0] - self.size[0],
            self.pos[0] + self.size[0],
            self.pos[1] - self.size[1],
            self.pos[1] + self.size[1],
        )


@dataclass
class ConveyorSpec:
    """Moving industrial conveyor belt specification."""

    name: str
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    width_m: float = 0.44
    height_z: float = 0.78
    speed_m_s: float = 0.12
    n_slats: int = 24
    approach_side: str = "neg_y"  # neg_y | pos_y
    friction: tuple[float, float, float] = (0.8, 0.005, 0.0001)

    @classmethod
    def from_dict(cls, name: str, d: dict[str, Any]) -> "ConveyorSpec":
        return cls(
            name=name,
            start_xy=tuple(float(v) for v in d["start_xy"]),
            end_xy=tuple(float(v) for v in d["end_xy"]),
            width_m=float(d.get("width_m", 0.44)),
            height_z=float(d.get("height_z", 0.78)),
            speed_m_s=float(d.get("speed_m_s", 0.12)),
            n_slats=int(d.get("n_slats", 24)),
            approach_side=str(d.get("approach_side", "neg_y")),
            friction=tuple(float(v) for v in d.get("friction", (0.8, 0.005, 0.0001))),
        )

    def direction_xy(self) -> np.ndarray:
        delta = np.asarray(self.end_xy, dtype=float) - np.asarray(self.start_xy, dtype=float)
        n = float(np.linalg.norm(delta))
        return delta / max(n, 1e-9)

    def length_m(self) -> float:
        return float(np.linalg.norm(np.asarray(self.end_xy, dtype=float) - np.asarray(self.start_xy, dtype=float)))

    def center_xy(self) -> np.ndarray:
        return 0.5 * (np.asarray(self.start_xy, dtype=float) + np.asarray(self.end_xy, dtype=float))

    def velocity_world(self, speed_override: float | None = None) -> np.ndarray:
        spd = self.speed_m_s if speed_override is None else float(speed_override)
        d = self.direction_xy()
        return np.array([d[0] * spd, d[1] * spd, 0.0], dtype=float)

    def yaw(self) -> float:
        d = self.direction_xy()
        return float(math.atan2(d[1], d[0]))

    def footprint_aabb_2d(self) -> tuple[float, float, float, float]:
        # Axis-aligned envelope around conveyor bed + side rails
        s = np.asarray(self.start_xy, dtype=float)
        e = np.asarray(self.end_xy, dtype=float)
        half_w = 0.5 * self.width_m + 0.04
        return (
            float(min(s[0], e[0]) - 0.06),
            float(max(s[0], e[0]) + 0.06),
            float(min(s[1], e[1]) - half_w),
            float(max(s[1], e[1]) + half_w),
        )


@dataclass
class MobileObjectSpec:
    """Movable industrial object (bimanual crate, single-arm parcel/workpiece)."""

    name: str
    kind: str  # crate | box | workpiece | tray | cylinder
    size: tuple[float, ...]
    mass_kg: float
    friction: tuple[float, float, float]
    pose: tuple[float, float, float]
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    color: tuple[float, float, float, float] = (0.20, 0.50, 0.82, 1.0)
    handle_spacing_m: float | None = None
    real_mass_kg: float | None = None
    handle_axis: str = "y"  # "y" -> handles along object local +/-Y; "x" -> along +/-X

    @classmethod
    def from_dict(cls, name: str, d: dict[str, Any]) -> "MobileObjectSpec":
        return cls(
            name=name,
            kind=str(d["kind"]),
            size=tuple(float(v) for v in d["size"]),
            mass_kg=float(d["mass_kg"]),
            friction=tuple(float(v) for v in d.get("friction", (1.0, 0.005, 0.0001))),
            pose=tuple(float(v) for v in d["pose"]),
            quat=tuple(float(v) for v in d.get("quat", (1.0, 0.0, 0.0, 0.0))),
            color=tuple(float(v) for v in d.get("color", (0.20, 0.50, 0.82, 1.0))),
            handle_spacing_m=(
                float(d["handle_spacing_m"]) if d.get("handle_spacing_m") is not None else None
            ),
            real_mass_kg=float(d["real_mass_kg"]) if d.get("real_mass_kg") is not None else None,
            handle_axis=str(d.get("handle_axis", "y")),
        )


@dataclass
class MobileDualPandaConfig:
    """Unified configuration for the mobile dual-arm robot and any industrial scene."""

    panda_xml: Path
    scene_id: str = "mobile_dual_arm"
    base_start: tuple[float, float, float] = (0.0, -0.5, 0.0)
    base_footprint_half_xy: tuple[float, float] = (0.32, 0.29)
    base_bounds_xy: tuple[float, float, float, float] = (-2.6, 2.6, -2.2, 2.2)
    left_mount_pos: tuple[float, float, float] = (0.08, 0.25, 0.78)
    right_mount_pos: tuple[float, float, float] = (0.08, -0.25, 0.78)
    left_home_pose: tuple[float, ...] = (0.18, -0.58, 0.12, -2.18, 0.05, 1.62, 0.785)
    right_home_pose: tuple[float, ...] = (-0.18, -0.58, -0.12, -2.18, -0.05, 1.62, 0.785)
    timestep_s: float = 0.002
    finger_open: float = 0.04
    arm_torque_limits_nm: tuple[float, ...] = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
    base_force_limits: tuple[float, float, float] = (450.0, 450.0, 220.0)
    gripper_force_scale: float = 12.0
    fixtures: dict[str, FixtureSpec] = field(default_factory=dict)
    conveyors: dict[str, ConveyorSpec] = field(default_factory=dict)
    objects: dict[str, MobileObjectSpec] = field(default_factory=dict)
    # Kept for duck-type compatibility with WorldModel/DualPandaEnv helpers
    table_pos: tuple[float, float, float] = (0.0, 0.0, 0.72)
    table_size: tuple[float, float, float] = (0.60, 0.40, 0.03)
    home_pose: tuple[float, ...] = (0.0, -0.58, 0.0, -2.18, 0.0, 1.62, 0.785)

    def all_slots(self) -> dict[str, SupportSlotSpec]:
        out: dict[str, SupportSlotSpec] = {}
        for fix in self.fixtures.values():
            out.update(fix.slots)
        return out

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MobileDualPandaConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        robot = d.get("robot", {})
        fixtures = {
            k: FixtureSpec.from_dict(k, v) for k, v in d.get("fixtures", {}).items()
        }
        conveyors = {
            k: ConveyorSpec.from_dict(k, v) for k, v in d.get("conveyors", {}).items()
        }
        objects = {
            k: MobileObjectSpec.from_dict(k, v) for k, v in d.get("objects", {}).items()
        }
        return cls(
            panda_xml=resolve_panda_xml(robot.get("panda_xml")),
            scene_id=str(d.get("scene_id", "mobile_dual_arm")),
            base_start=tuple(float(v) for v in robot.get("base_start", (0.0, -0.5, 0.0))),
            base_footprint_half_xy=tuple(float(v) for v in robot.get("base_footprint_half_xy", (0.32, 0.29))),
            base_bounds_xy=tuple(float(v) for v in d.get("base_bounds_xy", (-2.6, 2.6, -2.2, 2.2))),
            left_mount_pos=tuple(float(v) for v in robot.get("left_mount_pos", (0.08, 0.25, 0.78))),
            right_mount_pos=tuple(float(v) for v in robot.get("right_mount_pos", (0.08, -0.25, 0.78))),
            left_home_pose=tuple(float(v) for v in robot.get("left_home_pose", (0.18, -0.58, 0.12, -2.18, 0.05, 1.62, 0.785))),
            right_home_pose=tuple(float(v) for v in robot.get("right_home_pose", (-0.18, -0.58, -0.12, -2.18, -0.05, 1.62, 0.785))),
            timestep_s=float(robot.get("timestep_s", 0.002)),
            finger_open=float(robot.get("finger_open", 0.04)),
            arm_torque_limits_nm=tuple(float(v) for v in robot.get("arm_torque_limits_nm", (87, 87, 87, 87, 12, 12, 12))),
            base_force_limits=tuple(float(v) for v in robot.get("base_force_limits", (450.0, 450.0, 220.0))),
            gripper_force_scale=float(robot.get("gripper_force_scale", 12.0)),
            fixtures=fixtures,
            conveyors=conveyors,
            objects=objects,
        )


def _fixture_xml(fix: FixtureSpec) -> str:
    px, py, pz = fix.pos
    sx, sy, sz = fix.size
    rgba = _fmt(fix.color)

    if fix.kind == "shelf":
        deck_z = fix.surface_z if fix.surface_z is not None else (pz + sz)
        deck_half = 0.02
        deck_center_z = deck_z - deck_half
        upper_z = fix.upper_deck_z if fix.upper_deck_z is not None else (deck_z + 0.56)
        post_h = 0.5 * (upper_z + 0.06)
        post_r = 0.025
        slot_markers = ""
        for slot in fix.slots.values():
            dx = slot.center[0] - px
            dy = slot.center[1] - py
            dz = slot.center[2] - pz + 0.002
            slot_markers += (
                f'\n      <geom name="slot_vis_{slot.name}" type="box" '
                f'pos="{dx:.4f} {dy:.4f} {dz:.4f}" '
                f'size="{slot.size[0]:.4f} {slot.size[1]:.4f} 0.0015" '
                f'rgba="0.95 0.78 0.18 0.45" contype="0" conaffinity="0"/>'
            )
        return f"""
    <body name="{fix.name}" pos="{px:.4f} {py:.4f} {pz:.4f}">
      <geom name="{fix.name}_deck" type="box" pos="0 0 {deck_center_z - pz:.4f}" size="{sx:.4f} {sy:.4f} {deck_half:.4f}" rgba="{rgba}" friction="0.6 0.005 0.0001" condim="4"/>
      <geom name="{fix.name}_upper_deck" type="box" pos="0 0 {upper_z - pz:.4f}" size="{sx:.4f} {sy:.4f} 0.02" rgba="0.34 0.39 0.46 1" friction="0.6 0.005 0.0001"/>
      <geom name="{fix.name}_post_fl" type="box" pos="{sx - post_r:.4f} {sy - post_r:.4f} {post_h - pz:.4f}" size="{post_r} {post_r} {post_h:.4f}" rgba="0.18 0.30 0.48 1"/>
      <geom name="{fix.name}_post_fr" type="box" pos="{sx - post_r:.4f} {-(sy - post_r):.4f} {post_h - pz:.4f}" size="{post_r} {post_r} {post_h:.4f}" rgba="0.18 0.30 0.48 1"/>
      <geom name="{fix.name}_post_bl" type="box" pos="{-(sx - post_r):.4f} {sy - post_r:.4f} {post_h - pz:.4f}" size="{post_r} {post_r} {post_h:.4f}" rgba="0.18 0.30 0.48 1"/>
      <geom name="{fix.name}_post_br" type="box" pos="{-(sx - post_r):.4f} {-(sy - post_r):.4f} {post_h - pz:.4f}" size="{post_r} {post_r} {post_h:.4f}" rgba="0.18 0.30 0.48 1"/>
      <geom name="{fix.name}_back_bar" type="box" pos="{-(sx - 0.015):.4f} 0 {deck_z - pz + 0.14:.4f}" size="0.012 {sy - 0.02:.4f} 0.025" rgba="0.22 0.34 0.52 1"/>{slot_markers}
    </body>"""

    if fix.kind == "pallet":
        top_z = fix.surface_z if fix.surface_z is not None else (pz + sz)
        deck_half = 0.025
        pedestal_h = max(0.05, 0.5 * (top_z - 2 * deck_half))
        slot_markers = ""
        for slot in fix.slots.values():
            dx = slot.center[0] - px
            dy = slot.center[1] - py
            dz = slot.center[2] - pz + 0.002
            slot_markers += (
                f'\n      <geom name="slot_vis_{slot.name}" type="box" '
                f'pos="{dx:.4f} {dy:.4f} {dz:.4f}" '
                f'size="{slot.size[0]:.4f} {slot.size[1]:.4f} 0.0015" '
                f'rgba="0.18 0.85 0.42 0.55" contype="0" conaffinity="0"/>'
            )
        return f"""
    <body name="{fix.name}" pos="{px:.4f} {py:.4f} {pz:.4f}">
      <geom name="{fix.name}_pedestal" type="box" pos="0 0 {pedestal_h - pz:.4f}" size="{sx * 0.85:.4f} {sy * 0.85:.4f} {pedestal_h:.4f}" rgba="0.25 0.27 0.30 1"/>
      <geom name="{fix.name}_deck" type="box" pos="0 0 {top_z - deck_half - pz:.4f}" size="{sx:.4f} {sy:.4f} {deck_half:.4f}" rgba="{rgba}" friction="0.7 0.005 0.0001" condim="4"/>
      <geom name="{fix.name}_trim_l" type="box" pos="0 {sy - 0.015:.4f} {top_z - deck_half - pz:.4f}" size="{sx:.4f} 0.016 {deck_half + 0.004:.4f}" rgba="0.12 0.36 0.68 1" contype="0" conaffinity="0"/>
      <geom name="{fix.name}_trim_r" type="box" pos="0 {-(sy - 0.015):.4f} {top_z - deck_half - pz:.4f}" size="{sx:.4f} 0.016 {deck_half + 0.004:.4f}" rgba="0.12 0.36 0.68 1" contype="0" conaffinity="0"/>{slot_markers}
    </body>"""

    if fix.kind in ("station", "buffer"):
        top_z = fix.surface_z if fix.surface_z is not None else (pz + sz)
        top_half = 0.025
        leg_h = max(0.05, 0.5 * (top_z - 2 * top_half))
        lx = max(0.04, sx - 0.05)
        ly = max(0.04, sy - 0.05)
        accent = "0.14 0.78 0.56 1" if fix.kind == "station" else "0.92 0.68 0.14 1"
        slot_markers = ""
        for slot in fix.slots.values():
            dx = slot.center[0] - px
            dy = slot.center[1] - py
            dz = slot.center[2] - pz + 0.002
            slot_markers += (
                f'\n      <geom name="slot_vis_{slot.name}" type="box" '
                f'pos="{dx:.4f} {dy:.4f} {dz:.4f}" '
                f'size="{slot.size[0]:.4f} {slot.size[1]:.4f} 0.0018" '
                f'rgba="{accent}" contype="0" conaffinity="0"/>'
            )
        return f"""
    <body name="{fix.name}" pos="{px:.4f} {py:.4f} {pz:.4f}">
      <geom name="{fix.name}_top" type="box" pos="0 0 {top_z - top_half - pz:.4f}" size="{sx:.4f} {sy:.4f} {top_half:.4f}" rgba="{rgba}" friction="0.7 0.005 0.0001" condim="4"/>
      <geom name="{fix.name}_leg1" type="box" pos="{lx:.4f} {ly:.4f} {leg_h - pz:.4f}" size="0.03 0.03 {leg_h:.4f}" rgba="0.22 0.24 0.28 1"/>
      <geom name="{fix.name}_leg2" type="box" pos="{-lx:.4f} {ly:.4f} {leg_h - pz:.4f}" size="0.03 0.03 {leg_h:.4f}" rgba="0.22 0.24 0.28 1"/>
      <geom name="{fix.name}_leg3" type="box" pos="{lx:.4f} {-ly:.4f} {leg_h - pz:.4f}" size="0.03 0.03 {leg_h:.4f}" rgba="0.22 0.24 0.28 1"/>
      <geom name="{fix.name}_leg4" type="box" pos="{-lx:.4f} {-ly:.4f} {leg_h - pz:.4f}" size="0.03 0.03 {leg_h:.4f}" rgba="0.22 0.24 0.28 1"/>
      <geom name="{fix.name}_badge" type="box" pos="0 {sy + 0.005:.4f} {top_z - top_half - pz:.4f}" size="{sx * 0.6:.4f} 0.006 0.015" rgba="{accent}" contype="0" conaffinity="0"/>{slot_markers}
    </body>"""

    # Industrial obstacle / safety bollard / barrier column
    return f"""
    <body name="{fix.name}" pos="{px:.4f} {py:.4f} {pz:.4f}">
      <geom name="{fix.name}_geom" type="box" size="{sx:.4f} {sy:.4f} {sz:.4f}" rgba="{rgba}" friction="0.6 0.005 0.0001"/>
      <geom name="{fix.name}_stripe1" type="box" pos="0 0 {sz * 0.55:.4f}" size="{sx + 0.004:.4f} {sy + 0.004:.4f} {sz * 0.12:.4f}" rgba="0.96 0.74 0.10 1" contype="0" conaffinity="0"/>
      <geom name="{fix.name}_stripe2" type="box" pos="0 0 {-sz * 0.25:.4f}" size="{sx + 0.004:.4f} {sy + 0.004:.4f} {sz * 0.12:.4f}" rgba="0.96 0.74 0.10 1" contype="0" conaffinity="0"/>
    </body>"""


def _conveyor_xml(conv: ConveyorSpec) -> str:
    cx, cy = conv.center_xy()
    length = conv.length_m()
    half_l = 0.5 * length
    half_w = 0.5 * conv.width_m
    bed_half_z = 0.025
    bed_center_z = conv.height_z - bed_half_z
    leg_h = 0.5 * (conv.height_z - 2 * bed_half_z)
    yaw = conv.yaw()
    qw = math.cos(0.5 * yaw)
    qz = math.sin(0.5 * yaw)
    fr = _fmt(conv.friction)

    # Visual scrolling belt slats (mocap bodies updated every step for vivid belt motion)
    slats_xml = ""
    for i in range(conv.n_slats):
        s_rel = -half_l + (i + 0.5) * (length / conv.n_slats)
        d = conv.direction_xy()
        sx_w = cx + d[0] * s_rel
        sy_w = cy + d[1] * s_rel
        slats_xml += f"""
    <body name="{conv.name}_slat_{i}" mocap="true" pos="{sx_w:.4f} {sy_w:.4f} {conv.height_z + 0.0012:.4f}" quat="{qw:.6f} 0 0 {qz:.6f}">
      <geom name="{conv.name}_slat_vis_{i}" type="box" size="0.012 {half_w - 0.025:.4f} 0.0012" rgba="0.40 0.44 0.50 1" contype="0" conaffinity="0"/>
    </body>"""

    legs_xml = ""
    for lx in (-half_l + 0.15, 0.0, half_l - 0.15):
        for ly in (-half_w - 0.02, half_w + 0.02):
            legs_xml += (
                f'\n      <geom type="box" pos="{lx:.4f} {ly:.4f} {leg_h:.4f}" '
                f'size="0.028 0.028 {leg_h:.4f}" rgba="0.24 0.27 0.32 1"/>'
            )

    return f"""
    <body name="{conv.name}" pos="{cx:.4f} {cy:.4f} 0" quat="{qw:.6f} 0 0 {qz:.6f}">
      <geom name="{conv.name}_belt_top" type="box" pos="0 0 {bed_center_z:.4f}" size="{half_l:.4f} {half_w:.4f} {bed_half_z:.4f}" rgba="0.16 0.18 0.21 1" friction="{fr}" condim="4"/>
      <geom name="{conv.name}_rail_l" type="box" pos="0 {half_w + 0.022:.4f} {bed_center_z + 0.015:.4f}" size="{half_l + 0.03:.4f} 0.018 0.038" rgba="0.58 0.62 0.68 1"/>
      <geom name="{conv.name}_rail_r" type="box" pos="0 {-(half_w + 0.022):.4f} {bed_center_z + 0.015:.4f}" size="{half_l + 0.03:.4f} 0.018 0.038" rgba="0.58 0.62 0.68 1"/>
      <geom name="{conv.name}_entry_marker" type="box" pos="{-half_l + 0.12:.4f} 0 {conv.height_z + 0.0008:.4f}" size="0.10 {half_w - 0.02:.4f} 0.0008" rgba="0.15 0.78 0.35 0.45" contype="0" conaffinity="0"/>
      <geom name="{conv.name}_exit_marker" type="box" pos="{half_l - 0.12:.4f} 0 {conv.height_z + 0.0008:.4f}" size="0.10 {half_w - 0.02:.4f} 0.0008" rgba="0.95 0.48 0.12 0.45" contype="0" conaffinity="0"/>{legs_xml}
    </body>{slats_xml}"""


def _mobile_object_xml(obj: MobileObjectSpec) -> str:
    pos = _fmt(obj.pose)
    quat = _fmt(obj.quat)
    fr = _fmt(obj.friction)
    rgba = _fmt(obj.color)
    # Darken slightly for handles/trim
    r, g, b, a = obj.color
    rgba_dark = _fmt((max(r * 0.62, 0.05), max(g * 0.62, 0.05), max(b * 0.62, 0.05), a))
    rgba_trim = _fmt((min(r * 1.18, 1.0), min(g * 1.18, 1.0), min(b * 1.18, 1.0), a))

    if obj.kind == "crate":
        # Industrial logistics crate with ergonomic external carry handles & finger clearance slot.
        # Half-extents (hx, hy, hz) define the main crate box; two handles protrude along handle_axis
        # with a generous ~26 mm inner finger slot so Panda's parallel jaws form-close cleanly.
        hx, hy, hz = obj.size
        handle_mass = 0.06
        base_mass = max(obj.mass_kg - 2.0 * handle_mass, 0.08)
        slot_gap = 0.048  # wall-to-handle-center clearance (> 40 mm open finger reach!)
        bar_thick = 0.011  # 22 mm bar thickness
        bar_len = 0.036    # 72 mm bar length
        bar_hz = 0.014     # 28 mm vertical grasp pad height
        handle_z = hz - 0.012
        if obj.handle_axis == "y":
            hy_bar = hy + slot_gap
            return f"""
    <body name="{obj.name}" pos="{pos}" quat="{quat}">
      <freejoint name="{obj.name}_free"/>
      <geom name="{obj.name}_base" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" mass="{base_mass:.4f}" friction="{fr}" condim="4" rgba="{rgba}"/>
      <geom name="{obj.name}_rim" type="box" pos="0 0 {hz - 0.008:.4f}" size="{hx + 0.004:.4f} {hy + 0.004:.4f} 0.008" rgba="{rgba_trim}" contype="0" conaffinity="0"/>
      <geom name="{obj.name}_handle_l" type="box" pos="0 {hy_bar:.4f} {handle_z:.4f}" size="{bar_len:.4f} {bar_thick:.4f} {bar_hz:.4f}" mass="{handle_mass:.4f}" friction="{fr}" condim="4" rgba="{rgba_dark}"/>
      <geom name="{obj.name}_handle_r" type="box" pos="0 {-hy_bar:.4f} {handle_z:.4f}" size="{bar_len:.4f} {bar_thick:.4f} {bar_hz:.4f}" mass="{handle_mass:.4f}" friction="{fr}" condim="4" rgba="{rgba_dark}"/>
      <geom name="{obj.name}_hpost_l1" type="box" pos="{bar_len:.4f} {hy + 0.5 * slot_gap:.4f} {handle_z:.4f}" size="0.006 {0.5 * slot_gap:.4f} 0.008" rgba="{rgba_dark}" contype="0" conaffinity="0"/>
      <geom name="{obj.name}_hpost_l2" type="box" pos="{-bar_len:.4f} {hy + 0.5 * slot_gap:.4f} {handle_z:.4f}" size="0.006 {0.5 * slot_gap:.4f} 0.008" rgba="{rgba_dark}" contype="0" conaffinity="0"/>
      <geom name="{obj.name}_hpost_r1" type="box" pos="{bar_len:.4f} {-(hy + 0.5 * slot_gap):.4f} {handle_z:.4f}" size="0.006 {0.5 * slot_gap:.4f} 0.008" rgba="{rgba_dark}" contype="0" conaffinity="0"/>
      <geom name="{obj.name}_hpost_r2" type="box" pos="{-bar_len:.4f} {-(hy + 0.5 * slot_gap):.4f} {handle_z:.4f}" size="0.006 {0.5 * slot_gap:.4f} 0.008" rgba="{rgba_dark}" contype="0" conaffinity="0"/>
    </body>"""
        hx_bar = hx + slot_gap
        return f"""
    <body name="{obj.name}" pos="{pos}" quat="{quat}">
      <freejoint name="{obj.name}_free"/>
      <geom name="{obj.name}_base" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" mass="{base_mass:.4f}" friction="{fr}" condim="4" rgba="{rgba}"/>
      <geom name="{obj.name}_handle_l" type="box" pos="{-hx_bar:.4f} 0 {handle_z:.4f}" size="{bar_thick:.4f} {bar_len:.4f} {bar_hz:.4f}" mass="{handle_mass:.4f}" friction="{fr}" condim="4" rgba="{rgba_dark}"/>
      <geom name="{obj.name}_handle_r" type="box" pos="{hx_bar:.4f} 0 {handle_z:.4f}" size="{bar_thick:.4f} {bar_len:.4f} {bar_hz:.4f}" mass="{handle_mass:.4f}" friction="{fr}" condim="4" rgba="{rgba_dark}"/>
    </body>"""

    if obj.kind in ("box", "workpiece"):
        sx, sy, sz = obj.size
        return f"""
    <body name="{obj.name}" pos="{pos}" quat="{quat}">
      <freejoint name="{obj.name}_free"/>
      <geom name="{obj.name}_geom" type="box" size="{sx:.4f} {sy:.4f} {sz:.4f}" mass="{obj.mass_kg:.4f}" friction="{fr}" condim="4" rgba="{rgba}"/>
      <geom name="{obj.name}_cap" type="box" pos="0 0 {sz - 0.004:.4f}" size="{sx * 0.72:.4f} {sy * 0.72:.4f} 0.0045" rgba="{rgba_trim}" contype="0" conaffinity="0"/>
    </body>"""

    if obj.kind == "cylinder":
        radius, half_height = obj.size
        return f"""
    <body name="{obj.name}" pos="{pos}" quat="{quat}">
      <freejoint name="{obj.name}_free"/>
      <geom name="{obj.name}_geom" type="cylinder" size="{radius:.4f} {half_height:.4f}" mass="{obj.mass_kg:.4f}" friction="{fr}" condim="4" rgba="{rgba}"/>
    </body>"""

    raise ValueError(f"unsupported mobile object kind {obj.kind!r}")


def build_mobile_scene_spec(config: MobileDualPandaConfig) -> tuple[mujoco.MjSpec, str]:
    """Build the unified mobile dual-arm Panda scene and return ``(spec, xml_hash)``."""
    if not config.panda_xml.exists():
        raise FileNotFoundError(f"Panda XML not found: {config.panda_xml}")

    fixtures_xml = "".join(_fixture_xml(f) for f in config.fixtures.values())
    conveyors_xml = "".join(_conveyor_xml(c) for c in config.conveyors.values())
    objects_xml = "".join(_mobile_object_xml(o) for o in config.objects.values())

    bx_h, by_h = config.base_footprint_half_xy
    lm = config.left_mount_pos
    rm = config.right_mount_pos
    b_fx, b_fy, b_fz = config.base_force_limits
    xmin, xmax, ymin, ymax = config.base_bounds_xy

    world_xml = f"""<mujoco model="mobile_dual_panda_{config.scene_id}">
  <compiler angle="radian"/>
  <option timestep="{config.timestep_s}" integrator="implicitfast" gravity="0 0 -9.81" noslip_iterations="10"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight diffuse="0.48 0.48 0.50" ambient="0.34 0.35 0.38" specular="0.10 0.10 0.10"/>
    <rgba haze="0.82 0.86 0.92 1"/>
  </visual>
  <asset>
    <texture name="skybox_tex" type="skybox" builtin="gradient" rgb1="0.86 0.90 0.95" rgb2="0.64 0.70 0.78" width="256" height="256"/>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512" rgb1="0.82 0.84 0.87" rgb2="0.76 0.79 0.83"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="18 18" texuniform="true" reflectance="0.015" specular="0.05" shininess="0.1"/>
  </asset>
  <worldbody>
    <light name="key_light" directional="true" pos="2.5 -2.5 5.0" dir="-0.45 0.45 -1" diffuse="0.72 0.72 0.70" specular="0.15 0.15 0.15" castshadow="true"/>
    <light name="fill_light" directional="true" pos="-2.5 2.5 4.2" dir="0.45 -0.45 -1" diffuse="0.35 0.38 0.42" specular="0.05 0.05 0.05" castshadow="false"/>
    <geom name="floor" type="plane" size="8 8 0.1" material="floor_mat" friction="0.6 0.005 0.0001"/>

    <!-- Unified Omnidirectional Industrial AGV + Dual-Arm Torso -->
    <body name="mobile_base" pos="0 0 0">
      <inertial pos="0 0 0.30" mass="75.0" diaginertia="6.5 6.5 5.5"/>
      <joint name="base_x" type="slide" axis="1 0 0" limited="true" range="{xmin - 0.5:.2f} {xmax + 0.5:.2f}" damping="30.0"/>
      <joint name="base_y" type="slide" axis="0 1 0" limited="true" range="{ymin - 0.5:.2f} {ymax + 0.5:.2f}" damping="30.0"/>
      <joint name="base_yaw" type="hinge" axis="0 0 1" limited="false" damping="18.0"/>

      <!-- AGV Chassis (collision body kept 6 cm above floor to glide cleanly) -->
      <geom name="base_chassis" type="box" pos="0 0 0.20" size="{bx_h:.4f} {by_h:.4f} 0.12" rgba="0.16 0.19 0.24 1"/>
      <geom name="base_bumper" type="box" pos="0 0 0.12" size="{bx_h + 0.012:.4f} {by_h + 0.012:.4f} 0.032" rgba="0.95 0.66 0.08 1" contype="0" conaffinity="0"/>
      <geom name="base_front_led" type="box" pos="{bx_h + 0.014:.4f} 0 0.24" size="0.006 {by_h * 0.62:.4f} 0.016" rgba="0.10 0.88 0.98 1" contype="0" conaffinity="0"/>
      <geom name="base_lidar_base" type="cylinder" pos="{bx_h - 0.06:.4f} 0 0.345" size="0.048 0.025" rgba="0.10 0.11 0.13 1" contype="0" conaffinity="0"/>
      <geom name="base_lidar_ring" type="cylinder" pos="{bx_h - 0.06:.4f} 0 0.352" size="0.050 0.009" rgba="0.12 0.72 0.96 1" contype="0" conaffinity="0"/>

      <!-- 4 Mecanum Wheel Assemblies (visual) -->
      <geom name="wheel_fl" type="cylinder" pos="{bx_h - 0.08:.4f} {by_h - 0.02:.4f} 0.075" quat="0.7071 0.7071 0 0" size="0.075 0.032" rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>
      <geom name="wheel_fr" type="cylinder" pos="{bx_h - 0.08:.4f} {-(by_h - 0.02):.4f} 0.075" quat="0.7071 0.7071 0 0" size="0.075 0.032" rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>
      <geom name="wheel_rl" type="cylinder" pos="{-(bx_h - 0.08):.4f} {by_h - 0.02:.4f} 0.075" quat="0.7071 0.7071 0 0" size="0.075 0.032" rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>
      <geom name="wheel_rr" type="cylinder" pos="{-(bx_h - 0.08):.4f} {-(by_h - 0.02):.4f} 0.075" quat="0.7071 0.7071 0 0" size="0.075 0.032" rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>

      <!-- Dual-Arm Pedestal Torso & Shoulder Yoke -->
      <geom name="base_torso" type="box" pos="-0.02 0 0.54" size="0.12 0.16 0.22" rgba="0.28 0.32 0.38 1"/>
      <geom name="base_shoulder_bar" type="box" pos="{lm[0]:.4f} 0 {lm[2] - 0.035:.4f}" size="0.11 {abs(lm[1]) + 0.09:.4f} 0.035" rgba="0.20 0.24 0.30 1"/>

      <site name="left_attach" pos="{lm[0]:.4f} {lm[1]:.4f} {lm[2]:.4f}" quat="1 0 0 0"/>
      <site name="right_attach" pos="{rm[0]:.4f} {rm[1]:.4f} {rm[2]:.4f}" quat="1 0 0 0"/>
    </body>{fixtures_xml}{conveyors_xml}{objects_xml}
  </worldbody>
  <actuator>
    <motor name="base_act_x" joint="base_x" gear="1" ctrllimited="true" ctrlrange="{-b_fx:.1f} {b_fx:.1f}" forcelimited="true" forcerange="{-b_fx:.1f} {b_fx:.1f}"/>
    <motor name="base_act_y" joint="base_y" gear="1" ctrllimited="true" ctrlrange="{-b_fy:.1f} {b_fy:.1f}" forcelimited="true" forcerange="{-b_fy:.1f} {b_fy:.1f}"/>
    <motor name="base_act_yaw" joint="base_yaw" gear="1" ctrllimited="true" ctrlrange="{-b_fz:.1f} {b_fz:.1f}" forcelimited="true" forcerange="{-b_fz:.1f} {b_fz:.1f}"/>
  </actuator>
</mujoco>"""

    spec = mujoco.MjSpec.from_string(world_xml)
    for prefix, site_name in (("left_", "left_attach"), ("right_", "right_attach")):
        child = mujoco.MjSpec.from_file(str(config.panda_xml))
        for key in list(child.keys):
            child.delete(key)
        spec.attach(child, prefix=prefix, site=spec.site(site_name))

    # Exclude mounting contacts between base torso and arm bases / world floor
    spec.add_exclude(bodyname1="mobile_base", bodyname2="world")
    for prefix in ("left_", "right_"):
        for body in ("link0", "link1"):
            spec.add_exclude(bodyname1=f"{prefix}{body}", bodyname2="mobile_base")

    _configure_mobile_contacts(spec, config)
    _convert_arm_actuators_to_torque(spec, config.arm_torque_limits_nm)
    _scale_gripper_force(spec, config.gripper_force_scale)
    # Match real Franka Hand continuous grip force ceiling (30-70 N, configs/global_limits.yaml)
    # instead of Menagerie's default 20 N servo clamp so heavy crates carry with zero slip.
    for prefix in ("left_", "right_"):
        g_act = spec.actuator(f"{prefix}actuator8")
        g_act.forcelimited = True
        g_act.forcerange[:] = [-70.0, 70.0]

    panda_text = config.panda_xml.read_text(encoding="utf-8")
    material = json.dumps(
        {
            "world_xml": world_xml,
            "panda_xml": panda_text,
            "base_start": config.base_start,
            "torque": config.arm_torque_limits_nm,
            "gripper_force_scale": config.gripper_force_scale,
        },
        sort_keys=True,
    )
    return spec, hashlib.sha256(material.encode()).hexdigest()


def _configure_mobile_contacts(spec: mujoco.MjSpec, config: MobileDualPandaConfig) -> None:
    """Configure deterministic high-friction finger contacts and crisp support contacts."""
    solref = [0.015, 1.0]
    solimp = [0.92, 0.96, 0.001, 0.5, 2.0]
    geoms = {g.name: g for g in spec.geoms if g.name}

    for obj in config.objects.values():
        for suffix in ("_base", "_geom", "_handle_l", "_handle_r"):
            g = geoms.get(f"{obj.name}{suffix}")
            if g is not None:
                g.condim = 4
                g.solref[:] = solref
                g.solimp[:] = solimp

    for body_name in (
        "left_left_finger",
        "left_right_finger",
        "right_left_finger",
        "right_right_finger",
    ):
        for g in spec.body(body_name).geoms:
            g.friction[:] = [1.0, 0.005, 0.0001]
            g.condim = 4
            g.solref[:] = solref
            g.solimp[:] = solimp

    # Explicit low passive friction between moving conveyor belt top and objects;
    # real moving-surface Coulomb traction is applied in apply_conveyor_forces().
    for cname in config.conveyors:
        belt_name = f"{cname}_belt_top"
        if belt_name not in geoms:
            continue
        for obj in config.objects.values():
            for suffix in ("_base", "_geom"):
                oname = f"{obj.name}{suffix}"
                if oname in geoms:
                    spec.add_pair(
                        geomname1=belt_name,
                        geomname2=oname,
                        friction=[0.015, 0.015, 0.002, 0.0001, 0.0001],
                        condim=4,
                        solref=solref,
                        solimp=solimp,
                    )


class MobileDualPandaEnv:
    """Unified MuJoCo environment for the mobile dual-arm Franka Panda platform.

    Exposes the same observation/contact/snapshot API as ``DualPandaEnv`` so
    existing controllers, kinematics, and TAMP bridges compose cleanly, while
    adding omnidirectional mobile base actuation and dynamic conveyor belt
    physics.
    """

    ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
    FINGER_JOINTS = ("finger_joint1", "finger_joint2")
    BASE_JOINTS = ("base_x", "base_y", "base_yaw")
    BASE_ACTUATORS = ("base_act_x", "base_act_y", "base_act_yaw")

    def __init__(self, config: MobileDualPandaConfig):
        self.config = config
        spec, self.xml_hash = build_mobile_scene_spec(config)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._dist_data = mujoco.MjData(self.model)
        self.mjmodel = self.model
        self.mjdata = self.data
        self.nq = self.model.nq
        self.nv = self.model.nv
        self.nu = self.model.nu
        self.conveyor_speeds: dict[str, float] = {
            name: c.speed_m_s for name, c in config.conveyors.items()
        }
        self._conveyor_phase: dict[str, float] = {name: 0.0 for name in config.conveyors}
        self._cache_ids()
        self.reset()

    def _cache_ids(self) -> None:
        m = self.model
        self.actuator_ids: dict[str, int] = {}
        for name in self.BASE_ACTUATORS:
            self.actuator_ids[name] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        for prefix in ("left_", "right_"):
            for i in range(1, 9):
                aname = f"{prefix}actuator{i}"
                self.actuator_ids[aname] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)

        self.joint_ids: dict[str, int] = {}
        for j in self.BASE_JOINTS:
            self.joint_ids[j] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        for prefix in ("left_", "right_"):
            for j in self.ARM_JOINTS:
                self.joint_ids[f"{prefix}{j}"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{j}")
            for j in self.FINGER_JOINTS:
                self.joint_ids[f"{prefix}{j}"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{j}")

        self.base_qpos_adr = [int(m.jnt_qposadr[self.joint_ids[j]]) for j in self.BASE_JOINTS]
        self.base_dof_adr = [int(m.jnt_dofadr[self.joint_ids[j]]) for j in self.BASE_JOINTS]
        self.base_act_ids = [self.actuator_ids[a] for a in self.BASE_ACTUATORS]

        self.body_ids: dict[str, int] = {
            name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("mobile_base", "left_hand", "right_hand", "left_link0", "right_link0")
        }
        for fix in self.config.fixtures:
            self.body_ids[fix] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, fix)
        for conv in self.config.conveyors:
            self.body_ids[conv] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, conv)
        for obj in self.config.objects:
            self.body_ids[obj] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, obj)

        self.object_joint_ids = {
            obj: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{obj}_free")
            for obj in self.config.objects
        }

        self._slat_mocap_ids: dict[str, list[int]] = {}
        for cname, conv in self.config.conveyors.items():
            mids = []
            for i in range(conv.n_slats):
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{cname}_slat_{i}")
                mids.append(int(m.body_mocapid[bid]))
            self._slat_mocap_ids[cname] = mids

        self._arm_geoms = {
            "left": [
                gid
                for gid in range(m.ngeom)
                if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gid]) or "").startswith("left_")
                and (m.geom_contype[gid] != 0 or m.geom_conaffinity[gid] != 0)
            ],
            "right": [
                gid
                for gid in range(m.ngeom)
                if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gid]) or "").startswith("right_")
                and (m.geom_contype[gid] != 0 or m.geom_conaffinity[gid] != 0)
            ],
        }
        self._base_geoms = [
            gid
            for gid in range(m.ngeom)
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gid]) or "") == "mobile_base"
            and (m.geom_contype[gid] != 0 or m.geom_conaffinity[gid] != 0)
        ]

    # ----------------------------------------------------------- observation
    def observe(self) -> MobileObservation:
        """Build the backend-neutral observation bundle."""
        return MobileObservation(
            time=float(self.data.time),
            base=self.base_pose(),
            base_velocity=self.base_velocity(),
            qpos=self.data.qpos.copy(),
            qvel=self.data.qvel.copy(),
            objects={name: self.object_pose(name) for name in self.config.objects},
            ee={arm: self.ee_pose(arm) for arm in ("left", "right")},
            gripper_width={arm: self.gripper_width(arm) for arm in ("left", "right")},
            contacts=self.contacts(),
        )

    # --------------------------------------------------------------- reset
    def reset(self) -> MobileObservation:
        mujoco.mj_resetData(self.model, self.data)
        self.conveyor_speeds = {name: c.speed_m_s for name, c in self.config.conveyors.items()}
        self._conveyor_phase = {name: 0.0 for name in self.config.conveyors}

        self.set_base_pose(*self.config.base_start)
        for arm, q_home in (("left", self.config.left_home_pose), ("right", self.config.right_home_pose)):
            for i, val in enumerate(q_home, start=1):
                jid = self.joint_ids[f"{arm}_joint{i}"]
                self.data.qpos[self.model.jnt_qposadr[jid]] = float(val)
            for j in self.FINGER_JOINTS:
                jid = self.joint_ids[f"{arm}_{j}"]
                self.data.qpos[self.model.jnt_qposadr[jid]] = self.config.finger_open

        for obj in self.config.objects.values():
            self.set_object_pose(obj.name, np.asarray(obj.pose), np.asarray(obj.quat))

        self._update_conveyor_slats()
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[:] = self.gravity_compensation()
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    # ----------------------------------------------------------- base state
    def base_pose(self) -> BasePose:
        return BasePose(
            x=float(self.data.qpos[self.base_qpos_adr[0]]),
            y=float(self.data.qpos[self.base_qpos_adr[1]]),
            yaw=float(self.data.qpos[self.base_qpos_adr[2]]),
        )

    def base_velocity(self) -> np.ndarray:
        return np.array([float(self.data.qvel[d]) for d in self.base_dof_adr], dtype=float)

    def set_base_pose(self, x: float, y: float, yaw: float) -> None:
        self.data.qpos[self.base_qpos_adr[0]] = float(x)
        self.data.qpos[self.base_qpos_adr[1]] = float(y)
        self.data.qpos[self.base_qpos_adr[2]] = float(yaw)

    def set_conveyor_speed(self, conveyor_name: str, speed_m_s: float) -> None:
        if conveyor_name not in self.config.conveyors:
            raise KeyError(f"unknown conveyor {conveyor_name!r}")
        self.conveyor_speeds[conveyor_name] = float(speed_m_s)

    # -------------------------------------------------------------- objects
    def set_object_pose(self, name: str, position: np.ndarray, quaternion: np.ndarray) -> None:
        jid = self.object_joint_ids[name]
        adr = self.model.jnt_qposadr[jid]
        self.data.qpos[adr : adr + 3] = np.asarray(position, dtype=float)
        self.data.qpos[adr + 3 : adr + 7] = np.asarray(quaternion, dtype=float)

    def set_object_velocity(self, name: str, lin_vel: np.ndarray, ang_vel: np.ndarray | None = None) -> None:
        jid = self.object_joint_ids[name]
        adr = self.model.jnt_dofadr[jid]
        self.data.qvel[adr : adr + 3] = np.asarray(lin_vel, dtype=float)
        if ang_vel is not None:
            self.data.qvel[adr + 3 : adr + 6] = np.asarray(ang_vel, dtype=float)

    def body_pose(self, name: str) -> Pose:
        bid = self.body_ids[name]
        pos = self.data.xpos[bid].copy()
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, self.data.xmat[bid])
        return Pose(pos, quat)

    def object_pose(self, name: str) -> Pose:
        return self.body_pose(name)

    def object_velocity(self, name: str) -> np.ndarray:
        jid = self.object_joint_ids[name]
        adr = self.model.jnt_dofadr[jid]
        return self.data.qvel[adr : adr + 6].copy()

    def ee_pose(self, arm: str) -> Pose:
        if arm not in ("left", "right"):
            raise ValueError(arm)
        return self.body_pose(f"{arm}_hand")

    def ee_velocity(self, arm: str) -> np.ndarray:
        bid = self.body_ids[f"{arm}_hand"]
        vel6 = np.zeros(6, dtype=float)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, bid, vel6, 0)
        # MuJoCo objectVelocity returns [angular(3), linear(3)]; return [linear(3), angular(3)]
        return np.concatenate([vel6[3:6], vel6[0:3]])

    def gripper_width(self, arm: str) -> float:
        if arm not in ("left", "right"):
            raise ValueError(arm)
        width = 0.0
        for j in self.FINGER_JOINTS:
            jid = self.joint_ids[f"{arm}_{j}"]
            width += float(self.data.qpos[self.model.jnt_qposadr[jid]])
        return width

    # -------------------------------------------------------- conveyor belt
    def _update_conveyor_slats(self) -> None:
        for cname, conv in self.config.conveyors.items():
            length = conv.length_m()
            half_l = 0.5 * length
            cx, cy = conv.center_xy()
            d = conv.direction_xy()
            phase = self._conveyor_phase[cname]
            spacing = length / conv.n_slats
            for i, mid in enumerate(self._slat_mocap_ids[cname]):
                s_rel = ((i * spacing + phase) % length) - half_l
                self.data.mocap_pos[mid, 0] = cx + d[0] * s_rel
                self.data.mocap_pos[mid, 1] = cy + d[1] * s_rel
                self.data.mocap_pos[mid, 2] = conv.height_z + 0.0012

    def apply_conveyor_forces(self) -> None:
        """Apply friction-bounded tangential traction to objects resting on moving belts.

        Objects lifted off the belt (no contact with ``<conv>_belt_top``) or actively
        grasped by gripper fingers receive zero belt traction, so grasp lift-off and
        outbound conveyor placement behave physically smoothly.
        """
        self.data.xfrc_applied[:] = 0.0
        if not self.config.conveyors:
            return

        # Identify which objects are currently touching a conveyor belt vs gripped by fingers
        belt_contacts: dict[str, str] = {}
        finger_contacts: set[str] = set()
        m, d = self.model, self.data
        for i in range(d.ncon):
            c = d.contact[i]
            g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
            g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or ""
            b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or ""
            for cname in self.config.conveyors:
                belt_geom = f"{cname}_belt_top"
                if g1 == belt_geom and b2 in self.config.objects:
                    belt_contacts[b2] = cname
                elif g2 == belt_geom and b1 in self.config.objects:
                    belt_contacts[b1] = cname
            if b1 in self.config.objects and ("finger" in b2 or "hand" in b2):
                finger_contacts.add(b1)
            elif b2 in self.config.objects and ("finger" in b1 or "hand" in b1):
                finger_contacts.add(b2)

        for obj_name, cname in belt_contacts.items():
            if obj_name in finger_contacts:
                continue
            conv = self.config.conveyors[cname]
            v_belt = conv.velocity_world(self.conveyor_speeds[cname])
            bid = self.body_ids[obj_name]
            vel6 = self.object_velocity(obj_name)
            v_obj_xy = np.array([vel6[0], vel6[1], 0.0], dtype=float)
            mass = float(self.model.body_mass[bid])
            # Cancel lateral slip & match belt tangential speed smoothly within Coulomb limit
            mu = float(conv.friction[0])
            f_max = mu * mass * 9.81 * 1.2
            err_v = v_belt - v_obj_xy
            # Gentle centering toward conveyor centerline if object is near edges
            p_obj = self.data.xpos[bid]
            c_xy = conv.center_xy()
            d_hat = conv.direction_xy()
            n_hat = np.array([-d_hat[1], d_hat[0]], dtype=float)
            lat_off = float(np.dot(p_obj[:2] - c_xy, n_hat))
            # Belt traction force (PD velocity matching + passive drag compensation)
            f_xy = 55.0 * mass * err_v[:2] + 0.015 * mass * 9.81 * np.sign(self.conveyor_speeds[cname]) * d_hat
            if abs(lat_off) > 0.14:
                f_xy -= 8.0 * mass * lat_off * n_hat
            fnorm = float(np.linalg.norm(f_xy))
            if fnorm > f_max:
                f_xy *= f_max / fnorm
            self.data.xfrc_applied[bid, 0] = f_xy[0]
            self.data.xfrc_applied[bid, 1] = f_xy[1]
            # Damp yaw spin on belt so workpieces ride cleanly
            self.data.xfrc_applied[bid, 5] = -0.15 * mass * float(vel6[5])

    def advance_conveyors(self, dt: float) -> None:
        for cname in self.config.conveyors:
            self._conveyor_phase[cname] += self.conveyor_speeds[cname] * dt
        self._update_conveyor_slats()

    # ------------------------------------------------------------- contacts
    def contacts(self) -> list[ContactInfo]:
        out: list[ContactInfo] = []
        force = np.zeros(6, dtype=float)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            mujoco.mj_contactForce(self.model, self.data, i, force)
            out.append(
                ContactInfo(
                    geom1=mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or f"geom{c.geom1}",
                    geom2=mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or f"geom{c.geom2}",
                    body1=mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[c.geom1]) or "",
                    body2=mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[c.geom2]) or "",
                    dist=float(c.dist),
                    force=force.copy(),
                )
            )
        return out

    def arm_arm_min_distance(self, distmax: float = 0.20) -> float:
        self._dist_data.qpos[:] = self.data.qpos
        mujoco.mj_kinematics(self.model, self._dist_data)
        best = distmax
        nat_bit = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        prev_flags = int(self.model.opt.disableflags)
        self.model.opt.disableflags = prev_flags | nat_bit
        try:
            for g1 in self._arm_geoms["left"]:
                p1 = self._dist_data.geom_xpos[g1]
                r1 = self.model.geom_rbound[g1]
                for g2 in self._arm_geoms["right"]:
                    if float(np.linalg.norm(p1 - self._dist_data.geom_xpos[g2])) - r1 - self.model.geom_rbound[g2] >= best:
                        continue
                    d = mujoco.mj_geomDistance(self.model, self._dist_data, g1, g2, distmax, None)
                    if d < best:
                        best = d
        finally:
            self.model.opt.disableflags = prev_flags
        return float(best)

    # --------------------------------------------------------------- control
    def gravity_compensation(self) -> np.ndarray:
        ctrl = np.zeros(self.nu, dtype=float)
        tau = self.data.qfrc_bias - self.data.qfrc_passive
        for aid, dof in zip(self.base_act_ids, self.base_dof_adr):
            ctrl[aid] = tau[dof]
        for prefix in ("left_", "right_"):
            for i in range(1, 8):
                jid = self.joint_ids[f"{prefix}joint{i}"]
                dof = self.model.jnt_dofadr[jid]
                ctrl[self.actuator_ids[f"{prefix}actuator{i}"]] = tau[dof]
            ctrl[self.actuator_ids[f"{prefix}actuator8"]] = 255.0
        return ctrl

    def step_physics(self, ctrl: np.ndarray | None = None) -> None:
        if ctrl is None:
            ctrl = self.gravity_compensation()
        ctrl = np.asarray(ctrl, dtype=float)
        if ctrl.shape != (self.nu,):
            raise ValueError(f"ctrl shape {ctrl.shape} != ({self.nu},)")
        self.advance_conveyors(self.config.timestep_s)
        self.apply_conveyor_forces()
        self.data.ctrl[:] = ctrl
        mujoco.mj_step(self.model, self.data)

    def step_two_phase(self, control_fn: Any) -> np.ndarray:
        """Execute ``advance_conveyors -> mj_step1 -> apply_conveyor_forces -> control_fn -> mj_step2``."""
        self.advance_conveyors(self.config.timestep_s)
        mujoco.mj_step1(self.model, self.data)
        self.apply_conveyor_forces()
        ctrl = np.asarray(control_fn(self.model, self.data), dtype=float)
        if ctrl.shape != (self.nu,):
            raise ValueError(f"ctrl shape {ctrl.shape} != ({self.nu},)")
        self.data.ctrl[:] = ctrl
        mujoco.mj_step2(self.model, self.data)
        return ctrl

    # -------------------------------------------------------------- snapshot
    def state_hash(self) -> str:
        return compute_state_hash(self.model, self.data, xml_hash=self.xml_hash)

    def state_id(self) -> str:
        """Backend-neutral alias used by the harness protocol."""
        return self.state_hash()

    def snapshot(self) -> StateSnapshot:
        return make_snapshot(self.model, self.data, xml_hash=self.xml_hash)

    def restore(self, snap: StateSnapshot) -> None:
        restore_snapshot(self.model, self.data, snap, xml_hash=self.xml_hash)
        # Re-sync internal conveyor slat phase from restored mocap_pos for bit-exact replay.
        for cname, conv in self.config.conveyors.items():
            mids = self._slat_mocap_ids.get(cname)
            if mids:
                p0 = self.data.mocap_pos[mids[0], :2]
                s_rel = float(np.dot(p0 - conv.center_xy(), conv.direction_xy()))
                self._conveyor_phase[cname] = (s_rel + 0.5 * conv.length_m()) % conv.length_m()
