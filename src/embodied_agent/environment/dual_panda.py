"""Dual Franka Panda scene built from MuJoCo Menagerie fragments.

The model is assembled with ``MjSpec.attach`` (a fresh child spec per arm; reusing
one child spec triggers MuJoCo's tendon/exclude id remapping bug).  Arm actuators
are converted from Menagerie's affine position servos to torque motors with the
documented per-joint limits; the gripper stays position-controlled but its weak
simulation force scale is recorded in ``configs/global_limits.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from .state import (
    STATE_SPEC,
    StateSnapshot,
    make_snapshot,
    restore_snapshot,
    state_hash as compute_state_hash,
)


@dataclass(frozen=True)
class Pose:
    position: np.ndarray
    quaternion: np.ndarray  # w, x, y, z

    def copy(self) -> "Pose":
        return Pose(self.position.copy(), self.quaternion.copy())


@dataclass
class ObjectSpec:
    name: str
    kind: str
    size: tuple[float, ...]
    mass_kg: float
    friction: tuple[float, float, float]
    pose: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    handle_spacing_m: float | None = None
    real_mass_kg: float | None = None

    @classmethod
    def from_dict(cls, name: str, d: dict[str, Any]) -> "ObjectSpec":
        return cls(
            name=name,
            kind=str(d["kind"]),
            size=tuple(float(v) for v in d["size"]),
            mass_kg=float(d["mass_kg"]),
            friction=tuple(float(v) for v in d.get("friction", (1.0, 0.005, 0.0001))),
            pose=tuple(float(v) for v in d["pose"]),
            quat=tuple(float(v) for v in d.get("quat", (1.0, 0.0, 0.0, 0.0))),
            handle_spacing_m=(
                float(d["handle_spacing_m"]) if "handle_spacing_m" in d else None
            ),
            real_mass_kg=float(d["real_mass_kg"]) if "real_mass_kg" in d else None,
        )


@dataclass
class DualPandaConfig:
    panda_xml: Path
    base_dx_m: float = 0.55
    base_z_m: float = 0.78
    table_pos: tuple[float, float, float] = (0.0, 0.0, 0.72)
    table_size: tuple[float, float, float] = (0.60, 0.40, 0.03)
    timestep_s: float = 0.002
    home_pose: tuple[float, ...] = (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785)
    finger_open: float = 0.04
    arm_torque_limits_nm: tuple[float, ...] = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
    # Menagerie's position-servo gripper is ~25x weaker than the real Franka
    # Hand.  T1 keeps scale 1.0 to preserve the documented simulation-proxy
    # results; T2 opts into a stronger simulated hand (real Hand: 30-70 N).
    gripper_force_scale: float = 1.0
    objects: dict[str, ObjectSpec] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DualPandaConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        table = d.get("table", {})
        return cls(
            panda_xml=Path(d["panda_xml"]).expanduser(),
            base_dx_m=float(d.get("base_dx_m", 0.55)),
            base_z_m=float(d.get("base_z_m", 0.78)),
            table_pos=tuple(float(v) for v in table.get("pos", (0.0, 0.0, 0.72))),
            table_size=tuple(float(v) for v in table.get("size", (0.6, 0.4, 0.03))),
            timestep_s=float(d.get("timestep_s", 0.002)),
            home_pose=tuple(float(v) for v in d.get("home_pose", (0, -0.785, 0, -2.356, 0, 1.571, 0.785))),
            finger_open=float(d.get("finger_open", 0.04)),
            arm_torque_limits_nm=tuple(float(v) for v in d.get("arm_torque_limits_nm", (87, 87, 87, 87, 12, 12, 12))),
            gripper_force_scale=float(d.get("gripper_force_scale", 1.0)),
            objects={k: ObjectSpec.from_dict(k, v) for k, v in d.get("objects", {}).items()},
        )


@dataclass(frozen=True)
class ContactInfo:
    geom1: str
    geom2: str
    body1: str
    body2: str
    dist: float
    force: np.ndarray  # 6D contact-frame force


@dataclass
class Observation:
    time: float
    qpos: np.ndarray
    qvel: np.ndarray
    objects: dict[str, Pose]
    ee: dict[str, Pose]
    gripper_width: dict[str, float]
    contacts: list[ContactInfo]
    ncon: int
    arm_arm_min_distance_m: float


def _fmt(values: tuple[float, ...]) -> str:
    return " ".join(f"{v:.8g}" for v in values)


def _object_xml(obj: ObjectSpec) -> str:
    pos = _fmt(obj.pose)
    quat = _fmt(obj.quat)
    fr = _fmt(obj.friction)
    if obj.kind == "box":
        sx, sy, sz = obj.size
        return f"""
    <body name="{obj.name}" pos="{pos}" quat="{quat}">
      <freejoint name="{obj.name}_free"/>
      <geom name="{obj.name}_geom" type="box" size="{sx} {sy} {sz}" mass="{obj.mass_kg}" friction="{fr}" rgba="0.75 0.25 0.25 1"/>
    </body>"""
    if obj.kind == "cylinder":
        radius, half_height = obj.size
        return f"""
    <body name="{obj.name}" pos="{pos}" quat="{quat}">
      <freejoint name="{obj.name}_free"/>
      <geom name="{obj.name}_geom" type="cylinder" size="{radius} {half_height}" mass="{obj.mass_kg}" friction="{fr}" rgba="0.25 0.75 0.25 1"/>
    </body>"""
    if obj.kind == "tray":
        sx, sy, sz = obj.size
        handle_mass = 0.05
        base_mass = max(obj.mass_kg - 2 * handle_mass, 0.01)
        hx = sx + 0.02
        return f"""
    <body name="{obj.name}" pos="{pos}" quat="{quat}">
      <freejoint name="{obj.name}_free"/>
      <geom name="{obj.name}_base" type="box" size="{sx} {sy} {sz}" mass="{base_mass}" friction="{fr}" rgba="0.2 0.55 0.8 1"/>
      <geom name="{obj.name}_handle_l" type="box" pos="{-hx} 0 0.02" size="0.02 0.04 0.01" mass="{handle_mass}" friction="{fr}" rgba="0.1 0.35 0.6 1"/>
      <geom name="{obj.name}_handle_r" type="box" pos="{hx} 0 0.02" size="0.02 0.04 0.01" mass="{handle_mass}" friction="{fr}" rgba="0.1 0.35 0.6 1"/>
    </body>"""
    if obj.kind == "slot":
        # Hollow U-pocket receptacle: inner cavity half-widths (sx, sy) and outer half-height sz.
        sx, sy, sz = obj.size
        wall = 0.004
        flr = 0.004
        wall_z = max(sz - flr, 0.005)
        part_mass = max(obj.mass_kg / 5.0, 0.01)
        ox = sx + wall
        oy = sy + wall
        return f"""
    <body name="{obj.name}" pos="{pos}" quat="{quat}">
      <freejoint name="{obj.name}_free"/>
      <geom name="{obj.name}_floor" type="box" pos="0 0 {-(sz - flr)}" size="{ox + wall} {oy + wall} {flr}" mass="{part_mass}" friction="{fr}" rgba="0.18 0.52 0.62 1"/>
      <geom name="{obj.name}_wall_px" type="box" pos="{ox} 0 {flr}" size="{wall} {oy + wall} {wall_z}" mass="{part_mass}" friction="{fr}" rgba="0.18 0.52 0.62 1"/>
      <geom name="{obj.name}_wall_nx" type="box" pos="{-ox} 0 {flr}" size="{wall} {oy + wall} {wall_z}" mass="{part_mass}" friction="{fr}" rgba="0.18 0.52 0.62 1"/>
      <geom name="{obj.name}_wall_py" type="box" pos="0 {oy} {flr}" size="{sx} {wall} {wall_z}" mass="{part_mass}" friction="{fr}" rgba="0.18 0.52 0.62 1"/>
      <geom name="{obj.name}_wall_ny" type="box" pos="0 {-oy} {flr}" size="{sx} {wall} {wall_z}" mass="{part_mass}" friction="{fr}" rgba="0.18 0.52 0.62 1"/>
    </body>"""
    raise ValueError(f"unsupported object kind {obj.kind!r}")


def build_scene_spec(config: DualPandaConfig) -> tuple[mujoco.MjSpec, str]:
    """Build the dual-Panda scene and return (spec, xml_hash_material)."""
    if not config.panda_xml.exists():
        raise FileNotFoundError(f"Panda XML not found: {config.panda_xml}")
    objects_xml = "".join(_object_xml(o) for o in config.objects.values())
    world_xml = f"""<mujoco model="dual_panda_scene">
  <compiler angle="radian"/>
  <option timestep="{config.timestep_s}" integrator="implicitfast" gravity="0 0 -9.81" noslip_iterations="5"/>
  <worldbody>
    <light name="top" pos="0 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.3 0.3 0.3 1"/>
    <body name="table" pos="{_fmt(config.table_pos)}">
      <geom name="table_top" type="box" size="{_fmt(config.table_size)}" rgba="0.6 0.4 0.2 1" friction="0.4 0.005 0.0001"/>
      <geom name="table_leg_l" type="box" pos="-0.5 0 -0.35" size="0.04 0.04 0.35" rgba="0.4 0.25 0.1 1"/>
      <geom name="table_leg_r" type="box" pos="0.5 0 -0.35" size="0.04 0.04 0.35" rgba="0.4 0.25 0.1 1"/>
    </body>{objects_xml}
    <site name="left_attach" pos="{-config.base_dx_m} 0 {config.base_z_m}" quat="1 0 0 0"/>
    <site name="right_attach" pos="{config.base_dx_m} 0 {config.base_z_m}" quat="0 0 0 1"/>
  </worldbody>
</mujoco>"""
    spec = mujoco.MjSpec.from_string(world_xml)
    for prefix, site in (("left_", "left_attach"), ("right_", "right_attach")):
        # A fresh child per arm is required; reusing one triggers an id-remap bug
        # in MuJoCo's spec attach (tendon/exclude arrays).
        child = mujoco.MjSpec.from_file(str(config.panda_xml))
        for key in list(child.keys):
            child.delete(key)
        spec.attach(child, prefix=prefix, site=spec.site(site))
    for prefix in ("left_", "right_"):
        for body in ("link0", "link1"):
            spec.add_exclude(bodyname1=f"{prefix}{body}", bodyname2="table")
    _configure_contacts(spec, config)
    _convert_arm_actuators_to_torque(spec, config.arm_torque_limits_nm)
    _scale_gripper_force(spec, config.gripper_force_scale)
    panda_text = config.panda_xml.read_text(encoding="utf-8")
    material = json.dumps(
        {
            "world_xml": world_xml,
            "panda_xml": panda_text,
            "base_dx": config.base_dx_m,
            "base_z": config.base_z_m,
            "home_pose": config.home_pose,
            "torque": config.arm_torque_limits_nm,
            "gripper_force_scale": config.gripper_force_scale,
        },
        sort_keys=True,
    )
    return spec, hashlib.sha256(material.encode()).hexdigest()


def _configure_contacts(spec: mujoco.MjSpec, config: DualPandaConfig) -> None:
    """Set explicit contact parameters.

    MuJoCo takes the element-wise *max* of geom friction for equal-priority
    contacts, so a 0.4 tray geom against a 1.0 table default becomes 1.0.  The
    tray-table pair is therefore explicit; finger and tray geoms use the same
    friction so the max is the intended 0.8.
    """
    solref = [0.02, 1.0]
    solimp = [0.9, 0.95, 0.001, 0.5, 2.0]
    geoms = {g.name: g for g in spec.geoms if g.name}
    if "table_top" in geoms:
        table = geoms["table_top"]
        table.friction[:] = [0.4, 0.005, 0.0001]
        table.condim = 4
        table.solref[:] = solref
        table.solimp[:] = solimp
    for obj in config.objects.values():
        for name in (f"{obj.name}_base", f"{obj.name}_geom", f"{obj.name}_handle_l", f"{obj.name}_handle_r"):
            g = geoms.get(name)
            if g is not None:
                g.condim = 4
                g.solref[:] = solref
                g.solimp[:] = solimp
    # Finger collision geoms are unnamed in Menagerie; iterate by body.
    for body_name in (
        "left_left_finger",
        "left_right_finger",
        "right_left_finger",
        "right_right_finger",
    ):
        for g in spec.body(body_name).geoms:
            g.friction[:] = [0.8, 0.005, 0.0001]
            g.condim = 4
            g.solref[:] = solref
            g.solimp[:] = solimp
    if "tray" in config.objects and "tray_base" in geoms and "table_top" in geoms:
        spec.add_pair(
            geomname1="tray_base",
            geomname2="table_top",
            friction=[0.4, 0.4, 0.005, 0.0001, 0.0001],
            condim=4,
            solref=solref,
            solimp=solimp,
        )
    if "box" in config.objects and "box_geom" in geoms and "table_top" in geoms:
        fr_b = float(config.objects["box"].friction[0])
        spec.add_pair(
            geomname1="box_geom",
            geomname2="table_top",
            friction=[fr_b, fr_b, 0.005, 0.0001, 0.0001],
            condim=4,
            solref=solref,
            solimp=solimp,
        )
    if "disk" in config.objects and "disk_geom" in geoms and "table_top" in geoms:
        fr_d = float(config.objects["disk"].friction[0])
        spec.add_pair(
            geomname1="disk_geom",
            geomname2="table_top",
            friction=[fr_d, fr_d, 0.005, 0.0001, 0.0001],
            condim=4,
            solref=solref,
            solimp=solimp,
        )
    if "peg" in config.objects and "peg_geom" in geoms and "table_top" in geoms:
        fr_p = float(config.objects["peg"].friction[0])
        spec.add_pair(
            geomname1="peg_geom",
            geomname2="table_top",
            friction=[fr_p, fr_p, 0.005, 0.0001, 0.0001],
            condim=4,
            solref=solref,
            solimp=solimp,
        )
    if "slot" in config.objects and "slot_floor" in geoms and "table_top" in geoms:
        fr_s = float(config.objects["slot"].friction[0])
        spec.add_pair(
            geomname1="slot_floor",
            geomname2="table_top",
            friction=[fr_s, fr_s, 0.005, 0.0001, 0.0001],
            condim=4,
            solref=solref,
            solimp=solimp,
        )


def _scale_gripper_force(spec: mujoco.MjSpec, scale: float) -> None:
    """Scale the Menagerie gripper servo stiffness (default 1.0 = unchanged).

    The real Franka Hand provides 30-70 N continuous, while Menagerie's
    position servo gives ~1.25 N/finger at a 50 mm opening.  Scaling gainprm and
    biasprm together preserves the servo equilibrium (same commanded width) but
    multiplies the contact force.  Used only by the T2 platform config.
    """
    scale = float(scale)
    if abs(scale - 1.0) < 1e-9:
        return
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"gripper_force_scale must be finite and > 0, got {scale}")
    for prefix in ("left_", "right_"):
        actuator = spec.actuator(f"{prefix}actuator8")
        actuator.gainprm[0] *= scale
        actuator.biasprm[1] *= scale
        actuator.biasprm[2] *= scale


def _convert_arm_actuators_to_torque(
    spec: mujoco.MjSpec, limits: tuple[float, ...]
) -> None:
    if len(limits) != 7:
        raise ValueError("expected 7 arm torque limits")
    for prefix in ("left_", "right_"):
        for i in range(1, 8):
            actuator = spec.actuator(f"{prefix}actuator{i}")
            # Menagerie uses an affine position servo; clear all of it.
            actuator.gainprm[0] = 1.0
            for j in range(1, actuator.gainprm.size):
                actuator.gainprm[j] = 0.0
            actuator.biasprm[0] = 0.0
            actuator.biasprm[1] = 0.0
            actuator.biasprm[2] = 0.0
            actuator.biastype = mujoco.mjtBias.mjBIAS_NONE
            actuator.dyntype = mujoco.mjtDyn.mjDYN_NONE
            lo, hi = -limits[i - 1], limits[i - 1]
            actuator.ctrllimited = True
            actuator.ctrlrange[:] = [lo, hi]
            actuator.forcelimited = True
            actuator.forcerange[:] = [lo, hi]


class DualPandaEnv:
    """Thin, deterministic MuJoCo wrapper for the dual-arm scene."""

    ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
    FINGER_JOINTS = ("finger_joint1", "finger_joint2")

    def __init__(self, config: DualPandaConfig):
        self.config = config
        spec, self.xml_hash = build_scene_spec(config)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._dist_data = mujoco.MjData(self.model)
        self.mjmodel = self.model
        self.mjdata = self.data
        self.nq = self.model.nq
        self.nv = self.model.nv
        self.nu = self.model.nu
        self._cache_ids()
        self.reset()

    # ------------------------------------------------------------------ ids
    def _cache_ids(self) -> None:
        m = self.model
        self.actuator_ids = {
            f"{prefix}actuator{i}": mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}actuator{i}"
            )
            for prefix in ("left_", "right_")
            for i in range(1, 9)
        }
        self.joint_ids = {}
        for prefix in ("left_", "right_"):
            for j in self.ARM_JOINTS:
                self.joint_ids[f"{prefix}{j}"] = mujoco.mj_name2id(
                    m, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{j}"
                )
            for j in self.FINGER_JOINTS:
                self.joint_ids[f"{prefix}{j}"] = mujoco.mj_name2id(
                    m, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{j}"
                )
        self.body_ids = {
            name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("table", "left_hand", "right_hand")
        }
        for obj in self.config.objects:
            self.body_ids[obj] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, obj)
        self.object_joint_ids = {
            obj: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{obj}_free")
            for obj in self.config.objects
        }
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

    # --------------------------------------------------------------- reset
    def reset(self) -> Observation:
        mujoco.mj_resetData(self.model, self.data)
        for prefix in ("left_", "right_"):
            for i, value in enumerate(self.config.home_pose, start=1):
                jid = self.joint_ids[f"{prefix}joint{i}"]
                self.data.qpos[self.model.jnt_qposadr[jid]] = value
            for j in self.FINGER_JOINTS:
                jid = self.joint_ids[f"{prefix}{j}"]
                self.data.qpos[self.model.jnt_qposadr[jid]] = self.config.finger_open
        for obj in self.config.objects.values():
            self.set_object_pose(obj.name, np.asarray(obj.pose), np.asarray(obj.quat))
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[:] = self.gravity_compensation()
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    # -------------------------------------------------------------- objects
    def set_object_pose(self, name: str, position: np.ndarray, quaternion: np.ndarray) -> None:
        jid = self.object_joint_ids[name]
        adr = self.model.jnt_qposadr[jid]
        self.data.qpos[adr : adr + 3] = np.asarray(position, dtype=float)
        self.data.qpos[adr + 3 : adr + 7] = np.asarray(quaternion, dtype=float)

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

    def gripper_width(self, arm: str) -> float:
        if arm not in ("left", "right"):
            raise ValueError(arm)
        width = 0.0
        for j in self.FINGER_JOINTS:
            jid = self.joint_ids[f"{arm}_{j}"]
            width += float(self.data.qpos[self.model.jnt_qposadr[jid]])
        return width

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
        # Run mj_kinematics on a persistent scratch MjData so geom_xpos/xmat match
        # the latest integrated qpos after mj_step2 without clobbering contact forces.
        # Also disable MuJoCo 3.4 NATIVECCD around mj_geomDistance due to a mirror-mesh bug
        # that can return 0.0 on disjoint Panda hand_c meshes (~88 mm apart).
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
        ctrl = np.zeros(self.nu)
        tau = self.data.qfrc_bias - self.data.qfrc_passive
        for prefix in ("left_", "right_"):
            for i in range(1, 8):
                jid = self.joint_ids[f"{prefix}joint{i}"]
                dof = self.model.jnt_dofadr[jid]
                ctrl[self.actuator_ids[f"{prefix}actuator{i}"]] = tau[dof]
            # keep the gripper at its current command (open by default)
            ctrl[self.actuator_ids[f"{prefix}actuator8"]] = 255.0
        return ctrl

    def step_physics(self, ctrl: np.ndarray | None = None) -> None:
        if ctrl is None:
            ctrl = self.gravity_compensation()
        ctrl = np.asarray(ctrl, dtype=float)
        if ctrl.shape != (self.nu,):
            raise ValueError(f"ctrl shape {ctrl.shape} != ({self.nu},)")
        self.data.ctrl[:] = ctrl
        mujoco.mj_step(self.model, self.data)

    def step_two_phase(self, control_fn: Any) -> np.ndarray:
        """Execute ``mj_step1 -> control_fn(model, data) -> mj_step2``."""
        mujoco.mj_step1(self.model, self.data)
        ctrl = np.asarray(control_fn(self.model, self.data), dtype=float)
        if ctrl.shape != (self.nu,):
            raise ValueError(f"ctrl shape {ctrl.shape} != ({self.nu},)")
        self.data.ctrl[:] = ctrl
        mujoco.mj_step2(self.model, self.data)
        return ctrl

    def step(self, ctrl: np.ndarray | None = None) -> Observation:
        self.step_physics(ctrl)
        return self.observe()

    # -------------------------------------------------------------- snapshot
    def state_hash(self) -> str:
        return compute_state_hash(self.model, self.data, xml_hash=self.xml_hash)

    def snapshot(self) -> StateSnapshot:
        return make_snapshot(self.model, self.data, xml_hash=self.xml_hash)

    def restore(self, snap: StateSnapshot) -> None:
        restore_snapshot(self.model, self.data, snap, xml_hash=self.xml_hash)

    # ---------------------------------------------------------------- observe
    def observe(self) -> Observation:
        return Observation(
            time=float(self.data.time),
            qpos=self.data.qpos.copy(),
            qvel=self.data.qvel.copy(),
            objects={name: self.object_pose(name) for name in self.config.objects},
            ee={arm: self.ee_pose(arm) for arm in ("left", "right")},
            gripper_width={arm: self.gripper_width(arm) for arm in ("left", "right")},
            contacts=self.contacts(),
            ncon=int(self.data.ncon),
            arm_arm_min_distance_m=self.arm_arm_min_distance(),
        )
