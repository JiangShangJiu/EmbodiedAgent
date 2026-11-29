"""Configuration dataclasses shared by the environment, world model and validators."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class GlobalLimits:
    joint_margin_rad: float
    max_ee_speed_free_m_s: float
    max_ee_speed_contact_m_s: float
    max_contact_force_n: float
    object_contact_force_limits_n: dict[str, float]
    arm_arm_distance: dict[str, float]
    workspace: dict[str, float]
    gripper: dict[str, Any]
    forbidden_contacts: tuple[tuple[str, str], ...]
    control: dict[str, Any]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GlobalLimits":
        with open(path, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        return cls(
            joint_margin_rad=float(d["joint_margin_rad"]),
            max_ee_speed_free_m_s=float(d["max_ee_speed_free_m_s"]),
            max_ee_speed_contact_m_s=float(d["max_ee_speed_contact_m_s"]),
            max_contact_force_n=float(d["max_contact_force_n"]),
            object_contact_force_limits_n={
                k: float(v) for k, v in d.get("object_contact_force_limits_n", {}).items()
            },
            arm_arm_distance={k: float(v) for k, v in d.get("arm_arm_distance", {}).items()},
            workspace={k: float(v) for k, v in d.get("workspace", {}).items()},
            gripper=dict(d.get("gripper", {})),
            forbidden_contacts=tuple(tuple(x) for x in d.get("forbidden_contacts", [])),
            control=dict(d.get("control", {})),
        )

    def effective_opening_m(self) -> float:
        return float(self.gripper.get("max_opening_m", 0.08)) - float(
            self.gripper.get("grasp_margin_m", 0.01)
        )

    def min_finger_table_clearance_m(self) -> float:
        return float(self.gripper.get("min_finger_table_clearance_m", 0.005))

    def sim_max_finger_force_n(self) -> float:
        return float(self.gripper.get("sim_max_finger_force_n", 2.0))


@dataclass(frozen=True)
class SceneRegion:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SceneRegion":
        return cls(**{k: float(v) for k, v in d.items()})

    def contains(self, xyz: Any) -> bool:
        return (
            self.x_min <= float(xyz[0]) <= self.x_max
            and self.y_min <= float(xyz[1]) <= self.y_max
            and self.z_min <= float(xyz[2]) <= self.z_max
        )


@dataclass(frozen=True)
class SceneConfig:
    scene_id: str
    tray_object: str
    target_region: SceneRegion
    success: dict[str, Any] = field(default_factory=dict)
    distribution: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SceneConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        return cls(
            scene_id=str(d["scene_id"]),
            tray_object=str(d["tray_object"]),
            target_region=SceneRegion.from_dict(d["target_region"]),
            success=dict(d.get("success", {})),
            distribution=dict(d.get("distribution", {})),
        )


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
