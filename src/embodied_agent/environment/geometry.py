"""Backend-neutral geometry and scene types.

These types deliberately do not import MuJoCo.  They are re-exported from
``environment.dual_panda`` so existing imports keep working while harness and
protocol modules can depend on the geometry without pulling in the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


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


@dataclass(frozen=True)
class ContactInfo:
    geom1: str
    geom2: str
    body1: str
    body2: str
    dist: float
    force: np.ndarray  # 6D contact-frame force
