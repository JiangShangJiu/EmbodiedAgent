"""Primitive execution result types (backend-neutral)."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..environment.geometry import Pose
from ..safety.status import SafetyStatus


@dataclass
class PrimitiveResult:
    status: str  # success | guard_triggered | timeout | safety_stop
    primitive: str
    arms: tuple[str, ...]
    ee_poses: dict[str, Pose] = field(default_factory=dict)
    max_force_n: float = 0.0
    contacts: list[tuple[str, str]] = field(default_factory=list)
    rel_pose_error_m: float = 0.0
    rel_ori_error_deg: float = 0.0
    sync_error_ms: float = 0.0
    internal_force_n: float = 0.0
    load_share: dict[str, float] = field(default_factory=lambda: {"left": 0.5, "right": 0.5})
    slip_m: float = 0.0
    max_tilt_deg: float = 0.0
    safety_status: SafetyStatus | None = None
    message: str = ""
