"""Safety status value types (backend-neutral).

Kept separate from ``safety.monitor`` so execution results and harness
protocols can describe safety outcomes without importing MuJoCo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable


class SafetyState(str, Enum):
    RUN = "RUN"
    SLOW = "SLOW"
    COORD_STOP = "COORD_STOP"
    HOLD = "HOLD"
    SAFE_STOP = "SAFE_STOP"
    FAULT = "FAULT"


@dataclass(frozen=True)
class Violation:
    code: str
    message: str
    value: float | None = None
    arm: str | None = None
    severity: str = "critical"  # warning | critical


@dataclass
class SafetyStatus:
    ok: bool
    violations: list[Violation] = field(default_factory=list)
    state: SafetyState = SafetyState.RUN
    stop_scope: str = "none"       # none | arm | cell
    stop_category: int = 0         # 0 | 1 | 2
    max_force_n: float = 0.0
    arm_arm_distance_m: float = 0.20

    def raise_if_bad(self) -> None:
        if not self.ok:
            raise SafetyViolation(self.violations)


class SafetyViolation(RuntimeError):
    def __init__(self, violations: Iterable[Violation]):
        self.violations = list(violations)
        super().__init__("; ".join(v.message for v in self.violations))
