"""MuJoCo implementation of the robot-harness protocols.

Phase 1 keeps the existing ``DualPandaEnv`` and ``PrimitiveRunner`` behaviour
bit-for-bit; this module only wraps them behind the protocol seam so the tool
layer no longer constructs them itself.
"""

from __future__ import annotations

from typing import Any

from ..config import GlobalLimits
from ..environment.dual_panda import DualPandaConfig, DualPandaEnv
from ..execution.primitives import PrimitiveRunner
from .protocols import PrimitiveExecutor, RobotObservation


class MujocoHarness:
    """Harness bundle for a fixed-base dual-Panda MuJoCo scene."""

    def __init__(
        self,
        env: DualPandaEnv,
        limits: GlobalLimits,
        *,
        step_callback: Any = None,
        vision: Any = None,
    ):
        self.env = env
        self.limits = limits
        self._step_callback = step_callback
        self._vision = vision

    @property
    def observation(self) -> RobotObservation:
        # DualPandaEnv structurally satisfies RobotObservation.
        return self.env  # type: ignore[return-value]

    @property
    def vision(self) -> Any | None:
        return self._vision

    @property
    def config(self) -> DualPandaConfig:
        return self.env.config

    def make_executor(
        self,
        wm: Any,
        monitor: Any,
        *,
        step_callback: Any = None,
    ) -> PrimitiveExecutor:
        callback = step_callback if step_callback is not None else self._step_callback
        return PrimitiveRunner(
            self.env, wm, self.limits, monitor, step_callback=callback
        )

    def close(self) -> None:
        if self._vision is not None and hasattr(self._vision, "close"):
            self._vision.close()


class MujocoHarnessFactory:
    """Builds fresh MuJoCo harnesses (e.g. isolated validation twins)."""

    def __init__(self, config: DualPandaConfig, limits: GlobalLimits):
        self.config = config
        self.limits = limits

    def __call__(self) -> MujocoHarness:
        return MujocoHarness(DualPandaEnv(self.config), self.limits)
