"""Backend protocols for the robot harness seam.

The agent/tool layer depends on these structural interfaces instead of
``DualPandaEnv``.  MuJoCo stays behind ``harness.mujoco``; a real-robot
adapter can implement the same protocols later without changing the agent
loop, DSL compiler, registry, or L0–L3 gate.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from ..environment.geometry import ContactInfo, Pose
from ..execution.results import PrimitiveResult


@runtime_checkable
class RobotObservation(Protocol):
    """Observation/state surface consumed by ``WorldModel`` and ``AgentTools``."""

    @property
    def config(self) -> Any: ...

    def reset(self) -> Any: ...

    def observe(self) -> Any: ...

    def object_pose(self, name: str) -> Pose: ...

    def ee_pose(self, arm: str) -> Pose: ...

    def object_velocity(self, name: str) -> np.ndarray: ...

    def gripper_width(self, arm: str) -> float: ...

    def contacts(self) -> list[ContactInfo]: ...

    def set_object_pose(
        self, name: str, position: np.ndarray, quaternion: np.ndarray
    ) -> None: ...

    def arm_arm_min_distance(self, distmax: float = 0.20) -> float: ...

    def state_hash(self) -> str: ...

    def state_id(self) -> str: ...

    def snapshot(self) -> Any: ...

    def restore(self, snap: Any) -> None: ...


@runtime_checkable
class PrimitiveExecutor(Protocol):
    """Exactly the primitive surface ``SkillExecutor`` invokes."""

    def sync_hold_from_env(self) -> None: ...

    def move_joint(self, arm: str, q: np.ndarray, **kw: Any) -> PrimitiveResult: ...

    def move_to_pose(self, arm: str, pose: Pose, **kw: Any) -> PrimitiveResult: ...

    def move_relative(
        self, arm: str, offset: np.ndarray, **kw: Any
    ) -> PrimitiveResult: ...

    def grasp(self, arm: str, obj: str, **kw: Any) -> PrimitiveResult: ...

    def release(self, arms: tuple[str, ...], **kw: Any) -> PrimitiveResult: ...

    def cohold(
        self, obj: str, left: Pose, right: Pose, **kw: Any
    ) -> PrimitiveResult: ...

    def bimanual_move(
        self, obj: str, left: Pose, right: Pose, **kw: Any
    ) -> PrimitiveResult: ...

    def maintain_relative_pose(
        self, rel: Pose, **kw: Any
    ) -> PrimitiveResult: ...

    def handover(
        self, obj: str, giver: str, receiver: str, target: Pose, **kw: Any
    ) -> PrimitiveResult: ...

    def establish_contact(
        self, arm: str, direction: np.ndarray, **kw: Any
    ) -> PrimitiveResult: ...

    def compliant_move(
        self,
        arm: str,
        position: np.ndarray,
        quaternion: np.ndarray,
        **kw: Any,
    ) -> PrimitiveResult: ...

    def apply_wrench(
        self, arms: tuple[str, ...], mode: str, wrench: np.ndarray, **kw: Any
    ) -> PrimitiveResult: ...

    def maintain_constraint(
        self, constraint: str, **kw: Any
    ) -> PrimitiveResult: ...

    def wait(self, arms: tuple[str, ...], **kw: Any) -> PrimitiveResult: ...

    def observe(
        self, arms: tuple[str, ...] = ("left", "right"), **kw: Any
    ) -> PrimitiveResult: ...


@runtime_checkable
class RobotHarness(Protocol):
    """A robot backend bundle: observation + primitive executor factory."""

    @property
    def observation(self) -> RobotObservation: ...

    @property
    def config(self) -> Any: ...

    @property
    def vision(self) -> Any | None: ...

    def make_executor(
        self,
        wm: Any,
        monitor: Any,
        *,
        step_callback: Any = None,
    ) -> PrimitiveExecutor: ...

    def close(self) -> None: ...


class ValidationTwinFactory(Protocol):
    """Creates isolated simulation twins used by L2/L2.5/L3."""

    def __call__(self) -> RobotHarness: ...


MonitorFactory = Callable[[Any], Any]
