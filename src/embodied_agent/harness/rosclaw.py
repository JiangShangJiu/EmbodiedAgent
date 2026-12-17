"""Contract-level ROSClaw southbound adapter (Phase 5).

This module deliberately does **not** vendor ROSClaw, import ``rosclaw``, or
claim live hardware verification.  The verified ROSClaw surface at HEAD is a
42-tool MCP server; physical execution goes through
``request_guarded_action`` plus ``get_approval_status`` / ``cancel_approval``
(README/docs' 22-tool prose is stale).  The action body schema and the
dual-Panda body pack are deployment-specific, so callers must supply an
``ActionEncoder`` written against a pinned ROSClaw commit.

Safety boundary: the external guard is authoritative.  This adapter must not
be used to bypass L0-L3 admission or the local SafetyMonitor; it is a
southbound executor for already-admitted skills.

Known blockers for live use (verified 2026-12-06): ROSClaw is alpha, its REAL
gate is closed, it has no dual-Panda body, and it pins
``mujoco>=3.13,<3.14`` while this repo pins 3.4.  Use a separate process/venv.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from ..environment.geometry import Pose
from ..execution.results import PrimitiveResult
from .protocols import PrimitiveExecutor, RobotHarness, RobotObservation


@dataclass(frozen=True)
class GuardedAction:
    primitive: str
    arms: tuple[str, ...]
    arguments: dict[str, Any]


ActionEncoder = Callable[[GuardedAction], dict[str, Any]]


@runtime_checkable
class GuardedActionClient(Protocol):
    """Minimal verified ROSClaw tool surface (not the stale 22-tool list)."""

    def request_guarded_action(self, action: dict[str, Any]) -> dict[str, Any]: ...

    def get_approval_status(self, request_id: str) -> dict[str, Any]: ...

    def cancel_approval(self, request_id: str) -> dict[str, Any]: ...

    def emergency_stop(self, reason: str) -> dict[str, Any]: ...

    def get_execution_receipt(self, request_id: str) -> dict[str, Any]: ...


class RosClawPrimitiveExecutor:
    """Maps local primitive calls to guarded ROSClaw actions.

    The adapter is intentionally conservative: every primitive becomes one
    ``request_guarded_action``; denial becomes ``guard_triggered``; approval
    timeout cancels the request and returns ``timeout``.
    """

    SUCCESS_STATES = frozenset(
        {"allow", "approved", "allowed", "executed", "success", "completed", "done"}
    )
    BLOCKED_STATES = frozenset(
        {
            "deny",
            "denied",
            "blocked",
            "rejected",
            "cancelled",
            "canceled",
            "failed",
            "error",
            "require_human_confirmation",
        }
    )
    PENDING_STATES = frozenset({"pending", "queued", "approval_required", "waiting"})

    def __init__(
        self,
        client: GuardedActionClient,
        encoder: ActionEncoder,
        *,
        poll_interval_s: float = 0.05,
        timeout_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.client = client
        self.encoder = encoder
        self.poll_interval_s = float(poll_interval_s)
        self.timeout_s = float(timeout_s)
        self._clock = clock
        self._sleep = sleep

    def _execute(
        self,
        primitive: str,
        arms: tuple[str, ...],
        arguments: dict[str, Any],
    ) -> PrimitiveResult:
        action = self.encoder(GuardedAction(primitive, tuple(arms), dict(arguments)))
        response = dict(self.client.request_guarded_action(action) or {})
        request_id = str(response.get("request_id") or response.get("id") or "")
        if not request_id:
            return PrimitiveResult(
                status="guard_triggered",
                primitive=primitive,
                arms=tuple(arms),
                message="rosclaw: request_guarded_action returned no request_id",
            )

        deadline = self._clock() + self.timeout_s
        state = str(response.get("status") or response.get("decision") or "").lower()
        while True:
            if state in self.SUCCESS_STATES:
                return PrimitiveResult(
                    status="success",
                    primitive=primitive,
                    arms=tuple(arms),
                    message=f"rosclaw approved request {request_id}",
                )
            if state in self.BLOCKED_STATES:
                return PrimitiveResult(
                    status="guard_triggered",
                    primitive=primitive,
                    arms=tuple(arms),
                    message=f"rosclaw blocked request {request_id}: {state}",
                )
            if self._clock() >= deadline:
                self.client.cancel_approval(request_id)
                return PrimitiveResult(
                    status="timeout",
                    primitive=primitive,
                    arms=tuple(arms),
                    message=f"rosclaw approval timeout for request {request_id}",
                )
            self._sleep(self.poll_interval_s)
            try:
                status_payload = dict(
                    self.client.get_approval_status(request_id) or {}
                )
            except Exception as exc:  # keep the model/executor loop alive
                return PrimitiveResult(
                    status="guard_triggered",
                    primitive=primitive,
                    arms=tuple(arms),
                    message=f"rosclaw approval poll failed: {type(exc).__name__}: {exc}",
                )
            response = status_payload
            state = str(
                response.get("status") or response.get("decision") or ""
            ).lower()

    # ------------------------------------------------------ PrimitiveExecutor
    def sync_hold_from_env(self) -> None:
        """No local hold state exists; the external controller owns it."""

    def move_joint(self, arm: str, q: np.ndarray, **kw: Any) -> PrimitiveResult:
        return self._execute("MoveJoint", (arm,), {"q": list(q), **kw})

    def move_to_pose(self, arm: str, pose: Pose, **kw: Any) -> PrimitiveResult:
        return self._execute(
            "MoveToPose",
            (arm,),
            {"position": pose.position.tolist(), "quaternion": pose.quaternion.tolist(), **kw},
        )

    def move_relative(
        self, arm: str, offset: np.ndarray, **kw: Any
    ) -> PrimitiveResult:
        return self._execute("MoveRelative", (arm,), {"offset": list(offset), **kw})

    def grasp(self, arm: str, obj: str, **kw: Any) -> PrimitiveResult:
        return self._execute("Grasp", (arm,), {"object": obj, **kw})

    def release(self, arms: tuple[str, ...], **kw: Any) -> PrimitiveResult:
        return self._execute("Release", tuple(arms), dict(kw))

    def cohold(
        self, obj: str, left: Pose, right: Pose, **kw: Any
    ) -> PrimitiveResult:
        return self._execute(
            "Cohold",
            ("left", "right"),
            {
                "object": obj,
                "left": {
                    "position": left.position.tolist(),
                    "quaternion": left.quaternion.tolist(),
                },
                "right": {
                    "position": right.position.tolist(),
                    "quaternion": right.quaternion.tolist(),
                },
                **kw,
            },
        )

    def bimanual_move(
        self, obj: str, left: Pose, right: Pose, **kw: Any
    ) -> PrimitiveResult:
        return self._execute(
            "BimanualMove",
            ("left", "right"),
            {
                "object": obj,
                "left": {
                    "position": left.position.tolist(),
                    "quaternion": left.quaternion.tolist(),
                },
                "right": {
                    "position": right.position.tolist(),
                    "quaternion": right.quaternion.tolist(),
                },
                **kw,
            },
        )

    def maintain_relative_pose(
        self, rel: Pose, **kw: Any
    ) -> PrimitiveResult:
        return self._execute(
            "MaintainRelativePose",
            ("left", "right"),
            {
                "position": rel.position.tolist(),
                "quaternion": rel.quaternion.tolist(),
                **kw,
            },
        )

    def handover(
        self, obj: str, giver: str, receiver: str, target: Pose, **kw: Any
    ) -> PrimitiveResult:
        return self._execute(
            "Handover",
            (giver, receiver),
            {
                "object": obj,
                "giver": giver,
                "receiver": receiver,
                "target": {
                    "position": target.position.tolist(),
                    "quaternion": target.quaternion.tolist(),
                },
                **kw,
            },
        )

    def establish_contact(
        self, arm: str, direction: np.ndarray, **kw: Any
    ) -> PrimitiveResult:
        return self._execute(
            "EstablishContact", (arm,), {"direction": list(direction), **kw}
        )

    def compliant_move(
        self,
        arm: str,
        position: np.ndarray,
        quaternion: np.ndarray,
        **kw: Any,
    ) -> PrimitiveResult:
        return self._execute(
            "CompliantMove",
            (arm,),
            {
                "position": list(position),
                "quaternion": list(quaternion),
                **kw,
            },
        )

    def apply_wrench(
        self, arms: tuple[str, ...], mode: str, wrench: np.ndarray, **kw: Any
    ) -> PrimitiveResult:
        return self._execute(
            "ApplyWrench",
            tuple(arms),
            {"mode": mode, "wrench": list(wrench), **kw},
        )

    def maintain_constraint(
        self, constraint: str, **kw: Any
    ) -> PrimitiveResult:
        return self._execute(
            "MaintainConstraint", ("left", "right"), {"constraint": constraint, **kw}
        )

    def wait(self, arms: tuple[str, ...], **kw: Any) -> PrimitiveResult:
        return self._execute("Wait", tuple(arms), dict(kw))

    def observe(
        self, arms: tuple[str, ...] = ("left", "right"), **kw: Any
    ) -> PrimitiveResult:
        return self._execute("Observe", tuple(arms), dict(kw))


class RosClawHarness:
    """Southbound harness combining a local observation source with ROSClaw."""

    def __init__(
        self,
        observation: RobotObservation,
        client: GuardedActionClient,
        encoder: ActionEncoder,
        *,
        poll_interval_s: float = 0.05,
        timeout_s: float = 60.0,
    ):
        self._observation = observation
        self.client = client
        self.encoder = encoder
        self.poll_interval_s = poll_interval_s
        self.timeout_s = timeout_s

    @property
    def observation(self) -> RobotObservation:
        return self._observation

    @property
    def config(self) -> Any:
        return self._observation.config

    @property
    def vision(self) -> Any | None:
        return None

    def make_executor(
        self,
        wm: Any,
        monitor: Any,
        *,
        step_callback: Any = None,
    ) -> PrimitiveExecutor:
        # wm/monitor are intentionally unused here: the external guard owns
        # execution safety; admission still happens upstream via L0-L3.
        return RosClawPrimitiveExecutor(
            self.client,
            self.encoder,
            poll_interval_s=self.poll_interval_s,
            timeout_s=self.timeout_s,
        )

    def close(self) -> None:
        """Nothing to release; the ROSClaw daemon owns its own lifecycle."""

    def emergency_stop(self, reason: str) -> dict[str, Any]:
        return self.client.emergency_stop(reason)
