"""Contract tests for the ROSClaw southbound adapter (no live daemon)."""

from __future__ import annotations

import numpy as np

from embodied_agent.environment.geometry import Pose
from embodied_agent.harness.protocols import PrimitiveExecutor, RobotHarness
from embodied_agent.harness.rosclaw import (
    GuardedAction,
    RosClawHarness,
    RosClawPrimitiveExecutor,
)


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class FakeClient:
    def __init__(self, responses: list[dict]) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []
        self.cancelled: list[str] = []
        self.estops: list[str] = []

    def request_guarded_action(self, action: dict) -> dict:
        self.requests.append(action)
        return self.responses.pop(0)

    def get_approval_status(self, request_id: str) -> dict:
        return self.responses.pop(0)

    def cancel_approval(self, request_id: str) -> dict:
        self.cancelled.append(request_id)
        return {"ok": True}

    def emergency_stop(self, reason: str) -> dict:
        self.estops.append(reason)
        return {"ok": True}

    def get_execution_receipt(self, request_id: str) -> dict:
        return {"request_id": request_id}


def _encoder(action: GuardedAction) -> dict:
    return {
        "primitive": action.primitive,
        "arms": list(action.arms),
        "arguments": action.arguments,
    }


def test_guarded_action_success() -> None:
    client = FakeClient(
        [
            {"request_id": "r1", "status": "pending"},
            {"request_id": "r1", "status": "approved"},
        ]
    )
    executor = RosClawPrimitiveExecutor(
        client, _encoder, poll_interval_s=0.0, timeout_s=10.0
    )
    pose = Pose(np.array([0.1, 0.2, 0.3]), np.array([1.0, 0.0, 0.0, 0.0]))

    result = executor.move_to_pose("left", pose)

    assert result.status == "success"
    assert client.requests[0]["primitive"] == "MoveToPose"
    assert client.requests[0]["arms"] == ["left"]
    assert client.requests[0]["arguments"]["position"] == [0.1, 0.2, 0.3]


def test_guarded_action_denied_is_guard_triggered() -> None:
    client = FakeClient([{"request_id": "r2", "status": "denied"}])
    executor = RosClawPrimitiveExecutor(client, _encoder)
    result = executor.release(("left", "right"))
    assert result.status == "guard_triggered"
    assert "blocked" in result.message


def test_guarded_action_timeout_cancels() -> None:
    clock = FakeClock()
    client = FakeClient(
        [
            {"request_id": "r3", "status": "pending"},
            {"request_id": "r3", "status": "pending"},
        ]
    )

    def sleep(seconds: float) -> None:
        clock.t += seconds

    executor = RosClawPrimitiveExecutor(
        client,
        _encoder,
        poll_interval_s=1.0,
        timeout_s=0.5,
        clock=clock,
        sleep=sleep,
    )
    result = executor.wait(("left", "right"))
    assert result.status == "timeout"
    assert client.cancelled == ["r3"]


def test_harness_satisfies_protocols_and_emergency_stop(fresh_env) -> None:
    client = FakeClient([])
    harness = RosClawHarness(fresh_env, client, _encoder)

    assert isinstance(harness, RobotHarness)
    assert isinstance(
        harness.make_executor(None, None), PrimitiveExecutor
    )
    assert harness.emergency_stop("test")["ok"] is True
    assert client.estops == ["test"]
