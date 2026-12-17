"""Execution receipts and the runtime harness supervisor.

This is the Phase 4 "execution governance" layer borrowed from ROSClaw's
permit/receipt model, implemented in-repo rather than adopted as a runtime:

* every ``execute_plan`` call produces a versioned ``ExecutionReceipt``;
* the supervisor watches wall-clock deadline and control-loop liveness from
  the primitives' existing ``step_callback`` hook;
* a stop request is fail-closed: the caller must coordinated-stop first, then
  record a ``BLOCK`` receipt.

Honesty about cadence: ``PrimitiveRunner`` calls ``step_callback`` every
15–20 simulation steps (about 25–33 Hz at dt=0.002), not at 500 Hz.  This is a
liveness/deadline guard, not a certified hardware watchdog.  A loop that hangs
between callbacks cannot be interrupted from inside that loop; a real-robot
backend needs an independent process/thread and a hardware e-stop.

Clock domain: the supervisor uses ``time.monotonic`` (wall clock).  In MuJoCo
this bounds compute time, because the simulator may run faster than real time;
on hardware the same clock bounds physical execution.  Never mix
``env.data.time`` with this clock.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable
import uuid

from ..safety.status import SafetyState

DECISION_ALLOW = "ALLOW"
DECISION_MODIFY = "MODIFY"
DECISION_BLOCK = "BLOCK"
DECISION_REQUIRE_HUMAN_CONFIRMATION = "REQUIRE_HUMAN_CONFIRMATION"

RECEIPT_SCHEMA_VERSION = "1.0"


class HarnessStop(RuntimeError):
    """Fail-closed stop request raised from the control-loop callback."""

    def __init__(self, reason: str, decision: str = DECISION_BLOCK):
        self.reason = reason
        self.decision = decision
        super().__init__(reason)


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


def plan_digest(plan: list[Any]) -> str:
    payload = []
    for step in plan:
        if is_dataclass(step):
            payload.append(asdict(step))
        else:
            payload.append(str(step))
    encoded = json.dumps(_jsonable(payload), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExecutionReceipt:
    schema_version: str
    receipt_id: str
    run_id: str
    plan_digest: str
    state_id_before: str
    state_id_after: str
    decision: str
    safety_status: str
    safety_stop_count: int
    steps: tuple[dict[str, Any], ...]
    artifacts: dict[str, str]
    started_at: str
    finished_at: str
    wall_time_s: float
    deadline_s: float | None
    stop_reason: str
    callbacks: int = 0
    last_primitive: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


class HarnessSupervisor:
    """Wall-clock deadline + control-loop liveness guard for one execution."""

    def __init__(
        self,
        monitor: Any,
        *,
        deadline_s: float | None = 120.0,
        max_callback_gap_s: float | None = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.monitor = monitor
        self.deadline_s = deadline_s
        self.max_callback_gap_s = max_callback_gap_s
        self._clock = clock
        self._started_mono: float | None = None
        self._last_callback: float | None = None
        self._started_at = ""
        self._run_id = ""
        self._plan_digest = ""
        self._state_before = ""
        self._stop_reason = ""
        self._callbacks = 0
        self._last_info: dict[str, Any] = {}

    @property
    def callback_count(self) -> int:
        return self._callbacks

    @property
    def last_primitive(self) -> str:
        return str(self._last_info.get("primitive", ""))

    @property
    def stop_reason(self) -> str:
        return self._stop_reason

    def begin(
        self,
        plan: list[Any],
        *,
        run_id: str,
        state_id_before: str,
    ) -> None:
        now = self._clock()
        self._started_mono = now
        self._last_callback = now
        self._started_at = _now_iso()
        self._run_id = run_id
        self._plan_digest = plan_digest(plan)
        self._state_before = state_id_before
        self._stop_reason = ""
        self._callbacks = 0
        self._last_info = {}

    def step(self, env: Any, info: dict[str, Any] | None = None) -> None:
        """Control-loop callback: raise ``HarnessStop`` to fail closed."""
        if self._started_mono is None:
            raise RuntimeError("HarnessSupervisor.begin() must be called first")
        now = self._clock()
        self._callbacks += 1
        self._last_info = dict(info or {})

        elapsed = now - self._started_mono
        if self.deadline_s is not None and elapsed > self.deadline_s:
            self._fail(f"deadline_exceeded: {elapsed:.3f}s > {self.deadline_s:.3f}s")

        # The first callback may arrive after legitimate one-off planning
        # (e.g. RRT) before a primitive's control loop starts.  Only judge
        # gaps between consecutive control-loop callbacks.
        gap = now - self._last_callback if self._last_callback is not None else 0.0
        if (
            self._callbacks > 1
            and self.max_callback_gap_s is not None
            and gap > self.max_callback_gap_s
        ):
            self._fail(f"callback_gap_exceeded: {gap:.3f}s > {self.max_callback_gap_s:.3f}s")

        self._last_callback = now

        state = getattr(self.monitor, "state", SafetyState.RUN)
        if state in (SafetyState.SAFE_STOP, SafetyState.FAULT):
            self._fail(f"safety_state={state.value}")

    def _fail(self, reason: str) -> None:
        self._stop_reason = reason
        raise HarnessStop(reason)

    def finish(
        self,
        result: Any,
        *,
        state_id_after: str,
        artifacts: dict[str, str] | None = None,
    ) -> ExecutionReceipt:
        if self._started_mono is None:
            raise RuntimeError("HarnessSupervisor.begin() must be called first")

        failure = getattr(result, "failure", None)
        failure_type = str(getattr(failure, "type", "")) if failure is not None else ""
        if self._stop_reason:
            decision = DECISION_BLOCK
        elif bool(getattr(result, "success", False)):
            decision = DECISION_ALLOW
        elif failure_type == "safety_stop":
            decision = DECISION_BLOCK
        elif bool(getattr(result, "replan_required", False)):
            decision = DECISION_MODIFY
        else:
            decision = DECISION_REQUIRE_HUMAN_CONFIRMATION

        now = self._clock()
        state = getattr(self.monitor, "state", SafetyState.RUN)
        receipt = ExecutionReceipt(
            schema_version=RECEIPT_SCHEMA_VERSION,
            receipt_id=uuid.uuid4().hex[:16],
            run_id=self._run_id,
            plan_digest=self._plan_digest,
            state_id_before=self._state_before,
            state_id_after=str(state_id_after),
            decision=decision,
            safety_status=getattr(state, "value", str(state)),
            safety_stop_count=int(getattr(self.monitor, "safety_stop_count", 0)),
            steps=tuple(_jsonable(list(getattr(result, "per_step", []) or []))),
            artifacts=dict(artifacts or {}),
            started_at=self._started_at,
            finished_at=_now_iso(),
            wall_time_s=max(0.0, now - self._started_mono),
            deadline_s=self.deadline_s,
            stop_reason=self._stop_reason
            or str(getattr(failure, "domain_note", "") or ""),
            callbacks=self._callbacks,
            last_primitive=self.last_primitive,
        )
        return receipt


def write_receipt(receipt: ExecutionReceipt, directory: str | Path) -> Path:
    """Append one receipt to ``<directory>/receipts.jsonl``."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    ledger = path / "receipts.jsonl"
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(receipt.to_dict(), ensure_ascii=False) + "\n")
        handle.flush()
    return ledger
