"""Phase 4 execution-receipt and supervisor tests."""

from __future__ import annotations

import json

import pytest

from embodied_agent.agent import tools as tools_module
from embodied_agent.agent.tools import AgentTools
from embodied_agent.execution.executor import ExecutionResult
from embodied_agent.harness.receipt import (
    DECISION_ALLOW,
    DECISION_BLOCK,
    DECISION_MODIFY,
    DECISION_REQUIRE_HUMAN_CONFIRMATION,
    HarnessStop,
    HarnessSupervisor,
    plan_digest,
    write_receipt,
)
from embodied_agent.planning.symbolic.domain import SymbolicPlanStep
from embodied_agent.planning.symbolic.reachability import FailureEvidence
from embodied_agent.safety.status import SafetyState
from embodied_agent.skills.registry import SkillRegistry


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class FakeMonitor:
    def __init__(self, state: SafetyState = SafetyState.RUN) -> None:
        self.state = state
        self.safety_stop_count = 0
        self.stop_calls = 0

    def execute_coordinated_stop(self, env) -> None:
        self.stop_calls += 1
        self.state = SafetyState.SAFE_STOP


class FakeHarness:
    def __init__(self, env) -> None:
        self._env = env

    @property
    def observation(self):
        return self._env

    @property
    def config(self):
        return self._env.config

    def make_executor(self, wm, monitor, *, step_callback=None):
        return object()

    def close(self) -> None:
        pass


def _supervisor(monitor: FakeMonitor, clock: FakeClock, **kwargs) -> HarnessSupervisor:
    supervisor = HarnessSupervisor(monitor, clock=clock, **kwargs)
    supervisor.begin([], run_id="run-test", state_id_before="state-0")
    return supervisor


def test_deadline_raises_and_blocks() -> None:
    clock = FakeClock()
    monitor = FakeMonitor()
    supervisor = _supervisor(monitor, clock, deadline_s=1.0, max_callback_gap_s=10.0)

    clock.t = 1.1
    with pytest.raises(HarnessStop) as exc:
        supervisor.step(None, {"primitive": "MoveToPose"})
    assert "deadline_exceeded" in exc.value.reason

    receipt = supervisor.finish(
        ExecutionResult(success=True, steps_executed=1),
        state_id_after="state-1",
    )
    assert receipt.decision == DECISION_BLOCK
    assert "deadline_exceeded" in receipt.stop_reason
    assert receipt.last_primitive == "MoveToPose"
    assert receipt.callbacks == 1


def test_callback_gap_raises() -> None:
    clock = FakeClock()
    monitor = FakeMonitor()
    supervisor = _supervisor(monitor, clock, deadline_s=10.0, max_callback_gap_s=0.5)

    # The first callback is exempt: it may follow one-off planning before the
    # control loop starts.
    clock.t = 0.6
    supervisor.step(None, {"primitive": "Cohold"})

    clock.t = 1.2
    with pytest.raises(HarnessStop) as exc:
        supervisor.step(None, {"primitive": "Cohold"})
    assert "callback_gap_exceeded" in exc.value.reason


def test_monitor_fault_raises() -> None:
    clock = FakeClock()
    monitor = FakeMonitor(state=SafetyState.FAULT)
    supervisor = _supervisor(monitor, clock)

    with pytest.raises(HarnessStop) as exc:
        supervisor.step(None, {"primitive": "BimanualMove"})
    assert "safety_state=FAULT" in exc.value.reason


def test_success_receipt_is_allow() -> None:
    clock = FakeClock()
    monitor = FakeMonitor()
    supervisor = _supervisor(monitor, clock)
    clock.t = 0.2
    supervisor.step(None, {"primitive": "Observe"})

    receipt = supervisor.finish(
        ExecutionResult(success=True, steps_executed=1, per_step=[{"action": "pick"}]),
        state_id_after="state-1",
    )
    assert receipt.decision == DECISION_ALLOW
    assert receipt.state_id_before == "state-0"
    assert receipt.state_id_after == "state-1"
    assert receipt.safety_status == "RUN"
    assert receipt.steps == ({"action": "pick"},)


def test_replan_failure_is_modify() -> None:
    clock = FakeClock()
    supervisor = _supervisor(FakeMonitor(), clock)
    result = ExecutionResult(
        success=False,
        steps_executed=1,
        replan_required=True,
        failure=FailureEvidence(source="executor", type="execution_failure"),
    )
    receipt = supervisor.finish(result, state_id_after="state-1")
    assert receipt.decision == DECISION_MODIFY


def test_safety_failure_is_block() -> None:
    clock = FakeClock()
    monitor = FakeMonitor(state=SafetyState.SAFE_STOP)
    supervisor = _supervisor(monitor, clock)
    result = ExecutionResult(
        success=False,
        steps_executed=0,
        failure=FailureEvidence(source="safety_monitor", type="safety_stop"),
    )
    receipt = supervisor.finish(result, state_id_after="state-1")
    assert receipt.decision == DECISION_BLOCK


def test_unclassified_failure_requires_human_confirmation() -> None:
    clock = FakeClock()
    supervisor = _supervisor(FakeMonitor(), clock)
    result = ExecutionResult(
        success=False,
        steps_executed=1,
        failure=FailureEvidence(source="executor", type="execution_failure"),
    )
    receipt = supervisor.finish(result, state_id_after="state-1")
    assert receipt.decision == DECISION_REQUIRE_HUMAN_CONFIRMATION


def test_receipt_ledger_appends_jsonl(tmp_path) -> None:
    clock = FakeClock()
    supervisor = _supervisor(FakeMonitor(), clock)
    receipt = supervisor.finish(
        ExecutionResult(success=True, steps_executed=1),
        state_id_after="state-1",
    )
    ledger = write_receipt(receipt, tmp_path / "audit")
    lines = ledger.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["schema_version"] == "1.0"
    assert payload["decision"] == DECISION_ALLOW
    assert payload["run_id"] == "run-test"


def test_plan_digest_is_stable() -> None:
    plan = [{"name": "pick", "args": ["tray"], "arms": ["left"], "roles": {}}]
    assert plan_digest(plan) == plan_digest(plan)
    assert plan_digest(plan) != plan_digest([{"name": "place"}])


def test_agent_tools_execute_plan_emits_receipt(
    tmp_path,
    fresh_env,
    limits,
    scene,
    wm,
    compiler,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeSkillExecutor:
        def __init__(self, runner, wm) -> None:
            self.runner = runner
            self.wm = wm

        def execute_plan(self, plan, **kwargs):
            return ExecutionResult(
                success=True,
                steps_executed=len(plan),
                per_step=[{"index": 0, "action": plan[0].name, "status": "success"}],
            )

    monkeypatch.setattr(tools_module, "SkillExecutor", FakeSkillExecutor)
    monitor = FakeMonitor()
    registry = SkillRegistry(tmp_path / "registry")
    tools = AgentTools(
        FakeHarness(fresh_env),
        wm,
        limits,
        scene,
        compiler,
        registry,
        monitor_factory=lambda _limits: monitor,
        receipt_dir=tmp_path / "audit",
        run_id="run-test",
    )
    tools.last_plan = [SymbolicPlanStep(name="pick", args=(), arms=("left",), roles={})]

    result = tools.execute_plan()

    assert result["ok"] is True
    assert result["decision"] == DECISION_ALLOW
    assert tools.last_receipt is not None
    assert tools.last_receipt.state_id_before == fresh_env.state_id()
    ledger = tmp_path / "audit" / "receipts.jsonl"
    assert ledger.exists()
    assert json.loads(ledger.read_text(encoding="utf-8"))["decision"] == DECISION_ALLOW


def test_agent_tools_execute_plan_blocks_on_supervisor_stop(
    tmp_path,
    fresh_env,
    limits,
    scene,
    wm,
    compiler,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RaisingSkillExecutor:
        def __init__(self, runner, wm) -> None:
            pass

        def execute_plan(self, plan, **kwargs):
            raise HarnessStop("deadline_exceeded: injected")

    monkeypatch.setattr(tools_module, "SkillExecutor", RaisingSkillExecutor)
    monitor = FakeMonitor()
    tools = AgentTools(
        FakeHarness(fresh_env),
        wm,
        limits,
        scene,
        compiler,
        SkillRegistry(tmp_path / "registry"),
        monitor_factory=lambda _limits: monitor,
        run_id="run-test",
    )
    tools.last_plan = [SymbolicPlanStep(name="pick", args=(), arms=("left",), roles={})]

    result = tools.execute_plan()

    assert result["ok"] is False
    assert result["decision"] == DECISION_BLOCK
    assert result["failure"]["source"] == "harness_supervisor"
    assert monitor.stop_calls == 1
    assert monitor.state == SafetyState.SAFE_STOP
