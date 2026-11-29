from __future__ import annotations

import json
from pathlib import Path

from embodied_agent.agent.llm import ScriptedLLM
from embodied_agent.agent.loop import AgentLoop


class _DummyEnv:
    def state_hash(self) -> str:
        return "dummy-state-hash"


class _DummyRegistry:
    domain_version = "d0001"


class _DummyExecution:
    success = True
    steps_executed = 1
    replan_required = False
    failure = None


class _DummyTools:
    def __init__(self) -> None:
        self.env = _DummyEnv()
        self.registry = _DummyRegistry()
        self.last_plan: list = []
        self.last_execution = None
        self.calls: list[tuple[str, dict]] = []

    def dispatch(self, name: str, arguments: dict | None = None) -> dict:
        args = dict(arguments or {})
        self.calls.append((name, args))
        if name == "execute_plan":
            self.last_execution = _DummyExecution()
            return {"ok": True, "success": True}
        return {"ok": True, "tool": name}


def test_loop_executes_tool_calls_and_reports_success(tmp_path: Path) -> None:
    tools = _DummyTools()
    llm = ScriptedLLM.from_tool_script(
        [("get_world_state", {}), ("execute_plan", {})]
    )
    log = tmp_path / "events.jsonl"
    loop = AgentLoop(tools, llm, max_steps=5, max_revisions=2, log_path=log)
    result = loop.run(task_message="test task", system_prompt="system")
    assert result.outcome == "success"
    assert result.llm_calls == 3
    assert result.tool_calls == 2
    assert [name for name, _ in tools.calls] == ["get_world_state", "execute_plan"]
    assert result.prompt_tokens == 3
    assert result.completion_tokens == 3
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert any(e["event"] == "llm_response" for e in lines)
    assert any(e["event"] == "tool_call" for e in lines)
    assert any(e["event"] == "finish" for e in lines)


def test_loop_enforces_candidate_revision_budget() -> None:
    tools = _DummyTools()
    llm = ScriptedLLM.from_tool_script(
        [
            ("generate_skill", {"yaml_text": "a"}),
            ("generate_skill", {"yaml_text": "b"}),
            ("generate_skill", {"yaml_text": "c"}),
        ]
    )
    loop = AgentLoop(tools, llm, max_steps=10, max_revisions=1)
    result = loop.run(task_message="test", system_prompt="system")
    assert result.revisions == 3
    assert result.outcome == "failure"
    contents = [str(m.get("content", "")) for m in result.messages if m.get("role") == "tool"]
    assert any("revision budget" in content for content in contents)
