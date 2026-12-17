"""Bounded LLM tool loop for M6 skill-gap diagnosis and synthesis."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from pathlib import Path
from typing import Any

from .llm import LLMResponse
from .prompts import TASK_MESSAGE, build_system_prompt
from .tools import AgentTools, _jsonable, tool_schemas


@dataclass
class LoopResult:
    outcome: str  # success | failure | budget_exhausted | llm_error
    messages: list[dict[str, Any]] = field(default_factory=list)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    llm_calls: int = 0
    tool_calls: int = 0
    revisions: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_cny: float = 0.0
    request_ids: list[str] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""
    wall_time_s: float = 0.0
    error: str = ""
    final_text: str = ""
    state_hash_start: str = ""
    state_hash_end: str = ""
    domain_version_start: str = ""
    domain_version_end: str = ""
    last_plan: list[dict[str, Any]] = field(default_factory=list)
    last_execution: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(self.__dict__)


class AgentLoop:
    def __init__(
        self,
        tools: AgentTools,
        llm: Any,
        *,
        max_steps: int = 30,
        max_revisions: int = 5,
        seed: int = 0,
        log_path: str | Path | None = None,
        run_id: str | None = None,
    ):
        self.tools = tools
        self.llm = llm
        self.max_steps = int(max_steps)
        self.max_revisions = int(max_revisions)
        self.seed = int(seed)
        self.run_id = run_id or time.strftime("run_%Y%m%d_%H%M%S")
        self.log_path = Path(log_path) if log_path is not None else None
        self._log_file = None

    def _log(self, event: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        if self._log_file is None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.log_path.open("a", encoding="utf-8")
        payload = {"run_id": self.run_id, "ts": time.time(), **_jsonable(event)}
        self._log_file.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._log_file.flush()

    def close(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def _usage_cost(self, usage: dict[str, int]) -> float:
        try:
            return float(self.llm.cost_cny(usage))
        except Exception:
            return 0.0

    def run(
        self,
        task_message: str = TASK_MESSAGE,
        *,
        system_prompt: str | None = None,
    ) -> LoopResult:
        t0 = time.time()
        result = LoopResult(
            outcome="failure",
            started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            state_hash_start=self.tools.env.state_hash(),
            domain_version_start=self.tools.registry.domain_version,
        )
        system_text = system_prompt or build_system_prompt()
        if getattr(self.tools, "include_vision", False):
            system_text += (
                "\n\nVISION (opt-in)\n"
                "observe_scene renders an offscreen RGB image and returns its path plus "
                "camera intrinsics/extrinsics. project_point projects a world (x,y,z) "
                "to a pixel, or back-projects a pixel to a metric world point by "
                "raycast (or explicit depth_m). Vision is observation only: skill "
                "admission still goes through DSL v2 + L0–L3, and execution through TAMP.\n"
            )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": task_message},
        ]
        result.messages = messages
        schemas = tool_schemas(include_vision=bool(getattr(self.tools, "include_vision", False)))
        self._log({"event": "start", "task": task_message, "tools": [s["function"]["name"] for s in schemas]})

        final_text = ""
        for step in range(self.max_steps):
            try:
                resp: LLMResponse = self.llm.chat(messages, schemas, seed=self.seed)
            except Exception as exc:
                result.outcome = "llm_error"
                result.error = f"{type(exc).__name__}: {exc}"
                break

            result.llm_calls += 1
            if resp.request_id:
                result.request_ids.append(resp.request_id)
            usage = dict(resp.usage or {})
            result.prompt_tokens += int(usage.get("prompt_tokens", 0))
            result.completion_tokens += int(usage.get("completion_tokens", 0))
            result.cost_cny += self._usage_cost(usage)
            self._log(
                {
                    "event": "llm_response",
                    "step": step,
                    "content": resp.content,
                    "tool_calls": resp.tool_calls,
                    "usage": usage,
                    "request_id": resp.request_id,
                    "model": resp.model,
                    "system_fingerprint": resp.system_fingerprint,
                    "finish_reason": resp.finish_reason,
                }
            )

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": resp.content or "",
            }
            if resp.tool_calls:
                assistant_msg["tool_calls"] = resp.tool_calls
            messages.append(assistant_msg)
            result.messages = messages

            if not resp.tool_calls:
                if not (resp.content or "").strip():
                    # A thinking/truncation edge: neither answer nor tool call.
                    # Nudge the model instead of silently ending the run.
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "You produced neither a tool call nor a final answer. "
                                "Continue the workflow: if the diagnosis is skill_gap, "
                                "call generate_skill now; otherwise call plan_task or "
                                "execute_plan. Do not stop before execute_plan."
                            ),
                        }
                    )
                    continue
                final_text = resp.content or ""
                break

            for call in resp.tool_calls:
                result.tool_calls += 1
                call_id = str(call.get("id") or f"call_{step}_{result.tool_calls}")
                fn = call.get("function") or {}
                name = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                parsed_args: dict[str, Any] | None = None
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    if not isinstance(parsed_args, dict):
                        raise ValueError("arguments must be a JSON object")
                except Exception as exc:
                    tool_result = {"ok": False, "error": f"invalid tool arguments: {exc}"}
                else:
                    if name == "generate_skill":
                        result.revisions += 1
                        if result.revisions > self.max_revisions:
                            tool_result = {
                                "ok": False,
                                "error": f"candidate revision budget exhausted ({self.max_revisions})",
                            }
                            self._log(
                                {
                                    "event": "tool_call",
                                    "step": step,
                                    "name": name,
                                    "args_keys": list(parsed_args),
                                    "result_ok": False,
                                }
                            )
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call_id,
                                    "content": json.dumps(tool_result, ensure_ascii=False),
                                }
                            )
                            continue
                    tool_result = self.tools.dispatch(name, parsed_args)
                self._log(
                    {
                        "event": "tool_call",
                        "step": step,
                        "name": name,
                        "arguments": parsed_args if parsed_args is not None else raw_args,
                        "result_ok": tool_result.get("ok", False),
                    }
                )
                result.tool_events.append(
                    {"step": step, "name": name, "ok": bool(tool_result.get("ok", False))}
                )
                if name == "generate_skill" and tool_result.get("ok"):
                    self._log({"event": "candidate", "candidate": tool_result.get("candidate")})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )
                result.messages = messages

            # The agent may have finished the task; a final no-tool answer ends it.
        result.final_text = final_text
        result.finished_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        result.wall_time_s = time.time() - t0
        result.state_hash_end = self.tools.env.state_hash()
        result.domain_version_end = self.tools.registry.domain_version
        result.last_plan = [
            {"name": s.name, "arms": list(s.arms), "roles": dict(s.roles)}
            for s in self.tools.last_plan
        ]
        if self.tools.last_execution is not None:
            ex = self.tools.last_execution
            result.last_execution = {
                "success": bool(ex.success),
                "steps_executed": int(ex.steps_executed),
                "replan_required": bool(ex.replan_required),
                "failure": _jsonable(ex.failure.to_dict()) if ex.failure else None,
            }
        # Outcome: an executed plan that succeeded is a success; otherwise the
        # loop reports failure/budget/llm_error.  A textual answer alone is not
        # a task success.
        if result.outcome == "llm_error":
            pass
        elif result.last_execution is not None and result.last_execution.get("success"):
            result.outcome = "success"
        elif result.llm_calls >= self.max_steps:
            result.outcome = "budget_exhausted"
        else:
            result.outcome = "failure"
        self._log({"event": "finish", "result": result.to_dict()})
        self.close()
        return result
