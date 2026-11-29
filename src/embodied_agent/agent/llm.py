"""Minimal OpenAI-compatible client for DeepSeek plus a scripted fake client.

The real client never logs the API key.  It records the response id, model,
fingerprint and token usage for the M6 run logs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime as dt
import json
import os
import time
from typing import Any
import urllib.error
import urllib.request

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    request_id: str = ""
    model: str = ""
    system_fingerprint: str = ""
    finish_reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "tool_calls": self.tool_calls,
            "usage": self.usage,
            "request_id": self.request_id,
            "model": self.model,
            "system_fingerprint": self.system_fingerprint,
            "finish_reason": self.finish_reason,
        }


def tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


class DeepSeekClient:
    """OpenAI-compatible chat-completions client (default: deepseek-flash)."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = "deepseek-flash",
        base_url: str = "https://api.deepseek.com",
        temperature: float = 0.0,
        max_tokens: int = 16384,
        timeout_s: float = 180.0,
        usd_per_cny: float = 1.0 / 7.1,
        thinking: str = "disabled",
        reasoning_effort: str | None = None,
    ):
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set; export it or run through a login "
                "shell that loads it (the key is never logged)."
            )
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.usd_per_cny = float(usd_per_cny)
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort

    # ------------------------------------------------------------------ HTTP
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        seed: int | None = 0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": int(max_tokens or self.max_tokens),
            "stream": False,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if seed is not None:
            body["seed"] = int(seed)
        if self.thinking:
            body["thinking"] = {"type": str(self.thinking)}
        if self.reasoning_effort:
            body["reasoning_effort"] = str(self.reasoning_effort)

        last_err: Exception | None = None
        for attempt, delay in enumerate((0.0, 2.0, 5.0)):
            if delay:
                time.sleep(delay)
            req = urllib.request.Request(
                self.url,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return self._parse(data)
            except urllib.error.HTTPError as e:
                last_err = e
                detail = e.read().decode("utf-8", errors="replace")[:500]
                # Client errors (except rate limiting) are not retryable.
                if e.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"DeepSeek HTTP {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                last_err = e
        raise RuntimeError(f"DeepSeek request failed after retries: {last_err}")

    def _parse(self, data: dict[str, Any]) -> LLMResponse:
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"DeepSeek response has no choices: {str(data)[:500]}")
        msg = choices[0].get("message") or {}
        usage = data.get("usage") or {}
        return LLMResponse(
            content=str(msg.get("content") or ""),
            tool_calls=list(msg.get("tool_calls") or []),
            usage={k: int(v) for k, v in usage.items() if isinstance(v, (int, float))},
            request_id=str(data.get("id") or ""),
            model=str(data.get("model") or self.model),
            system_fingerprint=str(data.get("system_fingerprint") or ""),
            finish_reason=str(choices[0].get("finish_reason") or ""),
            raw=data,
        )

    # ------------------------------------------------------------------ cost
    def cost_cny(self, usage: dict[str, int], *, at: dt.datetime | None = None) -> float:
        """Estimate DeepSeek-flash cost in CNY using the public price table."""
        if at is None:
            tz = ZoneInfo("Asia/Shanghai") if ZoneInfo is not None else dt.timezone(dt.timedelta(hours=8))
            at = dt.datetime.now(tz)
        elif at.tzinfo is None:
            tz = ZoneInfo("Asia/Shanghai") if ZoneInfo is not None else dt.timezone(dt.timedelta(hours=8))
            at = at.replace(tzinfo=tz)
        local = at
        hour = local.hour + local.minute / 60.0
        peak = local.weekday() < 5 and ((9.0 <= hour < 12.0) or (14.0 <= hour < 18.0))
        hit_price = 0.04 if peak else 0.02
        miss_price = 2.0 if peak else 1.0
        out_price = 8.0 if peak else 4.0
        prompt = int(usage.get("prompt_tokens", 0))
        hit = int(usage.get("prompt_cache_hit_tokens", 0))
        miss = int(usage.get("prompt_cache_miss_tokens", 0))
        if hit + miss <= 0:
            miss = prompt
        completion = int(usage.get("completion_tokens", 0))
        return (hit * hit_price + miss * miss_price + completion * out_price) / 1e6

    def cost_usd(self, usage: dict[str, int], *, at: dt.datetime | None = None) -> float:
        return self.cost_cny(usage, at=at) * self.usd_per_cny


class ScriptedLLM:
    """Deterministic fake client for tests and the ``--mock`` M6 smoke run."""

    def __init__(self, responses: list[LLMResponse]):
        self.responses = list(responses)
        self.calls = 0

    @classmethod
    def from_tool_script(cls, script: list[tuple[str, dict[str, Any]]]) -> "ScriptedLLM":
        responses = []
        for i, (name, args) in enumerate(script):
            responses.append(
                LLMResponse(
                    content="",
                    tool_calls=[tool_call(f"mock-{i}", name, args)],
                    usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    request_id=f"mock-{i}",
                    model="scripted",
                )
            )
        responses.append(
            LLMResponse(
                content="Mock run complete.",
                usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                request_id="mock-final",
                model="scripted",
            )
        )
        return cls(responses)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        seed: int | None = 0,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if self.calls < len(self.responses):
            resp = self.responses[self.calls]
        else:
            resp = LLMResponse(content="ScriptedLLM exhausted.", request_id="mock-exhausted", model="scripted")
        self.calls += 1
        return resp
