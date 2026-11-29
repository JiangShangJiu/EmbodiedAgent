"""M6 LLM-Modulo agent: diagnosis, tools, prompts and the bounded tool loop."""

from .diagnosis import Diagnosis, classify_failure
from .llm import DeepSeekClient, LLMResponse, ScriptedLLM, tool_call
from .loop import AgentLoop, LoopResult
from .prompts import TASK_MESSAGE, build_system_prompt
from .tools import FULL_LEVELS, AgentTools, tool_schemas

__all__ = [
    "AgentLoop",
    "AgentTools",
    "DeepSeekClient",
    "Diagnosis",
    "FULL_LEVELS",
    "LLMResponse",
    "LoopResult",
    "ScriptedLLM",
    "TASK_MESSAGE",
    "build_system_prompt",
    "classify_failure",
    "tool_call",
    "tool_schemas",
]
