"""M6 LLM-Modulo agent: diagnosis, tools, prompts and the bounded tool loop."""

from .diagnosis import Diagnosis, classify_failure
from .isolation import (
    HOLDOUT_DIR,
    ORACLE_DIR,
    OracleIsolationError,
    assert_agent_path_safe,
    assert_oracle_access_allowed,
    bwrap_available,
    in_isolated_process,
    is_holdout_path,
    is_oracle_path,
    run_isolated_subprocess,
    wrap_isolated_command,
)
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
    "HOLDOUT_DIR",
    "LLMResponse",
    "LoopResult",
    "ORACLE_DIR",
    "OracleIsolationError",
    "ScriptedLLM",
    "TASK_MESSAGE",
    "assert_agent_path_safe",
    "assert_oracle_access_allowed",
    "build_system_prompt",
    "bwrap_available",
    "classify_failure",
    "in_isolated_process",
    "is_holdout_path",
    "is_oracle_path",
    "run_isolated_subprocess",
    "tool_call",
    "tool_schemas",
    "wrap_isolated_command",
]
