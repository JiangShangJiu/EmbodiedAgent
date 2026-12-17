"""Execution layer: 15 bimanual/contact primitives and macro-action SkillExecutor.

Imports are lazy: ``execution.results`` / ``execution.primitives`` can be
imported by the harness protocols without eagerly loading the MuJoCo-backed
executor.
"""

from __future__ import annotations

__all__ = [
    "ExecutionResult",
    "PrimitiveResult",
    "PrimitiveRunner",
    "SkillExecutor",
    "eval_expr_ast",
]


def __getattr__(name: str):
    if name in {"ExecutionResult", "SkillExecutor", "eval_expr_ast"}:
        from .executor import ExecutionResult, SkillExecutor, eval_expr_ast

        return {
            "ExecutionResult": ExecutionResult,
            "SkillExecutor": SkillExecutor,
            "eval_expr_ast": eval_expr_ast,
        }[name]
    if name in {"PrimitiveResult", "PrimitiveRunner"}:
        from .primitives import PrimitiveResult, PrimitiveRunner

        return {"PrimitiveResult": PrimitiveResult, "PrimitiveRunner": PrimitiveRunner}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
