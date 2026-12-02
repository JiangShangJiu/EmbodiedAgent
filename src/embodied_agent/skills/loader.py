"""Safe YAML/JSON loading for LLM-generated skill candidates.

Rejects duplicate keys, anchors/aliases, NaN/Inf, oversized documents and path
traversal attempts.  The parsed object is validated by the Pydantic schema.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

from ..isolation import assert_oracle_access_allowed
from .schema import SkillSpec

MAX_TEXT_BYTES = 256_000
MAX_DEPTH = 32


class SkillLoadError(ValueError):
    pass


class UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in mapping:
                raise SkillLoadError(f"duplicate YAML key {key!r}")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def _walk(node: yaml.Node, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        raise SkillLoadError("YAML nesting too deep")
    if getattr(node, "anchor", None):
        raise SkillLoadError("YAML anchors/aliases are not allowed")
    if isinstance(node, yaml.MappingNode):
        for k, v in node.value:
            _walk(k, depth + 1)
            _walk(v, depth + 1)
    elif isinstance(node, yaml.SequenceNode):
        for v in node.value:
            _walk(v, depth + 1)


def _check_finite(value: Any, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        raise SkillLoadError("object nesting too deep")
    if isinstance(value, float) and not math.isfinite(value):
        raise SkillLoadError("NaN/Inf are not allowed")
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, (str, int, float, bool)) and k is not None:
                raise SkillLoadError(f"non-scalar YAML key {k!r}")
            _check_finite(v, depth + 1)
    elif isinstance(value, list):
        for v in value:
            _check_finite(v, depth + 1)


def load_skill_text(text: str) -> SkillSpec:
    if len(text.encode("utf-8")) > MAX_TEXT_BYTES:
        raise SkillLoadError("skill document too large")
    try:
        node = yaml.compose(text, Loader=UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise SkillLoadError(f"YAML parse error: {exc}") from exc
    if node is not None:
        _walk(node)
    try:
        data = yaml.load(text, Loader=UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise SkillLoadError(f"YAML parse error: {exc}") from exc
    if not isinstance(data, dict) or "skill" not in data:
        raise SkillLoadError("top-level document must contain a 'skill' mapping")
    payload = data["skill"]
    _check_finite(payload)
    try:
        return SkillSpec.model_validate(payload)
    except Exception as exc:
        raise SkillLoadError(f"schema validation failed: {exc}") from exc


def load_skill(path: str | Path, *, allow_oracle: bool = True) -> SkillSpec:
    p = Path(path)
    assert_oracle_access_allowed(p, allow_oracle=allow_oracle)
    if not p.is_file():
        raise SkillLoadError(f"skill file not found: {p}")
    return load_skill_text(p.read_text(encoding="utf-8"))
