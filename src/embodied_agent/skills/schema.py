"""Pydantic DSL v2 models.

The YAML front-end is only a human-readable convenience; the wire format is JSON.
Logical formulas and pose expressions are structured objects, never flow scalars
with bare commas (the v1 ``add: [AtPose(o, p2)]`` bug).
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..world_model.predicates import NON_EFFECTABLE, PREDICATE_SPECS

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")

CONTACT_PRIMITIVES = {
    "Cohold",
    "BimanualMove",
    "MaintainRelativePose",
    "EstablishContact",
    "CompliantMove",
    "ApplyWrench",
    "MaintainConstraint",
    "Handover",
}
COORDINATED_PRIMITIVES = {
    "Cohold",
    "BimanualMove",
    "MaintainRelativePose",
    "MaintainConstraint",
    "ApplyWrench",
    "Handover",
}
ALL_PRIMITIVES = CONTACT_PRIMITIVES | {
    "MoveToPose",
    "MoveRelative",
    "MoveJoint",
    "Grasp",
    "Release",
    "Wait",
    "Observe",
}
FRAMES = {"world", "object", "ee", "arm_base"}
ARMS = {"left", "right"}
ALLOWED_EXPR_OPS = {
    "pre_grasp",
    "retreat",
    "approach",
    "toward_object",
    "relative",
    "interpolate",
    "offset_world",
}


def validate_expr_ast(expr: Any, declared_params: set[str] | None = None) -> list[str]:
    """Validate structured expression AST ops and return referenced unbound symbol errors."""
    errors: list[str] = []
    if isinstance(expr, dict):
        if "op" in expr:
            op = expr["op"]
            if op not in ALLOWED_EXPR_OPS:
                errors.append(f"unknown_ast_op:{op}")
            for arg in expr.get("args", []):
                errors.extend(validate_expr_ast(arg, declared_params))
        else:
            for v in expr.values():
                errors.extend(validate_expr_ast(v, declared_params))
    elif isinstance(expr, list):
        for item in expr:
            errors.extend(validate_expr_ast(item, declared_params))
    elif isinstance(expr, str) and declared_params is not None:
        if expr not in declared_params and expr not in ("left", "right", "relative_pose", "internal", "world", "object"):
            if re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", expr):
                errors.append(f"unbound_param:{expr}")
    return errors


class PredicateAtom(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pred: str
    args: list[str] = Field(default_factory=list)

    @field_validator("pred")
    @classmethod
    def _known_predicate(cls, v: str) -> str:
        if v not in PREDICATE_SPECS:
            raise ValueError(f"unknown predicate {v!r}")
        return v


class ParameterSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    type: str

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$", v):
            raise ValueError(f"bad parameter name {v!r}")
        return v


class ArmConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["left", "right", "both"] = "both"
    roles: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _roles(self) -> "ArmConfig":
        for key in self.roles:
            if key not in ARMS:
                raise ValueError(f"role key must be left/right, got {key!r}")
        return self


class Stiffness(BaseModel):
    model_config = ConfigDict(extra="forbid")
    translation: list[float]
    rotation: list[float]

    @field_validator("translation", "rotation")
    @classmethod
    def _three(cls, v: list[float]) -> list[float]:
        if len(v) != 3:
            raise ValueError("stiffness must have 3 components")
        if any((not math.isfinite(x)) or x <= 0 for x in v):
            raise ValueError("stiffness values must be finite and positive")
        return v


class StreamSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    domain: list[PredicateAtom] = Field(default_factory=list)
    inputs: list[str]
    outputs: list[str]
    certified: list[PredicateAtom]
    sampler: str
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not re.match(r"^[a-z][a-z0-9_-]{0,63}$", v):
            raise ValueError(f"bad stream name {v!r}")
        return v


class PrimitiveCall(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)
    primitive: str
    arms: list[str] = Field(min_length=1)
    frame: str
    target: Any | None = None
    targets: dict[str, Any] | None = None
    offset: Any | None = None
    relative_pose: Any | None = None
    internal_force_n: float | None = None
    maintain: dict[str, Any] | None = None
    clearance_m: float | None = None
    max_speed_m_s: float | None = None
    direction: Any | None = None
    force_threshold: float | None = None
    max_force_n: float | None = None
    mode: str | None = None
    wrench: list[float] | None = None
    constraint: str | None = None
    duration_s: float | None = None
    sync: dict[str, Any] | str | None = None
    load_share: dict[str, float] | None = None
    handover: dict[str, Any] | None = None
    stiffness: Stiffness | None = None
    timeout_s: float

    @field_validator("primitive")
    @classmethod
    def _known_primitive(cls, v: str) -> str:
        if v not in ALL_PRIMITIVES:
            raise ValueError(f"unknown primitive {v!r}; allowed: {sorted(ALL_PRIMITIVES)}")
        return v

    @field_validator("arms")
    @classmethod
    def _arms(cls, v: list[str]) -> list[str]:
        if any(a not in ARMS for a in v):
            raise ValueError(f"arms must be subset of {sorted(ARMS)}")
        if len(set(v)) != len(v):
            raise ValueError("duplicate arm")
        return v

    @field_validator("frame")
    @classmethod
    def _frame(cls, v: str) -> str:
        if v not in FRAMES:
            raise ValueError(f"frame must be one of {sorted(FRAMES)}")
        return v

    @field_validator("timeout_s")
    @classmethod
    def _timeout(cls, v: float) -> float:
        if not math.isfinite(v) or v <= 0:
            raise ValueError("timeout_s must be finite and > 0")
        return float(v)

    @model_validator(mode="after")
    def _contact_needs_stiffness(self) -> "PrimitiveCall":
        if self.primitive in CONTACT_PRIMITIVES and self.stiffness is None:
            raise ValueError(f"{self.primitive} requires translational and rotational stiffness")
        return self


class EffectSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    add: list[PredicateAtom] = Field(default_factory=list)
    del_: list[PredicateAtom] = Field(default_factory=list, alias="del")

    @model_validator(mode="after")
    def _effectable(self) -> "EffectSpec":
        for atom in [*self.add, *self.del_]:
            if atom.pred in NON_EFFECTABLE:
                raise ValueError(f"predicate {atom.pred} is not effectable")
        return self


class EffectCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pred: str
    args: list[str] = Field(default_factory=list)
    position_tol_m: float = 0.005
    orientation_tol_deg: float = 5.0

    @model_validator(mode="after")
    def _tol(self) -> "EffectCheck":
        if self.position_tol_m > 0.005 + 1e-12:
            raise ValueError("effect position_tol_m must be <= AtPose threshold (5 mm)")
        if self.orientation_tol_deg > 5.0 + 1e-12:
            raise ValueError("effect orientation_tol_deg must be <= 5 deg")
        return self


class EffectValidation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checks: list[EffectCheck]
    coverage: list[str] = Field(default_factory=list)


class PhysicalValidation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    allowed_contacts: list[list[str]] = Field(default_factory=list)
    max_force_n: float
    sync_tolerance_ms: float = 20.0
    internal_force_n: dict[str, float] | None = None

    @field_validator("max_force_n")
    @classmethod
    def _force(cls, v: float) -> float:
        if not math.isfinite(v) or v <= 0:
            raise ValueError("max_force_n must be finite and > 0")
        return float(v)

    @field_validator("sync_tolerance_ms")
    @classmethod
    def _sync(cls, v: float) -> float:
        if not (5.0 <= v <= 50.0):
            raise ValueError("sync_tolerance_ms must be in [5, 50]")
        return float(v)


class ValidationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    static: list[str]
    geometric: list[str]
    physical: PhysicalValidation
    effect: EffectValidation


class SkillSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    name: str
    version: str
    description: str = ""
    scope: dict[str, Any] = Field(default_factory=dict)
    arms: ArmConfig
    load_share: dict[str, float] | None = None
    sync: dict[str, Any] | str | None = None
    handover: dict[str, Any] | None = None
    parameters: list[ParameterSpec]
    preconditions: list[PredicateAtom]
    effects: EffectSpec
    streams: list[StreamSpec]
    execution: list[PrimitiveCall] = Field(min_length=1)
    validation: ValidationSpec

    @classmethod
    def export_json_schema(cls) -> dict[str, Any]:
        """Export strict JSON Schema with additionalProperties=false where appropriate."""
        return cls.model_json_schema(by_alias=True)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not NAME_RE.match(v):
            raise ValueError(f"bad skill name {v!r}")
        return v

    @field_validator("version")
    @classmethod
    def _version(cls, v: str) -> str:
        if not SEMVER_RE.match(v):
            raise ValueError(f"bad semver {v!r}")
        return v

    @field_validator("schema_version")
    @classmethod
    def _schema_version(cls, v: str) -> str:
        if v != "2.0":
            raise ValueError("schema_version must be '2.0'")
        return v

    @model_validator(mode="after")
    def _structural(self) -> "SkillSpec":
        names = [p.name for p in self.parameters]
        if len(names) != len(set(names)):
            raise ValueError("duplicate parameter name")
        known = set(names) | {"left", "right"}
        for atom in [*self.preconditions, *self.effects.add, *self.effects.del_]:
            spec = PREDICATE_SPECS[atom.pred]
            if len(atom.args) != spec.arity:
                raise ValueError(
                    f"{atom.pred} expects {spec.arity} args, got {len(atom.args)}"
                )
            for arg in atom.args:
                if arg not in known and not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", arg):
                    raise ValueError(f"bad argument {arg!r}")
        for stream in self.streams:
            for atom in [*stream.domain, *stream.certified]:
                spec = PREDICATE_SPECS[atom.pred]
                if len(atom.args) != spec.arity:
                    raise ValueError(
                        f"stream {stream.name}: {atom.pred} expects {spec.arity} args"
                    )
            for atom in stream.certified:
                # Certified facts must be positive-only by construction.
                if atom.pred not in PREDICATE_SPECS:
                    raise ValueError(atom.pred)
        # At least one effect must be checked, and every added/deleted predicate
        # must be covered by the effect checks or explicitly declared.
        checked = {c.pred for c in self.validation.effect.checks}
        effected = {a.pred for a in [*self.effects.add, *self.effects.del_]}
        missing = effected - checked - set(self.validation.effect.coverage)
        if missing:
            raise ValueError(f"effect predicates not checked: {sorted(missing)}")
        return self
