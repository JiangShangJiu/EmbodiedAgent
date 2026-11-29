"""Versioned skill registry with an explicit candidate -> validated -> registered state machine."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .loader import load_skill
from .schema import SkillSpec

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")


class RegistryError(ValueError):
    pass


@dataclass
class RegistryEntry:
    name: str
    version: str
    state: str  # candidate | validated | registered
    candidate_hash: str
    skill_file: str
    scope: dict[str, Any] = field(default_factory=dict)
    coordination_scope: str = "bimanual"
    validation: dict[str, Any] = field(default_factory=dict)
    registered_domain_version: str = ""


def _semver_key(version: str) -> tuple[int, int, int]:
    a, b, c = version.split(".")
    return int(a), int(b), int(c)


def _scope_value_matches(declared: Any, req: Any) -> bool:
    """Match scalar, closed numeric interval [lo, hi] / {min, max}, or list membership."""
    if isinstance(declared, dict) and ("min" in declared or "max" in declared):
        lo = float(declared.get("min", float("-inf")))
        hi = float(declared.get("max", float("inf")))
        if isinstance(req, (int, float)):
            return lo <= float(req) <= hi
        if isinstance(req, (list, tuple)) and len(req) == 2:
            return lo <= float(req[0]) and float(req[1]) <= hi
        return False
    if (
        isinstance(declared, list)
        and len(declared) == 2
        and all(isinstance(x, (int, float)) for x in declared)
        and not isinstance(req, str)
    ):
        lo, hi = float(declared[0]), float(declared[1])
        if isinstance(req, (int, float)):
            return lo <= float(req) <= hi
        if isinstance(req, (list, tuple)) and len(req) == 2:
            return lo <= float(req[0]) and float(req[1]) <= hi
        return False
    if isinstance(declared, list):
        if isinstance(req, list):
            return set(req).issubset(set(declared))
        return req in declared
    return declared == req


def candidate_hash(skill: SkillSpec) -> str:
    payload = skill.model_dump(by_alias=True, mode="json")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SkillRegistry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "registry.json"
        self._entries: dict[str, RegistryEntry] = {}
        self._domain_counter: int = 1
        self._domain_hash: str = ""
        self._load_index()

    @property
    def domain_version(self) -> str:
        return f"d{self._domain_counter:04d}"

    @property
    def domain_hash(self) -> str:
        return self._domain_hash or self._compute_domain_hash()

    def _compute_domain_hash(self) -> str:
        active = [
            {"name": e.name, "version": e.version, "hash": e.candidate_hash, "scope": e.scope}
            for e in sorted(
                (x for x in self._entries.values() if x.state == "registered"),
                key=lambda x: (x.name, _semver_key(x.version)),
            )
        ]
        blob = json.dumps(active, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    # -------------------------------------------------------------- index
    def _load_index(self) -> None:
        if not self.index_path.exists():
            self._domain_hash = self._compute_domain_hash()
            return
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        self._domain_counter = int(data.get("domain_counter", 1))
        self._domain_hash = str(data.get("domain_hash", ""))
        for item in data.get("entries", []):
            entry = RegistryEntry(**item)
            self._entries[self._key(entry.name, entry.version)] = entry
        if not self._domain_hash:
            self._domain_hash = self._compute_domain_hash()

    def _save_index(self) -> None:
        payload = {
            "domain_counter": self._domain_counter,
            "domain_version": self.domain_version,
            "domain_hash": self._compute_domain_hash(),
            "entries": [asdict(e) for e in self._entries.values()],
        }
        self._domain_hash = payload["domain_hash"]
        self._atomic_write(self.index_path, json.dumps(payload, indent=2, ensure_ascii=False))

    @staticmethod
    def _key(name: str, version: str) -> str:
        return f"{name}@{version}"

    @staticmethod
    def _check_name_version(name: str, version: str) -> None:
        if not NAME_RE.match(name):
            raise RegistryError(f"invalid skill name {name!r}")
        if not VERSION_RE.match(version):
            raise RegistryError(f"invalid version {version!r}")

    def _skill_path(self, name: str, version: str) -> Path:
        self._check_name_version(name, version)
        return self.root / name / version / "skill.yaml"

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    # ----------------------------------------------------------- lifecycle
    def add_candidate(
        self,
        skill: SkillSpec,
        *,
        scope: dict[str, Any] | None = None,
        coordination_scope: str = "bimanual",
    ) -> RegistryEntry:
        key = self._key(skill.name, skill.version)
        if key in self._entries:
            raise RegistryError(f"{key} already exists in state {self._entries[key].state}")
        path = self._skill_path(skill.name, skill.version)
        payload = skill.model_dump(by_alias=True, mode="json")
        text = yaml.safe_dump({"skill": payload}, sort_keys=False, allow_unicode=True)
        self._atomic_write(path, text)
        entry = RegistryEntry(
            name=skill.name,
            version=skill.version,
            state="candidate",
            candidate_hash=candidate_hash(skill),
            skill_file=str(path.relative_to(self.root)),
            scope=dict(scope if scope is not None else skill.scope),
            coordination_scope=coordination_scope,
        )
        self._entries[key] = entry
        self._save_index()
        return entry

    def mark_validated(
        self,
        name: str,
        version: str,
        validation_record: dict[str, Any],
        *,
        candidate_hash_value: str | None = None,
    ) -> RegistryEntry:
        entry = self.get(name, version)
        if entry.state != "candidate":
            raise RegistryError(f"{self._key(name, version)} is {entry.state}, not candidate")
        if candidate_hash_value is not None and candidate_hash_value != entry.candidate_hash:
            raise RegistryError("validation record does not match candidate hash")
        rec = dict(validation_record)
        rec.setdefault("domain_version", self.domain_version)
        entry.state = "validated"
        entry.validation = rec
        self._save_index()
        return entry

    def register(self, name: str, version: str) -> RegistryEntry:
        entry = self.get(name, version)
        if entry.state != "validated":
            raise RegistryError(f"{self._key(name, version)} is {entry.state}, not validated")
        skill = self.load(name, version)
        if candidate_hash(skill) != entry.candidate_hash:
            raise RegistryError("candidate file changed after validation; refusing to register")
        self._domain_counter += 1
        entry.state = "registered"
        entry.registered_domain_version = self.domain_version
        self._save_index()
        return entry

    def unregister(self, name: str, version: str) -> RegistryEntry:
        entry = self.get(name, version)
        if entry.state != "registered":
            raise RegistryError(f"{self._key(name, version)} is {entry.state}, not registered")
        self._domain_counter += 1
        entry.state = "validated"
        self._save_index()
        return entry

    # --------------------------------------------------------------- read
    def get(self, name: str, version: str) -> RegistryEntry:
        key = self._key(name, version)
        if key not in self._entries:
            raise RegistryError(f"{key} not found")
        return self._entries[key]

    def load(self, name: str, version: str) -> SkillSpec:
        entry = self.get(name, version)
        return load_skill(self.root / entry.skill_file)

    def list(self, state: str | None = None) -> list[RegistryEntry]:
        values = list(self._entries.values())
        if state is not None:
            values = [e for e in values if e.state == state]
        return sorted(values, key=lambda e: (e.name, _semver_key(e.version)))

    def select(
        self,
        *,
        required_scope: dict[str, Any] | None = None,
        coordination_scope: str | None = None,
        include_shadowed: bool = False,
        limit: int = 16,
    ) -> list[RegistryEntry]:
        """Return registered skills whose scope matches, applying semver shadowing."""
        matched: list[RegistryEntry] = []
        for entry in self.list("registered"):
            if coordination_scope is not None and entry.coordination_scope != coordination_scope:
                continue
            if required_scope:
                ok = True
                for k, v in required_scope.items():
                    if k not in entry.scope or not _scope_value_matches(entry.scope[k], v):
                        ok = False
                        break
                if not ok:
                    continue
            matched.append(entry)
        if not include_shadowed:
            by_name: dict[str, RegistryEntry] = {}
            for e in matched:
                prev = by_name.get(e.name)
                if prev is None or _semver_key(e.version) > _semver_key(prev.version):
                    by_name[e.name] = e
            matched = sorted(by_name.values(), key=lambda e: (e.name, _semver_key(e.version)))
        return matched[:limit]

    def load_active_compiled(
        self,
        compiler: Any,
        *,
        required_scope: dict[str, Any] | None = None,
        coordination_scope: str | None = None,
    ) -> list[Any]:
        """Load and compile active registered skills (with version shadowing)."""
        out = []
        for entry in self.select(
            required_scope=required_scope,
            coordination_scope=coordination_scope,
            include_shadowed=False,
        ):
            spec = self.load(entry.name, entry.version)
            out.append(compiler.compile(spec))
        return out
