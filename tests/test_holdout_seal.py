from __future__ import annotations

import hashlib
import json
from pathlib import Path

from embodied_agent.config import SceneConfig
from embodied_agent.validation.l3_distribution import generate_perturbations

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT = ROOT / "benchmarks" / "holdout"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest() -> dict:
    return json.loads((HOLDOUT / "manifest.json").read_text(encoding="utf-8"))


def _scenes() -> list[dict]:
    return [
        json.loads(line)
        for line in (HOLDOUT / "holdout_scenes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_holdout_is_sealed_and_tamper_evident() -> None:
    manifest = _manifest()
    digest = _sha256(HOLDOUT / "holdout_scenes.jsonl")
    assert digest == manifest["sha256_jsonl"]
    assert digest in (HOLDOUT / "SEALED").read_text(encoding="utf-8")
    scenes = _scenes()
    assert len(scenes) == manifest["n"] == 100
    assert len({s["scene_id"] for s in scenes}) == 100
    assert all(s["scene_id"].startswith("holdout_") for s in scenes)


def test_holdout_generator_and_scene_config_are_pinned() -> None:
    manifest = _manifest()
    assert _sha256(ROOT / "configs" / "scene_t1_tray.yaml") == manifest["scene_config_sha256"]
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    regenerated = generate_perturbations(
        manifest["n"], seed=manifest["root_seed"], split="holdout", scene=scene
    )
    stored = _scenes()
    assert len(regenerated) == len(stored)
    for spec, row in zip(regenerated, stored):
        assert spec.scene_id == row["scene_id"]
        assert spec.seed == row["seed"]
        assert abs(spec.mass_scale - row["mass_scale"]) < 1e-12
        assert abs(spec.friction_scale - row["friction_scale"]) < 1e-12
        assert spec.mirror == row["mirror"]
