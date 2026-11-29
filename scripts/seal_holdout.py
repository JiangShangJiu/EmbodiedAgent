#!/usr/bin/env python3
"""Generate and SHA256-seal the M7 holdout scene set.

The holdout is generated once from a dedicated RNG stream and must not be read
during M5/M6.  ``--verify`` checks the seal without exposing scene contents.

    PYTHONPATH=src python3 scripts/seal_holdout.py --n 100 --seed 20261129
    PYTHONPATH=src python3 scripts/seal_holdout.py --verify
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco  # noqa: E402

from embodied_agent.config import SceneConfig  # noqa: E402
from embodied_agent.validation.l3_distribution import generate_perturbations  # noqa: E402

HOLDOUT_DIR = ROOT / "benchmarks" / "holdout"
SCENES = HOLDOUT_DIR / "holdout_scenes.jsonl"
MANIFEST = HOLDOUT_DIR / "manifest.json"
SEALED = HOLDOUT_DIR / "SEALED"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def verify() -> int:
    if not (SCENES.exists() and MANIFEST.exists() and SEALED.exists()):
        print("holdout is NOT sealed (missing scenes/manifest/SEALED)")
        return 1
    manifest = _load_manifest()
    actual = _sha256(SCENES)
    expected = manifest["sha256_jsonl"]
    sealed_text = SEALED.read_text(encoding="utf-8")
    ok = actual == expected and expected in sealed_text
    print(f"manifest: {MANIFEST}")
    print(f"scenes:   {SCENES}")
    print(f"n={manifest['n']} root_seed={manifest['root_seed']} stream={manifest['stream']}")
    print(f"sha256:   {actual}")
    print("SEAL OK" if ok else "SEAL BROKEN (hash mismatch or SEALED file tampered)")
    return 0 if ok else 1


def generate(n: int, seed: int, force: bool) -> int:
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    specs = generate_perturbations(n, seed=seed, split="holdout", scene=scene)
    if len({s.scene_id for s in specs}) != n:
        raise SystemExit("duplicate holdout scene_id")

    HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)
    if SEALED.exists() and not force:
        raise SystemExit(
            f"{SEALED} already exists; refusing to re-seal an opened holdout. "
            "Use --force only if you intentionally invalidate the old protocol."
        )

    tmp = SCENES.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for spec in specs:
            f.write(json.dumps(dataclasses.asdict(spec), ensure_ascii=False) + "\n")
    tmp.replace(SCENES)

    digest = _sha256(SCENES)
    manifest = {
        "dataset": "embodied_agent_m7_holdout",
        "version": 1,
        "n": n,
        "root_seed": seed,
        "stream": "holdout",
        "generator": "embodied_agent.validation.l3_distribution.generate_perturbations",
        "scene_config": "configs/scene_t1_tray.yaml",
        "scene_config_sha256": _sha256(ROOT / "configs" / "scene_t1_tray.yaml"),
        "sha256_jsonl": digest,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "mujoco": mujoco.__version__,
        "protocol_note": (
            "Generated after M4 code completion; M4's pre-registration ordering "
            "is a documented process deviation. M5/M6 must not read this file; "
            "M7 runs it exactly once and appends the access entry to ACCESS_LOG.md."
        ),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    SEALED.write_text(
        f"SEALED {manifest['created_at']}\nsha256(jsonl)={digest}\nn={n}\nroot_seed={seed}\n",
        encoding="utf-8",
    )
    (HOLDOUT_DIR / "ACCESS_LOG.md").write_text(
        "# Holdout access log\n\n"
        "Sealed at generation time.  Every opening must be recorded here with\n"
        "date, operator, reason, and whether it was the single M7 run.\n\n"
        f"- {manifest['created_at']}: generated and sealed automatically by scripts/seal_holdout.py "
        f"(n={n}, root_seed={seed}).\n",
        encoding="utf-8",
    )
    print(f"sealed {n} scenes -> {SCENES}")
    print(f"sha256(jsonl)={digest}")
    print(f"manifest={MANIFEST}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        return verify()
    return generate(args.n, args.seed, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
