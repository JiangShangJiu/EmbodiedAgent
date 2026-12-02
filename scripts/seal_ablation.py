#!/usr/bin/env python3
"""Generate and SHA256-seal an independent ablation scene set (TASKS.md §9.3).

Using a dedicated ablation stream (``seed=20261201``) keeps the sealed M7 holdout
untouched while running multi-condition mechanism and planner ablations.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from embodied_agent.config import SceneConfig  # noqa: E402
from embodied_agent.validation.l2_rollout import ScenePerturbation  # noqa: E402

ABLATION_DIR = ROOT / "benchmarks" / "ablation"
SCENES = ABLATION_DIR / "ablation_scenes.jsonl"
MANIFEST = ABLATION_DIR / "manifest.json"
SEALED = ABLATION_DIR / "SEALED"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_ablation_perturbations(n: int, *, seed: int, scene: SceneConfig) -> list[ScenePerturbation]:
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    dist = scene.distribution
    m_lo, m_hi = dist.get("mass_scale", [0.8, 1.2])
    f_lo, f_hi = dist.get("friction_scale", [0.7, 1.3])
    noise_max = float(dist.get("pose_noise_m", 0.005))

    out: list[ScenePerturbation] = []
    for idx in range(n):
        mirror = bool(idx % 2 == 1)
        sx = float(rng.uniform(-0.04, 0.04))
        gx = float(rng.uniform(-0.05, 0.05))
        if mirror:
            sy = float(rng.uniform(0.18, 0.24))
            gy = float(rng.uniform(-0.08, 0.00))
        else:
            sy = float(rng.uniform(-0.24, -0.18))
            gy = float(rng.uniform(0.00, 0.08))
        out.append(
            ScenePerturbation(
                scene_id=f"ablation_{idx:04d}",
                seed=int(rng.integers(1, 2**31 - 1)),
                mass_scale=float(rng.uniform(m_lo, m_hi)),
                friction_scale=float(rng.uniform(f_lo, f_hi)),
                pose_noise_xy_m=(
                    float(rng.uniform(-noise_max, noise_max)),
                    float(rng.uniform(-noise_max, noise_max)),
                ),
                mirror=mirror,
                control_delay_steps=int(rng.integers(0, 2)),
                start_xy=(sx, sy),
                goal_xy=(gx, gy),
            )
        )
    return out


def verify() -> int:
    if not (SCENES.exists() and MANIFEST.exists() and SEALED.exists()):
        print("ablation set NOT sealed")
        return 1
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    actual = _sha256(SCENES)
    ok = actual == manifest["sha256_jsonl"] and actual in SEALED.read_text(encoding="utf-8")
    print(f"ablation n={manifest['n']} seed={manifest['root_seed']} sha256={actual} {'SEAL OK' if ok else 'BROKEN'}")
    return 0 if ok else 1


def generate(n: int, seed: int, force: bool) -> int:
    if SEALED.exists() and not force:
        return verify()
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    specs = generate_ablation_perturbations(n, seed=seed, scene=scene)
    ABLATION_DIR.mkdir(parents=True, exist_ok=True)
    tmp = SCENES.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for spec in specs:
            f.write(json.dumps(dataclasses.asdict(spec), ensure_ascii=False) + "\n")
    tmp.replace(SCENES)
    digest = _sha256(SCENES)
    manifest = {
        "dataset": "embodied_agent_ablation_set",
        "version": 1,
        "n": n,
        "root_seed": seed,
        "stream": "ablation",
        "scene_config": "configs/scene_t1_tray.yaml",
        "scene_config_sha256": _sha256(ROOT / "configs" / "scene_t1_tray.yaml"),
        "sha256_jsonl": digest,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "mujoco": mujoco.__version__,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    SEALED.write_text(f"SEALED {manifest['created_at']}\nsha256(jsonl)={digest}\nn={n}\nseed={seed}\n", encoding="utf-8")
    print(f"sealed {n} ablation scenes -> {SCENES}\nsha256(jsonl)={digest}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        return verify()
    return generate(args.n, args.seed, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
