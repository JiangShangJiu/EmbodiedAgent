#!/usr/bin/env python3
"""M7 sealed-holdout evaluation (generation disabled, fresh process).

Conditions:
    generated        registered M6 LLM skill (default: full-gate bimanual_tray_carry)
    oracle           human Oracle bimanual_carry (reference upper bound)
    single-arm       single-arm mask baseline
    no-coordination  generated skill with no relative-pose/internal-force control

The script verifies the holdout SHA256 seal, appends an access-log entry, and
runs the frozen 100-scene set.  It never modifies the sealed scenes/manifest.

    PYTHONPATH=src python3 scripts/eval_m7.py --condition generated --confirm-holdout
    PYTHONPATH=src python3 scripts/eval_m7.py --condition oracle --confirm-holdout
    PYTHONPATH=src python3 scripts/eval_m7.py --condition single-arm --confirm-holdout
    PYTHONPATH=src python3 scripts/eval_m7.py --condition no-coordination --confirm-holdout
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from embodied_agent.config import GlobalLimits, SceneConfig  # noqa: E402
from embodied_agent.environment.dual_panda import DualPandaConfig, DualPandaEnv  # noqa: E402
from embodied_agent.skills.compiler import StaticCompiler  # noqa: E402
from embodied_agent.skills.loader import load_skill  # noqa: E402
from embodied_agent.skills.registry import SkillRegistry  # noqa: E402
from embodied_agent.skills.samplers import SAMPLER_CATALOG  # noqa: E402
from embodied_agent.validation.l2_rollout import (  # noqa: E402
    ScenePerturbation,
    validate_l2_rollout,
)
from embodied_agent.validation.stats import clopper_pearson_upper, wilson_ci  # noqa: E402
from eval_m5_single_arm import run_episode as single_arm_episode  # noqa: E402

HOLDOUT = ROOT / "benchmarks" / "holdout"
SCENES = HOLDOUT / "holdout_scenes.jsonl"
MANIFEST = HOLDOUT / "manifest.json"
ACCESS_LOG = HOLDOUT / "ACCESS_LOG.md"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_holdout(confirm: bool) -> tuple[list[ScenePerturbation], dict]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    actual = _sha256(SCENES)
    if actual != manifest["sha256_jsonl"]:
        raise SystemExit("holdout seal broken: sha256 mismatch; refusing to read")
    sealed = (HOLDOUT / "SEALED").read_text(encoding="utf-8")
    if actual not in sealed:
        raise SystemExit("holdout SEALED file does not match; refusing to read")
    if not confirm:
        raise SystemExit(
            "refusing to read the sealed holdout without --confirm-holdout "
            f"(manifest {actual}); M7 is a one-time evaluation"
        )
    specs: list[ScenePerturbation] = []
    for line in SCENES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        specs.append(
            ScenePerturbation(
                scene_id=row["scene_id"],
                seed=int(row["seed"]),
                mass_scale=float(row["mass_scale"]),
                friction_scale=float(row["friction_scale"]),
                pose_noise_xy_m=tuple(float(v) for v in row["pose_noise_xy_m"]),
                mirror=bool(row["mirror"]),
                control_delay_steps=int(row["control_delay_steps"]),
                start_xy=tuple(float(v) for v in row["start_xy"]) if row.get("start_xy") else None,
                goal_xy=tuple(float(v) for v in row["goal_xy"]) if row.get("goal_xy") else None,
            )
        )
    return specs, manifest


def _append_access(condition: str, n: int, digest: str, note: str) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    line = (
        f"- {ts}: M7 condition `{condition}`, n={n}, manifest={digest}, "
        f"operator=automated, note={note}\n"
    )
    with ACCESS_LOG.open("a", encoding="utf-8") as f:
        f.write(line)


def _rate(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(1 for r in rows if r["passed"])
    return {
        "n": n,
        "success": k,
        "rate": k / n if n else 0.0,
        "wilson_95": list(wilson_ci(k, n)) if n else [0.0, 1.0],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition",
        choices=("generated", "oracle", "single-arm", "no-coordination"),
        default="generated",
    )
    parser.add_argument(
        "--registry",
        default=str(ROOT / "artifacts" / "m6_full" / "20261129_175950_00" / "registry"),
    )
    parser.add_argument("--skill-name", default="bimanual_tray_carry")
    parser.add_argument("--skill-version", default="0.1.2")
    parser.add_argument("--skill-yaml", default=str(ROOT / "benchmarks" / "oracle_skills" / "bimanual_carry.yaml"))
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--use-tamp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--confirm-holdout", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument("--episodes-out", default=None)
    args = parser.parse_args()

    specs, manifest = _load_holdout(args.confirm_holdout)
    if args.n > 0:
        specs = specs[: args.n]
    digest = manifest["sha256_jsonl"]
    _append_access(args.condition, len(specs), digest, "M7 frozen-holdout evaluation")
    print(f"holdout manifest {digest[:16]}… n={len(specs)} condition={args.condition}")

    limits = GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    env = DualPandaEnv(cfg)
    compiler = StaticCompiler(limits, SAMPLER_CATALOG)

    skill_meta: dict = {}
    compiled = None
    if args.condition in ("generated", "no-coordination"):
        registry = SkillRegistry(args.registry)
        entry = registry.get(args.skill_name, args.skill_version)
        if entry.state != "registered":
            raise SystemExit(f"{args.skill_name}@{args.skill_version} is {entry.state}, not registered")
        spec = registry.load(args.skill_name, args.skill_version)
        compiled = compiler.compile(spec)
        skill_meta = {
            "source": "llm_registered",
            "registry": str(Path(args.registry).resolve()),
            "name": spec.name,
            "version": spec.version,
            "domain_version": entry.registered_domain_version,
        }
    elif args.condition == "oracle":
        spec = load_skill(args.skill_yaml)
        compiled = compiler.compile(spec)
        skill_meta = {"source": "human_oracle", "name": spec.name, "version": spec.version}

    rows: list[dict] = []
    t0 = time.time()
    for idx, pert in enumerate(specs):
        ep_t0 = time.time()
        if args.condition == "single-arm":
            ep = single_arm_episode(env, limits, scene, pert)
            ep["mirror"] = bool(pert.mirror)
            ep["max_tilt_deg"] = float(ep.get("tilt_deg", 0.0))
            ep["safety_stopped"] = bool(ep.get("safety_stops", 0) > 0)
            if not ep.get("passed"):
                ep["reason"] = "single_arm_not_carried"
            ep["elapsed_s"] = time.time() - ep_t0
        else:
            use_tamp = bool(args.use_tamp) and args.condition in ("generated", "oracle")
            res = validate_l2_rollout(
                compiled,
                cfg,
                limits,
                scene,
                env=env,
                target_object="tray",
                perturbation=pert,
                use_tamp=use_tamp,
                check_end_in_region=True,
                use_internal_force_control=(args.condition != "no-coordination"),
                use_rel_constraint=(args.condition != "no-coordination"),
            )
            ep = {
                "scene_id": pert.scene_id,
                "seed": pert.seed,
                "mirror": pert.mirror,
                "mass_scale": round(pert.mass_scale, 4),
                "friction_scale": round(pert.friction_scale, 4),
                "pose_noise_xy_m": list(pert.pose_noise_xy_m),
                "passed": bool(res.passed),
                "reason": res.reason,
                "safety_stopped": bool(res.safety_stopped),
                "max_force_n": round(float(res.max_force_n), 3),
                "internal_force_n": round(float(res.internal_force_n), 3),
                "rel_pose_error_m": round(float(res.rel_pose_error_m), 5),
                "rel_ori_error_deg": round(float(res.rel_ori_error_deg), 3),
                "max_tilt_deg": round(float(res.max_tilt_deg), 3),
                "slip_m": round(float(res.slip_m), 5),
                "sync_error_ms": round(float(res.sync_error_ms), 3),
                "min_arm_distance_m": round(float(res.min_arm_distance_m), 4),
                "used_tamp": bool(res.used_tamp),
                "elapsed_s": round(time.time() - ep_t0, 2),
            }
        rows.append(ep)
        if (idx + 1) % 10 == 0:
            k = sum(1 for r in rows if r["passed"])
            print(f"  {idx + 1}/{len(specs)} success={k}")

    n = len(rows)
    k = sum(1 for r in rows if r["passed"])
    safety = sum(1 for r in rows if r.get("safety_stopped"))
    mirror_rows = [r for r in rows if r.get("mirror")]
    nonmirror_rows = [r for r in rows if not r.get("mirror")]
    failure_types: dict[str, int] = {}
    for r in rows:
        if r["passed"]:
            continue
        reason = str(r.get("reason", "unknown"))
        key = reason.split(":", 1)[0] or "unknown"
        failure_types[key] = failure_types.get(key, 0) + 1
    valid_metrics = [r for r in rows if r.get("rel_pose_error_m") is not None]
    summary = {
        "condition": args.condition,
        "skill": skill_meta,
        "holdout": {
            "n": n,
            "manifest_sha256": digest,
            "generated_at": manifest.get("created_at"),
        },
        "use_tamp": bool(args.use_tamp) and args.condition in ("generated", "oracle"),
        "success": k,
        "success_rate": k / n if n else 0.0,
        "wilson_95": list(wilson_ci(k, n)) if n else [0.0, 1.0],
        "safety_stops": safety,
        "safety_upper_95": clopper_pearson_upper(safety, n) if n else 1.0,
        "mirror": _rate(mirror_rows),
        "non_mirror": _rate(nonmirror_rows),
        "failure_types": failure_types,
        "mean_rel_pose_error_m": (
            float(np.mean([r["rel_pose_error_m"] for r in valid_metrics])) if valid_metrics else 0.0
        ),
        "mean_internal_force_n": (
            float(np.mean([r["internal_force_n"] for r in valid_metrics])) if valid_metrics else 0.0
        ),
        "min_arm_distance_m": min((r.get("min_arm_distance_m", 0.2) for r in rows), default=0.2),
        "max_tilt_deg": max((r.get("max_tilt_deg", 0.0) for r in rows), default=0.0),
        "wall_time_s": time.time() - t0,
        "episodes": rows,
    }
    out = Path(args.out) if args.out else ROOT / "artifacts" / f"m7_{args.condition}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    ep_out = Path(args.episodes_out) if args.episodes_out else out.with_name(f"m7_{args.condition}_episodes.jsonl")
    with ep_out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"{args.condition}: {k}/{n} success ({k / n if n else 0:.3f}), "
        f"Wilson95={summary['wilson_95']}, safety={safety} "
        f"(upper95={summary['safety_upper_95']:.3f}), "
        f"mirror={summary['mirror']['rate']:.3f}, non_mirror={summary['non_mirror']['rate']:.3f}, "
        f"wall={summary['wall_time_s']:.1f}s"
    )
    print(f"wrote {out} and {ep_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
