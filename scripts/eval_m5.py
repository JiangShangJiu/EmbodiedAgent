#!/usr/bin/env python3
"""M5 Oracle acceptance: run bimanual_carry across feedback and confirmation splits.

Example:
    PYTHONPATH=src python3 scripts/eval_m5.py \
        --n-feedback 10 --n-confirmation 100 --use-sprt \
        --out artifacts/eval_m5_oracle.json \
        --episodes-out artifacts/eval_m5_oracle_episodes.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_agent.config import GlobalLimits, SceneConfig  # noqa: E402
from embodied_agent.environment.dual_panda import DualPandaConfig  # noqa: E402
from embodied_agent.skills.compiler import StaticCompiler  # noqa: E402
from embodied_agent.skills.loader import load_skill  # noqa: E402
from embodied_agent.skills.samplers import SAMPLER_CATALOG  # noqa: E402
from embodied_agent.validation.l3_distribution import L3Result, validate_l3_distribution  # noqa: E402


def _print_summary(split: str, res: L3Result) -> None:
    lo, hi = res.wilson_95_ci
    print(
        f"[{split}] episodes={res.n_episodes} success={res.n_success} "
        f"rate={res.success_rate:.3f} Wilson95=[{lo:.3f},{hi:.3f}] "
        f"safety_stops={res.safety_stops} CP_upper={res.safety_upper_95:.3f}"
    )
    if res.sprt_decision is not None:
        d = res.sprt_decision
        print(
            f"[{split}] SPRT decision={d.decision} llr={d.llr:.3f} "
            f"n={d.n} k={d.k} (thresholds {d.lower_bound:.3f} / {d.upper_bound:.3f})"
        )
    print(
        f"[{split}] mean_rel_pose_err={res.mean_rel_pose_error_m * 1000:.2f} mm "
        f"mean_internal_force={res.mean_internal_force_n:.2f} N "
        f"min_arm_distance={res.min_arm_distance_m:.3f} m "
        f"max_tilt={res.max_tilt_deg:.2f} deg elapsed={res.elapsed_s:.1f}s"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skill", default=str(ROOT / "benchmarks" / "oracle_skills" / "bimanual_carry.yaml"))
    parser.add_argument("--split", choices=("feedback", "confirmation", "both"), default="both")
    parser.add_argument("--n-feedback", type=int, default=10)
    parser.add_argument("--n-confirmation", type=int, default=60)
    parser.add_argument("--use-sprt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-tamp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-pass-rate", type=float, default=0.80)
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "eval_m5_oracle.json"))
    parser.add_argument("--episodes-out", default=str(ROOT / "artifacts" / "eval_m5_oracle_episodes.jsonl"))
    args = parser.parse_args()

    limits = GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    compiler = StaticCompiler(limits, SAMPLER_CATALOG)
    compiled = compiler.compile(load_skill(args.skill))

    splits = ("feedback", "confirmation") if args.split == "both" else (args.split,)
    report: dict[str, object] = {
        "skill": compiled.skill.name,
        "version": compiled.skill.version,
        "skill_path": str(Path(args.skill).resolve()),
        "seed": args.seed,
        "use_tamp": args.use_tamp,
        "min_pass_rate": args.min_pass_rate,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "splits": {},
    }

    all_episodes: list[dict[str, object]] = []
    for split in splits:
        t0 = time.time()
        res = validate_l3_distribution(
            compiled,
            cfg,
            limits,
            scene,
            mode=split,
            n_feedback=args.n_feedback,
            max_confirmation=args.n_confirmation,
            use_sprt=args.use_sprt,
            seed=args.seed,
            min_pass_rate=args.min_pass_rate,
            target_object="tray",
            use_tamp=args.use_tamp,
        )
        _print_summary(split, res)
        report["splits"][split] = dataclasses.asdict(res)
        report["splits"][split]["wall_time_s"] = time.time() - t0
        for ep in res.episodes:
            all_episodes.append({"split": split, **ep})

    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    ep_out = Path(args.episodes_out)
    ep_out.parent.mkdir(parents=True, exist_ok=True)
    with ep_out.open("w", encoding="utf-8") as f:
        for ep in all_episodes:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    print(f"wrote {out} and {ep_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
