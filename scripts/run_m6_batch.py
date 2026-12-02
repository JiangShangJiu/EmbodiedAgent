#!/usr/bin/env python3
"""Run M6 independent agent runs as separate processes, in parallel.

Each child is a fresh process with a fresh registry, scene and LLM context
(the task book's run definition).  Example:

    bash -ic 'PYTHONPATH=src python3 scripts/run_m6_batch.py --runs 30 --parallel 4'

Use --fast for a cheaper pilot (L0–L2.5 + feedback only).  The default is the
full L0–L3 gate, including confirmation SPRT.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_agent.agent.isolation import wrap_isolated_command  # noqa: E402


def _find_summary(run_dir: Path) -> dict | None:
    paths = sorted(run_dir.glob("*/summary.json"))
    if not paths:
        return None
    try:
        return json.loads(paths[-1].read_text(encoding="utf-8"))
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--thinking", choices=("enabled", "disabled"), default="disabled")
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-revisions", type=int, default=5)
    parser.add_argument("--n-feedback", type=int, default=10)
    parser.add_argument("--max-confirmation", type=int, default=100)
    parser.add_argument(
        "--validation-levels",
        default="l0,l1,l2,l2.5,l3-feedback,l3-confirmation",
    )
    parser.add_argument("--timeout-per-run", type=int, default=1800)
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts" / "m6_batch"))
    parser.add_argument("--resume", action="store_true", help="skip run_NN dirs with a summary")
    parser.add_argument(
        "--isolate-oracle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run each worker in an OS mount-namespace hiding oracle_skills and holdout",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_m6.py"),
        "--runs", "1",
        "--model", args.model,
        "--thinking", args.thinking,
        "--max-steps", str(args.max_steps),
        "--max-revisions", str(args.max_revisions),
        "--n-feedback", str(args.n_feedback),
        "--max-confirmation", str(args.max_confirmation),
        "--validation-levels", args.validation_levels,
    ]
    if args.fast:
        base_cmd.append("--fast")

    pending = []
    for i in range(args.runs):
        run_dir = out_dir / f"run_{i:02d}"
        if args.resume and _find_summary(run_dir) is not None:
            print(f"[{i:02d}] already complete; skipping")
            continue
        pending.append(i)

    running: list[dict] = []
    rows: list[dict] = []
    completed = 0
    t0 = time.time()
    while pending or running:
        while pending and len(running) < max(1, args.parallel):
            i = pending.pop(0)
            run_dir = out_dir / f"run_{i:02d}"
            run_dir.mkdir(parents=True, exist_ok=True)
            log_path = run_dir / "run.log"
            raw_cmd = base_cmd + ["--seed", str(args.seed_base + i), "--out-dir", str(run_dir)]
            if args.isolate_oracle:
                cmd, child_env, mech = wrap_isolated_command(raw_cmd)
            else:
                cmd, child_env, mech = raw_cmd, os.environ.copy(), "disabled"
            log = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=child_env,
            )
            running.append(
                {"i": i, "proc": proc, "run_dir": run_dir, "log": log, "start": time.time()}
            )
            print(f"[{i:02d}] started pid={proc.pid} isolation={mech}")

        time.sleep(2)
        for entry in list(running):
            proc: subprocess.Popen = entry["proc"]
            timed_out = time.time() - entry["start"] > args.timeout_per_run
            if proc.poll() is None and not timed_out:
                continue
            if proc.poll() is None and timed_out:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except Exception:
                    proc.kill()
            entry["log"].close()
            running.remove(entry)
            summary = _find_summary(entry["run_dir"])
            if summary is None:
                row = {
                    "i": entry["i"],
                    "outcome": "missing_summary",
                    "registered": False,
                    "execution_success": False,
                    "revisions": 0,
                    "llm_calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cost_cny": 0.0,
                    "wall_time_s": 0.0,
                    "run_dir": str(entry["run_dir"]),
                }
            else:
                row = {
                    "i": entry["i"],
                    "outcome": summary.get("outcome"),
                    "registered": bool(summary.get("registered")),
                    "execution_success": bool(summary.get("execution_success")),
                    "revisions": int(summary.get("revisions", 0)),
                    "llm_calls": int(summary.get("llm_calls", 0)),
                    "prompt_tokens": int(summary.get("prompt_tokens", 0)),
                    "completion_tokens": int(summary.get("completion_tokens", 0)),
                    "cost_cny": float(summary.get("cost_cny", 0.0)),
                    "wall_time_s": float(summary.get("wall_time_s", 0.0)),
                    "run_dir": str(entry["run_dir"]),
                }
            rows.append(row)
            completed += 1
            print(
                f"[{entry['i']:02d}] done outcome={row['outcome']} "
                f"registered={row['registered']} exec={row['execution_success']} "
                f"rev={row['revisions']} cost={row['cost_cny']:.4f} "
                f"({completed}/{args.runs})"
            )

    rows.sort(key=lambda r: r["i"])
    aggregate = {
        "runs": len(rows),
        "success": sum(1 for r in rows if r["execution_success"]),
        "registered": sum(1 for r in rows if r["registered"]),
        "outcome_success": sum(1 for r in rows if r["outcome"] == "success"),
        "mean_revisions": sum(r["revisions"] for r in rows) / len(rows) if rows else 0.0,
        "mean_llm_calls": sum(r["llm_calls"] for r in rows) / len(rows) if rows else 0.0,
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "total_completion_tokens": sum(r["completion_tokens"] for r in rows),
        "total_cost_cny": sum(r["cost_cny"] for r in rows),
        "wall_time_s": time.time() - t0,
        "fast": bool(args.fast),
        "validation_levels": args.validation_levels,
        "model": args.model,
        "thinking": args.thinking,
        "rows": rows,
    }
    (out_dir / "batch_summary.json").write_text(
        json.dumps(aggregate, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"batch: runs={aggregate['runs']} exec_success={aggregate['success']} "
        f"registered={aggregate['registered']} mean_rev={aggregate['mean_revisions']:.2f} "
        f"tokens={aggregate['total_prompt_tokens']}+{aggregate['total_completion_tokens']} "
        f"cost_cny={aggregate['total_cost_cny']:.4f} wall={aggregate['wall_time_s']:.0f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
