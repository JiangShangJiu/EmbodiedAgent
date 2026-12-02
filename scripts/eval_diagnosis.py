#!/usr/bin/env python3
"""Evaluate ``diagnose_failure()`` / ``classify_failure()`` on the labelled failure corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_agent.agent.diagnosis import classify_failure  # noqa: E402

DEFAULT_CORPUS = ROOT / "benchmarks" / "diagnosis_corpus.jsonl"


def evaluate_corpus(corpus_path: Path = DEFAULT_CORPUS) -> dict:
    rows = [
        json.loads(line)
        for line in corpus_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = sorted({r["expected_category"] for r in rows} | {classify_failure(r["failure"]).category for r in rows})
    idx = {lbl: i for i, lbl in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    misclassified = []
    gen_tp = gen_fp = gen_fn = gen_tn = 0

    for row in rows:
        gold = row["expected_category"]
        pred_diag = classify_failure(row["failure"])
        pred = pred_diag.category
        matrix[idx[gold]][idx[pred]] += 1
        if pred != gold:
            misclassified.append({"id": row["id"], "expected": gold, "predicted": pred})
        exp_gen = bool(row.get("expected_needs_generation", gold == "skill_gap"))
        got_gen = bool(pred_diag.needs_skill_generation)
        if exp_gen and got_gen:
            gen_tp += 1
        elif not exp_gen and got_gen:
            gen_fp += 1
        elif exp_gen and not got_gen:
            gen_fn += 1
        else:
            gen_tn += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    for i, lbl in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(len(labels)) if r != i)
        fn = sum(matrix[i][c] for c in range(len(labels)) if c != i)
        support = sum(matrix[i])
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[lbl] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if support > 0:
            f1s.append(f1)

    total = len(rows)
    correct = sum(matrix[i][i] for i in range(len(labels)))
    return {
        "corpus": str(corpus_path),
        "n_cases": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "labels": labels,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "skill_gap_binary": {
            "tp": gen_tp,
            "fp": gen_fp,
            "fn": gen_fn,
            "tn": gen_tn,
        },
        "misclassified": misclassified,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "diagnosis_confusion_matrix.json"))
    args = parser.parse_args()

    res = evaluate_corpus(Path(args.corpus))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"diagnosis corpus n={res['n_cases']} accuracy={res['accuracy']:.4f} "
        f"macro_f1={res['macro_f1']:.4f} categories={len(res['labels'])}"
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
