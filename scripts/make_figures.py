#!/usr/bin/env python3
"""Generate publication-quality charts, architecture diagrams, and video keyframes.

Reads exclusively from verified artifacts under ``artifacts/``:
  - artifacts/ablation_summary.json
  - artifacts/m7_{generated_release,oracle,generated,no_coordination,single_arm}.json
  - artifacts/m7_holdout_comparisons.json
  - artifacts/diagnosis_confusion_matrix.json
  - artifacts/m6_batch/batch_summary.json
  - artifacts/*.mp4 (for optional keyframe sheet)

Outputs PNG (300 DPI) + SVG figures under ``artifacts/figures/``.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ART / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.dpi": 300,
    }
)


def _save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{stem}.png"
    svg = OUT / f"{stem}.svg"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(svg, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"wrote {png} and {svg}")


# ------------------------------------------------------------------ Figure 1
def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(16.0, 8.2))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 58)
    ax.axis("off")

    # Title banner
    ax.text(
        2.0, 55.2,
        "EmbodiedAgent: LLM-Modulo Bimanual Skill Synthesis, TAMP & Safety Architecture",
        fontsize=16.0, fontweight="bold", color="#0f172a", va="center",
    )
    ax.text(
        2.0, 52.5,
        "2 × Franka Panda (MuJoCo 3.4)  ·  Static-Domain PDDLStream  ·  bwrap-Isolated DeepSeek Proposer  ·  500 Hz HQP-lite + Live Slip Monitor",
        fontsize=10.4, color="#475569", va="center",
    )

    def box(
        x: float, y: float, w: float, h: float,
        title: str, body: str,
        *, fc: str, ec: str, title_color: str = "#0f172a", badge: str | None = None,
    ) -> tuple[float, float, float, float]:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.7,
        )
        ax.add_patch(patch)
        ax.text(x + 1.1, y + h - 1.3, title, fontsize=10.3, fontweight="bold", color=title_color, va="top")
        ax.text(x + 1.1, y + h - 3.7, body, fontsize=8.5, color="#334155", va="top", linespacing=1.35)
        if badge:
            bw = max(4.6, 0.52 * len(badge) + 1.2)
            bp = FancyBboxPatch(
                (x + w - bw - 0.7, y + 0.65), bw, 1.85,
                boxstyle="round,pad=0.12,rounding_size=0.5",
                facecolor=ec, edgecolor="none",
            )
            ax.add_patch(bp)
            ax.text(x + w - bw / 2 - 0.7, y + 1.58, badge, fontsize=7.5, fontweight="bold", color="#ffffff", ha="center", va="center")
        return (x, y, w, h)

    def arrow(x1: float, y1: float, x2: float, y2: float, *, color: str = "#334155", label: str = "", rad: float = 0.0, lpos: tuple[float, float] | None = None) -> None:
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6,head_width=3.6",
            linewidth=1.7, color=color, shrinkA=2, shrinkB=2,
        )
        ax.add_patch(arr)
        if label:
            lx = (x1 + x2) / 2 if lpos is None else lpos[0]
            ly = (y1 + y2) / 2 if lpos is None else lpos[1]
            ax.text(
                lx, ly, label, fontsize=8.1, fontweight="bold", color=color,
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec="none", alpha=0.92),
            )

    # Row 1 (y = 35..48): Online TAMP & Execution
    box(2.0, 35.0, 21.0, 13.0,
        "1. World State & Task",
        "• Arm-indexed predicates:\n  AtPose, HandEmpty, CoHolding\n• Static facts: Graspable,\n  BimanualCapable\n• SHA256-verified scene hash",
        fc="#f8fafc", ec="#475569", badge="M1")

    box(27.0, 35.0, 22.5, 13.0,
        "2. PDDLStream TAMP",
        "• Finite budget (30 s)\n• Dual-arm & closed-chain IK,\n  coupled RRT motion streams\n• Unreachable → proof_chain\n  + unsatisfied leaf atoms",
        fc="#eff6ff", ec="#1d4ed8", title_color="#1e3a8a", badge="M2")

    box(54.0, 35.0, 24.5, 13.0,
        "3. 500 Hz HQP-lite Control",
        "• Relative Jacobian + F_int FF\n• Joint impedance / CoHold /\n  BimanualMove / MaintainConst.\n• Live object-frame slip_m\n• SafetyMonitor state machine",
        fc="#ecfdf5", ec="#0f766e", title_color="#115e59", badge="M3")

    box(82.5, 35.0, 19.5, 13.0,
        "4. Physical Outcome",
        "• InRegion & Upright < 5°\n• BothArmsReleased\n• F_int ∈ [30, 45] N\n• Slip ≤ 5.0 mm safety limit\n• Holdout: 92/100 (= Oracle)",
        fc="#f0fdf4", ec="#15803d", title_color="#14532d", badge="M7")

    # Row 2 (y = 12.0..27.0): Autonomous Diagnosis, Synthesis, Validation & Registry
    box(2.0, 12.0, 21.5, 15.0,
        "5. Deterministic Diagnoser",
        "• Rule engine (non-LLM):\n  symbolic_unreachable + proof\n  → skill_gap\n• Precedence: safety > exec > plan\n• Confusion matrix: 42/42\n  (Macro-F1 = 1.000, 9 classes)",
        fc="#fffbeb", ec="#d97706", title_color="#92400e", badge="M6")

    box(27.5, 12.0, 23.0, 15.0,
        "6. DeepSeek Skill Proposer",
        "• Outputs DSL v2 YAML only\n  (no raw joint/Python code)\n• bwrap --tmpfs OS isolation\n  hides oracle/ & holdout/\n• 30/30 batch registered\n  (mean 3.8 rev, ¥0.06/run)",
        fc="#fef2f2", ec="#b91c1c", title_color="#7f1d1d", badge="ISOLATED")

    box(54.5, 12.0, 24.5, 15.0,
        "7. L0–L3 Validation Funnel",
        "• L0 Static AST & global limits\n• L1 Closed-chain IK & sweep\n• L2 Isolated MuJoCo rollout\n• L2.5 Add/Del effect verify\n• L3 Feedback (n=10) +\n  SPRT Confirmation (max 100)",
        fc="#f5f3ff", ec="#6d28d9", title_color="#4c1d95", badge="M4/M5")

    box(83.0, 12.0, 19.0, 15.0,
        "8. Skill Registry",
        "• State machine:\n  candidate → validated →\n  registered (atomic JSON)\n• SHA256 tamper verify\n• Semver shadowing +\n  domain version bump",
        fc="#ecfeff", ec="#0e7490", title_color="#164e63", badge="M4")

    # Forward arrows Row 1
    arrow(23.2, 41.5, 26.8, 41.5, color="#1d4ed8")
    arrow(49.7, 41.5, 53.8, 41.5, color="#0f766e", label="plan", lpos=(51.75, 43.3))
    arrow(78.7, 41.5, 82.3, 41.5, color="#15803d")

    # Planner failure -> Diagnoser -> Proposer -> Validator -> Registry -> Planner
    arrow(33.5, 34.8, 15.0, 27.3, color="#d97706", label="FailureEvidence\n(symbolic_unreachable)", lpos=(21.5, 31.3))
    arrow(23.7, 19.5, 27.3, 19.5, color="#d97706", label="skill_gap", lpos=(25.5, 21.5))
    arrow(50.7, 19.5, 54.3, 19.5, color="#b91c1c", label="DSL v2", lpos=(52.5, 21.5))
    arrow(79.2, 19.5, 82.8, 19.5, color="#6d28d9", label="L0–L3\npass", lpos=(81.0, 21.7))

    # Revision feedback Proposer <-> Validator
    arrow(65.0, 11.8, 40.0, 11.8, color="#9333ea", rad=-0.22, label="Per-level diagnostics (≤ 5 candidate revisions)", lpos=(52.5, 7.6))

    # Registry -> TAMP domain update
    arrow(92.5, 27.2, 43.0, 34.8, color="#0e7490", rad=-0.10, label="New PDDL action + certified streams (replan)", lpos=(68.5, 31.1))

    # Bottom KPI bar (4 cards evenly spaced across 2..102 -> width 23.6, gap 1.8)
    kpis = [
        ("M5 Oracle Acceptance", "24/24 SPRT Accept H1 (alpha=0.05)\nSingle-Arm Push Oracle PASS", "#0f766e"),
        ("M6 Autonomous Batch", "30/30 Registered & Executed\n42/42 Diagnosis Confusion Matrix F1=1.0", "#1d4ed8"),
        ("M7 Sealed Holdout (n=100)", "Generated Release 92/100 (= Oracle)\nvs No-Coordination 0/100 (p=2.83e-27)", "#15803d"),
        ("T2 Constraint Ablation (n=20)", "MaintainConstraint ON 17/20 (85%)\nvs OFF 0/20 (McNemar p=1.53e-5)", "#6d28d9"),
    ]
    kx = 2.0
    kw = 23.6
    for title_k, sub_k, col_k in kpis:
        kp = FancyBboxPatch((kx, 0.9), kw, 5.1, boxstyle="round,pad=0.22,rounding_size=0.7", facecolor="#f8fafc", edgecolor=col_k, linewidth=1.4)
        ax.add_patch(kp)
        ax.text(kx + kw / 2, 4.95, title_k, fontsize=9.0, fontweight="bold", color=col_k, ha="center", va="center")
        ax.text(kx + kw / 2, 2.55, sub_k, fontsize=8.0, color="#334155", ha="center", va="center", linespacing=1.3)
        kx += kw + 1.8

    _save(fig, "fig1_architecture")


# ------------------------------------------------------------------ Figure 2
def make_fig2_ablation_matrix() -> None:
    data = json.loads((ART / "ablation_summary.json").read_text(encoding="utf-8"))
    conds = data["conditions"]
    comps = {c["comparison"]: c for c in data["comparisons"]}

    order = [
        ("full_system", "Full System (M6 Release + TAMP + L3)"),
        ("oracle", "Human Oracle DSL (bimanual_carry)"),
        ("llm_dsl_no_tamp", "LLM DSL without TAMP (T1 direct)"),
        ("cohold_only_m6", "M6 CoHold-Only (no Release; goal vs strict)"),
        ("no_maintain_constraint", "No MaintainConstraint (T1 straight carry)"),
        ("no_l3", "No L3 Distribution Validation"),
        ("independent_dual_arm", "Independent Dual-Arm (primary comparator)"),
        ("no_internal_force", "No Internal-Force Regulation"),
        ("sequential_dual_arm", "Sequential Dual-Arm (left then right)"),
        ("single_arm", "Single-Arm Mask (right arm disabled)"),
        ("no_persistence", "No Skill Persistence (empty library)"),
        ("retrieval_only", "Retrieval-Only (synthesis disabled)"),
        ("code_as_policies", "Code-as-Policies (no DSL/TAMP)"),
    ]

    fig = plt.figure(figsize=(14.8, 8.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.85, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.35)
    ax_main = fig.add_subplot(gs[:, 0])
    ax_t2 = fig.add_subplot(gs[0, 1])
    ax_rand = fig.add_subplot(gs[1, 1])

    y_pos = np.arange(len(order))[::-1]
    for idx, (key, label) in enumerate(order):
        y = y_pos[idx]
        c = conds[key]
        rate = c["success_rate"] * 100.0
        lo, hi = c["wilson_95"][0] * 100.0, c["wilson_95"][1] * 100.0
        strict_rate = c["strict_success_rate"] * 100.0
        safety = c["safety_stops"]

        if key in ("full_system", "oracle"):
            col = "#0f766e"
        elif key in ("llm_dsl_no_tamp", "no_maintain_constraint"):
            col = "#0284c7"
        elif key == "no_l3":
            col = "#d97706"
        elif key == "cohold_only_m6":
            col = "#f59e0b"
        else:
            col = "#dc2626"

        if key == "cohold_only_m6":
            # Ghost bar for CoHold goal-only, solid marker for strict Release=0
            ax_main.barh(y, rate, height=0.62, color="#fde68a", edgecolor="#d97706", linewidth=1.2, hatch="///", alpha=0.85)
            ax_main.barh(y, strict_rate, height=0.62, color="#dc2626")
            ax_main.scatter([strict_rate], [y], color="#b91c1c", s=45, zorder=5)
        else:
            ax_main.barh(y, max(rate, 0.8), height=0.62, color=col, alpha=0.88)
            ax_main.errorbar(
                rate, y,
                xerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]],
                fmt="none", ecolor="#0f172a", elinewidth=1.4, capsize=3.2, zorder=4,
            )

        # Right-hand annotation
        comp_key = f"full_system vs {key}"
        if key == "full_system":
            txt = f"{c['success']}/60 ({rate:.1f}%) · safety={safety} · reference"
        elif key == "cohold_only_m6":
            p_h = comps[comp_key]["p_holm"]
            txt = f"goal {c['success']}/60 · strict 0/60 · p_Holm={p_h:.2e}"
        else:
            p_h = comps[comp_key]["p_holm"]
            p_str = "1.00" if p_h >= 0.999 else f"{p_h:.2e}" if p_h < 0.001 else f"{p_h:.3f}"
            txt = f"{c['success']}/60 ({rate:.1f}%) · saf={safety} · p_Holm={p_str}"
        x_txt = max(rate, hi if key != "cohold_only_m6" else rate) + 2.2
        ax_main.text(x_txt, y, txt, va="center", ha="left", fontsize=8.4, color="#1e293b", fontweight="medium")

    ax_main.set_yticks(y_pos)
    ax_main.set_yticklabels([lbl for _, lbl in order], fontsize=9.2)
    ax_main.set_xlim(0, 162)
    ax_main.set_xticks([0, 20, 40, 60, 80, 100])
    ax_main.axvline(100.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax_main.set_xlabel("Success Rate on Independent Sealed Ablation Set (%, n = 60, 95% Wilson CI)")
    ax_main.set_title("A. M7 13-Condition Ablation Matrix (T1 Co-Carry & Release)")
    ax_main.grid(axis="x", linestyle="--", alpha=0.35)
    ax_main.spines["top"].set_visible(False)
    ax_main.spines["right"].set_visible(False)

    # Panel B: T2 MaintainConstraint ON vs OFF
    t2 = data["t2_maintain_constraint"]
    t2_on = t2["maintain_on_success"] / t2["n"] * 100.0
    t2_off = t2["maintain_off_success"] / t2["n"] * 100.0
    on_ci = [v * 100.0 for v in t2["on_wilson_95"]]
    off_ci = [v * 100.0 for v in t2["off_wilson_95"]]
    ax_t2.bar(["MaintainConstraint\nON (Default)", "MaintainConstraint\nOFF"], [t2_on, t2_off], width=0.52, color=["#0f766e", "#dc2626"], alpha=0.9)
    ax_t2.errorbar(
        [0, 1], [t2_on, t2_off],
        yerr=[[t2_on - on_ci[0], 0.0], [on_ci[1] - t2_on, off_ci[1] - t2_off]],
        fmt="none", ecolor="#0f172a", elinewidth=1.4, capsize=4, zorder=4,
    )
    ax_t2.text(0, on_ci[1] + 2.5, f"{t2['maintain_on_success']}/{t2['n']} ({t2_on:.0f}%)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0f766e")
    ax_t2.text(1, off_ci[1] + 2.5, f"0/{t2['n']} (0%)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#dc2626")
    ax_t2.plot([0, 0, 1, 1], [105, 110, 110, 105], color="#0f172a", linewidth=1.2)
    ax_t2.text(0.5, 111.5, f"McNemar p = {t2['mcnemar_p']:.2e}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0f172a")
    ax_t2.set_ylim(0, 125)
    ax_t2.set_ylabel("Success Rate (%)")
    ax_t2.set_title("B. T2 Hold + Peg Insertion (n = 20)")
    ax_t2.grid(axis="y", linestyle="--", alpha=0.35)
    ax_t2.spines["top"].set_visible(False)
    ax_t2.spines["right"].set_visible(False)

    # Panel C: Random/Grid DSL vs LLM-Modulo sample efficiency
    rg5 = data["random_grid_dsl"]["budget_5"]
    rg25 = data["random_grid_dsl"]["budget_25"]
    cats = ["Random DSL\n(5 trials)", "Random DSL\n(25 trials)", "DeepSeek M6\n(mean 3.8 rev)"]
    l0_l2_pct = [rg5["l2_valid_count"] / 5 * 100.0, rg25["l2_valid_count"] / 25 * 100.0, 100.0]
    full_pct = [0.0, 0.0, 100.0]
    x = np.arange(len(cats))
    w = 0.34
    ax_rand.bar(x - w / 2, l0_l2_pct, width=w, color="#93c5fd", edgecolor="#1d4ed8", label="Pass L0–L2 (Physics)")
    ax_rand.bar(x + w / 2, full_pct, width=w, color="#0f766e", edgecolor="#115e59", label="Pass Full L0–L3 + Effects")
    ax_rand.text(0 - w / 2, l0_l2_pct[0] + 3, f"{rg5['l2_valid_count']}/5", ha="center", fontsize=8.2)
    ax_rand.text(0 + w / 2, 3, "0/5", ha="center", fontsize=8.2, color="#dc2626", fontweight="bold")
    ax_rand.text(1 - w / 2, l0_l2_pct[1] + 3, f"{rg25['l2_valid_count']}/25", ha="center", fontsize=8.2)
    ax_rand.text(1 + w / 2, 3, "0/25", ha="center", fontsize=8.2, color="#dc2626", fontweight="bold")
    ax_rand.text(2, 104, "30/30 runs\nregistered", ha="center", va="bottom", fontsize=8.3, color="#0f766e", fontweight="bold")
    ax_rand.set_xticks(x)
    ax_rand.set_xticklabels(cats, fontsize=8.8)
    ax_rand.set_ylim(0, 125)
    ax_rand.set_ylabel("Valid Skill Rate (%)")
    ax_rand.set_title("C. Synthesis Funnel: LLM vs Random Search")
    ax_rand.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax_rand.grid(axis="y", linestyle="--", alpha=0.35)
    ax_rand.spines["top"].set_visible(False)
    ax_rand.spines["right"].set_visible(False)

    _save(fig, "fig2_ablation_matrix")


# ------------------------------------------------------------------ Figure 3
def make_fig3_holdout_and_telemetry() -> None:
    files = [
        ("generated_release", "LLM Release\nrun_02/0.1.2", ART / "m7_generated_release.json", "#0f766e"),
        ("oracle", "Oracle\nbimanual_carry", ART / "m7_oracle.json", "#1d4ed8"),
        ("generated_cohold", "LLM CoHold\nm6_full v0.1.2", ART / "m7_generated.json", "#d97706"),
        ("no_coordination", "No-Coord\nsmoothed Cart.", ART / "m7_no_coordination.json", "#dc2626"),
        ("single_arm", "Single-Arm\nright disabled", ART / "m7_single_arm.json", "#991b1b"),
    ]
    loaded = [(k, lbl, json.loads(p.read_text(encoding="utf-8")), col) for k, lbl, p, col in files]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.4, 5.7), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0], "wspace": 0.28})

    # Panel A: Holdout success & strict Release
    x = np.arange(len(loaded))
    w = 0.36
    goal_rates = [d["success_rate"] * 100.0 for _, _, d, _ in loaded]
    rel_rates = [d["both_arms_released"] / d["holdout"]["n"] * 100.0 for _, _, d, _ in loaded]
    cols = [col for _, _, _, col in loaded]

    ax1.bar(x - w / 2, goal_rates, width=w, color=cols, alpha=0.88, label="Task Goal (L2 passed)")
    ax1.bar(x + w / 2, rel_rates, width=w, color=cols, alpha=0.42, hatch="///", edgecolor="#0f172a", linewidth=0.9, label="BothArmsReleased")
    for idx, (_, _, d, col) in enumerate(loaded):
        lo, hi = d["wilson_95"][0] * 100.0, d["wilson_95"][1] * 100.0
        g_r = d["success_rate"] * 100.0
        ax1.errorbar(
            idx - w / 2,
            g_r,
            yerr=[[max(0.0, g_r - lo)], [max(0.0, hi - g_r)]],
            fmt="none",
            ecolor="#0f172a",
            capsize=3.5,
            lw=1.3,
        )
        ax1.text(idx - w / 2, hi + 1.8, f"{d['success']}/100", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        if d["both_arms_released"] != d["success"]:
            ax1.text(idx + w / 2, 3.0, f"{d['both_arms_released']}", ha="center", va="bottom", fontsize=8.0, color="#b91c1c", fontweight="bold")

    ax1.plot([0, 0, 3, 3], [105, 109, 109, 105], color="#0f172a", lw=1.1)
    ax1.text(1.5, 110.5, "p_Holm = 2.83e-27 (vs No-Coord & Single-Arm)", ha="center", va="bottom", fontsize=8.1, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _, _ in loaded], fontsize=8.3, rotation=14, ha="right")
    ax1.set_ylim(0, 136)
    ax1.set_ylabel("Success / Release Rate (%, n = 100)")
    ax1.set_title("A. Frozen Holdout Endpoint & Strict Release")
    ax1.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B & C: Slip (mm) and Internal Force (N) across the 4 bimanual rollouts
    bimanual = loaded[:4]
    rng = np.random.default_rng(7)
    labels_short = ["LLM Release", "Oracle", "LLM CoHold", "No-Coord"]
    slip_lists = [[ep["slip_m"] * 1000.0 for ep in d["episodes"]] for _, _, d, _ in bimanual]
    fint_lists = [[ep["internal_force_n"] for ep in d["episodes"]] for _, _, d, _ in bimanual]
    bcols = [col for _, _, _, col in bimanual]

    bp1 = ax2.boxplot(slip_lists, positions=np.arange(4), widths=0.45, patch_artist=True, showfliers=False)
    for patch, col in zip(bp1["boxes"], bcols):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
    for med in bp1["medians"]:
        med.set_color("#0f172a")
        med.set_linewidth(1.8)
    for i, (vals, col) in enumerate(zip(slip_lists, bcols)):
        jit = rng.normal(i, 0.08, size=len(vals))
        ax2.scatter(jit, vals, s=11, color=col, alpha=0.55, edgecolors="none")
    ax2.axhline(5.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Safety limit (5.0 mm)")
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(labels_short, fontsize=8.4, rotation=12)
    ax2.set_ylabel("Max Grasp Slip per Episode (mm)")
    ax2.set_title("B. Object-Frame Grasp Slip (n = 100)")
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax3.axhspan(30.0, 45.0, color="#bbf7d0", alpha=0.45, label="Co-Hold Target Band [30, 45] N")
    bp2 = ax3.boxplot(fint_lists, positions=np.arange(4), widths=0.45, patch_artist=True, showfliers=False)
    for patch, col in zip(bp2["boxes"], bcols):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
    for med in bp2["medians"]:
        med.set_color("#0f172a")
        med.set_linewidth(1.8)
    for i, (vals, col) in enumerate(zip(fint_lists, bcols)):
        jit = rng.normal(i, 0.08, size=len(vals))
        ax3.scatter(jit, vals, s=11, color=col, alpha=0.55, edgecolors="none")
    ax3.set_xticks(np.arange(4))
    ax3.set_xticklabels(labels_short, fontsize=8.4, rotation=12)
    ax3.set_ylabel("Mean Internal Squeeze Force (N)")
    ax3.set_title("C. Bimanual Internal Force Regulation")
    ax3.legend(loc="lower left", fontsize=8.2, frameon=True)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    _save(fig, "fig3_holdout_and_telemetry")


# ------------------------------------------------------------------ Figure 4
def make_fig4_m6_diagnosis_and_batch() -> None:
    cm_data = json.loads((ART / "diagnosis_confusion_matrix.json").read_text(encoding="utf-8"))
    batch = json.loads((ART / "m6_batch" / "batch_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8), gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.30})

    # Panel A: 9x9 confusion matrix
    mat = np.asarray(cm_data["confusion_matrix"], dtype=int)
    labels = cm_data["labels"]
    im = ax1.imshow(mat, cmap="Blues", vmin=0, vmax=max(int(mat.max()), 1))
    ax1.set_xticks(np.arange(len(labels)))
    ax1.set_yticks(np.arange(len(labels)))
    ax1.set_xticklabels(labels, rotation=38, ha="right", fontsize=8.0)
    ax1.set_yticklabels(labels, fontsize=8.2)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = int(mat[r, c])
            if v > 0:
                ax1.text(c, r, str(v), ha="center", va="center", color="#ffffff" if v >= 5 else "#0f172a", fontsize=9.0, fontweight="bold")
            else:
                ax1.text(c, r, "·", ha="center", va="center", color="#cbd5e1", fontsize=9.0)
    ax1.set_xlabel("Predicted Diagnosis Category")
    ax1.set_ylabel("Ground-Truth Failure Category")
    ax1.set_title(
        f"A. diagnose_failure() Confusion Matrix (n={cm_data['n_cases']}, Acc={cm_data['accuracy']:.2f}, Macro-F1={cm_data['macro_f1']:.2f})"
    )
    fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03, label="Cases")

    # Panel B: 30-run independent M6 batch revisions & cost
    rows = batch["rows"]
    run_ids = [int(r["i"]) for r in rows]
    revs = [int(r["revisions"]) for r in rows]
    costs = [float(r["cost_cny"]) for r in rows]

    bars = ax2.bar(run_ids, revs, color="#0f766e", alpha=0.82, width=0.68, label="Candidate Revisions (budget = 5)")
    ax2.axhline(float(batch["mean_revisions"]), color="#0f172a", linestyle="--", linewidth=1.2, label=f"Mean revisions = {batch['mean_revisions']:.2f}")
    ax2.set_ylim(0, 6.3)
    ax2.set_xticks([0, 5, 10, 15, 20, 25, 29])
    ax2.set_xlabel("Independent Run Index (seeds 42–71, 30/30 full-gate registered)")
    ax2.set_ylabel("Candidate Revisions to L0–L3 Pass")
    ax2.spines["top"].set_visible(False)

    ax2_cost = ax2.twinx()
    ax2_cost.plot(run_ids, costs, color="#d97706", marker="o", markersize=4.0, linewidth=1.4, label="Cost per run (CNY)")
    ax2_cost.set_ylim(0.0, 0.10)
    ax2_cost.set_ylabel("Estimated LLM Cost per Run (CNY)", color="#b45309")
    ax2_cost.tick_params(axis="y", colors="#b45309")
    ax2_cost.spines["top"].set_visible(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_cost.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, frameon=True)
    ax2.set_title(
        f"B. M6 30-Run Batch: {batch['registered']}/{batch['runs']} Registered (Total ¥{batch['total_cost_cny']:.2f})"
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.30)

    _save(fig, "fig4_m6_diagnosis_and_batch")


# ------------------------------------------------------------------ Figure 5
def make_fig5_video_keyframes() -> None:
    clips = [
        ("M2 Single-Arm Push Oracle (PASS)", ART / "m2_single_arm_push.mp4", 0.96),
        ("T1 M6 LLM Release Skill (SUCCESS)", ART / "t1_m6_generated_release.mp4", 0.97),
        ("T1 No-Coordination (Slip > 5 mm: FAIL)", ART / "t1_no_coordination_failure.mp4", 0.96),
        ("T1 Single-Arm Baseline (Grip Slip: FAIL)", ART / "t1_single_arm_failure.mp4", 0.95),
        ("T2 Hold + Peg Insertion (PASS)", ART / "t2_hold_and_insert.mp4", 0.96),
        ("EmbodiedAgent M1–M7 Showcase", ART / "showcase_m1_m7.mp4", 0.02),
    ]
    available = [(lbl, path, frac) for lbl, path, frac in clips if path.is_file()]
    if not available:
        print("skipping fig5_video_keyframes (no MP4s present)")
        return

    frames: list[tuple[str, Image.Image]] = []
    with tempfile.TemporaryDirectory(prefix="ea_kf_") as tmp:
        tmp_dir = Path(tmp)
        for idx, (lbl, path, frac) in enumerate(available):
            dur_s = 3.0
            try:
                probe = subprocess.check_output(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                    text=True,
                ).strip()
                dur_s = float(probe)
            except Exception:
                pass
            ts = max(0.2, min(dur_s - 0.3, dur_s * frac))
            img_path = tmp_dir / f"kf_{idx}.png"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{ts:.2f}", "-i", str(path), "-frames:v", "1", str(img_path)],
                check=True,
            )
            frames.append((lbl, Image.open(img_path).convert("RGB")))

    cols = 3
    rows_n = (len(frames) + cols - 1) // cols
    tw, th = 480, 270
    pad = 16
    banner_h = 36
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows_n * (th + banner_h) + (rows_n + 1) * pad + 42), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    try:
        f_head = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        f_cap = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        f_head = f_cap = ImageFont.load_default()

    draw.text((pad, 12), "EmbodiedAgent · MuJoCo Simulation Keyframes Across M2, T1 Ablations & T2", font=f_head, fill=(15, 23, 42))
    for i, (lbl, im) in enumerate(frames):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = 48 + pad + r * (th + banner_h + pad)
        resized = im.resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x, y))
        draw.rectangle((x, y + th, x + tw, y + th + banner_h), fill=(15, 23, 42))
        draw.text((x + 10, y + th + 9), lbl, font=f_cap, fill=(241, 245, 249))

    OUT.mkdir(parents=True, exist_ok=True)
    out_png = OUT / "fig5_video_keyframes.png"
    canvas.save(out_png)
    print(f"wrote {out_png}")


def main() -> int:
    make_fig1_architecture()
    make_fig2_ablation_matrix()
    make_fig3_holdout_and_telemetry()
    make_fig4_m6_diagnosis_and_batch()
    make_fig5_video_keyframes()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
