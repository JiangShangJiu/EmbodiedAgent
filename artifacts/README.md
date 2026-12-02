# Artifacts

## Showcase Videos (960×540, 30 fps, H.264)

| File | Content |
| --- | --- |
| `showcase_m1_m7.mp4` | Title card + M2 push + T1 M6 Release + T1 No-Coordination slip fail + T1 single-arm fail + T2 insertion |
| `t1_m6_generated_release.mp4` | Real M6 LLM-synthesized `bimanual_tray_carry v0.1.2` (`run_02`) execution with live slip/force HUD and Release |
| `t1_no_coordination_failure.mp4` | Smoothed Cartesian `no-coordination` ablation failing via genuine grasp slip (`> 5.0 mm`, `SafetyStop`) |
| `m2_single_arm_push.mp4` | M2 single-arm push Oracle moving non-graspable `disk` into target region (`max_force <= 5.0 N`) |
| `showcase_dual_arm.mp4` | Earlier T1 Oracle success + T1 single-arm failure + T2 insertion showcase |
| `t1_bimanual_carry_success.mp4` | Scripted dual-arm Oracle tray co-carry |
| `t1_single_arm_failure.mp4` | Single-arm baseline (right arm disabled); tray never lifts (grip slip) |
| `t2_hold_and_insert.mp4` | One arm holds the suspended slotted receptacle, the other inserts the 90 mm peg |
| `m1_dual_panda.mp4` | Earlier M1 scene settle/orbit clip |

Regenerate videos and 300 DPI PNG / SVG charts:

```bash
PYTHONPATH=src python3 scripts/render_demo.py --mode new-showcase
PYTHONPATH=src python3 scripts/make_figures.py
```

## Publication Figures (`artifacts/figures/`)

| File | Description |
| --- | --- |
| `fig1_architecture.{png,svg}` | End-to-end LLM-Modulo architecture, `bwrap` isolation, L0–L3 funnel, and 500 Hz HQP-lite loop |
| `fig2_ablation_matrix.{png,svg}` | 13-condition T1 ablation matrix (`n=60`), T2 `MaintainConstraint` ON/OFF (`n=20`), and Random DSL comparison |
| `fig3_holdout_and_telemetry.{png,svg}` | Frozen holdout (`n=100`) task/release rates plus episode-level slip and internal-force distributions |
| `fig4_m6_diagnosis_and_batch.{png,svg}` | `diagnose_failure()` 9×9 confusion matrix (`42/42`) and 30-run independent M6 batch telemetry |
| `fig5_video_keyframes.png` | Multi-scenario MuJoCo simulation keyframe sheet |

## Evaluation & Reproducibility Outputs

| File | Content |
| --- | --- |
| `eval_m5_oracle.json` / `eval_m5_single_arm.json` | M5 Oracle SPRT (`24/24`) and single-arm baseline (`0/50`) |
| `diagnosis_confusion_matrix.json` | M6 42-case / 9-class diagnosis confusion matrix (`1.000` accuracy / macro-F1) |
| `m6_batch/batch_summary.json` | 30 independent full-gate M6 runs: `30/30` registered & executed, mean `3.8` revisions, `¥1.8002` |
| `m6_release_registered/registry/` | Exported Release-complete registered skill (`bimanual_tray_carry v0.1.2` from `run_02`) |
| `ablation_summary.json` & `ablations/` | M7 independent sealed ablation matrix (`n=60` T1, `n=20` T2, random DSL) + Holm-corrected McNemar tests |
| `m7_generated_release.json` / `m7_oracle.json` / `m7_generated.json` / `m7_no_coordination.json` / `m7_single_arm.json` | Sealed 100-scene holdout evaluations (`92/100`, `92/100`, `91/100` Goal / `0/100` Release, `0/100`, `0/100`) |
| `m7_holdout_comparisons.json` | Paired exact McNemar + Holm–Bonferroni comparisons on the holdout set |
| `repro_bundle/` | Pinned runtime versions, SHA256 hashes, seed tree, prompt/schema hashes, and log schemas |

Sealed datasets reside under `benchmarks/holdout/` and `benchmarks/ablation/`, with holdout reads logged in `benchmarks/holdout/ACCESS_LOG.md`.
