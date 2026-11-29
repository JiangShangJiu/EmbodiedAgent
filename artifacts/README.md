# Artifacts

## Videos (960×540, 30 fps, H.264)

| File | Content |
| --- | --- |
| `showcase_dual_arm.mp4` | title card + T1 success + T1 single-arm failure + T2 insertion |
| `t1_bimanual_carry_success.mp4` | scripted dual-arm tray co-carry; live tilt / relative pose / internal force / sync HUD; SUCCESS card |
| `t1_single_arm_failure.mp4` | single-arm baseline (right arm disabled); tray never lifts (grip slip); FAIL card |
| `t2_hold_and_insert.mp4` | one arm holds the suspended slotted receptacle, the other inserts the 90 mm peg; SUCCESS card |
| `m1_dual_panda.mp4` | earlier M1 pipeline clip (scene/settle/orbit) |

Regenerate with:

```bash
MUJOCO_GL=glfw PYTHONPATH=src python3 scripts/render_demo.py --mode all
```

## M5 evaluation outputs

| File | Content |
| --- | --- |
| `eval_m5_oracle.json` | Oracle `bimanual_carry` feedback 10 + SPRT confirmation (max 100): Wilson CI, safety bound, SPRT decision, per-episode metrics |
| `eval_m5_oracle_episodes.jsonl` | per-episode rows (split, scene_id, seed, mass/friction/noise, passed, metrics) |
| `eval_m5_single_arm.json` | single-arm baseline 0/50, failure modes (slip vs safety stop), Wilson upper bound |

## M6 agent pilot

| File | Content |
| --- | --- |
| `m6_pilot_success_summary.json` | curated result of the successful real DeepSeek pilot: outcome, revisions, tokens, cost, domain versions, execution metrics |
| `m6_generated_skill.yaml` | the LLM-generated `bimanual_cohoid_carry` v0.1.4 DSL skill (fast/partial pilot) |
| `m6_pilot4/20261129_175556_00/` | full event log (prompts/responses/tool calls), run summary and registry for that pilot |
| `m6_full/` | full L0–L3 (including confirmation SPRT) real run when present |

## M6 acceptance batch and M7 holdout results

| File | Content |
| --- | --- |
| `m6_batch/batch_summary.json` | 30 independent full-gate runs: 30/30 registered + executed, mean 3.8 revisions, ¥1.8002, 4,932 s; per-run rows |
| `m7_generated.json` / `m7_generated_episodes.jsonl` | generated skill on 100 sealed holdout scenes: 91/100, Wilson [0.838,0.952], 3 safety stops |
| `m7_oracle.json` / episodes | Oracle reference: 92/100 |
| `m7_single_arm.json` / episodes | single-arm mask: 0/100 |
| `m7_no_coordination.json` / episodes | no-coordination ablation: 0/100 |
| `m7_*_episodes.jsonl` | per-scene rows with perturbation, result, failure type and metrics |

The holdout is sealed under `benchmarks/holdout/`; access is recorded in
`benchmarks/holdout/ACCESS_LOG.md`.  The sealed scenes/manifest were not
modified.
