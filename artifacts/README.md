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

The holdout is **not** in this folder; it is sealed under `benchmarks/holdout/`
and must remain unread until M7.
