# M6 Implementation Status — LLM Skill-Gap Diagnosis & Synthesis

**Date:** 2026-11-29
**Status:** tool/prompt/loop implemented and tested; two real DeepSeek runs
completed the full diagnosis → synthesis → validation → registration → replan →
execute loop, including one run through the **full L0–L3 confirmation SPRT
gate**.  The 30–50 independent-run acceptance batch is still open.

## Architecture

| File | Responsibility |
| --- | --- |
| `agent/tools.py` | The eight §3.1 tools: `get_world_state`, `get_available_skills`, `plan_task`, `execute_plan`, `diagnose_failure`, `generate_skill`, `validate_skill`, `register_skill`; JSON schemas; per-level validation error capture; main-scene state-hash check. |
| `agent/diagnosis.py` | Deterministic failure classification (skill_gap / sampler_inadequate / resample / replan / reallocate / change_coordination / recover / revise_candidate / fix_model).  The LLM may explain the evidence but cannot override the category. |
| `agent/prompts.py` | System prompt with the DSL v2 format, static-only stream domain rule, bimanual pre-grasp/Cohold/BimanualMove field rules, sampler catalog, predicate table, budgets, and only the single-arm Pick example.  No oracle or target-skill content. |
| `agent/llm.py` | OpenAI-compatible DeepSeek client (default `deepseek-flash`): temperature 0, seed, thinking toggle, request-id/fingerprint/usage capture, cache-aware CNY cost estimate; plus `ScriptedLLM` for tests. |
| `agent/loop.py` | Bounded tool loop: max steps, max candidate revisions, JSONL event log, empty-response nudge, token/cost/request-id accounting, final execution-based outcome. |
| `scripts/run_m6.py` | Fresh registry + scene per run; `--mock`, `--fast`, full-validation modes; aggregate `runs_summary.json`. |

The initial library exposes only the built-in single-arm `pick`/`place`
actions; `plan_task` uses `include_bimanual=False`, so the tray is
symbolically unreachable until a generated skill is registered.

## Full-gate real DeepSeek run (success)

Run: `artifacts/m6_full/20261129_175950_00` (full L0/L1/L2/L2.5/L3-feedback/
L3-confirmation; full validation record required for registration).

- Outcome: **success**; registered and executed.
- Model: `deepseek-flash`, thinking disabled, temperature 0, seed 42.
- 13 LLM calls, 13 tool calls, **3 candidate revisions** (budget 5).
- Tokens: 217,271 prompt + 7,138 completion; estimated cost **¥0.0567**.
- Wall time: 706.7 s (includes 10 feedback + confirmation SPRT episodes).
- Validation: **all requested levels passed**, including L3-confirmation;
  `marked_validated=True`; main-scene state hash unchanged.
- Domain version: `d0001` → `d0002`.
- Generated skill: `bimanual_tray_carry` v0.1.2 (registered).
- Replan + execute: success; 1 skill step; no safety stop.
- Evidence: [`artifacts/m6_full_success_summary.json`](../artifacts/m6_full_success_summary.json),
  [`artifacts/m6_full_generated_skill.yaml`](../artifacts/m6_full_generated_skill.yaml),
  full event log in `artifacts/m6_full/20261129_175950_00/`.

## 30-run acceptance batch (success)

Command: `scripts/run_m6_batch.py --runs 30 --parallel 4` — each run is a
separate process with a fresh registry, scene and LLM context, seeds 42–71,
full L0–L3 confirmation gate, no partial registration.

- **30/30 runs** completed the full loop; **30/30 registered and 30/30
  executed successfully**.
- Mean candidate revisions: **3.80**; mean LLM calls: 14.27.
- Tokens: **7,307,340 prompt + 243,125 completion**; estimated cost
  **¥1.8002**; wall time 4,932 s (~82 min).
- `state_hash` unchanged before/after validation in **30/30** runs.
- Validators rejected over-limit/unsynced candidates during revisions; the
  revision histories and the unit tests cover force/speed/internal-force,
  stream-domain and sync negative cases.
- Evidence: [`artifacts/m6_batch/batch_summary.json`](../artifacts/m6_batch/batch_summary.json)
  (per-run rows; full logs kept locally under `artifacts/m6_batch/run_*/`).

## Fast partial pilot (success)

Run: `artifacts/m6_pilot4/20261129_175556_00` (fast validation: L0/L1/L2/L2.5/
L3-feedback, partial registration allowed).

- Outcome: **success**; registered and executed.
- Model: `deepseek-flash`, thinking disabled, temperature 0, seed 42.
- 16 LLM calls, 16 tool calls, 5 candidate revisions (budget 5).
- Tokens: 229,621 prompt + 9,655 completion; estimated cost **¥0.0605**.
- Wall time: 204.7 s.
- Domain version: `d0001` → `d0002`.
- Generated skill: `bimanual_cohoid_carry` v0.1.4 (two-arm co-hold carry;
  pre-grasp MoveToPose ×2 → Cohold 35 N → BimanualMove rel-pose maintain →
  Observe; effects CoHolding + AtPose).
- Validation: L0/L1/L2/L2.5/L3-feedback all passed; L2.5 caught an earlier
  candidate whose trailing Release destroyed CoHolding before effect checking.
- Execution: 1 skill step, success; max force 13.2 N, internal force 35.0 N,
  relative pose error 7.4 mm / 2.3°, tilt 0.39°, 0 safety stops; tray moved
  from `[0, -0.22, 0.765]` to within ~0.5 mm of `[0, 0, 0.761]`.
- Main-scene state hash before/after validation was unchanged.

Curated evidence: [`artifacts/m6_pilot_success_summary.json`](../artifacts/m6_pilot_success_summary.json)
and [`artifacts/m6_generated_skill.yaml`](../artifacts/m6_generated_skill.yaml).

## Commands

```bash
# deterministic harness smoke (no API)
PYTHONPATH=src python3 scripts/run_m6.py --mock

# real fast pilot (L0–L2.5 + 2 feedback episodes, partial registration)
bash -ic 'PYTHONPATH=src python3 scripts/run_m6.py --fast --runs 1'

# full gate (L0–L3 incl. confirmation SPRT; requires full validation record)
bash -ic 'PYTHONPATH=src python3 scripts/run_m6.py --runs 1'
```

`DeepSeekClient` reads `DEEPSEEK_API_KEY`; it never logs the key.  Every LLM
response logs the request id, model, fingerprint, finish reason and usage.

## L0 improvements driven by the pilot

The real model's early candidates exposed three DSL/validation gaps, now fixed:

1. Stream domains must be **static type facts** (`Pose/Movable/BimanualCapable/
   Grasp/Region/Arm`), not fluents (`AtPose`) or certified facts (`Contained`).
2. Stream domain variables must appear in the stream inputs/outputs.
3. `Cohold` requires `targets {left,right}` + `relative_pose`; `BimanualMove`
   requires `targets` and `maintain {constraint: relative_pose, value: rel}`;
   dual-arm pre-grasp MoveToPose calls are required before Cohold.
4. `Region`/`Surface` type guards are now in the predicate table.

`validate_skill` catches per-level exceptions and returns
`{level: {passed: false, error}}` instead of aborting the whole tool call, so
the model gets actionable feedback.

## Known gaps / deviations

- **Run count:** the 30-run batch (lower bound of 30–50) is complete with
  independent processes; the remaining 20 runs can be launched with
  `--runs 50 --resume` if needed.
- **Diagnosis confusion matrix:** the deterministic rules are unit-tested, but
  a labelled failure corpus/confusion matrix is not built.
- **Oracle isolation:** the prompt never contains oracle content, but the
  process/FS-level isolation of `benchmarks/oracle_skills/` is still a gap.
- **Thinking mode:** disabled for tool reliability; the exact setting is logged
  (`thinking: disabled`).  A thinking-enabled run should be reported separately
  if used.
- Token/USD: cost is a CNY estimate from the public price table; USD uses a
  fixed 7.1 CNY/USD conversion for reporting.
