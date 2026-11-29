# EmbodiedAgent

**Dual-arm embodied agent with bimanual skill synthesis and task-and-motion planning.**

This repository implements the **M1–M5** work from the revised
[`TASKS.md`](TASKS.md): a 2×Franka Panda MuJoCo platform, an arm-indexed PDDL
domain with a reachability diagnoser, finite-budget PDDLStream TAMP, bimanual
coordination control and primitives, DSL v2 compilation/registration, L0–L3
validation with SPRT, hand-written Oracle skills, a sealed holdout, and the
T2 hold-and-insert extension.  The single-arm v1 task book is preserved as
[`TASKS.v1.single-arm.md`](TASKS.v1.single-arm.md).

## What works now

- **Platform (M1)**: 2×Panda scene assembled from Menagerie via `MjSpec.attach`;
  14 torque actuators + 2 grippers; `mjSTATE_INTEGRATION` snapshots with
  version/mask/hash checks and bitwise replay; arm-indexed predicates; explicit
  contact pairs.
- **TAMP (M2)**: arm-indexed PDDL domain (`Pick/Place/Cohold/CoupledMove/
  ReleaseOne/ReleaseBoth/Handover`), dual-arm/closed-chain IK and motion,
  finite-budget PDDLStream bridge with stream instrumentation, and an
  independent reachability diagnoser producing `symbolic_unreachable` plus a
  readable `proof_chain`.  Single-arm counterfactual: symbolic unreachable and
  physical failure; the dual-arm domain solves T1.
- **Control (M3)**: joint/Cartesian impedance, relative Jacobian, internal-force
  estimation, HQP-lite QP (p99 < 2 ms at 500 Hz), 15 primitives, executor, and
  the RUN→SLOW→COORD_STOP→HOLD→SAFE_STOP→FAULT state machine.  Scripted
  co-carry meets tilt <5°, relative pose ≤10 mm/5°, internal force 30–45 N.
- **DSL and registry (M4)**: Pydantic/JSON-Schema DSL v2, safe YAML loader,
  compiler to PDDL actions/streams, L0 negative cases, versioned registry with
  scope, shadowing, tamper checks, and restart persistence.
- **Validation and M5 tooling**: L1 geometry, isolated L2 rollouts, L2.5
  semantic checks, L3 feedback/confirmation splits, Wilson/Clopper–Pearson/
  SPRT/McNemar/Holm statistics, Oracle `bimanual_carry` + `handover`, sealed
  100-scene holdout.  T2 holds a suspended slotted receptacle with one arm while
  the other inserts a battery-like peg (23.9 mm depth, 0.4 mm lateral error).
- **M6 agent loop (real runs)**: `agent/tools.py` (eight §3.1 tools),
  deterministic diagnosis, DSL system prompt, bounded LLM loop and DeepSeek
  client.  A **30-run acceptance batch** (independent processes, full L0–L3
  confirmation) achieved **30/30 registered + 30/30 executed** (mean 3.8
  revisions, 7.31M prompt tokens, **¥1.80** total, ~82 min).  A representative
  full-gate run generated `bimanual_tray_carry` v0.1.2 and bumped
  `d0001→d0002`; a fast partial pilot generated `bimanual_cohoid_carry`
  v0.1.4.  See [`docs/M6_IMPLEMENTATION.md`](docs/M6_IMPLEMENTATION.md).
- **M7 holdout reuse**: the M6-generated `bimanual_tray_carry` v0.1.2 scores
  **91/100** on the sealed holdout (Wilson 95% [0.838, 0.952]; mirror 44/50,
  non-mirror 47/50) vs **92/100** for the human Oracle, **0/100** single-arm
  and **0/100** no-coordination (McNemar p≈8.1e-28 for both).  See
  [`docs/EVALUATION.md`](docs/EVALUATION.md) §8.
- **70 (M1–M5) + 12 (M6) = 82 tests** pass; see [`docs/M6_IMPLEMENTATION.md`](docs/M6_IMPLEMENTATION.md).
- **Showcase videos**: [`artifacts/showcase_dual_arm.mp4`](artifacts/showcase_dual_arm.mp4)
  (title + T1 success + T1 single-arm failure + T2 insertion), plus the
  individual T1/T2 clips.

## Current M5 results

- **Oracle `bimanual_carry` on T1:** feedback 10/10 (Wilson 95% [0.722, 1.000]);
  confirmation 24/24 (Wilson 95% [0.862, 1.000], SPRT accepted H1, zero safety
  stops, CP upper 0.117).
- **Single-arm baseline:** 0/50 task successes (Wilson upper 0.071); 27 payload
  slips and 23 safety stops during the reach, all never lifting the tray.
- Full JSON and per-episode rows: [`artifacts/eval_m5_oracle.json`](artifacts/eval_m5_oracle.json),
  [`artifacts/eval_m5_oracle_episodes.jsonl`](artifacts/eval_m5_oracle_episodes.jsonl),
  [`artifacts/eval_m5_single_arm.json`](artifacts/eval_m5_single_arm.json).

## Install and run

```bash
python3 -m pip install -e ".[dev]"     # optional editable install
PYTHONPATH=src python3 -m pytest -q    # 82 tests
PYTHONPATH=src python3 scripts/smoke_m1.py

# M5 Oracle acceptance (feedback 10 + SPRT confirmation, max 100)
PYTHONPATH=src python3 scripts/eval_m5.py --n-feedback 10 --n-confirmation 100 --use-sprt
# M5 single-arm baseline (expected 0/50)
PYTHONPATH=src python3 scripts/eval_m5_single_arm.py --n 50

# Holdout seal check (contents must remain unread until M7)
PYTHONPATH=src python3 scripts/seal_holdout.py --verify

# Showcase videos (MUJOCO_GL=glfw; xvfb-run if headless)
MUJOCO_GL=glfw PYTHONPATH=src python3 scripts/render_demo.py --mode all

# M6 agent: deterministic harness smoke (no API)
PYTHONPATH=src python3 scripts/run_m6.py --mock
# M6 real pilot (needs DEEPSEEK_API_KEY in the environment)
bash -ic 'PYTHONPATH=src python3 scripts/run_m6.py --fast --runs 1'
# M6 acceptance batch: 30 independent processes, 4 parallel, full L0–L3
bash -ic 'PYTHONPATH=src python3 scripts/run_m6_batch.py --runs 30 --parallel 4'

# M7 sealed holdout (run each condition once; --confirm-holdout is required)
PYTHONPATH=src python3 scripts/eval_m7.py --condition generated --confirm-holdout
PYTHONPATH=src python3 scripts/eval_m7.py --condition oracle --confirm-holdout
PYTHONPATH=src python3 scripts/eval_m7.py --condition single-arm --confirm-holdout
PYTHONPATH=src python3 scripts/eval_m7.py --condition no-coordination --confirm-holdout
```

The default Menagerie path is configured in
`configs/platform_dual_panda.yaml`; change it if your checkout differs.

## Milestone status

| Milestone | Status |
| --- | --- |
| M1 platform/scene/observation | complete |
| M2 TAMP baseline + single-arm counterfactual | code complete, functional tests pass |
| M3 coordination control + primitives | code complete, functional tests pass |
| M4 DSL/compiler/registry | code complete, functional tests pass |
| M5 Oracle + validation distribution | tooling complete, holdout sealed; acceptance numbers in `artifacts/eval_m5_*.json`; single-arm 50-scene baseline done (0/50) |
| M6 LLM generation loop | tools/prompt/loop implemented; **30/30 full-gate independent runs registered and executed** (mean 3.8 revisions, ¥1.80 total); two earlier real pilots also succeeded |
| M7 holdout reuse + evaluation | main generated skill + Oracle + single-arm + no-coordination conditions complete (100 scenes each); full ablation matrix/reproduction package pending |

## Key documents

- [`TASKS.md`](TASKS.md) — revised dual-arm B-lite task book (checkboxes updated).
- [`TASKS.v1.single-arm.md`](TASKS.v1.single-arm.md) — original single-arm version.
- [`docs/HANDOVER.md`](docs/HANDOVER.md) — current handover status and gotchas.
- [`docs/M1_IMPLEMENTATION.md`](docs/M1_IMPLEMENTATION.md) — M1 mapping.
- [`docs/M2_M5_IMPLEMENTATION.md`](docs/M2_M5_IMPLEMENTATION.md) — M2–M5 mapping, deviations, T2 proxies.
- [`docs/M6_IMPLEMENTATION.md`](docs/M6_IMPLEMENTATION.md) — M6 tools/prompt/loop, real pilot results, gaps.
- [`docs/EVALUATION.md`](docs/EVALUATION.md) — pre-registered M5–M7 protocol, splits, statistics, holdout seal.
- [`docs/reviews/`](docs/reviews/) — raw single-arm/dual-arm review reports (2026 citations need re-checking).
- [`benchmarks/holdout/manifest.json`](benchmarks/holdout/manifest.json) — sealed holdout hash and metadata.
- [`artifacts/`](artifacts/) — M1 pipeline clip and T1/T2 showcase videos.

## Simulation caveats

**Gripper force.** Menagerie's Panda gripper is a position servo with
~1.25 N/finger at 50 mm opening, far below the real Franka Hand (30–70 N).
T1 therefore uses a **0.5 kg tray proxy** (real T1: 4.5 kg) and keeps
`gripper_force_scale = 1.0`; the single-arm baseline fails by payload slip.
T2 uses an **80 g slot** and a **90 mm battery-like peg**, and opts into
`gripper_force_scale: 8.0` in `configs/platform_t2_handover.yaml` so the
suspended-hold + insertion demo is meaningful.  Hardware requires a gripper
force/friction recalibration.

**Holdout ordering.** The holdout was generated and SHA256-sealed on
2026-11-29, after M4 code completion; the manifest records this deviation.
M6 must not read it; M7 runs it once and logs access.

**Not implemented yet.** M6's diagnosis confusion matrix; the remaining M7
ablation matrix (sequential vs coupled, no L3, no persistence, random/grid
DSL, retrieval-only, LLM-DSL-without-TAMP, Code-as-Policies) and reproduction
bundle; oracle process/FS isolation; vision, real hardware, VLA/RL, full
dynamic HQP.
