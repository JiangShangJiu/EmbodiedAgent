# EmbodiedAgent

**Dual-arm embodied agent with bimanual skill synthesis and task-and-motion planning.**

This repository implements **M1–M7** from [`TASKS.md`](TASKS.md): a 2×Franka Panda
MuJoCo platform, an arm-indexed PDDL domain with a reachability diagnoser,
finite-budget PDDLStream TAMP, bimanual coordination control and primitives, DSL
v2 compilation/registration, L0–L3 validation with SPRT, hand-written Oracle
skills, sealed ablation/holdout splits, and the T2 hold-and-insert extension.

![EmbodiedAgent Architecture](artifacts/figures/fig1_architecture.png)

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
  deterministic diagnosis (**42/42, macro-F1 1.0** across 9 categories in
  `benchmarks/diagnosis_corpus.jsonl`), `bwrap` OS/FS oracle isolation
  (`src/embodied_agent/isolation.py`), DSL system prompt, bounded LLM loop and
  DeepSeek client.  A **30-run acceptance batch** (independent processes, full
  L0–L3 confirmation) achieved **30/30 registered + 30/30 executed** (mean 3.8
  revisions, 7.31M prompt tokens, **¥1.80** total, ~82 min); the Release-complete
  registered skill from `run_02/0.1.2` is exported under
  `artifacts/m6_release_registered/registry/`.
- **M7 holdout verification & full ablation suite**: on the sealed 100-scene
  holdout (post-bugfix verification with live `slip_m` telemetry and smoothed
  Cartesian baselines), the Release-complete M6 skill (`run_02/0.1.2`) scores
  **92/100** (`both_arms_released=92`, Wilson 95% [0.850, 0.959]), matching the
  human Oracle (**92/100**) vs **0/100** single-arm and **0/100**
  no-coordination ($p_{\text{Holm}}=2.83 \times 10^{-27}$), and vs **91/100**
  (`both_arms_released=0`) for CoHold-only `m6_full`.  On the independent
  sealed 60-scene ablation set, **13 T1 conditions** (`full_system` **56/60**,
  `independent_dual_arm` **0/60**, `no_internal_force` **0/60**, `no_l3`
  **31/60**, `sequential_dual_arm`/`no_persistence`/`retrieval_only`/
  `code_as_policies` **0/60**), random/grid DSL search (**0** valid skills at
  budget 5/25), and T2 `MaintainConstraint` ON vs OFF (**17/20 vs 0/20**,
  $p=1.526 \times 10^{-5}$) complete with McNemar/Holm correction and
  reproduction bundle (`artifacts/repro_bundle/`).  See
  [`docs/EVALUATION.md`](docs/EVALUATION.md) §8–§10 and [`artifacts/ablation_summary.json`](artifacts/ablation_summary.json).
- **Harness layer (Phase 1–5)**: backend-neutral `RobotObservation` /
  `PrimitiveExecutor` / `RobotHarness` protocols with a MuJoCo implementation;
  per-execution `ExecutionReceipt` plus a wall-clock/liveness supervisor;
  opt-in fixed-camera RGB, projection and raycast tools (`--enable-vision`);
  and a clean-room ROSClaw guarded-action adapter contract (not live-verified;
  no dual-Panda body yet).  See `src/embodied_agent/harness/`.
- **124 tests** pass across M1–M7 and the harness layer.
- **Showcase videos & figures**: [`artifacts/showcase_m1_m7.mp4`](artifacts/showcase_m1_m7.mp4)
  (M2 push Oracle + T1 M6 Release + T1 No-Coordination slip failure + T1 single-arm
  failure + T2 insertion), individual MP4 clips under [`artifacts/`](artifacts/README.md),
  and 300 DPI PNG/SVG figures under [`artifacts/figures/`](artifacts/figures/).

![Ablation Matrix](artifacts/figures/fig2_ablation_matrix.png)

![Holdout and Telemetry](artifacts/figures/fig3_holdout_and_telemetry.png)

![Simulation Keyframes](artifacts/figures/fig5_video_keyframes.png)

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
export MUJOCO_MENAGERIE=/path/to/mujoco_menagerie  # optional; defaults to ~/mujoco/mujoco_menagerie
PYTHONPATH=src python3 -m pytest -q    # 124 tests
PYTHONPATH=src python3 scripts/smoke_m1.py

# M5 Oracle acceptance (feedback 10 + SPRT confirmation, max 100)
PYTHONPATH=src python3 scripts/eval_m5.py --n-feedback 10 --n-confirmation 100 --use-sprt
# M5 single-arm baseline (expected 0/50)
PYTHONPATH=src python3 scripts/eval_m5_single_arm.py --n 50

# Holdout & ablation seal checks
PYTHONPATH=src python3 scripts/seal_holdout.py --verify
PYTHONPATH=src python3 scripts/seal_ablation.py --verify

# M6 diagnosis confusion matrix & M7 ablations / repro bundle
PYTHONPATH=src python3 scripts/eval_diagnosis.py
PYTHONPATH=src python3 scripts/eval_ablations.py --workers 4
PYTHONPATH=src python3 scripts/make_repro_bundle.py

# Showcase videos & publication figures (headless EGL or GLFW)
PYTHONPATH=src python3 scripts/render_demo.py --mode new-showcase
PYTHONPATH=src python3 scripts/make_figures.py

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
| M2 TAMP baseline + single-arm counterfactual | complete (incl. single-arm push Oracle regression) |
| M3 coordination control + primitives | complete (incl. live object-frame slip telemetry & monitor) |
| M4 DSL/compiler/registry | complete |
| M5 Oracle + validation distribution | complete (`bwrap` FS isolation, sealed holdout, Oracle SPRT 24/24, single-arm 0/50) |
| M6 LLM generation loop | complete (**30/30** full-gate independent runs registered/executed; **42/42** diagnosis confusion matrix) |
| M7 holdout reuse + evaluation | complete (100-scene holdout verification + 13-condition sealed ablation matrix + T2 constraint ablation + repro bundle) |

## Key documents

- [`TASKS.md`](TASKS.md) — dual-arm system specification & milestone checklist.
- [`docs/EVALUATION.md`](docs/EVALUATION.md) — pre-registered M5–M7 protocol, splits, statistics, holdout & ablation results.
- [`docs/ANALYSIS_PLAN.md`](docs/ANALYSIS_PLAN.md) — pre-registered ablation matrix analysis plan.
- [`benchmarks/holdout/manifest.json`](benchmarks/holdout/manifest.json) — sealed holdout hash and metadata.
- [`benchmarks/ablation/manifest.json`](benchmarks/ablation/manifest.json) — sealed independent ablation set hash and metadata.
- [`artifacts/repro_bundle/`](artifacts/repro_bundle/) — pinned environment, prompt/schema hashes, seed tree, and log schemas.
- [`artifacts/README.md`](artifacts/README.md) — showcase videos, charts, and experiment artifacts.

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

**Not implemented yet.** Real hardware, VLA/RL, full dynamic HQP. Vision is
opt-in (`--enable-vision`) and provides fixed-camera RGB plus geometric
projection/raycast, not a learned perception stack.
