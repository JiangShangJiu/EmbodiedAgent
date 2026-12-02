# Statistical Analysis Plan — M7 Evaluation & Full Ablation Matrix

**Date:** 2026-12-01  
**Status:** Locked prior to executing the multi-condition ablation suite on `benchmarks/ablation/ablation_scenes.jsonl`.

## 1. Datasets & Isolation
- **Ablation dataset (`benchmarks/ablation/ablation_scenes.jsonl`):** `n = 60` independent perturbed scenes (30 `mirror=False`, 30 `mirror=True`), `root_seed = 20261201`, SHA256 `65bad9061b1cddcc49b515dbc9333877af586a29ed16851fb5b518e38f2640f1`. All mechanism and planning ablations run on this set so the sealed M7 holdout is never tuned on.
- **Holdout dataset (`benchmarks/holdout/holdout_scenes.jsonl`):** `n = 100` (50/50 mirror/non-mirror), `root_seed = 20261129`, SHA256 `dbc95a2244ad1e614ce7f006354caeb31171d5f7f36f4343586ca5c3707c7771`. Used only for M7 reference verification with every opening appended to `benchmarks/holdout/ACCESS_LOG.md`.
- **T2 perturbation check:** `n = 20` perturbed T2 scenes comparing `MaintainConstraint` ON vs OFF.

## 2. Endpoints & Success Criteria
- **Strict full-task endpoint:** `InRegion(tray, target_region)` (settled `< 0.01 m/s`), `Upright(< 5 deg)`, `BothArmsAtRelease` (`HandEmpty(left) & HandEmpty(right)`), `CoHeldDuringTransport` (`internal_force_n` in band & `rel_pose_error` within limit), `¬SafetyStop`, `¬DisallowedContact`, `max_force <= F_max`, and measured object-frame `slip_m` telemetry logged (monitor trips at `5 mm`).
- **L2 carry endpoint:** Same physical checks without requiring `HandEmpty` at end (used when comparing the co-holding-only skill `m6_full` v0.1.2).

## 3. Hypotheses, Comparisons, & Multiple Testing
- **Pre-registered primary comparison (unadjusted α = 0.05):** Full LLM-Modulo system (Release-complete `bimanual_tray_carry`) vs Independent Dual-Arm baseline (`use_rel_constraint=False, use_internal_force_control=False`, smooth Cartesian impedance) using two-sided **paired McNemar exact test**.
- **Secondary family comparisons (Holm–Bonferroni adjusted α = 0.05):** Full system vs:
  1. `single_arm` mask
  2. `sequential_dual_arm`
  3. `no_internal_force`
  4. `no_maintain_constraint` (`use_rel_constraint=False`)
  5. `llm_dsl_no_tamp` (`use_tamp=False`)
  6. `no_l3` (un-L3-validated nominal candidate)
  7. `no_persistence` (fresh empty registry, no generation)
  8. `retrieval_only` (`pick`/`place`/`oracle_push` only)
  9. `random_grid_dsl` (5-trial and 25-trial search budget)
  10. `code_as_policies` (imperative `PrimitiveRunner` calls without TAMP/DSL/HQP)
  11. `oracle` (human DSL v2 reference upper bound — equivalence check)
  12. `cohold_only_m6` (strict full-endpoint comparison showing `Release` gap)

## 4. Reporting & Reproducibility
- Report `success/N`, two-sided **Wilson 95% CI**, one-sided **Clopper–Pearson 95% upper bound** on safety stops, mirror/non-mirror splits, failure-type breakdown, coordination telemetry (`rel_pose_error_m`, `internal_force_n`, `slip_m`, `max_tilt_deg`, `min_arm_distance_m`), and full reproducibility bundle (`artifacts/repro_bundle/`).
