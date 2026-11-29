# M1 Implementation Status

This document maps the revised `TASKS.md` M1 items to the code that now exists.

## Run

```bash
python -m pip install -e ".[dev]"
pytest -q
python scripts/smoke_m1.py
```

Current result: **40 tests pass**, smoke script `PASS`.

## M1 checklist

| TASKS.md M1 item | Implementation | Test |
| --- | --- | --- |
| 2×Panda + table + tray/box/disk; 14 torque actuators + 2 grippers | `environment/dual_panda.py` (`build_scene_spec`, `_convert_arm_actuators_to_torque`) | `test_dual_panda.py::test_dimensions_and_reset`, `test_torque_actuator_conversion` |
| Torque actuator field-by-field conversion; 87/87/87/87/12/12/12 Nm | `_convert_arm_actuators_to_torque` | `test_torque_actuator_conversion` |
| `mjSTATE_INTEGRATION` snapshot + ctrl + model arrays; `mj_forward` after restore; version/mask/size checks | `environment/state.py` | `test_snapshot.py` |
| Reset without initial self-collision | `DualPandaEnv.reset`, `ready` home pose | `test_dimensions_and_reset` (ncon=0) |
| Arm-indexed predicates | `world_model/predicates.py` | `test_predicates.py` |
| `Graspable(box)=true`, `Graspable(disk)=false`, `BimanualGraspable(tray)=true` | `WorldModel.graspable`, `bimanual_graspable` | `test_graspable_geometry`, `test_bimanual_graspable_tray` |
| Contact parameters read-back: 0.4 tray-table pair, 0.8 finger/tray, condim 4 | `_configure_contacts` | `test_explicit_contact_parameters` |
| Safety monitor M1 subset | `safety/monitor.py` | `test_safety.py` |
| DSL v2 schema / safe loader / L0 compiler | `skills/schema.py`, `loader.py`, `compiler.py`, `samplers.py` | `test_skill_schema.py` |
| Versioned registry candidate→validated→registered | `skills/registry.py` | `test_registry.py` |

## Deliberate deviations / known gaps

1. **Tray mass proxy.** Menagerie's gripper is ~1.25 N/finger at 50 mm opening,
   so the real 4.5 kg T1 tray is not graspable in this simulation. The config
   uses a 0.5 kg simulation proxy (`real_mass_kg: 4.5`). The bimanual necessity
   argument for the proxy relies on the 0.30 m handle spacing / one-hand moment
   and level-carry requirement, not on payload alone.
2. **Home/stow workspace.** The ready pose puts the EE at z≈1.37 m; the monitored
   workspace includes z≤1.45 m so the home pose is not a false violation. The
   task workspace remains 0.72–1.20 m.
3. **`Holding` runtime checker** uses finger-object contact + gripper width, not
   the 2 cm lift test. The lift is a validation-only test (L2/L2.5), not a
   per-step checker that would move the robot.
4. **`CoHolding` internal force** is not yet estimated from contact forces; the
   checker currently requires both arms to hold and, if a target relative pose
   is supplied, checks it. The internal-force estimator is M3 work.
5. **Contact parameters**: tray-table is an explicit `<pair>` (0.4). Other
   object-table contacts still use MuJoCo's geom max rule; box/disk pairs are a
   later cleanup.
6. **No L1/L2/L2.5/L3, no PDDLStream, no control/HQP, no LLM loop.** The compiler
   emits a PDDL action scaffold and validates L0 semantics; PDDLStream binding,
   reachability diagnosis, torque impedance, relative Jacobian and L3 splits are
   M2–M5.

## Directory map

```text
src/embodied_agent/environment/dual_panda.py  # scene, actuators, contacts, env
src/embodied_agent/environment/state.py       # integration snapshot/replay
src/embodied_agent/world_model/predicates.py  # arm-indexed predicates + kinds
src/embodied_agent/skills/schema.py           # DSL v2 Pydantic models
src/embodied_agent/skills/loader.py           # safe YAML loader
src/embodied_agent/skills/compiler.py         # L0 static checks + PDDL scaffold
src/embodied_agent/skills/registry.py         # versioned registry
src/embodied_agent/skills/samplers.py         # sampler catalog
src/embodied_agent/safety/monitor.py          # M1 safety subset
configs/                                       # limits, platform, T1 scene
tests/                                         # 40 tests
scripts/smoke_m1.py                            # one-command M1 check
```

## Next milestone (M2)

1. Instrument `pddlstream.solve()` with a finite `max_time`; parse Fast Downward
   exit codes; add the static-closure + backward-reachability diagnoser with
   `proof_chain`.
2. Define the arm-indexed PDDL domain (`Pick(arm)`, `Place(arm)`, `Cohold`,
   `CoupledMove`, `ReleaseOne`, `ReleaseBoth`, `Handover`).
3. Add dual-arm IK, closed-chain IK and dual-arm motion streams (sampling stubs
   first; PDDLStream binding next).
4. Add the single-arm counterfactual baseline (mask the second arm) to prove
   the T1 task is genuinely bimanual.
