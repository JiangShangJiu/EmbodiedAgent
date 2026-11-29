from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from embodied_agent.environment.dual_panda import DualPandaEnv
from embodied_agent.environment.state import STATE_SPEC, make_snapshot, restore_snapshot


def test_integration_state_includes_warmstart(fresh_env: DualPandaEnv) -> None:
    assert STATE_SPEC & int(mujoco.mjtState.mjSTATE_WARMSTART)
    physics = int(mujoco.mjtState.mjSTATE_PHYSICS)
    assert mujoco.mj_stateSize(fresh_env.model, STATE_SPEC) > mujoco.mj_stateSize(
        fresh_env.model, physics
    )


def test_snapshot_restore_hash(fresh_env: DualPandaEnv) -> None:
    snap = fresh_env.snapshot()
    fresh_env.restore(snap)
    assert fresh_env.state_hash() == snap.hash


def test_replay_bitwise_after_contacts(fresh_env: DualPandaEnv) -> None:
    """M1 acceptance: snapshot -> 100 steps -> restore -> 100 steps -> same hash."""
    snap = fresh_env.snapshot()
    ctrl = np.zeros(fresh_env.nu)
    for _ in range(100):
        fresh_env.step(ctrl)
    hash_first = fresh_env.state_hash()

    fresh_env.restore(snap)
    for _ in range(100):
        fresh_env.step(ctrl)
    hash_replay = fresh_env.state_hash()
    assert hash_first == hash_replay


def test_restore_rejects_version_mismatch(fresh_env: DualPandaEnv) -> None:
    snap = fresh_env.snapshot()
    bad = replace(snap, mujoco_version="0.0.0")
    with pytest.raises(ValueError, match="version"):
        fresh_env.restore(bad)


def test_restore_rejects_spec_mismatch(fresh_env: DualPandaEnv) -> None:
    snap = fresh_env.snapshot()
    bad = replace(snap, spec=int(mujoco.mjtState.mjSTATE_PHYSICS))
    with pytest.raises(ValueError, match="spec"):
        fresh_env.restore(bad)


def test_physics_only_snapshot_is_smaller_and_rejected(fresh_env: DualPandaEnv) -> None:
    physics = int(mujoco.mjtState.mjSTATE_PHYSICS)
    snap = make_snapshot(fresh_env.model, fresh_env.data, spec=physics)
    assert snap.size < fresh_env.snapshot().size
    with pytest.raises(ValueError):
        fresh_env.restore(snap)
    # The integration snapshot must never silently degrade to a physics-only one.
    assert snap.spec != STATE_SPEC
