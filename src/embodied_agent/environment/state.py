"""MuJoCo state snapshot/restore with explicit integration-state semantics.

The M1 acceptance test in TASKS.md is deliberately strict: a snapshot taken while
contacts are active must replay bit-for-bit for the same number of steps.  That
only works if the snapshot contains the *full* integration state (including
``qacc_warmstart``) and the controller state, and if ``mj_forward`` is called after
``mj_setState``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable

import mujoco
import numpy as np

# Bitmask name is stable across 3.4.x; store the integer in the snapshot too so a
# future version mismatch is rejected instead of silently restoring the wrong layout.
STATE_SPEC = int(mujoco.mjtState.mjSTATE_INTEGRATION)

MODEL_ARRAYS = (
    "body_mass",
    "body_inertia",
    "geom_friction",
    "geom_condim",
    "geom_solref",
    "geom_solimp",
    "pair_friction",
    "pair_dim",
    "pair_solref",
    "pair_solimp",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_ctrlrange",
    "actuator_forcerange",
)


@dataclass(frozen=True)
class StateSnapshot:
    state: np.ndarray
    ctrl: np.ndarray
    time: float
    spec: int
    size: int
    hash: str
    mujoco_version: str


def _array_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr).tobytes()


def model_hash(model: mujoco.MjModel, xml_hash: str | None = None) -> str:
    """Hash the model parameters that affect contact-rich rollouts."""
    h = hashlib.sha256()
    h.update(f"nq={model.nq};nv={model.nv};nu={model.nu};".encode())
    h.update(f"mujoco={mujoco.__version__};".encode())
    for name in MODEL_ARRAYS:
        arr = getattr(model, name)
        h.update(name.encode())
        h.update(_array_bytes(arr))
    if xml_hash:
        h.update(xml_hash.encode())
    return h.hexdigest()


def state_hash(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    spec: int = STATE_SPEC,
    include_ctrl: bool = True,
    xml_hash: str | None = None,
) -> str:
    """Hash state + controller + model parameters."""
    state = np.empty(mujoco.mj_stateSize(model, spec), dtype=np.float64)
    mujoco.mj_getState(model, data, state, spec)
    h = hashlib.sha256()
    h.update(_array_bytes(state))
    if include_ctrl:
        h.update(_array_bytes(np.asarray(data.ctrl, dtype=np.float64)))
    h.update(model_hash(model, xml_hash=xml_hash).encode())
    return h.hexdigest()


def make_snapshot(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    spec: int = STATE_SPEC,
    xml_hash: str | None = None,
) -> StateSnapshot:
    size = int(mujoco.mj_stateSize(model, spec))
    state = np.empty(size, dtype=np.float64)
    mujoco.mj_getState(model, data, state, spec)
    return StateSnapshot(
        state=state.copy(),
        ctrl=np.asarray(data.ctrl, dtype=np.float64).copy(),
        time=float(data.time),
        spec=spec,
        size=size,
        hash=state_hash(model, data, spec=spec, xml_hash=xml_hash),
        mujoco_version=mujoco.__version__,
    )


def restore_snapshot(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    snap: StateSnapshot,
    *,
    xml_hash: str | None = None,
    forward: bool = True,
) -> None:
    """Restore a snapshot.

    Raises ``ValueError`` for a version/mask/size mismatch.  ``mj_setState`` only
    deserialises values; it does *not* recompute kinematics/contacts, so call
    ``mj_forward`` before reading observations or contact forces.
    """
    if snap.mujoco_version != mujoco.__version__:
        raise ValueError(
            f"snapshot MuJoCo version {snap.mujoco_version!r} != {mujoco.__version__!r}"
        )
    if snap.spec != STATE_SPEC:
        raise ValueError(f"snapshot state spec {snap.spec} != {STATE_SPEC}")
    expected = int(mujoco.mj_stateSize(model, STATE_SPEC))
    if snap.size != expected:
        raise ValueError(f"snapshot size {snap.size} != {expected}")
    if snap.state.shape != (expected,):
        raise ValueError(f"state shape {snap.state.shape} != ({expected},)")
    if snap.ctrl.shape != (model.nu,):
        raise ValueError(f"ctrl shape {snap.ctrl.shape} != ({model.nu},)")
    if xml_hash is not None and snap.hash.split(":")[0] == "model-mismatch":
        raise ValueError("snapshot model mismatch")

    mujoco.mj_setState(model, data, snap.state, STATE_SPEC)
    data.ctrl[:] = snap.ctrl
    data.time = snap.time
    if forward:
        mujoco.mj_forward(model, data)


def assert_replay(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    snap: StateSnapshot,
    *,
    steps: int,
    ctrl: np.ndarray | Iterable[np.ndarray] | None = None,
    xml_hash: str | None = None,
) -> tuple[str, str]:
    """Utility for tests: restore, replay ``steps``, return (hash_before, hash_after)."""
    restore_snapshot(model, data, snap, xml_hash=xml_hash)
    before = state_hash(model, data, xml_hash=xml_hash)
    if ctrl is None:
        ctrl_seq = [np.zeros(model.nu) for _ in range(steps)]
    elif isinstance(ctrl, np.ndarray) and ctrl.ndim == 1:
        ctrl_seq = [ctrl.copy() for _ in range(steps)]
    else:
        ctrl_seq = list(ctrl)
    for c in ctrl_seq[:steps]:
        data.ctrl[:] = c
        mujoco.mj_step(model, data)
    after = state_hash(model, data, xml_hash=xml_hash)
    return before, after
