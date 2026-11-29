from __future__ import annotations

import pytest

from embodied_agent.environment.dual_panda import DualPandaEnv
from embodied_agent.safety.monitor import SafetyMonitor, SafetyStatus, SafetyViolation, Violation


def test_safety_ok_at_reset(fresh_env: DualPandaEnv, monitor: SafetyMonitor) -> None:
    status = monitor.check(fresh_env)
    assert status.ok, [v.code for v in status.violations]


def test_safety_raises_on_violation() -> None:
    status = SafetyStatus(ok=False, violations=[Violation("test", "boom")])
    with pytest.raises(SafetyViolation, match="boom"):
        status.raise_if_bad()


def test_forbidden_contact_matching(monitor: SafetyMonitor) -> None:
    assert monitor._forbidden("left_link3", "table")
    assert monitor._forbidden("table", "left_link3")
    assert not monitor._forbidden("left_link3", "right_link3")


def test_arm_arm_distance_monitoring(fresh_env: DualPandaEnv, monitor: SafetyMonitor) -> None:
    # Move both arms forward along their respective x axes so end-effectors get close.
    for prefix in ("left_", "right_"):
        for idx, val in ((2, 0.55), (4, -1.2), (6, 1.8)):
            jid = fresh_env.joint_ids[f"{prefix}joint{idx}"]
            fresh_env.data.qpos[fresh_env.model.jnt_qposadr[jid]] = val
    import mujoco
    mujoco.mj_forward(fresh_env.model, fresh_env.data)
    dist = fresh_env.arm_arm_min_distance(distmax=0.30)
    assert dist < 0.15
    # Push further inward until arm-arm distance triggers warning or red violation.
    for prefix in ("left_", "right_"):
        jid2 = fresh_env.joint_ids[f"{prefix}joint2"]
        fresh_env.data.qpos[fresh_env.model.jnt_qposadr[jid2]] = 0.85
    mujoco.mj_forward(fresh_env.model, fresh_env.data)
    status = monitor.check(fresh_env)
    codes = {v.code for v in status.violations}
    assert codes & {"arm_arm_distance", "arm_arm_distance_warning", "arm_arm_contact"}
