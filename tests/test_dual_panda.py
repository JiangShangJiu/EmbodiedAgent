from __future__ import annotations

import mujoco
import numpy as np
import pytest

from embodied_agent.environment.dual_panda import DualPandaEnv


def test_dimensions_and_reset(fresh_env: DualPandaEnv) -> None:
    assert fresh_env.nq == 39  # 2 x 9 arm/fingers + 3 free objects x 7
    assert fresh_env.nv == 36
    assert fresh_env.nu == 16  # 2 x (7 torque + 1 gripper)
    assert fresh_env.data.ncon == 0
    assert fresh_env.gripper_width("left") == pytest.approx(0.08, abs=1e-6)
    assert fresh_env.gripper_width("right") == pytest.approx(0.08, abs=1e-6)


def test_arms_face_each_other(fresh_env: DualPandaEnv) -> None:
    left = fresh_env.ee_pose("left").position
    right = fresh_env.ee_pose("right").position
    assert left[0] < 0.0 < right[0]
    assert fresh_env.arm_arm_min_distance() >= 0.03


def test_torque_actuator_conversion(fresh_env: DualPandaEnv) -> None:
    m = fresh_env.model
    expected = [87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0]
    for prefix in ("left_", "right_"):
        for i in range(1, 8):
            aid = fresh_env.actuator_ids[f"{prefix}actuator{i}"]
            assert m.actuator_gainprm[aid, 0] == pytest.approx(1.0)
            assert m.actuator_biasprm[aid, 0] == pytest.approx(0.0)
            assert int(m.actuator_biastype[aid]) == 0  # mjBIAS_NONE
            lo, hi = m.actuator_ctrlrange[aid]
            assert lo == pytest.approx(-expected[i - 1])
            assert hi == pytest.approx(expected[i - 1])
            flo, fhi = m.actuator_forcerange[aid]
            assert flo == pytest.approx(-expected[i - 1])
            assert fhi == pytest.approx(expected[i - 1])


def test_gravity_compensation_is_finite(fresh_env: DualPandaEnv) -> None:
    ctrl = fresh_env.gravity_compensation()
    assert ctrl.shape == (fresh_env.nu,)
    assert np.isfinite(ctrl).all()
    # The gripper command is a position command in [0, 255].
    assert ctrl[fresh_env.actuator_ids["left_actuator8"]] == 255.0


def test_observation_shapes(fresh_env: DualPandaEnv) -> None:
    obs = fresh_env.observe()
    assert obs.qpos.shape == (39,)
    assert obs.qvel.shape == (36,)
    assert set(obs.objects) == {"tray", "box", "disk"}
    assert set(obs.ee) == {"left", "right"}
    assert obs.ncon == 0
    assert obs.arm_arm_min_distance_m >= 0.0


def test_explicit_contact_parameters(fresh_env: DualPandaEnv) -> None:
    m = fresh_env.model
    names = {
        gid: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        for gid in range(m.ngeom)
    }
    pairs = {
        (names[m.pair_geom1[i]], names[m.pair_geom2[i]]): i for i in range(m.npair)
    }
    key = ("tray_base", "table_top")
    assert key in pairs or key[::-1] in pairs
    idx = pairs.get(key, pairs.get(key[::-1]))
    assert m.pair_friction[idx][0] == pytest.approx(0.4)
    assert int(m.pair_dim[idx]) == 4

    tray_gid = next(gid for gid, name in names.items() if name == "tray_base")
    assert m.geom_friction[tray_gid][0] == pytest.approx(0.8)
    assert int(m.geom_condim[tray_gid]) == 4

    left_finger_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_left_finger")
    finger_geoms = [gid for gid in range(m.ngeom) if m.geom_bodyid[gid] == left_finger_bid]
    assert finger_geoms
    assert all(m.geom_friction[gid][0] == pytest.approx(0.8) for gid in finger_geoms)

    for gname, expected_mu in (("box_geom", 0.8), ("disk_geom", 0.4)):
        pkey = (gname, "table_top")
        assert pkey in pairs or pkey[::-1] in pairs
        pidx = pairs.get(pkey, pairs.get(pkey[::-1]))
        assert m.pair_friction[pidx][0] == pytest.approx(expected_mu)
        assert int(m.pair_dim[pidx]) == 4


def test_50nm_torque_command_readback(fresh_env: DualPandaEnv) -> None:
    """M1 unit check: commanding 50 Nm produces 50 Nm in qfrc_actuator on joints 1-4 (12 Nm clamp on 5-7)."""
    for prefix in ("left_", "right_"):
        ctrl = fresh_env.gravity_compensation()
        aid1 = fresh_env.actuator_ids[f"{prefix}actuator1"]
        aid5 = fresh_env.actuator_ids[f"{prefix}actuator5"]
        jid1 = fresh_env.joint_ids[f"{prefix}joint1"]
        jid5 = fresh_env.joint_ids[f"{prefix}joint5"]
        dof1 = fresh_env.model.jnt_dofadr[jid1]
        dof5 = fresh_env.model.jnt_dofadr[jid5]

        ctrl[aid1] = 50.0
        ctrl[aid5] = 50.0
        fresh_env.data.ctrl[:] = ctrl
        mujoco.mj_forward(fresh_env.model, fresh_env.data)
        assert fresh_env.data.qfrc_actuator[dof1] == pytest.approx(50.0, abs=1e-6)
        assert fresh_env.data.actuator_force[aid1] == pytest.approx(50.0, abs=1e-6)
        assert fresh_env.data.qfrc_actuator[dof5] == pytest.approx(12.0, abs=1e-6)
        assert fresh_env.data.actuator_force[aid5] == pytest.approx(12.0, abs=1e-6)
        fresh_env.reset()
