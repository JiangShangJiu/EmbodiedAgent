from __future__ import annotations

import numpy as np
import pytest

from embodied_agent.environment.dual_panda import DualPandaEnv
from embodied_agent.world_model.predicates import WorldModel


def test_graspable_geometry(wm: WorldModel) -> None:
    # 50 mm box <= 80 mm opening - 10 mm margin; 110 mm disk > 70 mm.
    assert wm.graspable("box") is True
    assert wm.graspable("disk") is False
    assert wm.graspable("tray") is False


def test_bimanual_graspable_tray(wm: WorldModel) -> None:
    assert wm.bimanual_graspable("tray") is True
    assert wm.bimanual_graspable("box") is False
    assert wm.bimanual_graspable("disk") is False


def test_hand_empty_and_holding(wm: WorldModel) -> None:
    assert wm.hand_empty("left") is True
    assert wm.hand_empty("right") is True
    assert wm.holding("left", "tray") is False
    assert wm.co_holding("tray") is False


def test_at_pose_initial(wm: WorldModel) -> None:
    pose = wm.object_pose("box")
    assert wm.at_pose("box", pose.position, pose.quaternion)
    assert not wm.at_pose("box", pose.position + np.array([0.02, 0.0, 0.0]), pose.quaternion)


def test_in_region_initial(wm: WorldModel) -> None:
    assert wm.in_region("tray") is True


def test_region_settle_timer(wm: WorldModel) -> None:
    for _ in range(500):
        wm.update_region_timer("tray", 0.002)
    assert wm.update_region_timer("tray", 0.002) is True


def test_supported_initially_false_then_contact(fresh_env: DualPandaEnv, wm: WorldModel) -> None:
    # Objects start 5 mm above the table; after settling the tray should contact.
    assert wm.supported("tray") is False
    for _ in range(300):
        fresh_env.step()
    assert wm.supported("tray") is True


def test_relative_pose_preserves_norm() -> None:
    from embodied_agent.environment.dual_panda import Pose
    from embodied_agent.world_model.predicates import relative_pose

    left = Pose(np.array([-0.17, 0.0, 0.88]), np.array([0.0, 1.0, 0.0, 0.0]))
    right = Pose(np.array([0.17, 0.0, 0.88]), np.array([0.0, 1.0, 0.0, 0.0]))
    rel = relative_pose(left, right)
    assert np.linalg.norm(rel.position) == pytest.approx(0.34, abs=1e-9)
    assert rel.position == pytest.approx(np.array([0.34, 0.0, 0.0]), abs=1e-9)
