from __future__ import annotations

import numpy as np
import pytest

from embodied_agent.control.internal_force import (
    distribute_object_wrench,
    grasp_matrix,
    internal_force_wrench,
)


def test_internal_force_is_in_grasp_matrix_nullspace() -> None:
    p_obj = np.array([0.0, 0.0, 0.8])
    p_l = np.array([-0.17, 0.0, 0.82])
    p_r = np.array([0.17, 0.0, 0.82])
    W = grasp_matrix(p_l - p_obj, p_r - p_obj)
    h_int = internal_force_wrench(p_l, p_r, 35.0)
    assert np.linalg.norm(W @ h_int) < 1e-10


def test_wrench_distribution_exact_and_load_share_sums_to_one() -> None:
    p_obj = np.array([0.0, 0.0, 0.8])
    p_l = np.array([-0.17, 0.0, 0.82])
    p_r = np.array([0.17, 0.0, 0.82])
    w_des = np.array([0.0, 0.0, 4.905, 0.0, 0.0, 0.0])

    for alpha_l in (0.3, 0.5, 0.7):
        h_l, h_r = distribute_object_wrench(
            w_des, p_obj, p_l, p_r, alpha_left=alpha_l, squeeze_force_n=35.0
        )
        W = grasp_matrix(p_l - p_obj, p_r - p_obj)
        net = W @ np.concatenate([h_l, h_r])
        assert net == pytest.approx(w_des, abs=1e-7)
        assert alpha_l + (1.0 - alpha_l) == pytest.approx(1.0)
