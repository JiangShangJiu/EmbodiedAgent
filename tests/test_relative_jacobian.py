from __future__ import annotations

import mujoco
import numpy as np

from embodied_agent.control.relative_jacobian import relative_pose_jacobian
from embodied_agent.environment.dual_panda import DualPandaEnv, Pose
from embodied_agent.world_model.predicates import relative_pose


def test_relative_jacobian_matches_finite_differences(fresh_env: DualPandaEnv) -> None:
    m, d = fresh_env.model, fresh_env.data
    J_rel = relative_pose_jacobian(m, d)
    assert J_rel.shape == (6, 14)

    p0 = relative_pose(fresh_env.ee_pose("left"), fresh_env.ee_pose("right"))
    eps = 1e-6
    rng = np.random.default_rng(42)
    for _ in range(5):
        dq = rng.uniform(-0.3, 0.3, size=14)
        d_fd = mujoco.MjData(m)
        d_fd.qpos[:] = d.qpos
        for idx, arm in enumerate(("left", "right")):
            for i in range(1, 8):
                jid = fresh_env.joint_ids[f"{arm}_joint{i}"]
                d_fd.qpos[m.jnt_qposadr[jid]] += eps * dq[idx * 7 + (i - 1)]
        mujoco.mj_kinematics(m, d_fd)

        def _body_pose(name: str) -> Pose:
            bid = fresh_env.body_ids[name]
            q = np.empty(4)
            mujoco.mju_mat2Quat(q, d_fd.xmat[bid])
            return Pose(d_fd.xpos[bid].copy(), q)

        p1 = relative_pose(_body_pose("left_hand"), _body_pose("right_hand"))
        dp_fd = (p1.position - p0.position) / eps
        dp_jac = (J_rel @ dq)[:3]
        assert np.max(np.abs(dp_fd - dp_jac)) < 1e-5
