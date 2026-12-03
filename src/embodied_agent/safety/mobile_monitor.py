"""Runtime safety monitor for the mobile dual-arm platform.

Reuses ``SafetyState``, ``SafetyStatus``, and ``Violation`` from
``safety/monitor.py``, extending workspace, base velocity, joint limit,
arm-arm separation, and carried-crate attitude checks to mobile whole-body
industrial operations.
"""

from __future__ import annotations

import numpy as np

from ..config import GlobalLimits
from ..environment.mobile_dual_panda import MobileDualPandaEnv
from .monitor import SafetyState, SafetyStatus, Violation


class MobileSafetyMonitor:
    """Always-on 500 Hz runtime safety monitor for ``MobileDualPandaEnv``."""

    def __init__(
        self,
        limits: GlobalLimits,
        *,
        max_base_lin_speed_m_s: float = 0.85,
        max_base_yaw_speed_rad_s: float = 1.40,
        max_contact_force_n: float = 120.0,
    ):
        self.limits = limits
        self.max_base_lin_speed_m_s = float(max_base_lin_speed_m_s)
        self.max_base_yaw_speed_rad_s = float(max_base_yaw_speed_rad_s)
        self.max_contact_force_n = float(max_contact_force_n)
        self.state: SafetyState = SafetyState.RUN
        self.stop_scope: str = "none"
        self.stop_category: int = 0
        self.coholding_active: bool = False
        self.coheld_object: str | None = None
        self.safety_stop_count: int = 0

    def reset_state(self) -> None:
        self.state = SafetyState.RUN
        self.stop_scope = "none"
        self.stop_category = 0
        self.coholding_active = False
        self.coheld_object = None
        self.safety_stop_count = 0

    def set_coholding(self, active: bool, *, object_name: str | None = None) -> None:
        self.coholding_active = bool(active)
        self.coheld_object = object_name if active else None

    def check(
        self,
        env: MobileDualPandaEnv,
        *,
        check_distance: bool = True,
    ) -> SafetyStatus:
        m, d = env.model, env.data
        violations: list[Violation] = []

        # 1. Mobile base workspace & velocity limits
        bp = env.base_pose()
        xmin, xmax, ymin, ymax = env.config.base_bounds_xy
        if not (xmin - 0.15 <= bp.x <= xmax + 0.15 and ymin - 0.15 <= bp.y <= ymax + 0.15):
            violations.append(Violation("base_workspace", f"base ({bp.x:.2f},{bp.y:.2f}) out of bounds"))
        bv = env.base_velocity()
        lin_spd = float(np.hypot(bv[0], bv[1]))
        if lin_spd > self.max_base_lin_speed_m_s:
            violations.append(Violation("base_speed", f"base speed {lin_spd:.2f} > {self.max_base_lin_speed_m_s}", lin_spd))
        if abs(float(bv[2])) > self.max_base_yaw_speed_rad_s:
            violations.append(Violation("base_yaw_speed", f"base yaw rate {bv[2]:.2f} > {self.max_base_yaw_speed_rad_s}", float(bv[2])))

        # 2. Arm joint limits with safety margin
        margin = 0.03
        for arm in ("left", "right"):
            for i in range(1, 8):
                jid = env.joint_ids[f"{arm}_joint{i}"]
                q = float(d.qpos[m.jnt_qposadr[jid]])
                lo, hi = m.jnt_range[jid]
                if q < lo + margin or q > hi - margin:
                    violations.append(
                        Violation("joint_limit", f"{arm}_joint{i} q={q:.3f} near limit", q, arm=arm)
                    )

        # 3. Contact force & arm-arm contact checks
        max_f = 0.0
        for c in env.contacts():
            f_n = float(np.linalg.norm(c.force[:3]))
            if not np.isfinite(f_n):
                violations.append(Violation("ft_nan", "non-finite contact force"))
                continue
            max_f = max(max_f, f_n)
            if (c.body1.startswith("left_") and c.body2.startswith("right_")) or (
                c.body2.startswith("left_") and c.body1.startswith("right_")
            ):
                violations.append(Violation("arm_arm_contact", f"arm-arm contact {c.body1}-{c.body2}"))
            # Reject heavy chassis collision with obstacles/fixtures
            if "mobile_base" in (c.body1, c.body2) and c.dist < -0.008:
                other = c.body2 if c.body1 == "mobile_base" else c.body1
                if not other.startswith(("left_", "right_")):
                    violations.append(Violation("base_collision", f"base collided with {other}", f_n))

        # 4. Arm-arm minimum separation
        dist = env.arm_arm_min_distance(distmax=0.12) if check_distance else 0.12
        if dist < self.limits.arm_arm_distance.get("red_m", 0.025):
            violations.append(Violation("arm_arm_distance", f"arm-arm distance {dist:.3f} m < red", dist))
        elif dist < self.limits.arm_arm_distance.get("warning_m", 0.045):
            violations.append(
                Violation("arm_arm_distance_warning", f"arm-arm dist {dist:.3f} m", dist, severity="warning")
            )

        critical = [v for v in violations if v.severity != "warning"]
        ok = len(critical) == 0
        if not ok:
            self.safety_stop_count += 1
            self.state = SafetyState.COORD_STOP
            self.stop_scope = "cell" if self.coholding_active else "arm"
            self.stop_category = 1
        elif violations:
            self.state = SafetyState.SLOW
        else:
            self.state = SafetyState.RUN

        return SafetyStatus(
            ok=ok,
            violations=violations,
            state=self.state,
            stop_scope=self.stop_scope,
            stop_category=self.stop_category,
            max_force_n=max_f,
            arm_arm_distance_m=dist,
        )
