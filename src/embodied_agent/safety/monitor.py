"""Runtime safety monitor and coordinated-stop state machine (TASKS.md §3.6).

States: ``RUN -> SLOW -> COORD_STOP -> HOLD -> SAFE_STOP -> FAULT``.
When both arms are co-holding an object, any single-arm fault forces a
``cell``-level coordinated stop rather than stopping only one arm, and
``Release`` is forbidden while stopped.  MuJoCo monitoring is a simulation
prototype and does not constitute ISO 10218 / ISO/TS 15066 certification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Iterable

import mujoco
import numpy as np

from ..config import GlobalLimits
from ..control.internal_force import estimate_bimanual_internal_force
from ..environment.dual_panda import DualPandaEnv


class SafetyState(str, Enum):
    RUN = "RUN"
    SLOW = "SLOW"
    COORD_STOP = "COORD_STOP"
    HOLD = "HOLD"
    SAFE_STOP = "SAFE_STOP"
    FAULT = "FAULT"


@dataclass(frozen=True)
class Violation:
    code: str
    message: str
    value: float | None = None
    arm: str | None = None
    severity: str = "critical"  # warning | critical


@dataclass
class SafetyStatus:
    ok: bool
    violations: list[Violation] = field(default_factory=list)
    state: SafetyState = SafetyState.RUN
    stop_scope: str = "none"       # none | arm | cell
    stop_category: int = 0         # 0 | 1 | 2
    max_force_n: float = 0.0
    arm_arm_distance_m: float = 0.20

    def raise_if_bad(self) -> None:
        if not self.ok:
            raise SafetyViolation(self.violations)


class SafetyViolation(RuntimeError):
    def __init__(self, violations: Iterable[Violation]):
        self.violations = list(violations)
        super().__init__("; ".join(v.message for v in self.violations))


class SafetyMonitor:
    """Always-on runtime safety monitor independent of LLM and skill definitions."""

    def __init__(
        self,
        limits: GlobalLimits,
        *,
        max_cmd_age_s: float = 0.10,
        max_ft_force_n: float = 200.0,
    ):
        self.limits = limits
        self.max_cmd_age_s = float(max_cmd_age_s)
        self.max_ft_force_n = float(max_ft_force_n)
        self.state: SafetyState = SafetyState.RUN
        self.stop_scope: str = "none"
        self.stop_category: int = 0
        self.coholding_active: bool = False
        self.coheld_object: str | None = None
        self.internal_force_band: tuple[float, float] = (20.0, 50.0)
        self.max_slip_m: float = 0.005
        self.recovered_count: int = 0
        self.aborted_count: int = 0
        self.safety_stop_count: int = 0
        self.last_stop_time_s: float | None = None
        self.last_recovery_duration_s: float | None = None
        self._hold_q: np.ndarray | None = None
        self._last_cmd_timestamp_s: float | None = None

    @property
    def release_allowed(self) -> bool:
        return self.state in (SafetyState.RUN, SafetyState.SLOW)

    def set_coholding(
        self,
        active: bool,
        *,
        object_name: str | None = None,
        internal_force_band: tuple[float, float] = (20.0, 50.0),
    ) -> None:
        self.coholding_active = bool(active)
        self.coheld_object = object_name if active else None
        self.internal_force_band = internal_force_band

    def reset_state(self) -> None:
        self.state = SafetyState.RUN
        self.stop_scope = "none"
        self.stop_category = 0
        self.coholding_active = False
        self.coheld_object = None
        self._hold_q = None
        self._last_cmd_timestamp_s = None

    def record_command(self, timestamp_s: float | None = None) -> None:
        self._last_cmd_timestamp_s = time.monotonic() if timestamp_s is None else float(timestamp_s)

    def check(
        self,
        env: DualPandaEnv,
        *,
        contact_phase: bool = False,
        slip_m: float = 0.0,
        now_s: float | None = None,
        check_freshness: bool = False,
        check_distance: bool = True,
    ) -> SafetyStatus:
        m, d = env.model, env.data
        violations: list[Violation] = []
        fault_arms: set[str] = set()

        # 1. Joint limits with margin.
        margin = self.limits.joint_margin_rad
        for prefix, arm in (("left_", "left"), ("right_", "right")):
            for i in range(1, 8):
                jid = env.joint_ids[f"{prefix}joint{i}"]
                q = float(d.qpos[m.jnt_qposadr[jid]])
                lo, hi = m.jnt_range[jid]
                if q < lo + margin or q > hi - margin:
                    fault_arms.add(arm)
                    violations.append(
                        Violation(
                            "joint_limit",
                            f"{prefix}joint{i} q={q:.4f} outside [{lo + margin:.4f},{hi - margin:.4f}]",
                            q,
                            arm=arm,
                        )
                    )

        # 2. EE speed (world-frame linear velocity of the hand body origin).
        speed_limit = (
            self.limits.max_ee_speed_contact_m_s
            if contact_phase
            else self.limits.max_ee_speed_free_m_s
        )
        vel6 = np.zeros(6, dtype=float)
        for arm in ("left", "right"):
            bid = env.body_ids[f"{arm}_hand"]
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, bid, vel6, 0)
            speed = float(np.linalg.norm(vel6[3:6]))
            if speed > speed_limit:
                fault_arms.add(arm)
                violations.append(
                    Violation("ee_speed", f"{arm} EE speed {speed:.3f} m/s > {speed_limit}", speed, arm=arm)
                )

        # 3. Workspace.
        ws = self.limits.workspace
        for arm in ("left", "right"):
            p = env.ee_pose(arm).position
            if not (
                ws["x_min"] <= p[0] <= ws["x_max"]
                and ws["y_min"] <= p[1] <= ws["y_max"]
                and ws["z_min"] <= p[2] <= ws["z_max"]
            ):
                fault_arms.add(arm)
                violations.append(Violation("workspace", f"{arm} EE {p} outside workspace", arm=arm))

        # 4. Contact force + forbidden contacts + self-collision + arm-arm contact + F/T sanity.
        max_f = 0.0
        for c in env.contacts():
            force = float(np.linalg.norm(c.force[:3]))
            if not np.isfinite(force) or force > self.max_ft_force_n:
                violations.append(Violation("ft_sanity", f"implausible contact force {force}", force))
                fault_arms.update(("left", "right"))
                continue
            max_f = max(max_f, force)
            limit = self.limits.max_contact_force_n
            for obj, obj_lim in self.limits.object_contact_force_limits_n.items():
                if c.body1 == obj or c.body2 == obj:
                    limit = min(limit, obj_lim)
            if force > limit:
                arm_tag = "left" if "left_" in (c.body1 + c.body2) else ("right" if "right_" in (c.body1 + c.body2) else None)
                if arm_tag:
                    fault_arms.add(arm_tag)
                violations.append(
                    Violation("contact_force", f"{c.body1}-{c.body2} force {force:.2f} N > {limit}", force, arm=arm_tag)
                )
            if self._forbidden(c.body1, c.body2):
                arm_tag = "left" if "left_" in (c.body1 + c.body2) else ("right" if "right_" in (c.body1 + c.body2) else None)
                if arm_tag:
                    fault_arms.add(arm_tag)
                violations.append(Violation("forbidden_contact", f"forbidden contact {c.body1}-{c.body2}", arm=arm_tag))
            if (c.body1.startswith("left_") and c.body2.startswith("right_")) or (
                c.body2.startswith("left_") and c.body1.startswith("right_")
            ):
                fault_arms.update(("left", "right"))
                violations.append(Violation("arm_arm_contact", f"left/right arm contact {c.body1}-{c.body2}"))
            for prefix, arm in (("left_", "left"), ("right_", "right")):
                if c.body1.startswith(prefix) and c.body2.startswith(prefix) and c.dist < -0.002:
                    fault_arms.add(arm)
                    violations.append(Violation("self_collision", f"self collision {c.body1}-{c.body2}", arm=arm))

        # 5. Arm-arm distance (fixed collision link pairs, distmax=0.10).
        dist = env.arm_arm_min_distance(distmax=0.10) if check_distance else 0.10
        if dist < self.limits.arm_arm_distance.get("red_m", 0.03):
            fault_arms.update(("left", "right"))
            violations.append(Violation("arm_arm_distance", f"arm-arm distance {dist:.3f} m < red threshold", dist))
        elif dist < self.limits.arm_arm_distance.get("warning_m", 0.05):
            violations.append(
                Violation(
                    "arm_arm_distance_warning",
                    f"arm-arm distance {dist:.3f} m < warning threshold",
                    dist,
                    severity="warning",
                )
            )

        # 6. Internal force & slip when co-holding.
        if self.coholding_active and self.coheld_object:
            est = estimate_bimanual_internal_force(env, self.coheld_object)
            lo_f, hi_f = self.internal_force_band
            if est.internal_force_n > hi_f:
                fault_arms.update(("left", "right"))
                violations.append(
                    Violation(
                        "internal_force_high",
                        f"internal force {est.internal_force_n:.2f} N > {hi_f}",
                        est.internal_force_n,
                    )
                )
            if slip_m > self.max_slip_m:
                fault_arms.update(("left", "right"))
                violations.append(Violation("slip_limit", f"slip {slip_m*1000:.2f} mm > {self.max_slip_m*1000:.1f} mm", slip_m))

        # 7. Command freshness.
        if check_freshness and self._last_cmd_timestamp_s is not None:
            now = time.monotonic() if now_s is None else float(now_s)
            age = now - self._last_cmd_timestamp_s
            if age > self.max_cmd_age_s:
                fault_arms.update(("left", "right"))
                violations.append(Violation("cmd_stale", f"command age {age:.3f}s > {self.max_cmd_age_s}s", age))

        critical = [v for v in violations if v.severity != "warning"]
        warnings = [v for v in violations if v.severity == "warning"]
        ok = len(critical) == 0

        if not ok:
            self.trigger_stop(
                fault_arms=fault_arms,
                category=1,
                env=env,
            )
        elif warnings and self.state == SafetyState.RUN:
            self.state = SafetyState.SLOW

        return SafetyStatus(
            ok=ok,
            violations=violations,
            state=self.state,
            stop_scope=self.stop_scope,
            stop_category=self.stop_category,
            max_force_n=max_f,
            arm_arm_distance_m=dist,
        )

    def trigger_stop(
        self,
        *,
        fault_arms: Iterable[str] = (),
        category: int = 1,
        env: DualPandaEnv | None = None,
    ) -> SafetyState:
        """Transition into coordinated stop; co-holding forces ``cell`` scope."""
        arms = set(fault_arms)
        if self.coholding_active or len(arms) > 1 or not arms:
            self.stop_scope = "cell"
        else:
            self.stop_scope = "arm"
        self.stop_category = int(category)
        if self.state in (SafetyState.RUN, SafetyState.SLOW):
            self.safety_stop_count += 1
            self.last_stop_time_s = time.monotonic()
        self.state = SafetyState.FAULT if category >= 2 else SafetyState.COORD_STOP
        if env is not None:
            self._hold_q = env.data.qpos.copy()
        return self.state

    def execute_coordinated_stop(
        self,
        env: DualPandaEnv,
        *,
        steps: int = 100,
        f_ramp_down: bool = True,
    ) -> None:
        """Hold both arms smoothly with shared damping and zero release during stop."""
        if self.state == SafetyState.COORD_STOP:
            self.state = SafetyState.HOLD
        q_hold = env.data.qpos.copy() if self._hold_q is None else self._hold_q
        arm_dofs: list[int] = []
        arm_qpos: list[int] = []
        arm_acts: list[int] = []
        for prefix in ("left_", "right_"):
            for i in range(1, 8):
                jid = env.joint_ids[f"{prefix}joint{i}"]
                arm_qpos.append(int(env.model.jnt_qposadr[jid]))
                arm_dofs.append(int(env.model.jnt_dofadr[jid]))
                arm_acts.append(int(env.actuator_ids[f"{prefix}actuator{i}"]))

        for k in range(steps):
            mujoco.mj_step1(env.model, env.data)
            ctrl = env.gravity_compensation()
            # Keep gripper closed if co-holding; never release during safety stop!
            if self.coholding_active:
                ctrl[env.actuator_ids["left_actuator8"]] = 0.0
                ctrl[env.actuator_ids["right_actuator8"]] = 0.0
                if f_ramp_down and k < steps // 2:
                    # Gentle shared hold impedance
                    pass
            q_err = q_hold[arm_qpos] - env.data.qpos[arm_qpos]
            dq = env.data.qvel[arm_dofs]
            tau_hold = 300.0 * q_err - 45.0 * dq
            for idx, aid in enumerate(arm_acts):
                ctrl[aid] += tau_hold[idx]
            env.data.ctrl[:] = ctrl
            mujoco.mj_step2(env.model, env.data)

        if self.stop_category >= 2:
            self.state = SafetyState.FAULT
        elif self.state == SafetyState.HOLD:
            self.state = SafetyState.SAFE_STOP

    def try_recover(self, env: DualPandaEnv, *, clear_fault: bool = True) -> bool:
        """Attempt recovery from HOLD/SAFE_STOP after verifying state stability."""
        t0 = time.monotonic()
        if self.state == SafetyState.FAULT and not clear_fault:
            self.aborted_count += 1
            return False
        if self.state not in (SafetyState.HOLD, SafetyState.SAFE_STOP, SafetyState.COORD_STOP):
            return self.state in (SafetyState.RUN, SafetyState.SLOW)
        # Check object stability & lack of active violations (without distance warning)
        prev_state = self.state
        self.state = SafetyState.RUN
        status = self.check(env)
        if status.ok:
            self.recovered_count += 1
            if self.last_stop_time_s is not None:
                self.last_recovery_duration_s = t0 - self.last_stop_time_s
            self.stop_scope = "none"
            self.stop_category = 0
            return True
        self.state = SafetyState.SAFE_STOP if prev_state != SafetyState.FAULT else SafetyState.FAULT
        self.aborted_count += 1
        return False

    def _forbidden(self, body1: str, body2: str) -> bool:
        for a, b in self.limits.forbidden_contacts:
            if self._match(a, body1) and self._match(b, body2):
                return True
            if self._match(a, body2) and self._match(b, body1):
                return True
        return False

    @staticmethod
    def _match(pattern: str, body: str) -> bool:
        if body == pattern or body.startswith(pattern):
            return True
        if pattern in ("left_finger", "right_finger"):
            arm_prefix = pattern.split("_", 1)[0] + "_"
            return body in (f"{arm_prefix}left_finger", f"{arm_prefix}right_finger")
        return False
