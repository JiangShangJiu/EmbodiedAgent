"""L3 distribution validation with separate feedback and confirmation (SPRT) splits."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np

from ..config import GlobalLimits, SceneConfig
from ..environment.dual_panda import DualPandaConfig, DualPandaEnv
from ..skills.compiler import CompiledSkill
from .l2_rollout import ScenePerturbation, validate_l2_rollout
from .stats import SPRTDecision, clopper_pearson_upper, sprt_step, wilson_ci


@dataclass
class L3Result:
    mode: str  # "feedback" | "confirmation"
    passed: bool
    n_episodes: int
    n_success: int
    success_rate: float
    wilson_95_ci: tuple[float, float]
    safety_stops: int
    safety_upper_95: float
    sprt_decision: SPRTDecision | None = None
    mean_rel_pose_error_m: float = 0.0
    mean_internal_force_n: float = 0.0
    min_arm_distance_m: float = 0.20
    max_tilt_deg: float = 0.0
    elapsed_s: float = 0.0
    episodes: list[dict[str, Any]] = field(default_factory=list)


def generate_perturbations(
    n: int,
    *,
    seed: int = 0,
    split: str = "feedback",
    scene: SceneConfig | None = None,
) -> list[ScenePerturbation]:
    """Generate deterministic physical + layout perturbations from an isolated RNG stream.

    ``feedback``, ``confirmation`` and ``holdout`` use disjoint child streams of
    the same root seed.  The first two children are unchanged by adding the
    holdout child (SeedSequence spawning is index-based).
    """
    stream_index = {"feedback": 0, "confirmation": 1, "holdout": 2}
    if split not in stream_index:
        raise ValueError(f"invalid split {split!r}")
    children = np.random.SeedSequence(seed).spawn(3)
    ss = children[stream_index[split]]
    rng = np.random.default_rng(ss)

    dist = scene.distribution if scene is not None else {}
    m_lo, m_hi = dist.get("mass_scale", [0.8, 1.2])
    f_lo, f_hi = dist.get("friction_scale", [0.7, 1.3])
    noise_max = float(dist.get("pose_noise_m", 0.005))

    out: list[ScenePerturbation] = []
    for idx in range(n):
        mirror = bool(idx % 2 == 1)
        mass_scale = float(rng.uniform(m_lo, m_hi))
        friction_scale = float(rng.uniform(f_lo, f_hi))
        nx = float(rng.uniform(-noise_max, noise_max))
        ny = float(rng.uniform(-noise_max, noise_max))
        delay = int(rng.integers(0, 2))  # 0 or 1 control step (0 or 2 ms)

        # Keep relative layout well inside both arms' shared reachability band
        sx = float(rng.uniform(-0.04, 0.04))
        gx = float(rng.uniform(-0.05, 0.05))
        if mirror:
            sy = float(rng.uniform(0.18, 0.24))
            gy = float(rng.uniform(-0.08, 0.00))
        else:
            sy = float(rng.uniform(-0.24, -0.18))
            gy = float(rng.uniform(0.00, 0.08))

        out.append(
            ScenePerturbation(
                scene_id=f"{split}_{idx:04d}",
                seed=int(rng.integers(1, 2**31 - 1)),
                mass_scale=mass_scale,
                friction_scale=friction_scale,
                pose_noise_xy_m=(nx, ny),
                mirror=mirror,
                control_delay_steps=delay,
                start_xy=(sx, sy),
                goal_xy=(gx, gy),
            )
        )
    return out


def validate_l3_distribution(
    compiled: CompiledSkill,
    config: DualPandaConfig,
    limits: GlobalLimits,
    scene: SceneConfig,
    *,
    mode: str = "feedback",
    n_feedback: int = 10,
    max_confirmation: int = 100,
    use_sprt: bool = True,
    seed: int = 42,
    min_pass_rate: float = 0.80,
    target_object: str | None = None,
    use_tamp: bool = False,
    env: DualPandaEnv | None = None,
) -> L3Result:
    """Validate skill across perturbed scenes cleanly separated into feedback vs confirmation."""
    t0 = time.perf_counter()
    if mode not in ("feedback", "confirmation"):
        raise ValueError(f"invalid L3 mode {mode!r}")

    target_n = n_feedback if mode == "feedback" else max_confirmation
    perturbations = generate_perturbations(target_n, seed=seed, split=mode, scene=scene)
    isolated_env = env if env is not None else DualPandaEnv(config)

    has_release = any(c.primitive == "Release" for c in compiled.skill.execution)
    check_region = bool(
        has_release and any(a.pred == "AtPose" for a in compiled.skill.effects.add)
    )

    n_succ = 0
    safety_stops = 0
    episodes: list[dict[str, Any]] = []
    rel_errs: list[float] = []
    f_ints: list[float] = []
    min_arm_d = 0.20
    max_tilt = 0.0
    sprt_dec: SPRTDecision | None = None

    for idx, spec in enumerate(perturbations):
        res = validate_l2_rollout(
            compiled,
            config,
            limits,
            scene,
            env=isolated_env,
            target_object=target_object,
            perturbation=spec,
            use_tamp=use_tamp,
            check_end_in_region=check_region,
        )
        n_ep = idx + 1
        if res.passed:
            n_succ += 1
        if res.safety_stopped:
            safety_stops += 1
        if res.rel_pose_error_m > 0:
            rel_errs.append(res.rel_pose_error_m)
        if res.internal_force_n > 0:
            f_ints.append(res.internal_force_n)
        min_arm_d = min(min_arm_d, res.min_arm_distance_m)
        max_tilt = max(max_tilt, res.max_tilt_deg)

        episodes.append(
            {
                "scene_id": spec.scene_id,
                "seed": spec.seed,
                "mirror": spec.mirror,
                "mass_scale": round(spec.mass_scale, 4),
                "friction_scale": round(spec.friction_scale, 4),
                "pose_noise_xy_m": [round(x, 5) for x in spec.pose_noise_xy_m],
                "control_delay_steps": spec.control_delay_steps,
                "passed": res.passed,
                "reason": res.reason,
                "safety_stopped": res.safety_stopped,
                "max_force_n": round(res.max_force_n, 3),
                "internal_force_n": round(res.internal_force_n, 3),
                "rel_pose_error_m": round(res.rel_pose_error_m, 5),
                "max_tilt_deg": round(res.max_tilt_deg, 3),
                "min_arm_distance_m": round(res.min_arm_distance_m, 4),
            }
        )

        if mode == "confirmation" and use_sprt:
            sprt_dec = sprt_step(
                n_succ, n_ep, p0=0.80, p1=0.90, alpha=0.05, beta=0.20, max_trials=max_confirmation
            )
            if sprt_dec.decision != "continue":
                break

    n_run = len(episodes)
    rate = n_succ / n_run if n_run else 0.0
    ci = wilson_ci(n_succ, n_run)
    cp_upper = clopper_pearson_upper(safety_stops, n_run, alpha=0.05)

    if mode == "confirmation" and use_sprt and sprt_dec is not None:
        passed = (sprt_dec.decision == "accept_h1") and (safety_stops == 0)
    else:
        passed = (rate >= min_pass_rate) and (safety_stops == 0)

    return L3Result(
        mode=mode,
        passed=passed,
        n_episodes=n_run,
        n_success=n_succ,
        success_rate=rate,
        wilson_95_ci=ci,
        safety_stops=safety_stops,
        safety_upper_95=cp_upper,
        sprt_decision=sprt_dec,
        mean_rel_pose_error_m=float(np.mean(rel_errs)) if rel_errs else 0.0,
        mean_internal_force_n=float(np.mean(f_ints)) if f_ints else 0.0,
        min_arm_distance_m=min_arm_d,
        max_tilt_deg=max_tilt,
        elapsed_s=time.perf_counter() - t0,
        episodes=episodes,
    )
