#!/usr/bin/env python3
"""M5 single-arm baseline: attempt T1 with only the left arm on perturbed scenes.

Expected result: 0/N (the task requires bimanual co-holding; the single-arm
attempt also slips under payload with the Menagerie gripper).  Success requires
the tray to be lifted (>0.80 m), upright (<5 deg), and inside the target region.

    PYTHONPATH=src python3 scripts/eval_m5_single_arm.py --n 50
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco  # noqa: E402

from embodied_agent.config import GlobalLimits, SceneConfig  # noqa: E402
from embodied_agent.environment.dual_panda import DualPandaConfig, DualPandaEnv  # noqa: E402
from embodied_agent.execution.primitives import PrimitiveRunner  # noqa: E402
from embodied_agent.planning.motion.dual_arm_ik import hand_pose_from_grasp_pose, solve_arm_ik  # noqa: E402
from embodied_agent.safety.monitor import SafetyMonitor  # noqa: E402
from embodied_agent.validation.l2_rollout import apply_scene_perturbation  # noqa: E402
from embodied_agent.validation.l3_distribution import generate_perturbations  # noqa: E402
from embodied_agent.validation.stats import clopper_pearson_upper, wilson_ci  # noqa: E402
from embodied_agent.world_model.predicates import WorldModel  # noqa: E402


def _tilt_deg(env: DualPandaEnv) -> float:
    q = env.object_pose("tray").quaternion
    r = np.empty(9)
    mujoco.mju_quat2Mat(r, q)
    return float(np.degrees(np.arccos(np.clip(r.reshape(3, 3)[2, 2], -1.0, 1.0))))


def run_episode(
    env: DualPandaEnv,
    limits: GlobalLimits,
    scene: SceneConfig,
    spec,
) -> dict:
    start, goal = apply_scene_perturbation(env, scene, spec, target_object="tray")
    wm = WorldModel(env, limits, region=scene.target_region)
    monitor = SafetyMonitor(limits)
    runner = PrimitiveRunner(env, wm, limits, monitor)

    hq_l = np.array([0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0])
    hl = hand_pose_from_grasp_pose(start.position + np.array([-0.17, 0.0, 0.02]), hq_l)
    ik = solve_arm_ik(env.model, env.data, "left", hl.position, hl.quaternion, ignored_bodies=("tray",))
    statuses: list[str] = []
    max_tray_z = float(start.position[2])

    if ik.success:
        statuses.append(runner.move_joint("left", ik.q, max_joint_vel=0.4).status)
        statuses.append(runner.grasp("left", "tray").status)
        statuses.append(runner.move_relative("left", np.array([0.0, 0.0, 0.14])).status)
        max_tray_z = max(max_tray_z, float(env.object_pose("tray").position[2]))
        delta = goal.position[:2] - start.position[:2]
        statuses.append(
            runner.move_relative("left", np.array([delta[0], delta[1], 0.0]), timeout_s=8.0).status
        )
        for _ in range(300):
            env.step_physics(runner._assemble_ctrl())
            max_tray_z = max(max_tray_z, float(env.object_pose("tray").position[2]))
    else:
        statuses.append("ik_failed")

    tilt = _tilt_deg(env)
    in_region = wm.in_region("tray", region=scene.target_region)
    carried = max_tray_z > 0.80
    passed = bool(in_region and tilt < 5.0 and carried and monitor.safety_stop_count == 0)
    return {
        "scene_id": spec.scene_id,
        "seed": spec.seed,
        "passed": passed,
        "in_region": bool(in_region),
        "tilt_deg": round(tilt, 3),
        "max_tray_z_m": round(max_tray_z, 4),
        "carried": bool(carried),
        "safety_stops": int(monitor.safety_stop_count),
        "statuses": statuses,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("feedback", "confirmation"), default="feedback")
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "eval_m5_single_arm.json"))
    args = parser.parse_args()

    limits = GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    env = DualPandaEnv(cfg)
    specs = generate_perturbations(args.n, seed=args.seed, split=args.split, scene=scene)

    episodes = []
    t0 = time.time()
    for idx, spec in enumerate(specs):
        ep = run_episode(env, limits, scene, spec)
        episodes.append(ep)
        if (idx + 1) % 10 == 0:
            print(f"  {idx + 1}/{len(specs)} episodes, successes={sum(e['passed'] for e in episodes)}")

    n = len(episodes)
    succ = sum(e["passed"] for e in episodes)
    report = {
        "baseline": "single_arm_left",
        "n": n,
        "success": succ,
        "success_rate": succ / n if n else 0.0,
        "wilson_95_ci": wilson_ci(succ, n) if n else (0.0, 0.0),
        "safety_stops": sum(e["safety_stops"] for e in episodes),
        "safety_upper_95": clopper_pearson_upper(sum(e["safety_stops"] for e in episodes), n) if n else 1.0,
        "split": args.split,
        "seed": args.seed,
        "elapsed_s": time.time() - t0,
        "episodes": episodes,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"single-arm baseline: {succ}/{n} success, Wilson95={report['wilson_95_ci']}, "
        f"safety_stops={report['safety_stops']}, elapsed={report['elapsed_s']:.1f}s"
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
