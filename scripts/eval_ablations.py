#!/usr/bin/env python3
"""Run M7 full ablation matrix + Holm–Bonferroni tests on the sealed ablation set."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from embodied_agent.config import GlobalLimits, SceneConfig  # noqa: E402
from embodied_agent.environment.dual_panda import DualPandaConfig, DualPandaEnv  # noqa: E402
from embodied_agent.skills.compiler import CompiledSkill, StaticCompiler  # noqa: E402
from embodied_agent.skills.loader import load_skill, load_skill_text  # noqa: E402
from embodied_agent.skills.registry import SkillRegistry  # noqa: E402
from embodied_agent.skills.samplers import SAMPLER_CATALOG  # noqa: E402
from embodied_agent.validation.ablation_baselines import (  # noqa: E402
    eval_t2_maintain_ablation,
    make_no_l3_nominal_candidate,
    run_code_as_policies_episode,
    run_random_grid_dsl_search,
    run_sequential_dual_arm_episode,
    run_symbolic_unavailable_episode,
)
from embodied_agent.validation.l2_rollout import ScenePerturbation, validate_l2_rollout  # noqa: E402
from embodied_agent.validation.stats import (  # noqa: E402
    clopper_pearson_upper,
    holm_bonferroni,
    mcnemar_exact,
    wilson_ci,
)
from eval_m5_single_arm import run_episode as single_arm_episode  # noqa: E402

ABLATION_DIR = ROOT / "benchmarks" / "ablation"
SCENES = ABLATION_DIR / "ablation_scenes.jsonl"
MANIFEST = ABLATION_DIR / "manifest.json"
DEFAULT_RELEASE_SKILL = (
    ROOT
    / "artifacts"
    / "m6_release_registered"
    / "registry"
    / "bimanual_tray_carry"
    / "0.1.2"
    / "skill.yaml"
)
DEFAULT_COHOLD_REGISTRY = ROOT / "artifacts" / "m6_full" / "20261129_175950_00" / "registry"
ORACLE_YAML = ROOT / "benchmarks" / "oracle_skills" / "bimanual_carry.yaml"
PUSH_ORACLE_YAML = ROOT / "benchmarks" / "oracle_skills" / "single_arm_push.yaml"

ALL_CONDITIONS = (
    "full_system",
    "cohold_only_m6",
    "oracle",
    "single_arm",
    "independent_dual_arm",
    "sequential_dual_arm",
    "no_internal_force",
    "no_maintain_constraint",
    "llm_dsl_no_tamp",
    "no_l3",
    "no_persistence",
    "retrieval_only",
    "code_as_policies",
)

# Worker globals (initialized per spawned process to reuse MjModel/Env safely).
_W_STATE: dict[str, Any] = {}


def _init_worker(full_skill_yaml: str, cohold_reg: str, no_l3_yaml: str) -> None:
    limits = GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    comp = StaticCompiler(limits, SAMPLER_CATALOG)

    full_spec = load_skill_text(full_skill_yaml)
    full_compiled = comp.compile(full_spec)

    reg_co = SkillRegistry(cohold_reg)
    co_spec = reg_co.load("bimanual_tray_carry", "0.1.2")
    co_compiled = comp.compile(co_spec)

    ora_compiled = comp.compile(load_skill(ORACLE_YAML, allow_oracle=True))
    push_compiled = comp.compile(load_skill(PUSH_ORACLE_YAML, allow_oracle=True))
    no_l3_compiled = comp.compile(load_skill_text(no_l3_yaml))

    _W_STATE.clear()
    _W_STATE.update(
        {
            "limits": limits,
            "scene": scene,
            "cfg": cfg,
            "env": DualPandaEnv(cfg),
            "skills": {
                "full_system": full_compiled,
                "cohold_only_m6": co_compiled,
                "oracle": ora_compiled,
                "no_l3": no_l3_compiled,
                "push": push_compiled,
            },
        }
    )


def _has_release(compiled: CompiledSkill) -> bool:
    return any(c.primitive == "Release" for c in compiled.skill.execution)


def _l2_episode_row(
    cond: str,
    compiled: CompiledSkill,
    spec: ScenePerturbation,
    *,
    use_tamp: bool,
    use_internal_force: bool,
    use_rel_constraint: bool,
) -> dict[str, Any]:
    limits = _W_STATE["limits"]
    scene = _W_STATE["scene"]
    cfg = _W_STATE["cfg"]
    env = _W_STATE["env"]

    res = validate_l2_rollout(
        compiled,
        cfg,
        limits,
        scene,
        env=env,
        target_object="tray",
        perturbation=spec,
        use_tamp=use_tamp,
        check_end_in_region=True,
        use_internal_force_control=use_internal_force,
        use_rel_constraint=use_rel_constraint,
    )
    released = _has_release(compiled) and res.passed
    return {
        "scene_id": spec.scene_id,
        "seed": spec.seed,
        "mirror": bool(spec.mirror),
        "mass_scale": round(spec.mass_scale, 4),
        "friction_scale": round(spec.friction_scale, 4),
        "pose_noise_xy_m": list(spec.pose_noise_xy_m),
        "passed": bool(res.passed),
        "strict_passed": bool(res.passed and released),
        "both_arms_released": bool(released),
        "reason": res.reason,
        "safety_stopped": bool(res.safety_stopped),
        "max_force_n": round(float(res.max_force_n), 3),
        "internal_force_n": round(float(res.internal_force_n), 3),
        "rel_pose_error_m": round(float(res.rel_pose_error_m), 5),
        "rel_ori_error_deg": round(float(res.rel_ori_error_deg), 3),
        "max_tilt_deg": round(float(res.max_tilt_deg), 3),
        "slip_m": round(float(res.slip_m), 5),
        "sync_error_ms": round(float(res.sync_error_ms), 3),
        "min_arm_distance_m": round(float(res.min_arm_distance_m), 4),
        "used_tamp": bool(res.used_tamp),
        "elapsed_s": round(float(res.elapsed_s), 2),
    }


def _eval_one_episode(task: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    cond, spec_dict = task
    spec = ScenePerturbation(
        scene_id=spec_dict["scene_id"],
        seed=int(spec_dict["seed"]),
        mass_scale=float(spec_dict["mass_scale"]),
        friction_scale=float(spec_dict["friction_scale"]),
        pose_noise_xy_m=tuple(float(v) for v in spec_dict["pose_noise_xy_m"]),
        mirror=bool(spec_dict["mirror"]),
        control_delay_steps=int(spec_dict["control_delay_steps"]),
        start_xy=tuple(float(v) for v in spec_dict["start_xy"]) if spec_dict.get("start_xy") else None,
        goal_xy=tuple(float(v) for v in spec_dict["goal_xy"]) if spec_dict.get("goal_xy") else None,
    )
    limits = _W_STATE["limits"]
    scene = _W_STATE["scene"]
    env = _W_STATE["env"]
    skills = _W_STATE["skills"]

    if cond == "full_system":
        return _l2_episode_row(cond, skills["full_system"], spec, use_tamp=True, use_internal_force=True, use_rel_constraint=True)
    if cond == "cohold_only_m6":
        return _l2_episode_row(cond, skills["cohold_only_m6"], spec, use_tamp=True, use_internal_force=True, use_rel_constraint=True)
    if cond == "oracle":
        return _l2_episode_row(cond, skills["oracle"], spec, use_tamp=True, use_internal_force=True, use_rel_constraint=True)
    if cond == "independent_dual_arm":
        return _l2_episode_row(cond, skills["full_system"], spec, use_tamp=True, use_internal_force=False, use_rel_constraint=False)
    if cond == "no_internal_force":
        return _l2_episode_row(cond, skills["full_system"], spec, use_tamp=True, use_internal_force=False, use_rel_constraint=True)
    if cond == "no_maintain_constraint":
        return _l2_episode_row(cond, skills["full_system"], spec, use_tamp=True, use_internal_force=True, use_rel_constraint=False)
    if cond == "llm_dsl_no_tamp":
        return _l2_episode_row(cond, skills["full_system"], spec, use_tamp=False, use_internal_force=True, use_rel_constraint=True)
    if cond == "no_l3":
        return _l2_episode_row(cond, skills["no_l3"], spec, use_tamp=True, use_internal_force=True, use_rel_constraint=True)
    if cond == "single_arm":
        ep = single_arm_episode(env, limits, scene, spec)
        ep["mirror"] = bool(spec.mirror)
        ep["max_tilt_deg"] = float(ep.get("tilt_deg", 0.0))
        ep["safety_stopped"] = bool(ep.get("safety_stops", 0) > 0)
        ep["strict_passed"] = bool(ep.get("passed"))
        ep["both_arms_released"] = False
        ep["slip_m"] = 0.0
        ep["rel_pose_error_m"] = 0.0
        ep["internal_force_n"] = 0.0
        ep["min_arm_distance_m"] = 0.2
        if not ep.get("passed"):
            ep["reason"] = "single_arm_not_carried"
        return ep
    if cond == "sequential_dual_arm":
        row = run_sequential_dual_arm_episode(env, limits, scene, spec)
        row["strict_passed"] = bool(row["passed"])
        return row
    if cond == "code_as_policies":
        row = run_code_as_policies_episode(env, limits, scene, spec)
        row["strict_passed"] = bool(row["passed"])
        return row
    if cond == "no_persistence":
        row = run_symbolic_unavailable_episode(env, limits, scene, spec, mode="no_persistence")
        row["strict_passed"] = bool(row["passed"])
        return row
    if cond == "retrieval_only":
        row = run_symbolic_unavailable_episode(env, limits, scene, spec, mode="retrieval_only", push_skill=skills["push"])
        row["strict_passed"] = bool(row["passed"])
        return row
    raise ValueError(cond)


def _summarize(cond: str, rows: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    n = len(rows)
    k = sum(1 for r in rows if r["passed"])
    k_strict = sum(1 for r in rows if r.get("strict_passed", r["passed"]))
    safety = sum(1 for r in rows if r.get("safety_stopped"))
    rel_ok = sum(1 for r in rows if r.get("both_arms_released"))
    m_rows = [r for r in rows if r.get("mirror")]
    nm_rows = [r for r in rows if not r.get("mirror")]
    ftypes: dict[str, int] = {}
    for r in rows:
        if r["passed"]:
            continue
        key = str(r.get("reason", "unknown")).split(":", 1)[0] or "unknown"
        ftypes[key] = ftypes.get(key, 0) + 1
    return {
        "condition": cond,
        "n": n,
        "success": k,
        "success_rate": k / n if n else 0.0,
        "wilson_95": list(wilson_ci(k, n)) if n else [0.0, 1.0],
        "strict_success": k_strict,
        "strict_success_rate": k_strict / n if n else 0.0,
        "strict_wilson_95": list(wilson_ci(k_strict, n)) if n else [0.0, 1.0],
        "both_arms_released": rel_ok,
        "safety_stops": safety,
        "safety_upper_95": clopper_pearson_upper(safety, n) if n else 1.0,
        "mirror_success": sum(1 for r in m_rows if r["passed"]),
        "mirror_n": len(m_rows),
        "non_mirror_success": sum(1 for r in nm_rows if r["passed"]),
        "non_mirror_n": len(nm_rows),
        "mean_rel_pose_error_m": float(np.mean([r.get("rel_pose_error_m", 0.0) for r in rows])) if rows else 0.0,
        "mean_internal_force_n": float(np.mean([r.get("internal_force_n", 0.0) for r in rows])) if rows else 0.0,
        "mean_slip_m": float(np.mean([r.get("slip_m", 0.0) for r in rows])) if rows else 0.0,
        "max_slip_m": max((r.get("slip_m", 0.0) for r in rows), default=0.0),
        "min_arm_distance_m": min((r.get("min_arm_distance_m", 0.2) for r in rows), default=0.2),
        "max_tilt_deg": max((r.get("max_tilt_deg", 0.0) for r in rows), default=0.0),
        "failure_types": ftypes,
        "wall_time_s": round(wall_s, 2),
    }


def _find_release_skill(explicit_path: str | None) -> Path:
    if explicit_path:
        return Path(explicit_path)
    reg_dirs = sorted((ROOT / "artifacts" / "m6_release").glob("*/registry"))
    for reg_dir in reversed(reg_dirs):
        reg = SkillRegistry(reg_dir)
        for entry in reversed(reg.list("registered")):
            p = reg_dir / entry.skill_file
            data = yaml.safe_load(p.read_text(encoding="utf-8"))["skill"]
            if any(st.get("primitive") == "Release" for st in data.get("execution", [])):
                return p
    return DEFAULT_RELEASE_SKILL


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-skill", default=None)
    parser.add_argument("--cohold-registry", default=str(DEFAULT_COHOLD_REGISTRY))
    parser.add_argument("--n", type=int, default=0, help="0 uses all scenes in ablation_scenes.jsonl")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--conditions", nargs="+", default=list(ALL_CONDITIONS))
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "ablation_summary.json"))
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    raw_rows = [json.loads(line) for line in SCENES.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.n > 0:
        raw_rows = raw_rows[: args.n]

    skill_path = _find_release_skill(args.release_skill)
    full_yaml = skill_path.read_text(encoding="utf-8")
    no_l3_yaml = make_no_l3_nominal_candidate(full_yaml)
    print(f"ablation n={len(raw_rows)} manifest={manifest['sha256_jsonl'][:16]}… skill={skill_path}")

    out_dir = ROOT / "artifacts" / "ablations"
    out_dir.mkdir(parents=True, exist_ok=True)

    results_by_cond: dict[str, dict[str, Any]] = {}
    episodes_by_cond: dict[str, list[dict[str, Any]]] = {}

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=max(1, args.workers),
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(full_yaml, args.cohold_registry, no_l3_yaml),
    ) as pool:
        for cond in args.conditions:
            t0 = time.time()
            tasks = [(cond, row) for row in raw_rows]
            rows = list(pool.map(_eval_one_episode, tasks))
            wall = time.time() - t0
            episodes_by_cond[cond] = rows
            summ = _summarize(cond, rows, wall)
            results_by_cond[cond] = summ
            ep_path = out_dir / f"ablation_{cond}_episodes.jsonl"
            with ep_path.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(
                f"  [{cond:22s}] {summ['success']:2d}/{summ['n']} "
                f"(strict {summ['strict_success']:2d}/{summ['n']}) "
                f"Wilson95={[round(x, 3) for x in summ['wilson_95']]} "
                f"safety={summ['safety_stops']} wall={wall:.1f}s"
            )

    # Sample-efficiency baseline: random/grid DSL search (budget 5 and 25)
    limits = GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    rand5 = run_random_grid_dsl_search(cfg, limits, scene, budget=5, seed=20261201)
    rand25 = run_random_grid_dsl_search(cfg, limits, scene, budget=25, seed=20261202)
    print(f"  [random_grid_dsl@5     ] found={rand5['found_valid_skill']} l0={rand5['l0_valid_count']}/5")
    print(f"  [random_grid_dsl@25    ] found={rand25['found_valid_skill']} l0={rand25['l0_valid_count']}/25 l2={rand25['l2_valid_count']}/25")

    # T2 MaintainConstraint paired perturbation check (n=20)
    t2_cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_t2_handover.yaml")
    t2_scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t2_handover.yaml")
    t2_ab = eval_t2_maintain_ablation(t2_cfg, limits, t2_scene, n=20, seed=20261201)
    t2_b = sum(1 for a, b in zip(t2_ab["on_episodes"], t2_ab["off_episodes"]) if a["passed"] and not b["passed"])
    t2_c = sum(1 for a, b in zip(t2_ab["on_episodes"], t2_ab["off_episodes"]) if not a["passed"] and b["passed"])
    t2_ab["mcnemar_p"] = mcnemar_exact(t2_b, t2_c)
    t2_ab["on_wilson_95"] = list(wilson_ci(t2_ab["maintain_on_success"], t2_ab["n"]))
    t2_ab["off_wilson_95"] = list(wilson_ci(t2_ab["maintain_off_success"], t2_ab["n"]))
    print(
        f"  [t2_maintain_constraint] ON={t2_ab['maintain_on_success']}/{t2_ab['n']} "
        f"OFF={t2_ab['maintain_off_success']}/{t2_ab['n']} McNemar p={t2_ab['mcnemar_p']:.3e}"
    )

    # Paired McNemar exact tests vs full_system + Holm-Bonferroni correction across secondary family
    comparisons: list[dict[str, Any]] = []
    if "full_system" in episodes_by_cond:
        ref_rows = episodes_by_cond["full_system"]
        for cond, rows in episodes_by_cond.items():
            if cond == "full_system":
                continue
            use_strict = cond == "cohold_only_m6"
            b = sum(
                1
                for ra, rb in zip(ref_rows, rows)
                if ra.get("strict_passed" if use_strict else "passed")
                and not rb.get("strict_passed" if use_strict else "passed")
            )
            c = sum(
                1
                for ra, rb in zip(ref_rows, rows)
                if not ra.get("strict_passed" if use_strict else "passed")
                and rb.get("strict_passed" if use_strict else "passed")
            )
            comparisons.append(
                {
                    "comparison": f"full_system vs {cond}",
                    "endpoint": "strict_with_release" if use_strict else "carry_l2",
                    "primary": cond == "independent_dual_arm",
                    "b_full_only": b,
                    "c_other_only": c,
                    "p_raw": mcnemar_exact(b, c),
                }
            )
        # Apply Holm-Bonferroni across all secondary comparisons (keep primary separate per pre-registration)
        sec_indices = [i for i, item in enumerate(comparisons) if not item["primary"]]
        adj = holm_bonferroni([comparisons[i]["p_raw"] for i in sec_indices])
        for idx_pos, p_adj in zip(sec_indices, adj):
            comparisons[idx_pos]["p_holm"] = p_adj
        for item in comparisons:
            if item["primary"]:
                item["p_holm"] = item["p_raw"]  # single pre-registered primary hypothesis

    payload = {
        "dataset": manifest,
        "full_skill_path": str(skill_path),
        "conditions": results_by_cond,
        "comparisons": comparisons,
        "random_grid_dsl": {
            "budget_5": {k: v for k, v in rand5.items() if k != "best_skill_yaml"},
            "budget_25": {k: v for k, v in rand25.items() if k != "best_skill_yaml"},
        },
        "t2_maintain_constraint": t2_ab,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
