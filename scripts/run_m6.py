#!/usr/bin/env python3
"""Run M6 independent agent runs (skill-gap diagnosis + DSL synthesis).

Real run (uses DEEPSEEK_API_KEY, never prints it):
    bash -ic 'PYTHONPATH=src python3 scripts/run_m6.py --runs 1'

Deterministic harness smoke (no API):
    PYTHONPATH=src python3 scripts/run_m6.py --mock

Fast pilot validation (L0–L2.5 + 2 feedback episodes, no confirmation):
    PYTHONPATH=src python3 scripts/run_m6.py --fast --runs 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_agent.agent import (  # noqa: E402
    AgentLoop,
    AgentTools,
    DeepSeekClient,
    ScriptedLLM,
    TASK_MESSAGE,
    build_system_prompt,
)
from embodied_agent.agent.isolation import ISOLATED_ENV_VAR  # noqa: E402
from embodied_agent.config import GlobalLimits, SceneConfig  # noqa: E402
from embodied_agent.environment.dual_panda import DualPandaConfig, DualPandaEnv  # noqa: E402
from embodied_agent.harness.mujoco import MujocoHarness  # noqa: E402
from embodied_agent.harness.vision import MujocoVision  # noqa: E402
from embodied_agent.skills.compiler import StaticCompiler  # noqa: E402
from embodied_agent.skills.loader import load_skill  # noqa: E402
from embodied_agent.skills.registry import SkillRegistry  # noqa: E402
from embodied_agent.skills.samplers import SAMPLER_CATALOG  # noqa: E402
from embodied_agent.world_model.predicates import WorldModel  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "skills" / "dsl_v2" / "valid_bimanual_carry.yaml"


def _parse_levels(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _build_tools(args: argparse.Namespace, run_dir: Path) -> AgentTools:
    limits = GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    env = DualPandaEnv(cfg)
    # The T1 tray starts outside the target region; keep the task non-trivial.
    env.set_object_pose("tray", np.array([0.0, -0.22, 0.765]), np.array([1.0, 0.0, 0.0, 0.0]))
    mujoco.mj_forward(env.model, env.data)
    wm = WorldModel(env, limits, region=scene.target_region)
    compiler = StaticCompiler(limits, SAMPLER_CATALOG)
    registry = SkillRegistry(run_dir / "registry")
    vision = MujocoVision(env) if args.enable_vision else None
    return AgentTools(
        MujocoHarness(env, limits, vision=vision),
        wm,
        limits,
        scene,
        compiler,
        registry,
        receipt_dir=run_dir / "audit",
        run_id=run_dir.name,
        enable_vision=args.enable_vision,
        vision_dir=run_dir / "observations",
        target_object="tray",
        goal_region="target_region",
        include_bimanual=False,
        require_full_validation=not args.allow_partial_registration,
        n_feedback=args.n_feedback,
        max_confirmation=args.max_confirmation,
        default_levels=args.validation_levels,
        seed=args.seed,
    )


def _mock_llm() -> ScriptedLLM:
    fixture = load_skill(FIXTURE)
    yaml_text = FIXTURE.read_text(encoding="utf-8")
    script = [
        ("get_world_state", {}),
        ("get_available_skills", {}),
        ("plan_task", {"goal_object": "tray"}),
        ("diagnose_failure", {}),
        ("generate_skill", {"yaml_text": yaml_text}),
        (
            "validate_skill",
            {
                "name": fixture.name,
                "version": fixture.version,
                "levels": ["L0"],
                "allow_partial": True,
            },
        ),
        ("register_skill", {"name": fixture.name, "version": fixture.version}),
        ("plan_task", {"goal_object": "tray"}),
        ("execute_plan", {}),
    ]
    return ScriptedLLM.from_tool_script(script)


def _policy_text(args: argparse.Namespace) -> str:
    gate = "partial allowed" if args.allow_partial_registration else "full L0–L3 record required"
    return (
        "\n\nRUN POLICY\n"
        f"Validation levels: {args.validation_levels}. n_feedback={args.n_feedback}, "
        f"max_confirmation={args.max_confirmation}. Registration gate: {gate}. "
        "Call validate_skill with exactly these levels. Do not skip a requested level."
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--enable-vision", action="store_true")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--thinking", choices=("enabled", "disabled"), default="disabled")
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-revisions", type=int, default=5)
    parser.add_argument("--n-feedback", type=int, default=10)
    parser.add_argument("--max-confirmation", type=int, default=100)
    parser.add_argument(
        "--validation-levels",
        default="l0,l1,l2,l2.5,l3-feedback,l3-confirmation",
        help="comma-separated validation levels",
    )
    parser.add_argument(
        "--allow-partial-registration",
        action="store_true",
        help="allow registering with fewer than the full L0–L3 levels (pilot only)",
    )
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts" / "m6_runs"))
    parser.add_argument(
        "--isolate-oracle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enforce process/FS Oracle isolation during M6 runs",
    )
    args = parser.parse_args()

    if args.isolate_oracle:
        import os

        os.environ[ISOLATED_ENV_VAR] = "1"

    if args.mock:
        # The scripted harness uses the fixture skill and L0-only validation;
        # this is a pipeline smoke, not a real M6 acceptance run.
        args.allow_partial_registration = True
    if args.fast:
        if args.validation_levels == "l0,l1,l2,l2.5,l3-feedback,l3-confirmation":
            args.validation_levels = "l0,l1,l2,l2.5,l3-feedback"
        if args.n_feedback == 10:
            args.n_feedback = 2
        args.allow_partial_registration = True
    args.validation_levels = _parse_levels(args.validation_levels)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for idx in range(args.runs):
        run_id = time.strftime("%Y%m%d_%H%M%S") + f"_{idx:02d}"
        run_dir = out_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        tools = _build_tools(args, run_dir)
        llm = (
            _mock_llm()
            if args.mock
            else DeepSeekClient(
                model=args.model,
                thinking=args.thinking,
                reasoning_effort=args.reasoning_effort,
            )
        )
        loop = AgentLoop(
            tools,
            llm,
            max_steps=args.max_steps,
            max_revisions=args.max_revisions,
            seed=args.seed,
            log_path=run_dir / "events.jsonl",
            run_id=run_id,
        )
        print(f"[{run_id}] starting (mock={args.mock}, levels={args.validation_levels})")
        result = loop.run(system_prompt=build_system_prompt() + _policy_text(args))
        summary = result.to_dict()
        summary.update(
            {
                "run_id": run_id,
                "mock": bool(args.mock),
                "model": args.model,
                "thinking": args.thinking,
                "reasoning_effort": args.reasoning_effort,
                "validation_levels": list(args.validation_levels),
                "allow_partial_registration": bool(args.allow_partial_registration),
                "registered": result.domain_version_end != result.domain_version_start,
                "execution_success": bool(
                    result.last_execution and result.last_execution.get("success")
                ),
                "last_validation": tools.last_validation,
                "last_failure": tools.last_failure,
                "registry_dir": str(run_dir / "registry"),
            }
        )
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[{run_id}] outcome={result.outcome} llm_calls={result.llm_calls} "
            f"tool_calls={result.tool_calls} revisions={result.revisions} "
            f"tokens={result.prompt_tokens}+{result.completion_tokens} "
            f"cost_cny={result.cost_cny:.4f} registered={summary['registered']} "
            f"exec={summary['execution_success']} wall={result.wall_time_s:.1f}s"
        )
        summaries.append({k: summary[k] for k in summary if k != "messages"})

    aggregate = {
        "runs": len(summaries),
        "success": sum(1 for s in summaries if s["outcome"] == "success"),
        "registered": sum(1 for s in summaries if s["registered"]),
        "execution_success": sum(1 for s in summaries if s["execution_success"]),
        "mean_revisions": (
            sum(s["revisions"] for s in summaries) / len(summaries) if summaries else 0.0
        ),
        "mean_llm_calls": (
            sum(s["llm_calls"] for s in summaries) / len(summaries) if summaries else 0.0
        ),
        "total_prompt_tokens": sum(s["prompt_tokens"] for s in summaries),
        "total_completion_tokens": sum(s["completion_tokens"] for s in summaries),
        "total_cost_cny": sum(s["cost_cny"] for s in summaries),
        "mock": bool(args.mock),
        "validation_levels": list(args.validation_levels),
        "rows": summaries,
    }
    (out_dir / "runs_summary.json").write_text(
        json.dumps(aggregate, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"aggregate: runs={aggregate['runs']} success={aggregate['success']} "
        f"registered={aggregate['registered']} exec={aggregate['execution_success']} "
        f"mean_revisions={aggregate['mean_revisions']:.2f} "
        f"tokens={aggregate['total_prompt_tokens']}+{aggregate['total_completion_tokens']} "
        f"cost_cny={aggregate['total_cost_cny']:.4f}"
    )
    return 0 if aggregate["execution_success"] == aggregate["runs"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
