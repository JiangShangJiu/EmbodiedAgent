#!/usr/bin/env python3
"""Generate the M7 reproducibility bundle under ``artifacts/repro_bundle/``."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco  # noqa: E402

from embodied_agent.agent.prompts import TASK_MESSAGE, build_system_prompt  # noqa: E402
from embodied_agent.agent.tools import tool_schemas  # noqa: E402
from embodied_agent.environment.dual_panda import DualPandaConfig  # noqa: E402


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git(cmd: list[str], cwd: Path = ROOT) -> str:
    try:
        out = subprocess.check_output(["git", *cmd], cwd=cwd, stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def main() -> int:
    out_dir = ROOT / "artifacts" / "repro_bundle"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_t1 = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    panda_xml_sha = _sha256_file(cfg_t1.panda_xml)

    pddlstream_dir = ROOT / "third_party" / "pddlstream"
    fd_bin = pddlstream_dir / "downward" / "builds" / "release" / "bin" / "downward"
    if not fd_bin.exists():
        fd_bin = pddlstream_dir / "downward" / "fast-downward.py"

    pin_files = [
        "pyproject.toml",
        "configs/global_limits.yaml",
        "configs/platform_dual_panda.yaml",
        "configs/platform_t2_handover.yaml",
        "configs/scene_t1_tray.yaml",
        "configs/scene_t2_handover.yaml",
        "benchmarks/holdout/holdout_scenes.jsonl",
        "benchmarks/holdout/manifest.json",
        "benchmarks/ablation/ablation_scenes.jsonl",
        "benchmarks/ablation/manifest.json",
        "benchmarks/diagnosis_corpus.jsonl",
        "docs/ANALYSIS_PLAN.md",
        "docs/EVALUATION.md",
    ]
    file_hashes = {rel: _sha256_file(ROOT / rel) for rel in pin_files}

    schemas = tool_schemas()
    prompt_text = build_system_prompt()
    bundle = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git": {
            "repo_commit": _git(["rev-parse", "HEAD"]),
            "repo_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
            "pddlstream_commit": _git(["rev-parse", "HEAD"], cwd=pddlstream_dir),
            "fast_downward_sha256": _sha256_file(fd_bin),
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "packages": {
                "mujoco": mujoco.__version__,
                "numpy": _pkg_version("numpy"),
                "scipy": _pkg_version("scipy"),
                "pydantic": _pkg_version("pydantic"),
                "pyyaml": _pkg_version("PyYAML"),
                "pytest": _pkg_version("pytest"),
            },
            "container_or_isolation": {
                "bwrap_version": subprocess.check_output(["bwrap", "--version"], text=True).strip()
                if Path("/usr/bin/bwrap").exists()
                else "unavailable",
                "docker_digest": os.environ.get("IMAGE_DIGEST", "host-native (no container)"),
            },
        },
        "assets": {
            "panda_xml_path": str(cfg_t1.panda_xml),
            "panda_xml_sha256": panda_xml_sha,
            "file_sha256": file_hashes,
        },
        "seeds": {
            "m5_l3_seed": 42,
            "m6_batch_seed_range": "42..71",
            "m7_holdout_root_seed": 20261129,
            "ablation_root_seed": 20261201,
        },
        "llm_pin": {
            "default_model": "deepseek-flash",
            "base_url": "https://api.deepseek.com",
            "temperature": 0.0,
            "thinking": "disabled",
            "max_tokens": 16384,
            "usd_per_cny": 1.0 / 7.1,
            "system_prompt_sha256": _sha256_text(prompt_text),
            "task_message_sha256": _sha256_text(TASK_MESSAGE),
            "tool_schemas_sha256": _sha256_text(json.dumps(schemas, sort_keys=True)),
        },
        "log_schemas": {
            "agent_events_jsonl": [
                "run_id", "ts", "event (start|llm_response|tool_call|tool_result|finish)",
                "step", "tool", "arguments", "result", "usage", "request_id", "model", "system_fingerprint",
            ],
            "episode_jsonl": [
                "scene_id", "seed", "mirror", "mass_scale", "friction_scale", "pose_noise_xy_m",
                "passed", "reason", "safety_stopped", "max_force_n", "internal_force_n",
                "rel_pose_error_m", "rel_ori_error_deg", "max_tilt_deg", "slip_m",
                "sync_error_ms", "min_arm_distance_m", "both_arms_released", "used_tamp", "elapsed_s",
            ],
        },
    }

    (out_dir / "bundle_manifest.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "system_prompt.txt").write_text(prompt_text, encoding="utf-8")
    (out_dir / "tool_schemas.json").write_text(json.dumps(schemas, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "CHECKLIST.md").write_text(
        "# Reproducibility Bundle\n\n"
        f"- Generated: `{bundle['generated_at']}`\n"
        f"- Git commit: `{bundle['git']['repo_commit']}`\n"
        f"- PDDLStream commit: `{bundle['git']['pddlstream_commit']}`\n"
        f"- MuJoCo: `{bundle['runtime']['packages']['mujoco']}`, Python `{bundle['runtime']['python']}`\n"
        f"- Analysis plan SHA256: `{file_hashes.get('docs/ANALYSIS_PLAN.md')}`\n"
        f"- Holdout SHA256: `{file_hashes.get('benchmarks/holdout/holdout_scenes.jsonl')}`\n"
        f"- Ablation SHA256: `{file_hashes.get('benchmarks/ablation/ablation_scenes.jsonl')}`\n"
        f"- System prompt SHA256: `{bundle['llm_pin']['system_prompt_sha256']}`\n\n"
        "## Exact reproduction commands\n\n"
        "```bash\n"
        "PYTHONPATH=src python3 scripts/seal_holdout.py --verify\n"
        "PYTHONPATH=src python3 scripts/seal_ablation.py --verify\n"
        "PYTHONPATH=src python3 scripts/smoke_m1.py\n"
        "PYTHONPATH=src python3 -m pytest -q\n"
        "PYTHONPATH=src python3 scripts/eval_diagnosis.py\n"
        "PYTHONPATH=src python3 scripts/eval_ablations.py --workers 4\n"
        "```\n",
        encoding="utf-8",
    )
    print(f"wrote reproducibility bundle -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
