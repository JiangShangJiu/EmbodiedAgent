from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

from embodied_agent.agent.isolation import (
    HOLDOUT_DIR,
    ORACLE_DIR,
    OracleIsolationError,
    bwrap_available,
    run_isolated_subprocess,
)
from embodied_agent.agent.tools import AgentTools
from embodied_agent.config import GlobalLimits, SceneConfig
from embodied_agent.environment.dual_panda import DualPandaConfig, DualPandaEnv
from embodied_agent.skills.compiler import StaticCompiler
from embodied_agent.skills.loader import load_skill
from embodied_agent.skills.registry import SkillRegistry
from embodied_agent.skills.samplers import SAMPLER_CATALOG
from embodied_agent.world_model.predicates import WorldModel

ROOT = Path(__file__).resolve().parents[1]
ORACLE_YAML = ORACLE_DIR / "bimanual_carry.yaml"


def test_loader_and_symlink_block_oracle_when_disallowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Explicit allow_oracle=False blocks even via symlink.
    link = tmp_path / "sneaky_link.yaml"
    link.symlink_to(ORACLE_YAML)
    with pytest.raises(OracleIsolationError):
        load_skill(link, allow_oracle=False)

    # Environment isolation flag blocks default load_skill too.
    monkeypatch.setenv("EMBODIED_AGENT_ISOLATED_ORACLE", "1")
    with pytest.raises(OracleIsolationError):
        load_skill(ORACLE_YAML)


def test_agent_tools_rejects_oracle_registry_and_yaml_references(
    tmp_path: Path,
    fresh_env: DualPandaEnv,
    limits: GlobalLimits,
    scene: SceneConfig,
    compiler: StaticCompiler,
) -> None:
    cfg = DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml")
    wm = WorldModel(fresh_env, limits, region=scene.target_region)

    with pytest.raises(OracleIsolationError):
        AgentTools(
            fresh_env,
            wm,
            limits,
            scene,
            cfg,
            compiler,
            SkillRegistry(ORACLE_DIR / "sneaky_reg"),
        )

    tools = AgentTools(
        fresh_env,
        wm,
        limits,
        scene,
        cfg,
        compiler,
        SkillRegistry(tmp_path / "reg"),
    )
    bad = tools.generate_skill("skill:\n  name: bad\n  description: benchmarks/oracle_skills/bimanual_carry.yaml\n")
    assert bad["ok"] is False
    assert bad["stage"] == "isolation"


def test_subprocess_oracle_isolation_hides_oracle_and_allows_m6_mock(tmp_path: Path) -> None:
    probe_code = "\n".join(
        [
            "import os",
            "from pathlib import Path",
            "from embodied_agent.skills.loader import load_skill",
            f"odir = Path({str(ORACLE_DIR)!r})",
            f"hdir = Path({str(HOLDOUT_DIR)!r})",
            "print('ORACLE_ENTRIES', len(list(odir.iterdir())) if odir.exists() else 0)",
            "print('HOLDOUT_ENTRIES', len(list(hdir.iterdir())) if hdir.exists() else 0)",
            "try:",
            f"    load_skill({str(ORACLE_YAML)!r})",
            "    raise SystemExit(2)",
            "except PermissionError:",
            "    print('LOADER_BLOCKED')",
        ]
    )
    proc, mech = run_isolated_subprocess(
        [sys.executable, "-c", probe_code],
        cwd=ROOT,
        timeout_s=30.0,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "LOADER_BLOCKED" in proc.stdout
    if bwrap_available():
        assert mech == "bwrap_mount_ns"
        assert "ORACLE_ENTRIES 0" in proc.stdout
        assert "HOLDOUT_ENTRIES 0" in proc.stdout

    # Also verify run_m6.py --mock completes cleanly under OS isolation
    mock_out = tmp_path / "m6_iso"
    proc_m6, _ = run_isolated_subprocess(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_m6.py"),
            "--mock",
            "--out-dir",
            str(mock_out),
        ],
        cwd=ROOT,
        timeout_s=90.0,
    )
    assert proc_m6.returncode == 0, proc_m6.stderr + proc_m6.stdout
