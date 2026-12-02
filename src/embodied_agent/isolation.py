"""OS- and filesystem-level Oracle skill and sealed-holdout isolation (TASKS.md §9.2 M5).

Runtime agent/M6 worker processes must have zero access to ``benchmarks/oracle_skills/``
(and must not read ``benchmarks/holdout/`` during candidate generation).  When
Linux user-namespace mount isolation (``bwrap``) is permitted by the kernel,
spawned worker processes see empty ``--tmpfs`` overlays at those directories;
in-process loader and path guards enforce the same boundary unconditionally.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
ORACLE_DIR = (REPO_ROOT / "benchmarks" / "oracle_skills").resolve()
HOLDOUT_DIR = (REPO_ROOT / "benchmarks" / "holdout").resolve()
ISOLATED_ENV_VAR = "EMBODIED_AGENT_ISOLATED_ORACLE"


class OracleIsolationError(PermissionError):
    """Raised when an isolated runtime attempts to inspect or load Oracle assets."""


def _under_dir(path: str | Path, base: Path) -> bool:
    resolved = Path(path).expanduser().resolve(strict=False)
    base_res = base.resolve(strict=False)
    return resolved == base_res or base_res in resolved.parents


def is_oracle_path(path: str | Path) -> bool:
    return _under_dir(path, ORACLE_DIR)


def is_holdout_path(path: str | Path) -> bool:
    return _under_dir(path, HOLDOUT_DIR)


def in_isolated_process() -> bool:
    return os.environ.get(ISOLATED_ENV_VAR) == "1"


def assert_oracle_access_allowed(path: str | Path, *, allow_oracle: bool = True) -> None:
    if is_oracle_path(path) and (not allow_oracle or in_isolated_process()):
        raise OracleIsolationError(
            f"blocked access to isolated Oracle skill path {Path(path)}"
        )


def assert_agent_path_safe(path: str | Path) -> None:
    if is_oracle_path(path):
        raise OracleIsolationError(
            f"agent runtime/registry path cannot reside inside Oracle directory {ORACLE_DIR}"
        )
    if is_holdout_path(path):
        raise OracleIsolationError(
            f"agent runtime/registry path cannot reside inside sealed holdout directory {HOLDOUT_DIR}"
        )


def bwrap_available() -> bool:
    exe = shutil.which("bwrap")
    if not exe:
        return False
    try:
        proc = subprocess.run(
            [exe, "--dev-bind", "/", "/", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def wrap_isolated_command(
    cmd: Sequence[str],
    *,
    hide_oracle: bool = True,
    hide_holdout: bool = True,
    allow_bwrap: bool = True,
) -> tuple[list[str], dict[str, str], str]:
    """Wrap ``cmd`` in an OS mount-namespace overlay when ``bwrap`` is available."""
    env = os.environ.copy()
    env[ISOLATED_ENV_VAR] = "1"
    if allow_bwrap and bwrap_available():
        prefix = [shutil.which("bwrap") or "bwrap", "--dev-bind", "/", "/"]
        if hide_oracle and ORACLE_DIR.exists():
            prefix.extend(["--tmpfs", str(ORACLE_DIR)])
        if hide_holdout and HOLDOUT_DIR.exists():
            prefix.extend(["--tmpfs", str(HOLDOUT_DIR)])
        prefix.extend(["--setenv", ISOLATED_ENV_VAR, "1"])
        return prefix + list(cmd), env, "bwrap_mount_ns"
    return list(cmd), env, "env_path_guard"


def run_isolated_subprocess(
    cmd: Sequence[str],
    *,
    cwd: str | Path = REPO_ROOT,
    hide_oracle: bool = True,
    hide_holdout: bool = True,
    allow_bwrap: bool = True,
    timeout_s: float = 60.0,
) -> tuple[subprocess.CompletedProcess[str], str]:
    wrapped, env, mechanism = wrap_isolated_command(
        cmd,
        hide_oracle=hide_oracle,
        hide_holdout=hide_holdout,
        allow_bwrap=allow_bwrap,
    )
    proc = subprocess.run(
        wrapped,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return proc, mechanism
