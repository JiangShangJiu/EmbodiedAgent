#!/usr/bin/env python3
"""M1 smoke test: dual-Panda scene, predicates, safety, snapshot replay, DSL compile."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_agent.config import GlobalLimits, SceneConfig  # noqa: E402
from embodied_agent.environment.dual_panda import DualPandaConfig, DualPandaEnv  # noqa: E402
from embodied_agent.safety.monitor import SafetyMonitor  # noqa: E402
from embodied_agent.skills.compiler import StaticCompiler  # noqa: E402
from embodied_agent.skills.loader import load_skill  # noqa: E402
from embodied_agent.skills.samplers import SAMPLER_CATALOG  # noqa: E402
from embodied_agent.world_model.predicates import WorldModel  # noqa: E402


def main() -> int:
    limits = GlobalLimits.from_yaml(ROOT / "configs" / "global_limits.yaml")
    scene = SceneConfig.from_yaml(ROOT / "configs" / "scene_t1_tray.yaml")
    env = DualPandaEnv(DualPandaConfig.from_yaml(ROOT / "configs" / "platform_dual_panda.yaml"))
    wm = WorldModel(env, limits, region=scene.target_region)
    monitor = SafetyMonitor(limits)

    print(f"[env] nq={env.nq} nv={env.nv} nu={env.nu} ncon={env.data.ncon}")
    print(f"[pred] Graspable box/disk/tray = {wm.graspable('box')}/{wm.graspable('disk')}/{wm.graspable('tray')}")
    print(f"[pred] BimanualGraspable tray = {wm.bimanual_graspable('tray')}")
    print(f"[pred] HandEmpty left/right = {wm.hand_empty('left')}/{wm.hand_empty('right')}")
    status = monitor.check(env)
    print(f"[safety] ok={status.ok} violations={[v.code for v in status.violations]}")

    snap = env.snapshot()
    print(f"[snapshot] spec={snap.spec} size={snap.size} version={snap.mujoco_version} hash={snap.hash[:16]}")
    ctrl = np.zeros(env.nu)
    for _ in range(100):
        env.step(ctrl)
    h1 = env.state_hash()
    env.restore(snap)
    for _ in range(100):
        env.step(ctrl)
    h2 = env.state_hash()
    print(f"[snapshot] replay hash match = {h1 == h2}")

    skill = load_skill(ROOT / "tests" / "fixtures" / "skills" / "bimanual_carry.yaml")
    compiler = StaticCompiler(limits, SAMPLER_CATALOG)
    compiled = compiler.compile(skill)
    print(f"[dsl] {skill.name}@{skill.version} streams={len(compiled.streams)} steps={len(compiled.execution)}")
    print(f"[dsl] pddl action: {compiled.pddl_action.splitlines()[0]}")

    ok = (
        env.nq == 39
        and env.nu == 16
        and wm.graspable("box")
        and not wm.graspable("disk")
        and wm.bimanual_graspable("tray")
        and wm.hand_empty("left")
        and wm.hand_empty("right")
        and status.ok
        and h1 == h2
    )
    print("[result]", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
