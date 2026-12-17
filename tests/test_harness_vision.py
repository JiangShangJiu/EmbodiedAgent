"""Phase 3 opt-in vision channel tests."""

from __future__ import annotations

import numpy as np
import pytest

from embodied_agent.agent.tools import AgentTools, tool_schemas
from embodied_agent.environment.dual_panda import DualPandaEnv
from embodied_agent.harness.mujoco import MujocoHarness
from embodied_agent.harness.vision import MujocoVision
from embodied_agent.skills.registry import SkillRegistry


def test_project_unproject_and_raycast_roundtrip(fresh_env: DualPandaEnv) -> None:
    vision = MujocoVision(fresh_env, width=64, height=48)
    try:
        point = fresh_env.object_pose("tray").position
        projected = vision.project("overview", point)
        assert projected is not None
        back = vision.unproject(
            "overview", projected["u"], projected["v"], projected["depth_m"]
        )
        assert np.allclose(back, point, atol=1e-6)

        hit = vision.raycast("overview", projected["u"], projected["v"])
        assert hit is not None
        assert hit["distance_m"] > 0.0
        assert hit["geom"]
    finally:
        vision.close()


def test_render_rgb_shape(fresh_env: DualPandaEnv) -> None:
    vision = MujocoVision(fresh_env, width=64, height=48)
    try:
        rgb = vision.render_rgb("overview")
        assert rgb.shape == (48, 64, 3)
        assert rgb.dtype == np.uint8
    finally:
        vision.close()


def test_tool_schemas_vision_toggle() -> None:
    assert len(tool_schemas()) == 8
    vision_schemas = tool_schemas(include_vision=True)
    assert len(vision_schemas) == 10
    names = [schema["function"]["name"] for schema in vision_schemas]
    assert "observe_scene" in names
    assert "project_point" in names


def test_agent_tools_observe_and_project(
    tmp_path,
    fresh_env: DualPandaEnv,
    limits,
    scene,
    wm,
    compiler,
) -> None:
    vision = MujocoVision(fresh_env, width=64, height=48)
    try:
        tools = AgentTools(
            MujocoHarness(fresh_env, limits, vision=vision),
            wm,
            limits,
            scene,
            compiler,
            SkillRegistry(tmp_path / "registry"),
            enable_vision=True,
            vision_dir=tmp_path / "observations",
            run_id="vision-test",
        )
        scene_result = tools.observe_scene("overview")
        assert scene_result["ok"] is True
        path = scene_result["rgb_path"]
        assert path.endswith(".ppm")
        assert open(path, "rb").read(2) == b"P6"

        point = fresh_env.object_pose("tray").position
        projected = tools.project_point(
            "overview", x=float(point[0]), y=float(point[1]), z=float(point[2])
        )
        assert projected["ok"] is True
        assert projected["mode"] == "project"

        back = tools.project_point(
            "overview",
            u=projected["u"],
            v=projected["v"],
            depth_m=projected["depth_m"],
        )
        assert back["ok"] is True
        assert back["mode"] == "unproject"
        assert np.allclose(back["world"], point, atol=1e-6)

        ray = tools.project_point("overview", u=projected["u"], v=projected["v"])
        assert ray["ok"] is True
        assert ray["mode"] == "raycast"
        assert ray["geom"]
    finally:
        vision.close()


def test_agent_tools_rejects_vision_without_capability(
    tmp_path,
    fresh_env: DualPandaEnv,
    limits,
    scene,
    wm,
    compiler,
) -> None:
    with pytest.raises(ValueError):
        AgentTools(
            MujocoHarness(fresh_env, limits),
            wm,
            limits,
            scene,
            compiler,
            SkillRegistry(tmp_path / "registry"),
            enable_vision=True,
        )
