"""Opt-in MuJoCo vision channel for the agent tools.

The platform has no model cameras, so this module uses named *free* cameras
(the same ``MjvCamera`` parameters for rendering and projection).  It exposes:

* ``render_rgb`` — offscreen RGB (no depth shader dependency);
* ``project`` — world point -> pixel + forward-depth;
* ``unproject`` — pixel + depth -> world point;
* ``raycast`` — pixel -> world point via ``mj_ray`` (metric, no depth scaling).

Everything is read-only; the TAMP/DSL/L0–L3 path is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


@dataclass(frozen=True)
class FreeCameraSpec:
    lookat: tuple[float, float, float] = (0.0, 0.0, 0.78)
    distance: float = 1.6
    azimuth: float = 135.0
    elevation: float = -30.0


_DEFAULT_CAMERAS = {"overview": FreeCameraSpec()}


class MujocoVision:
    """Free-camera RGB rendering and geometric projection helpers."""

    def __init__(
        self,
        env: Any,
        *,
        width: int = 320,
        height: int = 240,
        cameras: dict[str, FreeCameraSpec] | None = None,
    ):
        if width <= 0 or height <= 0:
            raise ValueError("width/height must be positive")
        self.env = env
        self.width = int(width)
        self.height = int(height)
        self.cameras = dict(cameras or _DEFAULT_CAMERAS)
        self._mjv_cameras: dict[str, mujoco.MjvCamera] = {}
        self._extrinsic_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._scene: mujoco.MjvScene | None = None
        self._option: mujoco.MjvOption | None = None
        self._renderer: mujoco.Renderer | None = None

    @property
    def camera_names(self) -> list[str]:
        return sorted(self.cameras)

    def _camera(self, name: str) -> mujoco.MjvCamera:
        if name not in self.cameras:
            raise KeyError(f"unknown camera {name!r}; available: {self.camera_names}")
        cam = self._mjv_cameras.get(name)
        if cam is None:
            spec = self.cameras[name]
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = spec.lookat
            cam.distance = spec.distance
            cam.azimuth = spec.azimuth
            cam.elevation = spec.elevation
            self._mjv_cameras[name] = cam
        return cam

    def _extrinsics(
        self, name: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (position, forward, up, right) in world coordinates."""
        cached = self._extrinsic_cache.get(name)
        if cached is not None:
            return cached
        if self._scene is None:
            self._scene = mujoco.MjvScene(self.env.model, maxgeom=10000)
            self._option = mujoco.MjvOption()
        mujoco.mjv_updateScene(
            self.env.model,
            self.env.data,
            self._option,
            None,
            self._camera(name),
            mujoco.mjtCatBit.mjCAT_ALL,
            self._scene,
        )
        gl_cam = self._scene.camera[0]
        pos = np.asarray(gl_cam.pos, dtype=float).copy()
        forward = np.asarray(gl_cam.forward, dtype=float).copy()
        up = np.asarray(gl_cam.up, dtype=float).copy()
        forward /= max(float(np.linalg.norm(forward)), 1e-12)
        up /= max(float(np.linalg.norm(up)), 1e-12)
        right = np.cross(forward, up)
        right /= max(float(np.linalg.norm(right)), 1e-12)
        result = (pos, forward, up, right)
        self._extrinsic_cache[name] = result
        return result

    def extrinsics(self, name: str = "overview") -> dict[str, Any]:
        pos, forward, up, right = self._extrinsics(name)
        return {
            "position": pos.tolist(),
            "forward": forward.tolist(),
            "up": up.tolist(),
            "right": right.tolist(),
        }

    def intrinsics(self, name: str = "overview") -> dict[str, Any]:
        self._camera(name)  # validate name
        fovy_deg = float(self.env.model.vis.global_.fovy)
        fy = 0.5 * self.height / np.tan(np.deg2rad(fovy_deg) / 2.0)
        fx = fy  # square pixels
        cx = 0.5 * (self.width - 1)
        cy = 0.5 * (self.height - 1)
        return {
            "width": self.width,
            "height": self.height,
            "fx": float(fx),
            "fy": float(fy),
            "cx": float(cx),
            "cy": float(cy),
            "fovy_deg": fovy_deg,
        }

    def project(self, camera: str, point: Any) -> dict[str, Any] | None:
        pos, forward, up, right = self._extrinsics(camera)
        rel = np.asarray(point, dtype=float) - pos
        depth = float(rel @ forward)
        if depth <= 1e-9:
            return None
        k = self.intrinsics(camera)
        u = k["cx"] + k["fx"] * float(rel @ right) / depth
        v = k["cy"] - k["fy"] * float(rel @ up) / depth
        return {"u": u, "v": v, "depth_m": depth}

    def unproject(self, camera: str, u: float, v: float, depth_m: float) -> np.ndarray:
        pos, forward, up, right = self._extrinsics(camera)
        k = self.intrinsics(camera)
        x = (float(u) - k["cx"]) / k["fx"]
        y = -(float(v) - k["cy"]) / k["fy"]
        return pos + float(depth_m) * (forward + x * right + y * up)

    def raycast(self, camera: str, u: float, v: float) -> dict[str, Any] | None:
        pos, forward, up, right = self._extrinsics(camera)
        k = self.intrinsics(camera)
        x = (float(u) - k["cx"]) / k["fx"]
        y = -(float(v) - k["cy"]) / k["fy"]
        direction = forward + x * right + y * up
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        geomid = np.zeros(1, dtype=np.int32)
        distance = float(
            mujoco.mj_ray(
                self.env.model,
                self.env.data,
                pos,
                direction,
                None,
                1,
                -1,
                geomid,
            )
        )
        if distance < 0.0:
            return None
        world = pos + distance * direction
        gid = int(geomid[0])
        geom_name = mujoco.mj_id2name(self.env.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        return {
            "world": world.tolist(),
            "distance_m": distance,
            "geom_id": gid,
            "geom": geom_name,
            "direction": direction.tolist(),
        }

    def render_rgb(self, camera: str = "overview") -> np.ndarray:
        cam = self._camera(camera)
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.env.model, height=self.height, width=self.width
            )
        self._renderer.update_scene(self.env.data, camera=cam)
        return self._renderer.render().copy()

    def save_rgb(self, path: str | Path, rgb: np.ndarray) -> Path:
        return save_rgb_ppm(path, rgb)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._scene = None
        self._option = None
        self._extrinsic_cache.clear()


def save_rgb_ppm(path: str | Path, rgb: np.ndarray) -> Path:
    """Write an RGB array as a binary PPM (no Pillow dependency)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    image = np.asarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB, got {image.shape}")
    h, w, _ = image.shape
    with out.open("wb") as handle:
        handle.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        handle.write(image.tobytes())
    return out
