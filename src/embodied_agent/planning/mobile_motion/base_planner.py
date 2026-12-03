"""Mobile base stance sampling and obstacle-avoiding SE(2) path planning.

Provides exact 2D oriented bounding box (OBB) collision checking (both unladen
and carrying a wide crate in front of the robot), stance sampling for shelves,
pallets, workstations, buffers, and conveyors, and clearance-aware A* +
string-pulling + smooth SE(2) trajectory generation.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

import numpy as np

from ...environment.mobile_dual_panda import (
    BasePose,
    ConveyorSpec,
    MobileDualPandaConfig,
    SupportSlotSpec,
)


def wrap_angle(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def angle_diff(target: float, source: float) -> float:
    return wrap_angle(target - source)


@dataclass(frozen=True)
class BaseTrajectory:
    """Smooth time-parameterized SE(2) trajectory for the holonomic mobile base."""

    waypoints: np.ndarray  # (N, 3) -> [x, y, yaw] (continuously unwrapped yaw)
    times: np.ndarray      # (N,)

    @property
    def duration_s(self) -> float:
        return float(self.times[-1] - self.times[0]) if len(self.times) else 0.0

    @property
    def length_m(self) -> float:
        if len(self.waypoints) < 2:
            return 0.0
        diffs = np.diff(self.waypoints[:, :2], axis=0)
        return float(np.sum(np.linalg.norm(diffs, axis=1)))

    def sample(self, t: float) -> tuple[BasePose, np.ndarray]:
        """Return ``(BasePose, vel_xy_yaw[3])`` at time ``t``."""
        if len(self.times) == 0:
            return BasePose(0.0, 0.0, 0.0), np.zeros(3, dtype=float)
        if len(self.times) == 1 or t <= self.times[0]:
            w = self.waypoints[0]
            return BasePose(float(w[0]), float(w[1]), float(w[2])), np.zeros(3, dtype=float)
        if t >= self.times[-1]:
            w = self.waypoints[-1]
            return BasePose(float(w[0]), float(w[1]), float(w[2])), np.zeros(3, dtype=float)

        idx = int(np.searchsorted(self.times, t, side="right")) - 1
        idx = max(0, min(idx, len(self.times) - 2))
        t0, t1 = float(self.times[idx]), float(self.times[idx + 1])
        dt = max(t1 - t0, 1e-9)
        u = (t - t0) / dt
        w0 = self.waypoints[idx]
        w1 = self.waypoints[idx + 1]
        if idx == 0 and len(self.times) == 2:
            s = 3.0 * u * u - 2.0 * u * u * u
            ds = (6.0 * u - 6.0 * u * u) / dt
        else:
            s = u
            ds = 1.0 / dt
        pos = (1.0 - s) * w0 + s * w1
        vel = ds * (w1 - w0)
        return BasePose(float(pos[0]), float(pos[1]), float(pos[2])), vel


class MobileObstacleMap:
    """2D obstacle map built from all scene fixtures and conveyors."""

    def __init__(self, config: MobileDualPandaConfig, safety_margin_m: float = 0.075):
        self.config = config
        self.safety_margin_m = float(safety_margin_m)
        self.bounds = config.base_bounds_xy  # (xmin, xmax, ymin, ymax)
        self.obstacles: list[tuple[str, tuple[float, float, float, float]]] = []
        for name, fix in config.fixtures.items():
            self.obstacles.append((name, fix.footprint_aabb_2d()))
        for name, conv in config.conveyors.items():
            self.obstacles.append((name, conv.footprint_aabb_2d()))

    def min_clearance(self, x: float, y: float) -> float:
        best = 10.0
        for _, (ox0, ox1, oy0, oy1) in self.obstacles:
            cx = min(max(x, ox0), ox1)
            cy = min(max(y, oy0), oy1)
            d = float(math.hypot(x - cx, y - cy))
            if d < best:
                best = d
        return best

    def pose_collision_free(
        self,
        bp: BasePose,
        *,
        carrying_crate: bool = False,
        extra_margin_m: float = 0.0,
        use_oriented_box: bool = True,
    ) -> tuple[bool, str]:
        """Check whether mobile base at ``bp`` is inside bounds and clear of all fixtures."""
        xmin, xmax, ymin, ymax = self.bounds
        bx, by = self.config.base_footprint_half_xy
        if not (xmin + bx <= bp.x <= xmax - bx and ymin + by <= bp.y <= ymax - by):
            return False, "base_out_of_bounds"

        margin = self.safety_margin_m + extra_margin_m
        front_ext = 0.14 if carrying_crate else 0.0

        if not use_oriented_box:
            # Conservative transit disk (robot rotates freely once pulled clear of fixture face)
            r = max(bx, by) + (0.08 if carrying_crate else 0.04) + margin
            for name, (ox0, ox1, oy0, oy1) in self.obstacles:
                cx = min(max(bp.x, ox0), ox1)
                cy = min(max(bp.y, oy0), oy1)
                if math.hypot(bp.x - cx, bp.y - cy) < r:
                    return False, f"base_obstacle_collision:{name}"
            return True, ""

        c, s = math.cos(bp.yaw), math.sin(bp.yaw)
        hx = bx + 0.5 * front_ext + margin
        hy = by + margin
        rx = bp.x + 0.5 * front_ext * c
        ry = bp.y + 0.5 * front_ext * s

        for name, (ox0, ox1, oy0, oy1) in self.obstacles:
            ocx = 0.5 * (ox0 + ox1)
            ocy = 0.5 * (oy0 + oy1)
            ohx = 0.5 * (ox1 - ox0)
            ohy = 0.5 * (oy1 - oy0)
            dx = rx - ocx
            dy = ry - ocy

            if abs(dx) > ohx + hx * abs(c) + hy * abs(s):
                continue
            if abs(dy) > ohy + hx * abs(s) + hy * abs(c):
                continue
            dx_r = dx * c + dy * s
            dy_r = -dx * s + dy * c
            if abs(dx_r) > hx + ohx * abs(c) + ohy * abs(s):
                continue
            if abs(dy_r) > hy + ohx * abs(s) + ohy * abs(c):
                continue
            return False, f"base_obstacle_collision:{name}"
        return True, ""

    def segment_collision_free(
        self,
        bp1: BasePose,
        bp2: BasePose,
        *,
        carrying_crate: bool = False,
        step_m: float = 0.05,
        step_rad: float = 0.15,
        use_oriented_box: bool = True,
    ) -> tuple[bool, str]:
        dist = math.hypot(bp2.x - bp1.x, bp2.y - bp1.y)
        dyaw = angle_diff(bp2.yaw, bp1.yaw)
        n = max(2, int(math.ceil(max(dist / step_m, abs(dyaw) / step_rad))) + 1)
        for alpha in np.linspace(0.0, 1.0, n):
            a = float(alpha)
            bp = BasePose(
                bp1.x + a * (bp2.x - bp1.x),
                bp1.y + a * (bp2.y - bp1.y),
                bp1.yaw + a * dyaw,
            )
            # Only apply front carry extension during transit interior (endpoints face fixture deck)
            check_carry = carrying_crate and (0.12 < a < 0.88)
            ok, reason = self.pose_collision_free(
                bp, carrying_crate=check_carry, use_oriented_box=use_oriented_box
            )
            if not ok:
                return False, reason
        return True, ""


def sample_base_stances_for_slot(
    slot: SupportSlotSpec,
    obs_map: MobileObstacleMap,
    *,
    standoff_candidates_m: tuple[float, ...] = (0.68, 0.72, 0.64, 0.76),
    lateral_offsets_m: tuple[float, ...] = (0.0, -0.06, 0.06),
    carrying_crate: bool = False,
) -> list[BasePose]:
    """Sample collision-free mobile base stances facing a shelf/pallet/station/buffer slot."""
    yaw = float(slot.approach_yaw)
    fwd = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
    lat = np.array([-math.sin(yaw), math.cos(yaw)], dtype=float)
    target_xy = np.array([slot.center[0], slot.center[1]], dtype=float)

    stances: list[BasePose] = []
    for standoff in standoff_candidates_m:
        for lat_off in lateral_offsets_m:
            xy = target_xy - standoff * fwd + lat_off * lat
            bp = BasePose(round(float(xy[0]), 4), round(float(xy[1]), 4), round(yaw, 5))
            ok, _ = obs_map.pose_collision_free(bp, carrying_crate=False)
            if ok:
                stances.append(bp)
    return stances


def sample_base_stances_for_point(
    target_xy: np.ndarray,
    preferred_yaw: float,
    obs_map: MobileObstacleMap,
    *,
    standoff_candidates_m: tuple[float, ...] = (0.68, 0.64, 0.72, 0.76),
    yaw_offsets_rad: tuple[float, ...] = (0.0, 0.20, -0.20),
    carrying_crate: bool = False,
) -> list[BasePose]:
    """Sample collision-free stances around an arbitrary world XY point."""
    t_xy = np.asarray(target_xy, dtype=float)[:2]
    stances: list[BasePose] = []
    for dyaw in yaw_offsets_rad:
        yaw = wrap_angle(preferred_yaw + dyaw)
        fwd = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
        for standoff in standoff_candidates_m:
            xy = t_xy - standoff * fwd
            bp = BasePose(round(float(xy[0]), 4), round(float(xy[1]), 4), round(yaw, 5))
            ok, _ = obs_map.pose_collision_free(bp, carrying_crate=carrying_crate)
            if ok:
                stances.append(bp)
    return stances


def sample_base_stances_for_conveyor(
    conv: ConveyorSpec,
    x_along: float,
    obs_map: MobileObstacleMap,
    *,
    standoff_m: float = 0.68,
) -> list[BasePose]:
    """Sample collision-free operating stances facing the conveyor belt at ``x_along``."""
    d_hat = conv.direction_xy()
    if conv.approach_side == "neg_y":
        face_vec = np.array([-d_hat[1], d_hat[0]], dtype=float)
    else:
        face_vec = np.array([d_hat[1], -d_hat[0]], dtype=float)
    yaw = float(math.atan2(face_vec[1], face_vec[0]))
    c_xy = conv.center_xy()
    pt_on_belt = c_xy + x_along * d_hat

    stances: list[BasePose] = []
    for ds in (0.0, -0.04, 0.04):
        xy = pt_on_belt - (standoff_m + ds) * face_vec
        bp = BasePose(round(float(xy[0]), 4), round(float(xy[1]), 4), round(yaw, 5))
        ok, _ = obs_map.pose_collision_free(bp, carrying_crate=False)
        if ok:
            stances.append(bp)
    return stances


def plan_base_path(
    start: BasePose,
    goal: BasePose,
    obs_map: MobileObstacleMap,
    *,
    carrying_crate: bool = False,
    grid_res_m: float = 0.08,
    max_lin_vel: float = 0.46,
    max_ang_vel: float = 0.85,
) -> BaseTrajectory | None:
    """Plan a smooth collision-free SE(2) mobile base trajectory using A* + shortcutting."""
    ok_s, _ = obs_map.pose_collision_free(start, carrying_crate=False)
    ok_g, _ = obs_map.pose_collision_free(goal, carrying_crate=False)
    if not ok_g:
        return None
    if not ok_s:
        # Handle slight (1-3 cm) dynamic PD overshoot into the inflated safety buffer at start
        recovered: BasePose | None = None
        for d in (0.03, 0.06, 0.10):
            for ang in (start.yaw + math.pi, start.yaw + math.pi / 2, start.yaw - math.pi / 2, 0.0, math.pi, math.pi / 2, -math.pi / 2):
                cand = BasePose(start.x + d * math.cos(ang), start.y + d * math.sin(ang), start.yaw)
                if obs_map.pose_collision_free(cand, carrying_crate=False)[0]:
                    recovered = cand
                    break
            if recovered is not None:
                break
        if recovered is None:
            return None
        start = recovered

    need_carry_pullback = carrying_crate and abs(angle_diff(goal.yaw, start.yaw)) > 0.35
    if not need_carry_pullback:
        ok_dir, _ = obs_map.segment_collision_free(start, goal, carrying_crate=carrying_crate)
        if ok_dir:
            return _parameterize_base_waypoints([start, goal], max_lin_vel=max_lin_vel, max_ang_vel=max_ang_vel)

    xmin, xmax, ymin, ymax = obs_map.bounds
    nx = int(math.ceil((xmax - xmin) / grid_res_m)) + 1
    ny = int(math.ceil((ymax - ymin) / grid_res_m)) + 1

    def to_grid(x: float, y: float) -> tuple[int, int]:
        ix = int(round((x - xmin) / grid_res_m))
        iy = int(round((y - ymin) / grid_res_m))
        return max(0, min(nx - 1, ix)), max(0, min(ny - 1, iy))

    def to_world(ix: int, iy: int) -> tuple[float, float]:
        return xmin + ix * grid_res_m, ymin + iy * grid_res_m

    # Pull back slightly along -heading from fixture faces when near an obstacle so
    # the robot backs cleanly out of shelves/pallets before turning.
    def _pullback(bp: BasePose) -> BasePose:
        ok_disk, _ = obs_map.pose_collision_free(bp, carrying_crate=carrying_crate, use_oriented_box=False)
        if ok_disk and not need_carry_pullback:
            return bp
        fwd = np.array([math.cos(bp.yaw), math.sin(bp.yaw)], dtype=float)
        for d_back in (0.28, 0.22, 0.16):
            cand = BasePose(bp.x - d_back * float(fwd[0]), bp.y - d_back * float(fwd[1]), bp.yaw)
            ok_d, _ = obs_map.pose_collision_free(cand, carrying_crate=carrying_crate, use_oriented_box=False)
            ok_s_seg, _ = obs_map.segment_collision_free(bp, cand, carrying_crate=False, use_oriented_box=True)
            if ok_d and ok_s_seg:
                return cand
        return bp

    start_mid = _pullback(start)
    goal_mid = _pullback(goal)

    start_ij = to_grid(start_mid.x, start_mid.y)
    goal_ij = to_grid(goal_mid.x, goal_mid.y)
    free_cache: dict[tuple[int, int], bool] = {}

    def cell_free(ij: tuple[int, int]) -> bool:
        if ij in (start_ij, goal_ij):
            return True
        if ij not in free_cache:
            wx, wy = to_world(ij[0], ij[1])
            ok, _ = obs_map.pose_collision_free(
                BasePose(wx, wy, 0.0),
                carrying_crate=carrying_crate,
                use_oriented_box=False,
            )
            free_cache[ij] = ok
        return free_cache[ij]

    neighbors = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (-1, -1, math.sqrt(2.0)),
    ]

    open_heap: list[tuple[float, float, tuple[int, int]]] = []
    heapq.heappush(open_heap, (0.0, 0.0, start_ij))
    g_score: dict[tuple[int, int], float] = {start_ij: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    closed: set[tuple[int, int]] = set()

    found = False
    while open_heap:
        _, g_cur, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        if cur == goal_ij:
            found = True
            break
        closed.add(cur)
        for dx, dy, step_cost in neighbors:
            nxt = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nxt[0] < nx and 0 <= nxt[1] < ny):
                continue
            if nxt in closed or not cell_free(nxt):
                continue
            wx, wy = to_world(nxt[0], nxt[1])
            clr = obs_map.min_clearance(wx, wy)
            pen = max(0.0, 0.65 - clr) * 1.5
            ng = g_cur + step_cost + pen
            if ng < g_score.get(nxt, float("inf")):
                g_score[nxt] = ng
                came_from[nxt] = cur
                h = math.hypot(goal_ij[0] - nxt[0], goal_ij[1] - nxt[1])
                heapq.heappush(open_heap, (ng + h, ng, nxt))

    if not found:
        return None

    grid_path: list[tuple[int, int]] = []
    cur = goal_ij
    while cur != start_ij:
        grid_path.append(cur)
        cur = came_from[cur]
    grid_path.append(start_ij)
    grid_path.reverse()

    raw_xy: list[tuple[float, float]] = [(start_mid.x, start_mid.y)]
    for ij in grid_path[1:-1]:
        raw_xy.append(to_world(ij[0], ij[1]))
    raw_xy.append((goal_mid.x, goal_mid.y))

    short_xy: list[tuple[float, float]] = [raw_xy[0]]
    i = 0
    while i < len(raw_xy) - 1:
        best_j = i + 1
        for j in range(len(raw_xy) - 1, i, -1):
            p0 = BasePose(raw_xy[i][0], raw_xy[i][1], start.yaw if i == 0 else goal.yaw)
            p1 = BasePose(raw_xy[j][0], raw_xy[j][1], goal.yaw)
            ok, _ = obs_map.segment_collision_free(
                p0, p1, carrying_crate=carrying_crate, use_oriented_box=False
            )
            if ok:
                best_j = j
                break
        short_xy.append(raw_xy[best_j])
        i = best_j

    total_len = sum(
        math.hypot(short_xy[k + 1][0] - short_xy[k][0], short_xy[k + 1][1] - short_xy[k][1])
        for k in range(len(short_xy) - 1)
    )
    dyaw_total = angle_diff(goal.yaw, start.yaw)
    bps: list[BasePose] = []
    if math.hypot(start_mid.x - start.x, start_mid.y - start.y) > 1e-3:
        bps.append(start)
    cum = 0.0
    for k, (x, y) in enumerate(short_xy):
        if k > 0:
            cum += math.hypot(x - short_xy[k - 1][0], y - short_xy[k - 1][1])
        frac = cum / max(total_len, 1e-6) if total_len > 1e-6 else (1.0 if k == len(short_xy) - 1 else 0.0)
        bps.append(BasePose(x, y, start.yaw + frac * dyaw_total))
    if math.hypot(goal_mid.x - goal.x, goal_mid.y - goal.y) > 1e-3:
        bps.append(goal)

    return _parameterize_base_waypoints(bps, max_lin_vel=max_lin_vel, max_ang_vel=max_ang_vel)


def _parameterize_base_waypoints(
    bps: list[BasePose],
    *,
    max_lin_vel: float,
    max_ang_vel: float,
) -> BaseTrajectory:
    pts = []
    cur_yaw = bps[0].yaw
    pts.append([bps[0].x, bps[0].y, cur_yaw])
    for bp in bps[1:]:
        cur_yaw = cur_yaw + angle_diff(bp.yaw, cur_yaw)
        pts.append([bp.x, bp.y, cur_yaw])

    arr = np.asarray(pts, dtype=float)
    if len(arr) >= 3:
        dense = [arr[0]]
        for i in range(1, len(arr) - 1):
            p_prev, p_cur, p_next = arr[i - 1], arr[i], arr[i + 1]
            dense.append(0.25 * p_prev + 0.75 * p_cur)
            dense.append(0.75 * p_cur + 0.25 * p_next)
        dense.append(arr[-1])
        arr = np.asarray(dense, dtype=float)

    peak_factor = 1.5 if len(arr) == 2 else 1.0
    times = [0.0]
    for i in range(1, len(arr)):
        dist = float(np.linalg.norm(arr[i, :2] - arr[i - 1, :2]))
        dyaw = abs(float(arr[i, 2] - arr[i - 1, 2]))
        dt = max(peak_factor * dist / max(max_lin_vel, 0.05), peak_factor * dyaw / max(max_ang_vel, 0.10), 0.18)
        times.append(times[-1] + dt)

    return BaseTrajectory(waypoints=arr, times=np.asarray(times, dtype=float))
