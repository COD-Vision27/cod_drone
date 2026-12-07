"""Procedural 3D obstacle courses (pillars, aerial tunnels, baffle walls) for Task A training.

Pure NumPy geometric generator (zero Isaac imports) producing batched poses for a fixed bank
of 12 kinematic cuboids per parallel environment. Unused blocks are parked underground at
``z = -15.0 m`` so pure RMUC2027 episodes remain completely unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

PARKED_Z_M = -15.0
NUM_PROCEDURAL_OBSTACLES = 12
ARENA_X_LIMIT_M = 11.2
ARENA_Y_LIMIT_M = 5.2


@dataclass(frozen=True, slots=True)
class ObstacleSpec:
    """Fixed geometry of one reusable kinematic cuboid in the training obstacle bank."""

    name: str
    size_xyz: tuple[float, float, float]
    color_rgb: tuple[float, float, float]


# 12 reusable kinematic cuboids per parallel env:
#   0..5  : vertical pillars (0.55 x 0.55 x 3.40 m)
#   6..9  : vertical wall / tunnel side panels (2.60 x 0.32 x 2.20 m)
#   10..11: horizontal ceiling / floor tunnel slabs (2.60 x 2.30 x 0.28 m)
OBSTACLE_SPECS: tuple[ObstacleSpec, ...] = (
    *(
        ObstacleSpec(f"pillar_{i}", (0.55, 0.55, 3.40), (0.85, 0.42, 0.16))
        for i in range(6)
    ),
    *(
        ObstacleSpec(f"wall_{i}", (2.60, 0.32, 2.20), (0.20, 0.58, 0.78))
        for i in range(4)
    ),
    *(
        ObstacleSpec(f"slab_{i}", (2.60, 2.30, 0.28), (0.28, 0.45, 0.65))
        for i in range(2)
    ),
)

assert len(OBSTACLE_SPECS) == NUM_PROCEDURAL_OBSTACLES


def parked_obstacle_poses() -> np.ndarray:
    """Return ``(12, 7)`` local poses ``[x, y, z, qx, qy, qz, qw]`` parked underground."""
    poses = np.zeros((NUM_PROCEDURAL_OBSTACLES, 7), dtype=np.float32)
    poses[:, 2] = PARKED_Z_M
    poses[:, 6] = 1.0
    return poses


def _set_pose(poses: np.ndarray, idx: int, x: float, y: float, z: float, yaw_rad: float) -> None:
    half = 0.5 * float(yaw_rad)
    poses[idx, 0] = float(x)
    poses[idx, 1] = float(y)
    poses[idx, 2] = float(z)
    poses[idx, 3] = 0.0
    poses[idx, 4] = 0.0
    poses[idx, 5] = math.sin(half)
    poses[idx, 6] = math.cos(half)


def _point_to_box_clearance_xy(
    px: float,
    py: float,
    bx: float,
    by: float,
    yaw: float,
    hx: float,
    hy: float,
) -> float:
    """Signed Euclidean distance in XY from point ``(px, py)`` to an oriented 2D box."""
    dx = px - bx
    dy = py - by
    c = math.cos(yaw)
    s = math.sin(yaw)
    lx = abs(c * dx + s * dy) - hx
    ly = abs(-s * dx + c * dy) - hy
    return math.hypot(max(lx, 0.0), max(ly, 0.0))


def _box_safe_from_endpoints(
    bx: float,
    by: float,
    yaw: float,
    size_xyz: tuple[float, float, float],
    spawn_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    min_clearance_m: float = 1.35,
) -> bool:
    hx = 0.5 * size_xyz[0]
    hy = 0.5 * size_xyz[1]
    if abs(bx) > ARENA_X_LIMIT_M or abs(by) > ARENA_Y_LIMIT_M:
        return False
    d_spawn = _point_to_box_clearance_xy(spawn_xy[0], spawn_xy[1], bx, by, yaw, hx, hy)
    d_goal = _point_to_box_clearance_xy(goal_xy[0], goal_xy[1], bx, by, yaw, hx, hy)
    return d_spawn >= min_clearance_m and d_goal >= min_clearance_m


def _sample_corridor_endpoints(
    free_xy: np.ndarray,
    rng: np.random.Generator,
    *,
    min_dist_m: float = 6.2,
    max_dist_m: float = 11.2,
    avoid_center_rune: bool = False,
    z_range_m: tuple[float, float] = (1.55, 2.15),
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Sample a pair of arena free-space points with optional open-midfield preference."""
    n_free = len(free_xy)
    if n_free == 0:
        z = float(rng.uniform(*z_range_m))
        return ((-4.5, -3.0, z), (4.5, -3.0, z))

    for _ in range(96):
        ia = int(rng.integers(0, n_free))
        ib = int(rng.integers(0, n_free))
        ax, ay = float(free_xy[ia, 0]), float(free_xy[ia, 1])
        bx, by = float(free_xy[ib, 0]), float(free_xy[ib, 1])
        if abs(ax) > 10.5 or abs(bx) > 10.5 or abs(ay) > 4.6 or abs(by) > 4.6:
            continue
        dist = math.hypot(bx - ax, by - ay)
        if not (min_dist_m <= dist <= max_dist_m):
            continue
        if avoid_center_rune:
            # Keep the corridor midpoint clear of the center Big Rune ([-1.8, 1.8]^2)
            # and outposts so the procedural tunnel / baffle is cleanly placed in open space.
            blocked = False
            for t in (0.30, 0.50, 0.70):
                mx = ax + t * (bx - ax)
                my = ay + t * (by - ay)
                if abs(mx) < 2.2 and abs(my) < 2.2:
                    blocked = True
                    break
                if (abs(mx - 3.1) < 1.3 and abs(my - 3.9) < 1.3) or (
                    abs(mx + 3.1) < 1.3 and abs(my + 3.9) < 1.3
                ):
                    blocked = True
                    break
            if blocked:
                continue
        z_start = float(rng.uniform(*z_range_m))
        z_goal = float(np.clip(z_start + float(rng.uniform(-0.20, 0.20)), z_range_m[0], z_range_m[1]))
        return ((ax, ay, z_start), (bx, by, z_goal))

    # Deterministic open-side fallback along y = ±3.2 m.
    side = 1.0 if float(rng.random()) < 0.5 else -1.0
    z = float(rng.uniform(*z_range_m))
    return ((-4.2, side * 3.1, z), (4.2, side * 3.1, z))


def _sample_cross_rune_endpoints(
    free_xy: np.ndarray,
    rng: np.random.Generator,
    *,
    z_range_m: tuple[float, float] = (1.50, 2.20),
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Sample airborne endpoints directly across or close to the center Big Rune."""
    # Sample angle around the center Big Rune, spawn at r ∈ [2.3, 5.2], goal on opposite side.
    for _ in range(32):
        theta = float(rng.uniform(-math.pi, math.pi))
        r1 = float(rng.uniform(2.35, 5.2))
        r2 = float(rng.uniform(2.35, 5.2))
        ax, ay = r1 * math.cos(theta), r1 * math.sin(theta)
        opp = theta + math.pi + float(rng.uniform(-0.45, 0.45))
        bx, by = r2 * math.cos(opp), r2 * math.sin(opp)
        if abs(ax) > 9.5 or abs(bx) > 9.5 or abs(ay) > 4.4 or abs(by) > 4.4:
            continue
        # Ensure endpoints are outside the Big Rune footprint ([-1.53, 1.53]^2) with >= 0.75 m margin
        # and outside both outposts.
        if (abs(ax) < 2.25 and abs(ay) < 2.25) or (abs(bx) < 2.25 and abs(by) < 2.25):
            continue
        if (abs(ax - 3.1) < 1.1 and abs(ay - 3.9) < 1.1) or (abs(ax + 3.1) < 1.1 and abs(ay + 3.9) < 1.1):
            continue
        if (abs(bx - 3.1) < 1.1 and abs(by - 3.9) < 1.1) or (abs(bx + 3.1) < 1.1 and abs(by + 3.9) < 1.1):
            continue
        z1 = float(rng.uniform(*z_range_m))
        z2 = float(rng.uniform(*z_range_m))
        return ((ax, ay, z1), (bx, by, z2))
    return _sample_corridor_endpoints(free_xy, rng, avoid_center_rune=False, z_range_m=z_range_m)


def sample_obstacle_course_episode(
    free_xy: np.ndarray,
    rng: np.random.Generator,
    *,
    dock_start_pos: Sequence[float],
    dock_start_yaw: float,
    dock_pools: dict[str, list[tuple[float, float, float]]],
    archetype: str | None = None,
) -> tuple[str, tuple[float, float, float], float, tuple[float, float, float], bool, np.ndarray]:
    """Generate one procedural obstacle-course episode.

    Returns ``(archetype, spawn_xyz, spawn_yaw, goal_xyz, airborne, obs_poses_12x7)``.
    """
    if archetype is None:
        p = float(rng.random())
        if p < 0.30:
            archetype = "rmuc_native"
        elif p < 0.50:
            archetype = "pillar_slalom"
        elif p < 0.70:
            archetype = "aerial_tunnel"
        else:
            archetype = "baffle_wall"

    poses = parked_obstacle_poses()

    if archetype == "rmuc_native":
        # 45% official dock launches, 55% airborne cross-Big-Rune occluded routes.
        if float(rng.random()) < 0.45:
            q = float(rng.random())
            if q < 0.25 and dock_pools.get("clear_short"):
                cands = dock_pools["clear_short"]
            elif q < 0.55 and dock_pools.get("midfield_gantry"):
                cands = dock_pools["midfield_gantry"]
            elif dock_pools.get("full_arena"):
                cands = dock_pools["full_arena"]
            else:
                cands = dock_pools.get("all") or next(iter(dock_pools.values()))
            wp = cands[int(rng.integers(0, len(cands)))]
            start = (float(dock_start_pos[0]), float(dock_start_pos[1]), float(dock_start_pos[2]))
            return (archetype, start, float(dock_start_yaw), wp, False, poses)
        start, goal = _sample_cross_rune_endpoints(free_xy, rng)
        yaw = float(rng.uniform(-math.pi, math.pi))
        return (archetype, start, yaw, goal, True, poses)

    if archetype == "pillar_slalom":
        start, goal = _sample_corridor_endpoints(free_xy, rng, min_dist_m=7.2, max_dist_m=11.2, avoid_center_rune=True)
        dx = goal[0] - start[0]
        dy = goal[1] - start[1]
        dist = max(math.hypot(dx, dy), 1e-6)
        ux, uy = dx / dist, dy / dist
        nx, ny = -uy, ux  # left normal
        base_yaw = math.atan2(dy, dx)

        n_pillars = int(rng.integers(4, 7))  # 4..6 pillars
        sign = 1.0 if float(rng.random()) < 0.5 else -1.0
        t_margin = min(0.28, 1.90 / dist)
        fracs = np.linspace(t_margin, 1.0 - t_margin, n_pillars)
        placed_xy: list[tuple[float, float]] = []
        for idx, frac in enumerate(fracs):
            t = float(frac) + float(rng.uniform(-0.02, 0.02))
            if idx == 0:
                lat_cands = (float(rng.uniform(-0.35, 0.35)), 0.0)
            else:
                mag = float(rng.uniform(0.85, 1.45))
                lat_cands = (sign * mag, -sign * mag, sign * 0.45, -sign * 0.45)
                sign = -sign
            for lat in lat_cands:
                px = start[0] + t * dx + lat * nx
                py = start[1] + t * dy + lat * ny
                if not _box_safe_from_endpoints(
                    px, py, base_yaw, OBSTACLE_SPECS[idx].size_xyz, start[:2], goal[:2], min_clearance_m=1.40
                ):
                    continue
                if any(math.hypot(px - ox, py - oy) < 1.55 for ox, oy in placed_xy):
                    continue
                _set_pose(poses, idx, px, py, 1.70, base_yaw + float(rng.uniform(-0.4, 0.4)))
                placed_xy.append((px, py))
                break

        # Initial yaw within ±110 deg of target so drone exercises both forward entry and turning.
        yaw = base_yaw + float(rng.uniform(-1.9, 1.9))
        return (archetype, start, yaw, goal, True, poses)

    if archetype == "aerial_tunnel":
        start, goal = _sample_corridor_endpoints(
            free_xy, rng, min_dist_m=7.0, max_dist_m=11.0, avoid_center_rune=True, z_range_m=(1.65, 2.05)
        )
        dx = goal[0] - start[0]
        dy = goal[1] - start[1]
        dist = max(math.hypot(dx, dy), 1e-6)
        ux, uy = dx / dist, dy / dist
        nx, ny = -uy, ux
        base_yaw = math.atan2(dy, dx)
        tunnel_yaw = base_yaw + float(rng.uniform(-0.18, 0.18))
        tc, ts = math.cos(tunnel_yaw), math.sin(tunnel_yaw)
        tnx, tny = -ts, tc

        mid_t = float(rng.uniform(0.42, 0.58))
        mx = start[0] + mid_t * dx
        my = start[1] + mid_t * dy
        mz = 0.5 * (start[2] + goal[2])
        # Wall thickness is 0.32 m -> half_offset ∈ [1.00, 1.32] gives inner clear width ∈ [1.68, 2.32] m.
        half_w = float(rng.uniform(1.00, 1.32))
        wall_len = OBSTACLE_SPECS[6].size_xyz[0]  # 2.60 m

        # Side walls (slots 6, 7) + ceiling & floor slabs (slots 10, 11) -> 3D enclosed aerial tunnel!
        lx, ly = mx + half_w * tnx, my + half_w * tny
        rx, ry = mx - half_w * tnx, my - half_w * tny
        if _box_safe_from_endpoints(lx, ly, tunnel_yaw, OBSTACLE_SPECS[6].size_xyz, start[:2], goal[:2], 1.35) and _box_safe_from_endpoints(
            rx, ry, tunnel_yaw, OBSTACLE_SPECS[7].size_xyz, start[:2], goal[:2], 1.35
        ):
            _set_pose(poses, 6, lx, ly, mz, tunnel_yaw)
            _set_pose(poses, 7, rx, ry, mz, tunnel_yaw)
            # Top & bottom slabs at mz ± 0.95 m (slab thickness 0.28 m -> 1.62 m clear vertical window).
            _set_pose(poses, 10, mx, my, mz + 0.95, tunnel_yaw)
            _set_pose(poses, 11, mx, my, max(0.20, mz - 0.95), tunnel_yaw)

            # Wing walls (slots 8, 9) flanking the tunnel entrance so going THROUGH the tunnel
            # is strongly preferable to skirting around the outside.
            ent_x = mx - 0.5 * wall_len * tc
            ent_y = my - 0.5 * wall_len * ts
            wing_offset = half_w + 0.16 + 0.5 * wall_len
            wing_yaw = tunnel_yaw + 0.5 * math.pi
            wlx, wly = ent_x + wing_offset * tnx, ent_y + wing_offset * tny
            wrx, wry = ent_x - wing_offset * tnx, ent_y - wing_offset * tny
            if _box_safe_from_endpoints(wlx, wly, wing_yaw, OBSTACLE_SPECS[8].size_xyz, start[:2], goal[:2], 1.35):
                _set_pose(poses, 8, wlx, wly, mz, wing_yaw)
            if _box_safe_from_endpoints(wrx, wry, wing_yaw, OBSTACLE_SPECS[9].size_xyz, start[:2], goal[:2], 1.35):
                _set_pose(poses, 9, wrx, wry, mz, wing_yaw)

            # 50% of tunnels also place an offset exit pillar (slot 0) 2.2 m beyond the tunnel exit
            # so the drone must keep scanning after exiting the tunnel!
            if float(rng.random()) < 0.50:
                ex_sign = 1.0 if float(rng.random()) < 0.5 else -1.0
                ex_x = mx + (0.5 * wall_len + 2.1) * tc + ex_sign * 0.55 * tnx
                ex_y = my + (0.5 * wall_len + 2.1) * ts + ex_sign * 0.55 * tny
                if _box_safe_from_endpoints(ex_x, ex_y, tunnel_yaw, OBSTACLE_SPECS[0].size_xyz, start[:2], goal[:2], 1.35):
                    _set_pose(poses, 0, ex_x, ex_y, 1.70, tunnel_yaw)

        yaw = base_yaw + float(rng.uniform(-1.4, 1.4))
        return (archetype, start, yaw, goal, True, poses)

    # Default: "baffle_wall" — wide blocking wall(s) / S-curve chicane directly across line of sight.
    start, goal = _sample_corridor_endpoints(free_xy, rng, min_dist_m=6.5, max_dist_m=11.2, avoid_center_rune=True)
    dx = goal[0] - start[0]
    dy = goal[1] - start[1]
    dist = max(math.hypot(dx, dy), 1e-6)
    ux, uy = dx / dist, dy / dist
    nx, ny = -uy, ux
    base_yaw = math.atan2(dy, dx)
    wall_yaw = base_yaw + 0.5 * math.pi + float(rng.uniform(-0.22, 0.22))
    mz = 0.5 * (start[2] + goal[2])

    # Primary wide baffle wall (2.6 m wide) blocking the direct line of sight at t ∈ [0.36, 0.52].
    t1 = float(rng.uniform(0.36, 0.50))
    shift1 = float(rng.uniform(-0.65, 0.65))
    w1x = start[0] + t1 * dx + shift1 * nx
    w1y = start[1] + t1 * dy + shift1 * ny
    if _box_safe_from_endpoints(w1x, w1y, wall_yaw, OBSTACLE_SPECS[6].size_xyz, start[:2], goal[:2], 1.45):
        _set_pose(poses, 6, w1x, w1y, mz, wall_yaw)

    # Secondary staggered baffle wall (60% probability) or flanking pillars forming a chicane.
    if dist >= 8.2 and float(rng.random()) < 0.60:
        t2 = min(0.76, t1 + float(rng.uniform(0.24, 0.30)))
        opp_sign = -1.0 if shift1 >= 0.0 else 1.0
        shift2 = opp_sign * float(rng.uniform(0.70, 1.35))
        w2x = start[0] + t2 * dx + shift2 * nx
        w2y = start[1] + t2 * dy + shift2 * ny
        if _box_safe_from_endpoints(w2x, w2y, wall_yaw, OBSTACLE_SPECS[7].size_xyz, start[:2], goal[:2], 1.45):
            _set_pose(poses, 7, w2x, w2y, mz, wall_yaw)
    else:
        # Place two staggered pillars behind the wall on opposite lateral offsets.
        for p_idx, (tf, lat_off) in enumerate(((min(0.74, t1 + 0.25), 1.65), (min(0.74, t1 + 0.25), -1.65))):
            px = start[0] + tf * dx + lat_off * nx
            py = start[1] + tf * dy + lat_off * ny
            if _box_safe_from_endpoints(px, py, base_yaw, OBSTACLE_SPECS[p_idx].size_xyz, start[:2], goal[:2], 1.45):
                _set_pose(poses, p_idx, px, py, 1.70, base_yaw)

    yaw = base_yaw + float(rng.uniform(-math.pi, math.pi))
    return ("baffle_wall", start, yaw, goal, True, poses)
