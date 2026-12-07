"""Unit tests for the 3-layer body-centered local rolling occupancy grid & local gap guidance."""

from __future__ import annotations

import math
import time

import numpy as np

from airplan_sim.perception.local_grid import (
    LayeredLocalRollingGrid,
    LocalGridConfig,
)


def test_local_grid_preserves_height_layers_through_aerial_tunnel() -> None:
    """Roof (+0.85 m) and floor (-0.85 m) slabs must NOT collapse Layer 1 of an aerial tunnel."""
    grid = LayeredLocalRollingGrid()
    grid.reset((0.0, 0.0))

    # Build synthetic raw depth cloud of a 3D aerial tunnel along +X (x in [1.0, 2.8] m):
    # - left & right walls at y = ±1.15 m, z in [-0.3, +0.3] m (Layer 1)
    # - roof slab at z = +0.85 m (Layer 2)
    # - floor slab at z = -0.85 m (Layer 0)
    xs = np.linspace(1.0, 2.7, 15, dtype=np.float32)
    ys_slab = np.linspace(-1.0, 1.0, 11, dtype=np.float32)
    pts = []
    for x in xs:
        pts.append((x, 1.15, 0.0))
        pts.append((x, -1.15, 0.0))
        for y in ys_slab:
            pts.append((x, y, 0.85))   # roof -> Layer 2
            pts.append((x, y, -0.85))  # floor -> Layer 0
    hit_pts = np.asarray(pts, dtype=np.float32)

    for _ in range(3):
        grid.update(odom_pos_xy=(0.0, 0.0), odom_yaw_rad=0.0, hit_points_bh=hit_pts, dt_s=0.05)

    # Layer 0 (floor) and Layer 2 (roof) should have dense occupancy along the centerline y=0.
    assert np.any(grid.log_odds[0] > 0.65)
    assert np.any(grid.log_odds[2] > 0.65)
    # Layer 1 (flight corridor) must remain completely open along the tunnel centerline!
    wp, guided = grid.plan_local_waypoint(odom_pos_xy=(0.0, 0.0), goal_xy=(6.0, 0.0))
    assert guided is False
    assert wp == (6.0, 0.0)


def test_local_grid_remembers_wide_wall_after_90_deg_yaw_turn() -> None:
    """Turning 90 deg so a 2.6 m wide wall leaves the 60-deg FoV must NOT erase the wall."""
    grid = LayeredLocalRollingGrid()
    grid.reset((0.0, 0.0))

    # Scan a 2.6 m wide wall at x = 1.6 m, y in [-1.3, +1.3] m while facing +X (yaw = 0).
    ys = np.linspace(-1.3, 1.3, 27, dtype=np.float32)
    wall_pts = np.stack((np.full_like(ys, 1.6), ys, np.zeros_like(ys)), axis=-1)
    for _ in range(3):
        grid.update(odom_pos_xy=(0.0, 0.0), odom_yaw_rad=0.0, hit_points_bh=wall_pts, dt_s=0.05)

    # Now rotate 90 deg left (yaw = +pi/2) and step for 1.5 s (30 steps) seeing only empty space ahead!
    clear_dirs = np.array([[1.0, 0.0, 0.0], [0.95, 0.25, 0.0], [0.95, -0.25, 0.0]], dtype=np.float32)
    for _ in range(30):
        grid.update(
            odom_pos_xy=(0.0, 0.0),
            odom_yaw_rad=0.5 * math.pi,
            hit_points_bh=None,
            clear_ray_dirs_bh=clear_dirs,
            dt_s=0.05,
        )

    # Wall MUST still be remembered in Layer 1 and local planner must guide AROUND the wall shoulder!
    wp, guided = grid.plan_local_waypoint(odom_pos_xy=(0.0, 0.0), goal_xy=(6.0, 0.0))
    assert guided is True
    assert abs(wp[1]) >= 0.85, f"Expected detour around wall shoulder, got wp={wp}"


def test_local_grid_handles_cumulative_relative_odom_drift_and_runs_fast() -> None:
    """Accumulating relative odometry drift must wash out stale ghost walls via decay + ray carving."""
    cfg = LocalGridConfig(decay_tau_s=3.0)
    grid = LayeredLocalRollingGrid(cfg)
    grid.reset((0.0, 0.0))

    # Stamp a wall at x=1.5 m in initial frame.
    ys = np.linspace(-1.0, 1.0, 15, dtype=np.float32)
    wall_pts = np.stack((np.full_like(ys, 1.5), ys, np.zeros_like(ys)), axis=-1)
    for _ in range(3):
        grid.update(odom_pos_xy=(0.0, 0.0), odom_yaw_rad=0.0, hit_points_bh=wall_pts, dt_s=0.05)
    assert np.any(grid.log_odds[1] > cfg.occ_threshold)

    # Simulate 6.0 s (120 steps) of forward flight with cumulative random-walk odom drift
    # (0.08 m/s XY drift + 2 deg/s yaw drift) while rescanning open space ahead.
    rng = np.random.default_rng(7)
    ox, oy, oyaw = 0.0, 0.0, 0.0
    clear_dirs = np.stack(
        (np.ones(9), np.linspace(-0.45, 0.45, 9), np.zeros(9)), axis=-1
    ).astype(np.float32)
    t0 = time.monotonic()
    for _ in range(120):
        ox += 0.05 * (0.2 + float(rng.normal(0.0, 0.08)))
        oy += 0.05 * float(rng.normal(0.0, 0.08))
        oyaw += 0.05 * math.radians(float(rng.normal(0.0, 2.0)))
        grid.update(
            odom_pos_xy=(ox, oy),
            odom_yaw_rad=oyaw,
            hit_points_bh=None,
            clear_ray_dirs_bh=clear_dirs,
            dt_s=0.05,
        )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert elapsed_ms < 250.0, f"120 local grid updates took too long: {elapsed_ms:.1f} ms"
    # Stale ghost wall must have decayed / been carved away so path straight ahead is now clear!
    _, guided = grid.plan_local_waypoint(odom_pos_xy=(ox, oy), goal_xy=(ox + 5.0, oy))
    assert guided is False


def test_local_grid_inside_inflated_zone_never_jumps_behind_wall() -> None:
    """When the drone starts inside the inflated band near a wall, lookahead must stay on the safe side."""
    grid = LayeredLocalRollingGrid()
    grid.reset((0.0, 0.0))

    # Wide wall at x = 0.40 m (drone at x=0 is inside 0.45 m inflation zone!).
    ys = np.linspace(-1.6, 1.6, 33, dtype=np.float32)
    wall_pts = np.stack((np.full_like(ys, 0.40), ys, np.zeros_like(ys)), axis=-1)
    for _ in range(3):
        grid.update(odom_pos_xy=(0.0, 0.0), odom_yaw_rad=0.0, hit_points_bh=wall_pts, dt_s=0.05)

    wp, guided = grid.plan_local_waypoint(odom_pos_xy=(0.0, 0.0), goal_xy=(3.0, 0.0))
    assert guided is True
    # Must NOT jump to (3.0, 0.0) behind the wall; must guide laterally / outward on x <= 0.35 m!
    assert wp[0] < 0.35, f"Lookahead jumped behind the wall: wp={wp}"
