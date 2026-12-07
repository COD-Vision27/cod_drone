"""Unit tests for RMUC2027 2D static occupancy grid and sparse A* planner."""

from __future__ import annotations

import numpy as np

from airplan_sim.eval.static_map import StaticArenaMap


def test_static_arena_map_loads_rmuc2027_npz() -> None:
    arena = StaticArenaMap.from_npz()
    assert arena.raw_grid.shape == (280, 160)
    assert arena.inflated_grid.shape == (280, 160)
    assert arena.resolution_m == 0.1
    assert arena.bounds_xy == (-14.0, 14.0, -8.0, 8.0)
    assert int(np.sum(arena.raw_grid)) > 0
    assert int(np.sum(arena.inflated_grid)) >= int(np.sum(arena.raw_grid))
    # Docks at arena corners are skipped when building static obstacle occupancy.
    assert arena.is_occupied(-13.0, -7.0, inflated=True) is False
    assert arena.is_occupied(13.0, 7.0, inflated=True) is False


def test_static_arena_map_astar_detours_around_wall() -> None:
    raw = np.zeros((100, 100), dtype=bool)
    raw[45:55, 20:80] = True
    arena = StaticArenaMap(
        raw_grid=raw,
        inflated_grid=raw.copy(),
        origin_xy=(0.0, 0.0),
        resolution_m=0.1,
    )
    waypoints = arena.plan_waypoints((2.0, 5.0), (8.0, 5.0), target_z_m=1.8)
    assert len(waypoints) >= 2
    assert waypoints[-1] == (8.0, 5.0, 1.8)
    prev = (2.0, 5.0)
    for wp in waypoints:
        assert abs(wp[2] - 1.8) < 1e-6
        assert arena.is_segment_clear(prev, (wp[0], wp[1]), inflated=True)
        prev = (wp[0], wp[1])


def test_static_arena_map_real_cross_field_plan() -> None:
    arena = StaticArenaMap.from_npz()
    waypoints = arena.plan_waypoints((-12.5, -6.5), (12.5, 6.5), target_z_m=1.75)
    assert len(waypoints) >= 1
    assert waypoints[-1] == (12.5, 6.5, 1.75)
    prev = (-12.5, -6.5)
    for wp in waypoints:
        assert arena.is_segment_clear(prev, (wp[0], wp[1]), inflated=True)
        prev = (wp[0], wp[1])
