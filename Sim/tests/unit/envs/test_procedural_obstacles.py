"""Unit tests for procedural 3D obstacle & aerial-tunnel course generation."""

from __future__ import annotations

import math

import numpy as np

from airplan_sim.envs.procedural_obstacles import (
    NUM_PROCEDURAL_OBSTACLES,
    OBSTACLE_SPECS,
    PARKED_Z_M,
    _point_to_box_clearance_xy,
    parked_obstacle_poses,
    sample_obstacle_course_episode,
)


def _dummy_free_xy() -> np.ndarray:
    xs = np.linspace(-9.0, 9.0, 19, dtype=np.float32)
    ys = np.linspace(-4.2, 4.2, 11, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)
    # Exclude center Big Rune footprint.
    mask = ~((np.abs(pts[:, 0]) < 2.1) & (np.abs(pts[:, 1]) < 2.1))
    return pts[mask]


def test_procedural_obstacle_course_all_archetypes_valid_and_clear() -> None:
    free_xy = _dummy_free_xy()
    rng = np.random.default_rng(42)
    dock_pools = {
        "clear_short": [(2.0, 2.0, 1.8)],
        "midfield_gantry": [(-2.0, 2.0, 1.8)],
        "full_arena": [(-6.0, -2.0, 1.8)],
    }

    for archetype in ("rmuc_native", "pillar_slalom", "aerial_tunnel", "baffle_wall"):
        active_counts = []
        for _ in range(40):
            arch, sp, yaw, wp, airborne, poses = sample_obstacle_course_episode(
                free_xy,
                rng,
                dock_start_pos=(1.0, 1.1, 1.78),
                dock_start_yaw=0.7,
                dock_pools=dock_pools,
                archetype=archetype,
            )
            assert arch == archetype
            assert poses.shape == (NUM_PROCEDURAL_OBSTACLES, 7)
            assert np.all(np.isfinite(poses))
            assert math.isfinite(yaw)

            active_mask = poses[:, 2] > (PARKED_Z_M + 1.0)
            active_counts.append(int(np.sum(active_mask)))

            if archetype == "rmuc_native":
                assert not np.any(active_mask)
            else:
                assert airborne is True
                # Every active vertical obstacle (pillars & walls, slots 0..9) must clear spawn & goal >= 1.30 m.
                for idx in range(10):
                    if not active_mask[idx]:
                        continue
                    bx, by = float(poses[idx, 0]), float(poses[idx, 1])
                    byaw = 2.0 * math.atan2(float(poses[idx, 5]), float(poses[idx, 6]))
                    hx = 0.5 * OBSTACLE_SPECS[idx].size_xyz[0]
                    hy = 0.5 * OBSTACLE_SPECS[idx].size_xyz[1]
                    assert _point_to_box_clearance_xy(sp[0], sp[1], bx, by, byaw, hx, hy) >= 1.30
                    assert _point_to_box_clearance_xy(wp[0], wp[1], bx, by, byaw, hx, hy) >= 1.30

        if archetype == "pillar_slalom":
            assert min(active_counts) >= 3
        elif archetype == "aerial_tunnel":
            # At least 2 side walls + 2 ceiling/floor slabs = 4 active blocks.
            assert min(active_counts) >= 4
        elif archetype == "baffle_wall":
            assert min(active_counts) >= 1


def test_parked_poses_identity_quaternion() -> None:
    poses = parked_obstacle_poses()
    assert poses.shape == (NUM_PROCEDURAL_OBSTACLES, 7)
    assert np.allclose(poses[:, 2], PARKED_Z_M)
    assert np.allclose(poses[:, 3:7], [0.0, 0.0, 0.0, 1.0])
