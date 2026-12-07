"""Unit tests verifying GPU/batched depth sector projection matches CPU reference."""

from __future__ import annotations

import numpy as np
import torch

from airplan_sim.depth_sectors import CameraIntrinsics, project_depth, summarize_sectors
from airplan_sim.perception.batch_depth import BatchDepthProjector


def test_batch_depth_projector_matches_cpu_reference() -> None:
    width, height = 121, 81
    fx, fy, cx, cy = 100.0, 100.0, 60.0, 40.0
    intrinsics_cpu = CameraIntrinsics(width, height, fx, fy, cx, cy)
    intrinsics_t = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=torch.float32)

    cam_to_body_np = np.eye(4, dtype=np.float64)
    cam_to_body_np[:3, :3] = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    az_edges_np = np.deg2rad(np.linspace(-30.0, 30.0, 13))
    height_edges = (-0.2, 0.0, 0.2)

    depth_0 = np.zeros((height, width), dtype=np.float32)
    depth_0[38:44, 55:65] = 1.25
    depth_1 = np.zeros((height, width), dtype=np.float32)
    depth_1[39:43, 10:16] = 1.80
    depth_1[42:46, 102:108] = 0.85

    yaw = 0.35
    c, s = np.cos(yaw), np.sin(yaw)
    rot_np = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    projector = BatchDepthProjector(
        width=width,
        height=height,
        intrinsics_matrix=intrinsics_t,
        camera_to_body=torch.tensor(cam_to_body_np, dtype=torch.float32),
        azimuth_edges_rad=torch.tensor(az_edges_np, dtype=torch.float32),
        height_edges_m=height_edges,
        device="cpu",
    )

    depth_batch = torch.from_numpy(np.stack([depth_0, depth_1], axis=0))
    rot_batch = torch.tensor(np.stack([np.eye(3), rot_np], axis=0), dtype=torch.float32)
    dists, valid, nearest, tof_m, tof_hit = projector.compute(depth_batch, rot_batch)

    for idx, (d_np, r_np) in enumerate(((depth_0, np.eye(3)), (depth_1, rot_np))):
        ref_pts = project_depth(d_np, intrinsics_cpu, cam_to_body_np, r_np)
        ref = summarize_sectors(ref_pts, az_edges_np, height_edges)
        assert np.array_equal(valid[idx].numpy(), ref.valid)
        assert np.allclose(dists[idx].numpy(), ref.distance_m, atol=1e-4)
        assert np.allclose(nearest[idx].numpy(), ref.nearest_m, atol=1e-4)

    assert bool(tof_hit[0].item()) is True
    assert abs(float(tof_m[0].item()) - 1.25) < 1e-4
    assert bool(tof_hit[1].item()) is False
