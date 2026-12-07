"""Batched PyTorch depth projection and 24-sector summarization for GPU vectorization."""

from __future__ import annotations

import torch

AZIMUTH_BINS = 12
HEIGHT_BANDS = 2
MAX_SECTOR_DISTANCE_M = 3.0
NEAR_QUANTILE = 0.10
NEIGHBOR_GAP_M = 0.05


class BatchDepthProjector:
    """Vectorized GPU equivalent of ``project_depth`` + ``summarize_sectors``."""

    def __init__(
        self,
        *,
        width: int,
        height: int,
        intrinsics_matrix: torch.Tensor,
        camera_to_body: torch.Tensor,
        azimuth_edges_rad: torch.Tensor,
        height_edges_m: tuple[float, float, float] | torch.Tensor,
        max_distance_m: float = MAX_SECTOR_DISTANCE_M,
        neighbor_gap_m: float = NEIGHBOR_GAP_M,
        near_quantile: float = NEAR_QUANTILE,
        device: str | torch.device = "cpu",
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.max_distance_m = float(max_distance_m)
        self.neighbor_gap_m = float(neighbor_gap_m)
        self.near_quantile = float(near_quantile)
        self.device = torch.device(device)

        k = intrinsics_matrix.to(device=self.device, dtype=torch.float32)
        if k.ndim == 3:
            k = k[0]
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        rows = torch.arange(self.height, device=self.device, dtype=torch.float32)
        cols = torch.arange(self.width, device=self.device, dtype=torch.float32)
        grid_r, grid_c = torch.meshgrid(rows, cols, indexing="ij")
        self._ray_grid = torch.stack(
            ((grid_c - cx) / fx, (grid_r - cy) / fy, torch.ones_like(grid_r)),
            dim=-1,
        )  # (H, W, 3)

        extrinsic = camera_to_body.to(device=self.device, dtype=torch.float32)
        self._cam_rot = extrinsic[:3, :3].contiguous()
        self._cam_trans = extrinsic[:3, 3].contiguous()
        self._az_edges = azimuth_edges_rad.to(device=self.device, dtype=torch.float32)
        self._h_edges = torch.as_tensor(height_edges_m, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def compute(
        self,
        depth_m: torch.Tensor,
        body_to_world: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project ``(N, H, W)`` depths and return sector distances, valid, nearest, tof, tof_hit."""
        n, h, w = depth_m.shape
        if h != self.height or w != self.width:
            raise ValueError(f"Expected depth {(self.height, self.width)}, got {(h, w)}")
        depth = depth_m.to(device=self.device, dtype=torch.float32)
        rot = body_to_world.to(device=self.device, dtype=torch.float32)

        valid_depth = torch.isfinite(depth) & (depth > 0.0)
        depth_safe = torch.where(valid_depth, depth, 0.0)
        optical = depth_safe.unsqueeze(-1) * self._ray_grid  # (N, H, W, 3)

        fwd_x = rot[:, 0, 0]
        fwd_y = rot[:, 1, 0]
        fwd_len = torch.hypot(fwd_x, fwd_y).clamp_min(1e-6)
        c = fwd_x / fwd_len
        s = fwd_y / fwd_len
        world_to_heading = torch.zeros((n, 3, 3), device=self.device, dtype=torch.float32)
        world_to_heading[:, 0, 0] = c
        world_to_heading[:, 0, 1] = s
        world_to_heading[:, 1, 0] = -s
        world_to_heading[:, 1, 1] = c
        world_to_heading[:, 2, 2] = 1.0

        body_to_heading = torch.bmm(world_to_heading, rot)
        cam_to_heading = torch.matmul(body_to_heading, self._cam_rot)  # (N, 3, 3)
        origin_h = torch.matmul(body_to_heading, self._cam_trans)  # (N, 3)

        points_bh = torch.einsum("nhwc,nkc->nhwk", optical, cam_to_heading) + origin_h[:, None, None, :]
        self.last_points_bh = points_bh
        self.last_valid_depth = valid_depth
        self.last_cam_to_heading = cam_to_heading

        # 4-connected neighbor support (matches depth_sectors._supported_pixels).
        h_dist = torch.linalg.vector_norm(points_bh[:, :, 1:, :] - points_bh[:, :, :-1, :], dim=-1)
        h_ok = valid_depth[:, :, 1:] & valid_depth[:, :, :-1] & (h_dist <= self.neighbor_gap_m)
        v_dist = torch.linalg.vector_norm(points_bh[:, 1:, :, :] - points_bh[:, :-1, :, :], dim=-1)
        v_ok = valid_depth[:, 1:, :] & valid_depth[:, :-1, :] & (v_dist <= self.neighbor_gap_m)
        supported = torch.zeros_like(valid_depth)
        supported[:, :, 1:] |= h_ok
        supported[:, :, :-1] |= h_ok
        supported[:, 1:, :] |= v_ok
        supported[:, :-1, :] |= v_ok

        num_pixels = h * w
        fwd = points_bh[..., 0].reshape(n, num_pixels).contiguous()
        left = points_bh[..., 1].reshape(n, num_pixels).contiguous()
        up = points_bh[..., 2].reshape(n, num_pixels).contiguous()
        sup_flat = supported.reshape(n, num_pixels)
        angles = torch.atan2(left, fwd).contiguous()
        inside = (
            sup_flat
            & (fwd > 0.0)
            & (angles >= self._az_edges[0])
            & (angles <= self._az_edges[-1])
            & (up >= self._h_edges[0])
            & (up <= self._h_edges[-1])
        )
        az_idx = (torch.bucketize(angles, self._az_edges, right=True) - 1).clamp(0, AZIMUTH_BINS - 1)
        band_idx = (torch.bucketize(up, self._h_edges, right=True) - 1).clamp(0, HEIGHT_BANDS - 1)
        flat_bin = band_idx * AZIMUTH_BINS + az_idx
        dist = torch.hypot(fwd, left).clamp(max=self.max_distance_m)

        num_bins = AZIMUTH_BINS * HEIGHT_BANDS
        bin_stride = 16.0
        inf_key = float(num_bins + 1) * bin_stride
        keys = torch.where(inside, flat_bin.float() * bin_stride + dist, inf_key)
        sorted_keys, _ = torch.sort(keys, dim=1)

        counts_all = torch.zeros((n, num_bins + 1), dtype=torch.long, device=self.device)
        bin_safe = torch.where(inside, flat_bin, num_bins)
        counts_all.scatter_add_(1, bin_safe, torch.ones_like(bin_safe))
        counts = counts_all[:, :num_bins]

        ends = torch.cumsum(counts, dim=1)
        starts = ends - counts
        valid_bins = counts > 0
        q_idx = (
            starts + torch.floor((counts - 1).clamp_min(0).float() * self.near_quantile).long()
        ).clamp(max=num_pixels - 1)
        m_idx = starts.clamp(max=num_pixels - 1)
        offsets = torch.arange(num_bins, device=self.device, dtype=torch.float32).unsqueeze(0) * bin_stride
        q_vals = (torch.gather(sorted_keys, 1, q_idx) - offsets).clamp(0.0, self.max_distance_m)
        min_vals = (torch.gather(sorted_keys, 1, m_idx) - offsets).clamp(0.0, self.max_distance_m)

        sector_distances = torch.where(valid_bins, q_vals, 0.0)
        sector_nearest = torch.where(valid_bins, min_vals, 0.0)

        # Forward ToF proxy from small center 5x5 optical patch.
        r0, r1 = max(h // 2 - 2, 0), min(h // 2 + 3, h)
        c0, c1 = max(w // 2 - 2, 0), min(w // 2 + 3, w)
        patch = depth[:, r0:r1, c0:c1]
        patch_hit = torch.isfinite(patch) & (patch > 0.0) & (patch <= self.max_distance_m)
        patch_inf = torch.where(patch_hit, patch, 1e6).reshape(n, -1)
        front_tof_min = patch_inf.min(dim=1).values
        front_tof_hit = patch_hit.reshape(n, -1).any(dim=1)
        front_tof_m = torch.where(front_tof_hit, front_tof_min, 0.0)
        return sector_distances, valid_bins, sector_nearest, front_tof_m, front_tof_hit
