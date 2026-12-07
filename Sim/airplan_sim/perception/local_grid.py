"""Height-layered body-centered local rolling occupancy grid & local gap guidance.

Maintains a 3-layer (below / flight-corridor / above) rolling 8.8 m x 8.8 m occupancy grid
aligned to short-term relative odometry XY axes (integer cell shifting => zero yaw-rotation blur),
updated directly from raw depth points with log-odds ray carving and exponential age decay.

Key properties:
- Zero global map and zero global relocalization required (pure onboard depth + relative odom).
- Preserves vertical height layers so 3D aerial tunnel roofs/floors never collapse the flight layer.
- Retains recently observed walls for ~5-6 s after they leave the 60-deg forward depth FoV,
  preventing memoryless premature turn-back and local-minimum trapping.
- Fast (<0.4 ms/step) local A* lookahead guidance on the 44x44 flight layer, compatible with
  frozen 100-dim ObservationV1 PPO policies without altering the observation schema.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class LocalGridConfig:
    """Geometry, log-odds update, and local planning parameters."""

    grid_size: int = 44               # 44 x 44 cells = 8.8 m x 8.8 m window
    resolution_m: float = 0.20        # 20 cm cells
    # 3 vertical layers relative to drone Z:
    #   Layer 0 (below):    [-1.10, -0.35] m  (tunnel floor / low obstacles)
    #   Layer 1 (corridor): [-0.35, +0.35] m  (drone body + prop flight band)
    #   Layer 2 (above):    [+0.35, +1.10] m  (tunnel roof / overhangs)
    layer_z_edges_m: tuple[float, float, float, float] = (-1.10, -0.35, 0.35, 1.10)
    min_depth_m: float = 0.15
    max_depth_m: float = 2.92
    log_odds_occ: float = 1.35
    log_odds_free: float = -0.38
    log_odds_min: float = -3.0
    log_odds_max: float = 4.5
    occ_threshold: float = 0.65
    free_threshold: float = -0.25
    decay_tau_s: float = 6.0          # Exponential decay time constant (washes out odom drift)
    inflate_radius_m: float = 0.45    # Hard collision inflation (matches 0.45 m swept tube)
    soft_radius_m: float = 0.70       # Soft clearance halo (keeps paths centered in gaps)
    soft_cost: float = 2.8
    unknown_cost: float = 1.12
    side_hysteresis_m: float = 0.45   # Anti-dither tie-breaker around symmetric walls
    lookahead_min_m: float = 1.35
    lookahead_max_m: float = 2.80
    goal_clamp_radius_m: float = 3.80


DEFAULT_LOCAL_GRID_CONFIG = LocalGridConfig()


def _disk_offsets(radius_cells: int) -> tuple[tuple[int, int], ...]:
    pts: list[tuple[int, int]] = []
    r2 = radius_cells * radius_cells
    for dy in range(-radius_cells, radius_cells + 1):
        for dx in range(-radius_cells, radius_cells + 1):
            if dx * dx + dy * dy <= r2:
                pts.append((dx, dy))
    return tuple(pts)


def _inflate_binary_grid(occ: np.ndarray, radius_cells: int) -> np.ndarray:
    """Fast pure-NumPy binary dilation of a 2D boolean grid by a Euclidean disk."""
    if radius_cells <= 0 or not np.any(occ):
        return occ.copy()
    h, w = occ.shape
    padded = np.pad(occ, radius_cells, mode="constant", constant_values=False)
    out = np.zeros_like(occ, dtype=bool)
    for dx, dy in _disk_offsets(radius_cells):
        y0 = radius_cells + dy
        x0 = radius_cells + dx
        out |= padded[y0 : y0 + h, x0 : x0 + w]
    return out


def depth_image_to_points_bh(
    depth_m: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    cam_to_bh_rot: np.ndarray,
    cam_to_bh_trans: np.ndarray,
    stride: int = 2,
    max_range_m: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a raw 2D depth image ``(H, W)`` into subsampled body-horizontal 3D points.

    Returns ``(hit_points_bh, clear_ray_dirs_bh)``:
    - ``hit_points_bh``: ``(M, 3)`` valid obstacle hits ``[fwd, left, up]`` with ``0 < r <= max_range_m``.
    - ``clear_ray_dirs_bh``: ``(K, 3)`` unit directions of invalid/beyond-range rays in Layer 1
      (used to carve confirmed free space along open-sky rays).
    """
    sub = np.asarray(depth_m, dtype=np.float32)[::stride, ::stride]
    h, w = sub.shape
    rows = np.arange(0, h * stride, stride, dtype=np.float32)
    cols = np.arange(0, w * stride, stride, dtype=np.float32)
    gr, gc = np.meshgrid(rows, cols, indexing="ij")
    rx = (gc - float(cx)) / float(fx)
    ry = (gr - float(cy)) / float(fy)
    rz = np.ones_like(rx)
    rays_opt = np.stack((rx, ry, rz), axis=-1)  # (h, w, 3)

    rot = np.asarray(cam_to_bh_rot, dtype=np.float32)
    trans = np.asarray(cam_to_bh_trans, dtype=np.float32)

    valid = np.isfinite(sub) & (sub > 0.05)
    hits_opt = rays_opt[valid] * sub[valid, None]
    if len(hits_opt) > 0:
        pts_bh = hits_opt @ rot.T + trans[None, :]
        r_xy = np.hypot(pts_bh[:, 0], pts_bh[:, 1])
        keep = (pts_bh[:, 0] > 0.05) & (r_xy <= float(max_range_m))
        hit_points_bh = pts_bh[keep]
    else:
        hit_points_bh = np.zeros((0, 3), dtype=np.float32)

    # Rays that hit beyond max_range_m (inf / non-finite / > max_range_m) confirm open space!
    far_mask = (~np.isfinite(sub)) | (sub > float(max_range_m))
    if np.any(far_mask):
        far_dirs = rays_opt[far_mask] @ rot.T
        norms = np.linalg.norm(far_dirs, axis=-1, keepdims=True)
        far_dirs = far_dirs / np.maximum(norms, 1e-6)
        clear_ray_dirs_bh = far_dirs[far_dirs[:, 0] > 0.2]
    else:
        clear_ray_dirs_bh = np.zeros((0, 3), dtype=np.float32)

    return hit_points_bh.astype(np.float32, copy=False), clear_ray_dirs_bh.astype(np.float32, copy=False)


class LayeredLocalRollingGrid:
    """3-layer body-centered local rolling occupancy grid with local A* gap guidance."""

    def __init__(self, config: LocalGridConfig = DEFAULT_LOCAL_GRID_CONFIG) -> None:
        self.cfg = config
        self.size = int(config.grid_size)
        self.half = self.size // 2
        self.res = float(config.resolution_m)
        self._inflate_cells = max(1, int(math.ceil(config.inflate_radius_m / self.res - 1e-6)))
        self._soft_cells = max(self._inflate_cells + 1, int(math.ceil(config.soft_radius_m / self.res - 1e-6)))

        self.log_odds = np.zeros((3, self.size, self.size), dtype=np.float32)
        self.age_s = np.full((3, self.size, self.size), 99.0, dtype=np.float32)
        self._origin_ix: int = 0
        self._origin_iy: int = 0
        self._initialized: bool = False
        self._prev_detour_side: float = 0.0  # +1 = left of goal line, -1 = right of goal line
        self._last_path_xy: list[tuple[float, float]] = []

    def reset(self, odom_pos_xy: tuple[float, float] | None = None) -> None:
        """Clear all occupancy layers and re-center on ``odom_pos_xy``."""
        self.log_odds.fill(0.0)
        self.age_s.fill(99.0)
        self._prev_detour_side = 0.0
        self._last_path_xy = []
        if odom_pos_xy is not None:
            self._origin_ix = int(math.floor(float(odom_pos_xy[0]) / self.res))
            self._origin_iy = int(math.floor(float(odom_pos_xy[1]) / self.res))
            self._initialized = True
        else:
            self._origin_ix = 0
            self._origin_iy = 0
            self._initialized = False

    def _roll_to(self, odom_pos_xy: tuple[float, float]) -> None:
        ix = int(math.floor(float(odom_pos_xy[0]) / self.res))
        iy = int(math.floor(float(odom_pos_xy[1]) / self.res))
        if not self._initialized:
            self._origin_ix = ix
            self._origin_iy = iy
            self._initialized = True
            return
        dx = ix - self._origin_ix
        dy = iy - self._origin_iy
        if dx == 0 and dy == 0:
            return
        self._origin_ix = ix
        self._origin_iy = iy
        if abs(dx) >= self.size or abs(dy) >= self.size:
            self.log_odds.fill(0.0)
            self.age_s.fill(99.0)
            return

        new_lo = np.zeros_like(self.log_odds)
        new_age = np.full_like(self.age_s, 99.0)
        src_x0 = max(0, dx)
        src_x1 = min(self.size, self.size + dx)
        dst_x0 = max(0, -dx)
        dst_x1 = dst_x0 + (src_x1 - src_x0)

        src_y0 = max(0, dy)
        src_y1 = min(self.size, self.size + dy)
        dst_y0 = max(0, -dy)
        dst_y1 = dst_y0 + (src_y1 - src_y0)

        new_lo[:, dst_y0:dst_y1, dst_x0:dst_x1] = self.log_odds[:, src_y0:src_y1, src_x0:src_x1]
        new_age[:, dst_y0:dst_y1, dst_x0:dst_x1] = self.age_s[:, src_y0:src_y1, src_x0:src_x1]
        self.log_odds = new_lo
        self.age_s = new_age

    def _xy_to_cell(self, x_m: float, y_m: float) -> tuple[int, int]:
        gx = int(math.floor(x_m / self.res)) - self._origin_ix + self.half
        gy = int(math.floor(y_m / self.res)) - self._origin_iy + self.half
        return gx, gy

    def _cell_to_xy(self, gx: int, gy: int) -> tuple[float, float]:
        wx = (self._origin_ix + (gx - self.half) + 0.5) * self.res
        wy = (self._origin_iy + (gy - self.half) + 0.5) * self.res
        return wx, wy

    def update(
        self,
        *,
        odom_pos_xy: tuple[float, float],
        odom_yaw_rad: float,
        hit_points_bh: np.ndarray | None,
        clear_ray_dirs_bh: np.ndarray | None = None,
        dt_s: float = 0.05,
    ) -> None:
        """Roll grid to ``odom_pos_xy``, decay stale evidence, and fuse raw depth hits + free rays."""
        self._roll_to(odom_pos_xy)

        dt = max(0.0, float(dt_s))
        if dt > 0.0:
            self.age_s = np.minimum(self.age_s + dt, 99.0)
            decay = math.exp(-dt / max(float(self.cfg.decay_tau_s), 0.1))
            self.log_odds *= decay

        ox, oy = float(odom_pos_xy[0]), float(odom_pos_xy[1])
        c = math.cos(float(odom_yaw_rad))
        s = math.sin(float(odom_yaw_rad))
        z0, z1, z2, z3 = self.cfg.layer_z_edges_m

        # 1) Fuse valid hit points + mid-ray free-space carving.
        if hit_points_bh is not None and len(hit_points_bh) > 0:
            pts = np.asarray(hit_points_bh, dtype=np.float32)
            fwd = pts[:, 0]
            left = pts[:, 1]
            up = pts[:, 2]
            r_xy = np.hypot(fwd, left)
            in_range = (r_xy >= self.cfg.min_depth_m) & (r_xy <= self.cfg.max_depth_m) & (up >= z0) & (up <= z3)
            if np.any(in_range):
                fwd_v = fwd[in_range]
                left_v = left[in_range]
                up_v = up[in_range]
                r_v = r_xy[in_range]
                # Rotate body-horizontal [fwd, left] into local odometry XY.
                wx = ox + c * fwd_v - s * left_v
                wy = oy + s * fwd_v + c * left_v

                # Assign height layer: 0=below, 1=flight corridor, 2=above.
                layers = np.where(up_v < z1, 0, np.where(up_v <= z2, 1, 2))
                gx = np.floor(wx / self.res).astype(np.int32) - self._origin_ix + self.half
                gy = np.floor(wy / self.res).astype(np.int32) - self._origin_iy + self.half
                inside = (gx >= 0) & (gx < self.size) & (gy >= 0) & (gy < self.size)
                if np.any(inside):
                    # Deduplicate (layer, gy, gx) so dense wall pixels don't over-saturate in 1 frame.
                    lin_idx = (layers[inside] * self.size + gy[inside]) * self.size + gx[inside]
                    uniq = np.unique(lin_idx)
                    ul = uniq // (self.size * self.size)
                    rem = uniq % (self.size * self.size)
                    uy = rem // self.size
                    ux = rem % self.size
                    self.log_odds[ul, uy, ux] = np.minimum(
                        self.log_odds[ul, uy, ux] + self.cfg.log_odds_occ, self.cfg.log_odds_max
                    )
                    self.age_s[ul, uy, ux] = 0.0

                # Carve free space along each hit ray (stop 0.30 m short of hit surface).
                ray_len = np.maximum(0.0, r_v - 0.30)
                carve_mask = ray_len > 0.25
                if np.any(carve_mask):
                    dir_x = (c * fwd_v[carve_mask] - s * left_v[carve_mask]) / np.maximum(r_v[carve_mask], 1e-6)
                    dir_y = (s * fwd_v[carve_mask] + c * left_v[carve_mask]) / np.maximum(r_v[carve_mask], 1e-6)
                    rl = ray_len[carve_mask]
                    lay = layers[carve_mask]
                    for frac in (0.30, 0.58, 0.85):
                        fx = ox + (frac * rl) * dir_x
                        fy = oy + (frac * rl) * dir_y
                        fgx = np.floor(fx / self.res).astype(np.int32) - self._origin_ix + self.half
                        fgy = np.floor(fy / self.res).astype(np.int32) - self._origin_iy + self.half
                        f_in = (fgx >= 0) & (fgx < self.size) & (fgy >= 0) & (fgy < self.size)
                        if np.any(f_in):
                            flin = (lay[f_in] * self.size + fgy[f_in]) * self.size + fgx[f_in]
                            funiq = np.unique(flin)
                            fl = funiq // (self.size * self.size)
                            frem = funiq % (self.size * self.size)
                            fy_i = frem // self.size
                            fx_i = frem % self.size
                            self.log_odds[fl, fy_i, fx_i] = np.maximum(
                                self.log_odds[fl, fy_i, fx_i] + self.cfg.log_odds_free, self.cfg.log_odds_min
                            )
                            self.age_s[fl, fy_i, fx_i] = 0.0

        # 2) Carve confirmed free space along open-sky (beyond max_range) rays in Layer 1!
        if clear_ray_dirs_bh is not None and len(clear_ray_dirs_bh) > 0:
            dirs = np.asarray(clear_ray_dirs_bh, dtype=np.float32)
            # Only rays staying inside flight corridor Layer 1 at r = 2.0 m (|up * 2.0| <= 0.35 m).
            corridor = np.abs(dirs[:, 2]) <= (z2 / 2.0)
            if np.any(corridor):
                df = dirs[corridor, 0]
                dl = dirs[corridor, 1]
                r_h = np.maximum(np.hypot(df, dl), 1e-6)
                ux = (c * df - s * dl) / r_h
                uy = (s * df + c * dl) / r_h
                for dist_m in (0.7, 1.3, 1.9, 2.5):
                    fx = ox + dist_m * ux
                    fy = oy + dist_m * uy
                    fgx = np.floor(fx / self.res).astype(np.int32) - self._origin_ix + self.half
                    fgy = np.floor(fy / self.res).astype(np.int32) - self._origin_iy + self.half
                    f_in = (fgx >= 0) & (fgx < self.size) & (fgy >= 0) & (fgy < self.size)
                    if np.any(f_in):
                        funiq = np.unique(fgy[f_in] * self.size + fgx[f_in])
                        fy_i = funiq // self.size
                        fx_i = funiq % self.size
                        self.log_odds[1, fy_i, fx_i] = np.maximum(
                            self.log_odds[1, fy_i, fx_i] + 0.7 * self.cfg.log_odds_free, self.cfg.log_odds_min
                        )
                        self.age_s[1, fy_i, fx_i] = 0.0

    def corridor_occupancy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(raw_occ, inflated_occ, soft_halo)`` 2D boolean masks for Layer 1."""
        raw_occ = self.log_odds[1] > float(self.cfg.occ_threshold)
        inflated = _inflate_binary_grid(raw_occ, self._inflate_cells)
        soft = _inflate_binary_grid(raw_occ, self._soft_cells)
        return raw_occ, inflated, soft

    def _segment_clear(self, grid: np.ndarray, p0: tuple[int, int], p1: tuple[int, int]) -> bool:
        x0, y0 = p0
        x1, y1 = p1
        steps = max(abs(x1 - x0), abs(y1 - y0))
        if steps == 0:
            return not bool(grid[y0, x0])
        for k in range(1, steps + 1):
            t = k / steps
            x = int(round(x0 + t * (x1 - x0)))
            y = int(round(y0 + t * (y1 - y0)))
            if 0 <= x < self.size and 0 <= y < self.size and grid[y, x]:
                return False
        return True

    def plan_local_waypoint(
        self,
        *,
        odom_pos_xy: tuple[float, float],
        goal_xy: tuple[float, float],
    ) -> tuple[tuple[float, float], bool]:
        """Compute a local gap-guided waypoint on the remembered Layer 1 rolling grid.

        Returns ``(waypoint_xy, guided)`` where ``guided=False`` means the direct straight line
        is clear in the local grid and ``goal_xy`` is returned completely unchanged.
        """
        ox, oy = float(odom_pos_xy[0]), float(odom_pos_xy[1])
        gx_w, gy_w = float(goal_xy[0]), float(goal_xy[1])
        dx = gx_w - ox
        dy = gy_w - oy
        dist = math.hypot(dx, dy)
        if dist < 0.45 or not self._initialized:
            self._last_path_xy = []
            self._prev_detour_side = 0.0
            return (gx_w, gy_w), False

        raw_occ, inflated, soft = self.corridor_occupancy()
        if not np.any(raw_occ):
            self._last_path_xy = []
            self._prev_detour_side = 0.0
            return (gx_w, gy_w), False

        # Clamp target onto the local rolling grid window.
        clamp_r = min(dist, float(self.cfg.goal_clamp_radius_m))
        local_tx = ox + (dx / dist) * clamp_r
        local_ty = oy + (dy / dist) * clamp_r
        start_cell = self._xy_to_cell(ox, oy)
        sx = int(np.clip(start_cell[0], 1, self.size - 2))
        sy = int(np.clip(start_cell[1], 1, self.size - 2))
        goal_cell_raw = self._xy_to_cell(local_tx, local_ty)
        tx = int(np.clip(goal_cell_raw[0], 1, self.size - 2))
        ty = int(np.clip(goal_cell_raw[1], 1, self.size - 2))

        # Fast path: if straight line from drone to local goal is completely clear in Layer 1,
        # hand direct control back to PPO immediately!
        if self._segment_clear(inflated, (sx, sy), (tx, ty)):
            self._last_path_xy = []
            self._prev_detour_side = 0.0
            return (gx_w, gy_w), False

        # If target cell itself sits inside inflated obstacle, snap to nearest free cell toward goal.
        if inflated[ty, tx]:
            free_ys, free_xs = np.nonzero(~inflated)
            if len(free_xs) == 0:
                return (gx_w, gy_w), False
            d2 = (free_xs - tx) ** 2 + (free_ys - ty) ** 2
            best = int(np.argmin(d2))
            tx, ty = int(free_xs[best]), int(free_ys[best])

        # Build per-cell traversal cost map for fast 8-connected A*.
        unknown = (self.log_odds[1] >= self.cfg.free_threshold) & (~raw_occ)
        cell_cost = np.ones((self.size, self.size), dtype=np.float32)
        cell_cost[unknown] = float(self.cfg.unknown_cost)
        cell_cost[soft] += float(self.cfg.soft_cost)

        # Mild side-hysteresis bias so symmetric wide walls never cause left-right flipping.
        if self._prev_detour_side != 0.0:
            ux, uy = dx / dist, dy / dist
            nx, ny = -uy, ux  # left normal to goal line
            ys_g, xs_g = np.meshgrid(np.arange(self.size), np.arange(self.size), indexing="ij")
            rel_x = (xs_g - sx) * self.res
            rel_y = (ys_g - sy) * self.res
            side_proj = rel_x * nx + rel_y * ny
            opp_side = (side_proj * self._prev_detour_side) < -0.25
            cell_cost[opp_side] += float(self.cfg.side_hysteresis_m)

        # Allow escaping if start cell is currently inside inflated zone (step outward from raw_occ).
        blocked = inflated.copy()
        if blocked[sy, sx]:
            for ox_i in range(-2, 3):
                for oy_i in range(-2, 3):
                    nx_i, ny_i = sx + ox_i, sy + oy_i
                    if 0 <= nx_i < self.size and 0 <= ny_i < self.size and not raw_occ[ny_i, nx_i]:
                        blocked[ny_i, nx_i] = False
                        cell_cost[ny_i, nx_i] += 6.0

        # 8-connected A* on 44x44 grid.
        neighbors = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
        )
        g_score = np.full((self.size, self.size), np.inf, dtype=np.float32)
        g_score[sy, sx] = 0.0
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        heap: list[tuple[float, int, int]] = [(math.hypot(tx - sx, ty - sy), sx, sy)]
        found = False
        best_node = (sx, sy)
        best_h = math.hypot(tx - sx, ty - sy)

        while heap:
            _, cx_i, cy_i = heapq.heappop(heap)
            if (cx_i, cy_i) == (tx, ty):
                found = True
                best_node = (cx_i, cy_i)
                break
            cur_g = float(g_score[cy_i, cx_i])
            cur_h = math.hypot(tx - cx_i, ty - cy_i)
            if cur_h < best_h:
                best_h = cur_h
                best_node = (cx_i, cy_i)
            for ddx, ddy, step_len in neighbors:
                nx_i, ny_i = cx_i + ddx, cy_i + ddy
                if not (0 <= nx_i < self.size and 0 <= ny_i < self.size):
                    continue
                if blocked[ny_i, nx_i]:
                    continue
                ng = cur_g + step_len * float(cell_cost[ny_i, nx_i])
                if ng < float(g_score[ny_i, nx_i]):
                    g_score[ny_i, nx_i] = ng
                    came_from[(nx_i, ny_i)] = (cx_i, cy_i)
                    heapq.heappush(heap, (ng + math.hypot(tx - nx_i, ty - ny_i), nx_i, ny_i))

        if not found and best_node == (sx, sy):
            self._last_path_xy = []
            return (gx_w, gy_w), False

        # Reconstruct path from start -> best_node.
        path_cells: list[tuple[int, int]] = []
        node = best_node
        while node in came_from:
            path_cells.append(node)
            node = came_from[node]
        path_cells.append((sx, sy))
        path_cells.reverse()
        self._last_path_xy = [self._cell_to_xy(px, py) for px, py in path_cells]

        # Record which side of the goal line the chosen detour bends toward (for anti-flip hysteresis).
        ux, uy = dx / dist, dy / dist
        nx_v, ny_v = -uy, ux
        mid_wx, mid_wy = self._last_path_xy[min(len(self._last_path_xy) - 1, max(1, len(self._last_path_xy) // 2))]
        side_val = (mid_wx - ox) * nx_v + (mid_wy - oy) * ny_v
        if abs(side_val) > 0.25:
            self._prev_detour_side = 1.0 if side_val > 0.0 else -1.0

        # Pick farthest line-of-sight lookahead point along path within [lookahead_min_m, lookahead_max_m].
        # Check against `blocked` (which preserves the outward escape corridor when starting inside
        # `inflated`) and never fall back to the far goal behind a wall if line-of-sight breaks early.
        chosen_xy = self._last_path_xy[min(len(self._last_path_xy) - 1, 1)]
        had_clear = False
        for cell_pt, world_pt in zip(path_cells[1:], self._last_path_xy[1:]):
            d_pt = math.hypot(world_pt[0] - ox, world_pt[1] - oy)
            if d_pt > float(self.cfg.lookahead_max_m):
                break
            if self._segment_clear(blocked, (sx, sy), cell_pt):
                chosen_xy = world_pt
                had_clear = True
            elif had_clear:
                if d_pt >= float(self.cfg.lookahead_min_m):
                    break
            else:
                chosen_xy = world_pt
                if d_pt >= 0.80:
                    break
        return chosen_xy, True
