"""2D static arena occupancy grid and sparse A* waypoint planner from rmuc2027 collision."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from airplan_sim.contracts.types import Vec3

DEFAULT_NAV_GRID = (
    Path(__file__).resolve().parents[2] / "assets/map/rmuc2027/nav_grid_2d.npz"
)


@dataclass(frozen=True)
class StaticArenaMap:
    """2D slice of static RMUC2027 arena collision for map picking and sparse A*."""

    raw_grid: np.ndarray  # (nx, ny) bool
    inflated_grid: np.ndarray  # (nx, ny) bool
    origin_xy: tuple[float, float]
    resolution_m: float
    z_band_m: tuple[float, float] = (1.25, 2.25)

    @classmethod
    def from_npz(cls, path: Path | None = None) -> StaticArenaMap:
        target = (path or DEFAULT_NAV_GRID).resolve()
        if not target.exists():
            raise FileNotFoundError(
                f"Static nav grid not found at {target}. Run scripts/build/build_nav_grid_2d.py."
            )
        with np.load(target) as data:
            raw = np.asarray(data["raw_grid"], dtype=bool)
            inflated = np.asarray(data["inflated_grid"], dtype=bool)
            origin = tuple(float(v) for v in data["origin_xy"].tolist())
            res = float(data["resolution_m"])
            z_band = tuple(float(v) for v in data["z_band_m"].tolist())
        return cls(
            raw_grid=raw,
            inflated_grid=inflated,
            origin_xy=(origin[0], origin[1]),
            resolution_m=res,
            z_band_m=(z_band[0], z_band[1]),
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.raw_grid.shape[0]), int(self.raw_grid.shape[1]))

    @property
    def bounds_xy(self) -> tuple[float, float, float, float]:
        nx, ny = self.shape
        x0, y0 = self.origin_xy
        return (x0, x0 + nx * self.resolution_m, y0, y0 + ny * self.resolution_m)

    def world_to_cell(self, x_m: float, y_m: float) -> tuple[int, int]:
        ix = int(math.floor((float(x_m) - self.origin_xy[0]) / self.resolution_m))
        iy = int(math.floor((float(y_m) - self.origin_xy[1]) / self.resolution_m))
        return ix, iy

    def cell_to_world(self, ix: int, iy: int) -> tuple[float, float]:
        return (
            self.origin_xy[0] + (ix + 0.5) * self.resolution_m,
            self.origin_xy[1] + (iy + 0.5) * self.resolution_m,
        )

    def in_bounds(self, ix: int, iy: int) -> bool:
        nx, ny = self.shape
        return 0 <= ix < nx and 0 <= iy < ny

    def is_occupied(self, x_m: float, y_m: float, *, inflated: bool = True) -> bool:
        ix, iy = self.world_to_cell(x_m, y_m)
        if not self.in_bounds(ix, iy):
            return True
        grid = self.inflated_grid if inflated else self.raw_grid
        return bool(grid[ix, iy])

    def is_segment_clear(
        self,
        p0_xy: tuple[float, float],
        p1_xy: tuple[float, float],
        *,
        inflated: bool = True,
    ) -> bool:
        dist = math.hypot(p1_xy[0] - p0_xy[0], p1_xy[1] - p0_xy[1])
        steps = max(int(math.ceil(dist / (0.5 * self.resolution_m))), 1)
        for i in range(steps + 1):
            t = i / steps
            x = p0_xy[0] + t * (p1_xy[0] - p0_xy[0])
            y = p0_xy[1] + t * (p1_xy[1] - p0_xy[1])
            if self.is_occupied(x, y, inflated=inflated):
                return False
        return True

    def plan_waypoints(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        target_z_m: float,
    ) -> list[Vec3]:
        """Compute sparse collision-free 3D waypoints via inflated A* + string pulling."""
        sx, sy = self.world_to_cell(*start_xy)
        gx, gy = self.world_to_cell(*goal_xy)
        if not self.in_bounds(sx, sy) or not self.in_bounds(gx, gy):
            raise ValueError("Start or goal is outside static arena bounds.")
        if self.raw_grid[gx, gy]:
            raise ValueError(f"Goal {goal_xy} lies inside a static obstacle.")

        start = self._nearest_free_cell((sx, sy), max_radius=6)
        goal = self._nearest_free_cell((gx, gy), max_radius=6)
        if start is None or goal is None:
            raise ValueError("No free inflated cell near start or goal.")

        if self.is_segment_clear(start_xy, goal_xy, inflated=True):
            return [(float(goal_xy[0]), float(goal_xy[1]), float(target_z_m))]

        path_cells = self._astar(start, goal)
        if not path_cells:
            raise ValueError(f"No static path found from {start_xy} to {goal_xy}.")

        world_pts = [start_xy] + [self.cell_to_world(ix, iy) for ix, iy in path_cells[1:-1]] + [goal_xy]
        sparse = self._simplify_path(world_pts)
        # Drop start point so caller starts flying toward the first next waypoint.
        return [(float(x), float(y), float(target_z_m)) for x, y in sparse[1:]]

    def _nearest_free_cell(
        self, cell: tuple[int, int], *, max_radius: int
    ) -> tuple[int, int] | None:
        cx, cy = cell
        if self.in_bounds(cx, cy) and not self.inflated_grid[cx, cy]:
            return (cx, cy)
        best: tuple[int, tuple[int, int]] | None = None
        for r in range(1, max_radius + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    nx, ny = cx + dx, cy + dy
                    if self.in_bounds(nx, ny) and not self.inflated_grid[nx, ny]:
                        d2 = dx * dx + dy * dy
                        if best is None or d2 < best[0]:
                            best = (d2, (nx, ny))
            if best is not None:
                return best[1]
        return None

    def _astar(
        self, start: tuple[int, int], goal: tuple[int, int]
    ) -> list[tuple[int, int]]:
        nx, ny = self.shape
        neighbors = (
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)),
            (-1, -1, math.sqrt(2.0)),
        )
        open_heap: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {start: 0.0}
        closed: set[tuple[int, int]] = set()
        grid = self.inflated_grid

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal:
                out = [current]
                while current in came_from:
                    current = came_from[current]
                    out.append(current)
                out.reverse()
                return out
            closed.add(current)
            cur_g = g_score[current]
            cx, cy = current
            for dx, dy, step_cost in neighbors:
                qx, qy = cx + dx, cy + dy
                if not (0 <= qx < nx and 0 <= qy < ny) or grid[qx, qy]:
                    continue
                nxt = (qx, qy)
                cand_g = cur_g + step_cost
                if cand_g < g_score.get(nxt, float("inf")):
                    came_from[nxt] = current
                    g_score[nxt] = cand_g
                    h = math.hypot(goal[0] - qx, goal[1] - qy)
                    heapq.heappush(open_heap, (cand_g + h, nxt))
        return []

    def _simplify_path(
        self, pts: list[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        if len(pts) <= 2:
            return pts
        simplified = [pts[0]]
        idx = 0
        while idx < len(pts) - 1:
            farthest = idx + 1
            for cand in range(len(pts) - 1, idx, -1):
                if self.is_segment_clear(pts[idx], pts[cand], inflated=True):
                    farthest = cand
                    break
            simplified.append(pts[farthest])
            idx = farthest
        return simplified
