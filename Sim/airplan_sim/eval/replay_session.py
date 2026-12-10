"""Interactive 20 Hz replay session state, telemetry and 2D tactical map renderer."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from airplan_sim.config.schema import MissionConfig, Task
from airplan_sim.contracts.events import EventType
from airplan_sim.contracts.observation import (
    EGO_VELOCITY_SCALE,
    SECTOR_DISTANCE_SCALE,
    TARGET_DISTANCE_SCALE,
    TARGET_SCALES,
    V1_EGO_MOTION,
    V1_SECTOR_DISTANCES,
    V1_SECTOR_VALID,
    V1_TARGET,
)
from airplan_sim.contracts.state import StateEstimate
from airplan_sim.contracts.types import Vec3
from airplan_sim.core.frames import world_to_bh, yaw_from_quat_xyzw
from airplan_sim.envs.mission_env import LayeredLocalRollingGrid, MissionEnv
from airplan_sim.eval.static_map import StaticArenaMap

PolicyCallable = Callable[[np.ndarray, StateEstimate, dict[str, Any]], Sequence[float]]

DEFAULT_REPLAY_HEIGHT_M = 2.05
MIN_REPLAY_HEIGHT_M = 0.80
MAX_REPLAY_HEIGHT_M = 3.00
WAYPOINT_ADVANCE_RADIUS_M = 0.95
TASK_C_HOVER_SETTLE_STEPS = 12


@dataclass(frozen=True, slots=True)
class ReplayConfig:
    """User-configurable parameters for an interactive replay session."""

    task: Task
    team: str = "blue"
    stage: str | None = None
    use_astar: bool = True
    target_z_m: float = DEFAULT_REPLAY_HEIGHT_M
    dart_speed_mps: float | None = None
    dart_elevation_deg: float | None = 42.0
    waypoint_advance_radius_m: float = WAYPOINT_ADVANCE_RADIUS_M
    custom_height_schedule: bool = True
    use_kinematic_envelope: bool = True
    use_local_grid: bool = True


@dataclass(frozen=True, slots=True)
class ReplaySnapshot:
    """Single 20 Hz telemetry snapshot exposed to HUDs and tests."""

    task: str
    team: str
    phase: str
    mode: str
    time_s: float
    paused: bool
    waiting_for_trigger: bool
    terminated: bool
    truncated: bool
    position_m: Vec3
    yaw_rad: float
    velocity_world_mps: Vec3
    speed_3d_mps: float
    speed_xy_mps: float
    speed_fwd_mps: float
    v_normal_to_plate_mps: float | None
    incidence_deg: float | None
    peak_speed_mps: float
    return_error_m: float | None
    active_waypoint_world: Vec3 | None
    goal_world: Vec3 | None
    sub_waypoints: tuple[Vec3, ...]
    front_tof_m: float
    front_tof_valid: bool
    min_sector_m: float | None
    sector_distances: tuple[float, ...]
    sector_valid: tuple[bool, ...]
    protection_reason: str | None
    plate_valid: bool
    plate_distance_m: float | None
    dart_launched: bool
    dart_active: bool
    dart_position_world: Vec3 | None
    dart_plate_distance_m: float | None
    dart_ttc_s: float | None
    side_ratio: float | None
    recent_events: tuple[str, ...]
    status_banner: str


def default_reactive_nav_action(obs: np.ndarray, *, max_speed: float = 2.0) -> np.ndarray:
    """Self-contained Task A forward-facing reactive controller for replay.

    Faces the active waypoint so the 60-deg forward depth FOV covers the flight
    corridor, brakes smoothly into the 0.35m arrival zone without orbiting, and
    steers around nearby forward obstacles using exact V1 observation slices.
    """
    target_norm = obs[V1_TARGET]
    tx = float(target_norm[0]) * TARGET_SCALES[0]
    ty = float(target_norm[1]) * TARGET_SCALES[1]
    dist_m = math.hypot(tx, ty)
    if dist_m <= 0.22:
        return np.zeros(3, dtype=np.float32)

    yaw_err = math.atan2(ty, tx)
    abs_yaw_err = abs(yaw_err)
    ux, uy = tx / dist_m, ty / dist_m

    # Inside close approach: kill yaw swirl and glide directly to the goal center.
    if dist_m <= 0.65:
        approach_speed = min(0.55, max(0.18, 0.85 * dist_m))
        cmd_scale = approach_speed / 3.0
        vx = ux * cmd_scale
        vy = uy * cmd_scale
        yaw_cmd = float(np.clip(yaw_err * 0.5, -0.35, 0.35)) if dist_m > 0.35 else 0.0
        return np.array([np.clip(vx, -1.0, 1.0), np.clip(vy, -1.0, 1.0), yaw_cmd], dtype=np.float32)

    # Rotate toward target first so the 60-deg forward camera looks along the path.
    yaw_cmd = float(np.clip(yaw_err / 0.75, -0.85, 0.85))
    turn_throttle = max(0.20, math.cos(min(abs_yaw_err, 0.5 * math.pi)))
    desired_speed = min(max_speed, max(0.35, 1.35 * dist_m)) * turn_throttle
    cmd_scale = desired_speed / 3.0
    vx = ux * cmd_scale
    vy = uy * cmd_scale

    # Check valid forward depth sectors (2 height bands x 12 right-to-left bins).
    sector_dists = np.asarray(obs[V1_SECTOR_DISTANCES], dtype=np.float64) * SECTOR_DISTANCE_SCALE
    sector_valid = np.asarray(obs[V1_SECTOR_VALID], dtype=bool)
    dist_grid = np.where(sector_valid, sector_dists, SECTOR_DISTANCE_SCALE).reshape(2, 12)
    valid_grid = sector_valid.reshape(2, 12)
    front_valid = valid_grid[:, 3:9]
    if np.any(front_valid):
        front_min = float(np.min(dist_grid[:, 3:9][front_valid]))
        if front_min < 1.25:
            right_clear = float(np.mean(dist_grid[:, 0:5]))
            left_clear = float(np.mean(dist_grid[:, 7:12]))
            sidestep = 0.45 if left_clear >= right_clear else -0.45
            vx = min(vx, 0.12)
            vy = float(np.clip(vy * 0.4 + sidestep, -0.8, 0.8))

    return np.array([np.clip(vx, -1.0, 1.0), np.clip(vy, -1.0, 1.0), yaw_cmd], dtype=np.float32)


def _draw_filled_circle(
    buf: np.ndarray, cx: int, cy: int, radius: int, color: tuple[int, int, int, int]
) -> None:
    h, w, _ = buf.shape
    x0 = max(0, cx - radius)
    x1 = min(w - 1, cx + radius)
    y0 = max(0, cy - radius)
    y1 = min(h - 1, cy + radius)
    if x0 > x1 or y0 > y1:
        return
    yy, xx = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
    buf[y0 : y1 + 1, x0 : x1 + 1][mask] = color


def _draw_line(
    buf: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int, int],
    *,
    thickness: int = 1,
) -> None:
    h, w, _ = buf.shape
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.rint(np.linspace(x0, x1, steps + 1)).astype(int)
    ys = np.rint(np.linspace(y0, y1, steps + 1)).astype(int)
    if thickness <= 1:
        mask = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        buf[ys[mask], xs[mask]] = color
        return
    radius = thickness // 2
    for px, py in zip(xs, ys):
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                nx, ny = int(px) + dx, int(py) + dy
                if 0 <= nx < w and 0 <= ny < h:
                    buf[ny, nx] = color


class MissionReplaySession:
    """Interactive replay orchestrator for Tasks A (map nav), B (strike), and C (intercept)."""

    def __init__(
        self,
        env: MissionEnv,
        *,
        config: MissionConfig,
        static_map: StaticArenaMap | None = None,
        flight_env: Any | None = None,
        policy_fn: PolicyCallable | None = None,
        replay_config: ReplayConfig | None = None,
    ) -> None:
        self.env = env
        self.config = config
        self.static_map = static_map if static_map is not None else StaticArenaMap.from_npz()
        self.flight_env = flight_env
        self.policy_fn = policy_fn
        default_z = (
            float(config.waypoint.position_m[2])
            if config.waypoint is not None
            else float(
                config.plate.pose.position_m[2]
                if config.plate is not None
                else DEFAULT_REPLAY_HEIGHT_M
            )
        )
        default_dart_elev = (
            config.launch.elevation_deg if config.launch is not None else 42.0
        )
        default_dart_speed = (
            None
            if default_dart_elev is not None
            else (float(config.launch.speed_mps) if config.launch is not None else 15.98)
        )
        self.replay_cfg = replay_config or ReplayConfig(
            task=config.task,
            team=config.team.value if config.team is not None else "blue",
            target_z_m=default_z,
            dart_speed_mps=default_dart_speed,
            dart_elevation_deg=default_dart_elev,
        )
        self._use_astar = bool(self.replay_cfg.use_astar)
        self._target_z_m = float(np.clip(self.replay_cfg.target_z_m, MIN_REPLAY_HEIGHT_M, MAX_REPLAY_HEIGHT_M))
        self._dart_speed_mps: float | None = (
            None if self.replay_cfg.dart_speed_mps is None else float(self.replay_cfg.dart_speed_mps)
        )
        self._dart_elevation_deg: float | None = (
            None
            if self.replay_cfg.dart_elevation_deg is None
            else float(self.replay_cfg.dart_elevation_deg)
        )
        self._paused = False
        self._obs: np.ndarray | None = None
        self._info: dict[str, Any] = {}
        self._terminated = False
        self._truncated = False
        self._peak_speed_mps = 0.0
        self._goal_world: Vec3 | None = None
        self._waypoint_queue: list[Vec3] = []
        self._prev_filtered_action: np.ndarray | None = None
        self._avoid_steer_sign: float = 0.0
        self._avoid_hold_steps: int = 0
        self._local_grid = LayeredLocalRollingGrid()
        self._local_subgoal_xy: tuple[float, float] | None = None
        self._goal_arrived_hold: bool = False
        self._recent_events: deque[str] = deque(maxlen=6)
        self._start_xy: tuple[float, float] = (
            (float(config.drone_start.position_m[0]), float(config.drone_start.position_m[1]))
            if config.drone_start is not None
            else (0.0, 0.0)
        )
        self._start_z_m = (
            float(config.drone_start.position_m[2]) if config.drone_start is not None else 1.785
        )
        self._dart_trail: deque[tuple[float, float]] = deque(maxlen=40)
        self._marker_prim_created = False
        self._last_reset_seed: int = 0
        self._last_snapshot: ReplaySnapshot | None = None

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def ended(self) -> bool:
        return bool(self._terminated or self._truncated)

    @property
    def use_astar(self) -> bool:
        return self._use_astar

    @property
    def target_z_m(self) -> float:
        return self._target_z_m

    @property
    def dart_speed_mps(self) -> float | None:
        return self._dart_speed_mps

    @property
    def dart_elevation_deg(self) -> float | None:
        return self._dart_elevation_deg

    def toggle_pause(self) -> bool:
        self._paused = not self._paused
        self._last_snapshot = self._build_snapshot()
        return self._paused

    def set_use_astar(self, enabled: bool) -> None:
        self._use_astar = bool(enabled)
        if self.config.task is Task.A and self._goal_world is not None:
            self.set_goal(self._goal_world[0], self._goal_world[1], self._target_z_m, use_astar=self._use_astar)

    def adjust_target_z(self, delta_z_m: float) -> ReplaySnapshot:
        self._target_z_m = float(
            np.clip(self._target_z_m + float(delta_z_m), MIN_REPLAY_HEIGHT_M, MAX_REPLAY_HEIGHT_M)
        )
        if self.config.task is Task.A and self._goal_world is not None:
            return self.set_goal(self._goal_world[0], self._goal_world[1], self._target_z_m)
        self._last_snapshot = self._build_snapshot()
        return self._last_snapshot

    def reset(self, seed: int | None = None) -> ReplaySnapshot:
        use_seed = self._last_reset_seed if seed is None else int(seed)
        self._last_reset_seed = use_seed
        options: dict[str, Any] = {"team": self.replay_cfg.team}
        if self.replay_cfg.stage is not None:
            options["stage"] = self.replay_cfg.stage
        obs, info = self.env.reset(seed=use_seed, options=options)
        self._obs = obs
        self._info = dict(info)
        self._terminated = False
        self._truncated = False
        self._paused = False
        self._peak_speed_mps = 0.0
        self._prev_filtered_action = None
        self._avoid_steer_sign = 0.0
        self._avoid_hold_steps = 0
        self._recent_events.clear()
        self._dart_trail.clear()
        self._goal_world = info.get("safe_waypoint_world")
        self._waypoint_queue = [self._goal_world] if self._goal_world is not None else []
        state = self.env.last_state
        if state is not None:
            self._start_xy = (float(state.position_world_m[0]), float(state.position_world_m[1]))
            self._start_z_m = float(state.position_world_m[2])
        self._local_grid.reset(self._start_xy)
        self._local_subgoal_xy = None
        self._goal_arrived_hold = False

        if self.config.task is Task.C:
            self._prepare_task_c_airborne_hover()

        self._record_events(self._info.get("events", ()))
        self._sync_3d_target_marker()
        self._last_snapshot = self._build_snapshot()
        return self._last_snapshot

    def _prepare_task_c_airborne_hover(self) -> None:
        search_wp = self._info.get("safe_waypoint_world")
        look_yaw = self._info.get("search_look_yaw_rad")
        if self.flight_env is not None and search_wp is not None and look_yaw is not None:
            self.flight_env.set_spawn_pose(tuple(float(v) for v in search_wp), float(look_yaw))
            self.flight_env.reset()
            self.flight_env.set_target_height(float(search_wp[2]))
            for _ in range(TASK_C_HOVER_SETTLE_STEPS):
                obs, _, terminated, truncated, info = self.env.step((0.0, 0.0, 0.0))
                self._obs = obs
                self._info = dict(info)
                self._terminated = bool(terminated)
                self._truncated = bool(truncated)
                if terminated or truncated:
                    break
            self._recent_events.clear()
            self._recent_events.append(f"{float(self._info.get('time_s', 0.0)):.1f}s AIRBORNE_READY")
        else:
            self._recent_events.append("0.0s AIRBORNE_READY")

    def set_goal(
        self,
        x_m: float,
        y_m: float,
        z_m: float | None = None,
        *,
        use_astar: bool | None = None,
    ) -> ReplaySnapshot:
        """Retarget Task A navigation online (clicks on the 2D arena map)."""
        if self.config.task is not Task.A:
            self._last_snapshot = self._build_snapshot()
            return self._last_snapshot
        if z_m is not None:
            self._target_z_m = float(np.clip(z_m, MIN_REPLAY_HEIGHT_M, MAX_REPLAY_HEIGHT_M))
        x_min, x_max, y_min, y_max = self.static_map.bounds_xy
        gx = float(np.clip(x_m, x_min + 0.25, x_max - 0.25))
        gy = float(np.clip(y_m, y_min + 0.25, y_max - 0.25))
        gz = float(self._target_z_m)
        goal = (gx, gy, gz)
        astar = self._use_astar if use_astar is None else bool(use_astar)

        state = self.env.last_state
        start_xy = (
            (float(state.position_world_m[0]), float(state.position_world_m[1]))
            if state is not None
            else (gx, gy)
        )
        if astar and state is not None:
            try:
                plan = self.static_map.plan_waypoints(start_xy, (gx, gy), gz)
            except ValueError:
                plan = [goal]
        else:
            plan = [goal]

        self._goal_world = goal
        self._waypoint_queue = list(plan) if plan else [goal]
        self._goal_arrived_hold = False
        self._prev_filtered_action = None
        obs, info = self.env.retarget_waypoint(self._waypoint_queue[0])
        self._obs = obs
        self._info = dict(info)
        if str(self._info.get("phase", "")) != "ABORT":
            self._terminated = False
            self._truncated = False
        self._recent_events.append(
            f"{float(self._info.get('time_s', 0.0)):.1f}s GOAL ({gx:.2f}, {gy:.2f}, {gz:.2f})"
        )
        self._sync_3d_target_marker()
        self._last_snapshot = self._build_snapshot()
        return self._last_snapshot

    def trigger_start(self) -> ReplaySnapshot:
        """Task B trigger: start launch -> strike -> return from READY.

        If a previous Task B episode already ended (COMPLETE / ABORT / terminated), automatically
        resets the episode back to the dock and immediately starts a fresh Task B run.
        """
        if self.config.task is not Task.B:
            self._last_snapshot = self._build_snapshot()
            return self._last_snapshot
        cur_phase = str(self._info.get("phase", ""))
        if (
            self._obs is None
            or self._terminated
            or self._truncated
            or cur_phase in ("COMPLETE", "ABORT")
        ):
            self.reset(seed=self._last_reset_seed)
            cur_phase = str(self._info.get("phase", ""))
        if cur_phase != "READY":
            self._last_snapshot = self._build_snapshot()
            return self._last_snapshot
        info = self.env.start_mission()
        self._info = dict(info)
        self._paused = False
        self._record_events(self._info.get("events", ()))
        self._recent_events.append(f"{float(self._info.get('time_s', 0.0)):.1f}s START_B")
        self._last_snapshot = self._build_snapshot()
        return self._last_snapshot

    def trigger_dart_launch(
        self,
        speed_mps: float | None = None,
        *,
        elevation_deg: float | None = None,
    ) -> ReplaySnapshot:
        """Task C trigger: manually fire high-arc dart from airborne SEARCH station.

        If a previous Task C episode already ended (COMPLETE / ABORT / terminated), automatically
        resets back to the airborne terminal-funnel ambush station before firing the new dart.
        """
        if self.config.task is not Task.C:
            self._last_snapshot = self._build_snapshot()
            return self._last_snapshot
        if speed_mps is not None:
            self._dart_speed_mps = float(speed_mps)
        elif elevation_deg is not None:
            # Angle-preset launch uses exact physical speed for that angle under Earth gravity.
            self._dart_speed_mps = None
        if elevation_deg is not None:
            self._dart_elevation_deg = float(elevation_deg)
        cur_phase = str(self._info.get("phase", ""))
        if (
            self._obs is None
            or self._terminated
            or self._truncated
            or cur_phase in ("COMPLETE", "ABORT")
        ):
            self.reset(seed=self._last_reset_seed)
        launched = self.env.trigger_dart_launch(
            self._dart_speed_mps, elevation_deg=self._dart_elevation_deg
        )
        self._paused = False
        elev_str = f"{self._dart_elevation_deg:.0f}°" if self._dart_elevation_deg is not None else "auto"
        spd_str = f"{self._dart_speed_mps:.1f}m/s" if self._dart_speed_mps is not None else "phys"
        tag = f"DART_LAUNCH ({elev_str}, {spd_str})" if launched else "DART_ALREADY_LAUNCHED"
        self._recent_events.append(f"{float(self._info.get('time_s', 0.0)):.1f}s {tag}")
        self._last_snapshot = self._build_snapshot()
        return self._last_snapshot

    def _advance_astar_subwaypoint(self, state: StateEstimate) -> None:
        if self.config.task is not Task.A or len(self._waypoint_queue) <= 1:
            return
        pos_xy = (float(state.position_world_m[0]), float(state.position_world_m[1]))
        advanced = False
        while len(self._waypoint_queue) > 1:
            cur = self._waypoint_queue[0]
            nxt = self._waypoint_queue[1]
            dist_xy = math.hypot(cur[0] - pos_xy[0], cur[1] - pos_xy[1])
            clear_to_next = self.static_map.is_segment_clear(
                pos_xy, (float(nxt[0]), float(nxt[1])), inflated=True
            )
            if dist_xy <= self.replay_cfg.waypoint_advance_radius_m or clear_to_next:
                self._waypoint_queue.pop(0)
                advanced = True
            else:
                break
        if advanced:
            obs, info = self.env.retarget_waypoint(self._waypoint_queue[0])
            self._obs = obs
            self._info = dict(info)
            self._sync_3d_target_marker()

    def _apply_height_schedule(self, state: StateEstimate, info: dict[str, Any]) -> None:
        if self.flight_env is None:
            return
        phase = str(info.get("phase", ""))
        if self.config.task is Task.B and phase == "READY":
            self.flight_env.set_target_height(self._start_z_m)
            return
        if self.config.task is Task.B and phase == "LAND":
            # DownwardLandingServo inside MissionEnv manages the overhead align & vertical descent height.
            return
        if self.config.task is Task.C and phase in ("TRACK", "INTERCEPT", "STRIKE", "LAND"):
            # DartInterceptGuidance & DownwardLandingServo inside MissionEnv manage vertical motion.
            return
        waypoint = info.get("safe_waypoint_world")
        if waypoint is None:
            return
        if self.config.task is Task.A:
            dock_dist = math.hypot(
                state.position_world_m[0] - self._start_xy[0],
                state.position_world_m[1] - self._start_xy[1],
            )
            if phase == "TAKEOFF" or dock_dist < 1.5:
                self.flight_env.set_target_height(max(float(waypoint[2]), self._start_z_m + 0.30))
            else:
                self.flight_env.set_target_height(float(waypoint[2]))
            return
        if not self.replay_cfg.custom_height_schedule:
            return
        horizontal = math.hypot(
            float(waypoint[0]) - state.position_world_m[0],
            float(waypoint[1]) - state.position_world_m[1],
        )
        if self.config.task is Task.B:
            # Follow BController's calibrated safe_waypoint_world[2] across all phases
            # (STRIKE 1.25m, RECOVER 1.05m wall-detach, RETURN 2.04m dock clearance).
            height = float(waypoint[2])
        elif self.config.task is Task.C and phase == "RETURN":
            height = max(float(waypoint[2]), 1.85 if horizontal > 1.0 else float(waypoint[2]))
        else:
            height = float(waypoint[2])
        self.flight_env.set_target_height(height)

    def _apply_task_a_kinematic_envelope(
        self, act: np.ndarray, obs: np.ndarray, info: dict[str, Any]
    ) -> np.ndarray:
        """Lightweight non-intrusive guard: near-goal anti-wobble + <0.58m SafetyGate yaw escape.

        Leaves normal flight and obstacle-avoidance steering 100% to the neural-network PPO policy.
        """
        out = np.clip(act, -1.0, 1.0).astype(np.float32, copy=True)
        out[0] = max(0.0, float(out[0]))
        tx = float(obs[V1_TARGET][0]) * TARGET_SCALES[0]
        ty = float(obs[V1_TARGET][1]) * TARGET_SCALES[1]
        dist_xy = math.hypot(tx, ty)
        hdg_err = math.atan2(ty, tx) if dist_xy > 1e-4 else 0.0
        abs_hdg_err = abs(hdg_err)

        sec_dist = np.asarray(obs[V1_SECTOR_DISTANCES], dtype=np.float64) * SECTOR_DISTANCE_SCALE
        sec_val = np.asarray(obs[V1_SECTOR_VALID], dtype=bool)
        grid_d = np.where(sec_val, sec_dist, SECTOR_DISTANCE_SCALE).reshape(2, 12)
        grid_v = sec_val.reshape(2, 12)
        min_obs_m = float(np.min(grid_d[grid_v])) if np.any(grid_v) else float("inf")
        fwd_v = grid_v[:, 3:9]
        min_fwd_m = float(np.min(grid_d[:, 3:9][fwd_v])) if np.any(fwd_v) else float("inf")
        tof_valid = bool(info.get("front_tof_valid", False))
        tof_m = info.get("front_tof_distance_m")
        if tof_valid and tof_m is not None and math.isfinite(float(tof_m)) and float(tof_m) > 0.0:
            min_obs_m = min(min_obs_m, float(tof_m))
            min_fwd_m = min(min_fwd_m, float(tof_m))

        # 1) Last-resort anti-deadlock escape: ONLY when SafetyGate is actually blocking translation
        # (min_obs_m < 0.50 m) or an obstacle sits dead-ahead inside stop_margin (min_fwd_m < 0.62 m).
        # Never spin in place when min_obs_m >= 0.50 m and the forward exit cone is open!
        if min_obs_m < 0.50 or min_fwd_m < 0.62:
            right_v = grid_v[:, 0:4]
            left_v = grid_v[:, 8:12]
            right_min = float(np.min(grid_d[:, 0:4][right_v])) if np.any(right_v) else SECTOR_DISTANCE_SCALE
            left_min = float(np.min(grid_d[:, 8:12][left_v])) if np.any(left_v) else SECTOR_DISTANCE_SCALE
            right_clear = float(np.mean(grid_d[:, 0:5]))
            left_clear = float(np.mean(grid_d[:, 7:12]))
            out[0] = 0.0
            out[1] = 0.0
            if self._avoid_steer_sign == 0.0:
                self._avoid_steer_sign = 1.0 if (left_clear + left_min) >= (right_clear + right_min) else -1.0
            elif right_min < left_min - 0.15:
                self._avoid_steer_sign = 1.0
            elif left_min < right_min - 0.15:
                self._avoid_steer_sign = -1.0
            out[2] = float(self._avoid_steer_sign * 0.90)
        elif min_obs_m > 0.85:
            self._avoid_steer_sign = 0.0

        # 3) Near-goal anti-wobble & anti-spin: smooth final approach & prevent 180-deg spin on tiny overshoots.
        if min_obs_m >= 0.65 and dist_xy < 1.30:
            if dist_xy < 0.55:
                # Inside the final settling radius, suppress yaw spinning regardless of heading error
                # (a 5-15 cm overshoot flips hdg_err to ~180 deg because NAV_TRAIN has no reverse gear).
                yaw_cap = max(0.0, (dist_xy - 0.32) / 0.23) * 0.22
                out[2] = float(np.clip(out[2], -yaw_cap, yaw_cap))
                if dist_xy <= 0.35:
                    out[0] = 0.0
            elif abs_hdg_err < math.radians(30.0):
                gentle_yaw = float(np.clip(hdg_err * 0.7, -0.22, 0.22)) if dist_xy > 0.45 else 0.0
                blend = max(0.0, min(1.0, (1.30 - dist_xy) / 0.80))
                out[2] = float((1.0 - blend) * out[2] + blend * gentle_yaw)
            if dist_xy < 0.90:
                lat_scale = max(0.12, dist_xy / 0.90)
                out[1] = float(np.clip(out[1] * lat_scale, -0.35, 0.35))
            if self._prev_filtered_action is not None:
                alpha = 0.45
                out[1] = float(alpha * out[1] + (1.0 - alpha) * self._prev_filtered_action[1])
                out[2] = float(alpha * out[2] + (1.0 - alpha) * self._prev_filtered_action[2])

        self._prev_filtered_action = out.copy()
        return out

    def _guide_obs_with_local_grid(
        self, obs: np.ndarray, state: StateEstimate, info: dict[str, Any]
    ) -> np.ndarray:
        """Update 3-layer rolling local grid from raw depth and redirect target around remembered walls."""
        pos = state.position_world_m
        yaw = yaw_from_quat_xyzw(state.orientation_world_xyzw)
        self._local_grid.update(
            odom_pos_xy=(float(pos[0]), float(pos[1])),
            odom_yaw_rad=yaw,
            hit_points_bh=info.get("depth_points_bh"),
            clear_ray_dirs_bh=info.get("depth_clear_dirs_bh"),
            dt_s=0.05,
        )
        goal = self._waypoint_queue[0] if self._waypoint_queue else self._goal_world
        if goal is None:
            self._local_subgoal_xy = None
            return obs
        sub_xy, guided = self._local_grid.plan_local_waypoint(
            odom_pos_xy=(float(pos[0]), float(pos[1])),
            goal_xy=(float(goal[0]), float(goal[1])),
        )
        if not guided:
            self._local_subgoal_xy = None
            return obs
        self._local_subgoal_xy = sub_xy
        out_obs = obs.copy()
        delta = (sub_xy[0] - float(pos[0]), sub_xy[1] - float(pos[1]), float(goal[2]) - float(pos[2]))
        t_bh = world_to_bh(delta, yaw)
        h_dist = math.hypot(t_bh[0], t_bh[1])
        out_obs[V1_TARGET] = np.array(
            [
                float(np.clip(t_bh[0] / TARGET_SCALES[0], -1.0, 1.0)),
                float(np.clip(t_bh[1] / TARGET_SCALES[1], -1.0, 1.0)),
                float(np.clip(t_bh[2] / TARGET_SCALES[2], -1.0, 1.0)),
                float(np.clip(h_dist / TARGET_DISTANCE_SCALE, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )
        return out_obs

    def _select_action(self, obs: np.ndarray, state: StateEstimate, info: dict[str, Any]) -> np.ndarray:
        phase = str(info.get("phase", ""))
        if self.config.task is Task.B and phase == "READY":
            return np.zeros(3, dtype=np.float32)
        if self.policy_fn is not None:
            policy_obs = obs
            if self.config.task is Task.A and phase == "NAVIGATE":
                # Latch dead-still hover hold once arrived at the final goal (cleared on set_goal/reset),
                # eliminating post-arrival in-place yaw spinning in continuous interactive replay.
                if self._goal_world is not None and len(self._waypoint_queue) <= 1:
                    dist_goal_xy = math.hypot(
                        float(state.position_world_m[0]) - float(self._goal_world[0]),
                        float(state.position_world_m[1]) - float(self._goal_world[1]),
                    )
                    speed_xy = math.hypot(
                        float(state.velocity_world_mps[0]),
                        float(state.velocity_world_mps[1]),
                    )
                    arrived_ev = any(
                        getattr(ev, "event", None) is EventType.TASK_COMPLETE
                        for ev in (info.get("events") or ())
                    )
                    if arrived_ev or (dist_goal_xy <= 0.38 and speed_xy <= 0.65):
                        self._goal_arrived_hold = True
                    elif self._goal_arrived_hold and dist_goal_xy > 0.70:
                        self._goal_arrived_hold = False
                if (not self._use_astar) and self.replay_cfg.use_local_grid:
                    policy_obs = self._guide_obs_with_local_grid(obs, state, info)
                if self._goal_arrived_hold:
                    self._prev_filtered_action = np.zeros(3, dtype=np.float32)
                    return np.zeros(3, dtype=np.float32)
            act = np.asarray(self.policy_fn(policy_obs, state, info), dtype=np.float32).reshape(3)
            act = np.clip(act, -1.0, 1.0)
            if self.config.task is Task.A and phase == "NAVIGATE" and self.replay_cfg.use_kinematic_envelope:
                act = self._apply_task_a_kinematic_envelope(act, policy_obs, info)
            return act
        if self.config.task is Task.A:
            return default_reactive_nav_action(obs)
        return np.zeros(3, dtype=np.float32)

    def step(self) -> ReplaySnapshot:
        """Advance replay by one 20 Hz control step (unless paused or ended)."""
        if self._obs is None:
            return self.reset()
        if self._paused or (self._terminated or self._truncated):
            self._last_snapshot = self._build_snapshot()
            return self._last_snapshot

        state = self.env.last_state
        if state is None:
            self._last_snapshot = self._build_snapshot()
            return self._last_snapshot

        self._apply_height_schedule(state, self._info)
        action = self._select_action(self._obs, state, self._info)
        obs, _, terminated, truncated, info = self.env.step(action)
        self._obs = obs
        self._info = dict(info)
        self._terminated = bool(terminated)
        self._truncated = bool(truncated)

        next_state = self.env.last_state
        if next_state is not None:
            speed_3d = math.sqrt(sum(float(v) * float(v) for v in next_state.velocity_world_mps))
            self._peak_speed_mps = max(self._peak_speed_mps, speed_3d)
            self._advance_astar_subwaypoint(next_state)

        dart_report = self._info.get("dart_report")
        if dart_report is not None and getattr(dart_report, "valid", False):
            dp = dart_report.position_world
            self._dart_trail.append((float(dp[0]), float(dp[1])))

        self._record_events(self._info.get("events", ()))
        self._last_snapshot = self._build_snapshot()
        return self._last_snapshot

    def _record_events(self, events: Sequence[Any]) -> None:
        for ev in events or ():
            etype = getattr(ev, "event", None)
            ts = float(getattr(ev, "t_s", self._info.get("time_s", 0.0)))
            name = etype.value if isinstance(etype, EventType) else str(etype)
            if etype is EventType.STRIKE_VALID and isinstance(getattr(ev, "payload", None), dict):
                vnorm = ev.payload.get("impact_speed_mps")
                if vnorm is not None:
                    name = f"{name} ({float(vnorm):.2f} m/s)"
            self._recent_events.append(f"{ts:.1f}s {name}")

    def _sync_3d_target_marker(self) -> None:
        """Render or move a 3D target beacon prim in the USD stage when running in Isaac."""
        if self.flight_env is None or not hasattr(self.flight_env, "sim"):
            return
        goal = self._goal_world
        if goal is None:
            return
        try:
            from pxr import Gf, Sdf, UsdGeom

            stage = self.flight_env.sim.stage
            if stage is None:
                return
            root_path = Sdf.Path("/World/ReplayMarkers")
            if not stage.GetPrimAtPath(root_path):
                UsdGeom.Xform.Define(stage, root_path)
            marker_path = Sdf.Path("/World/ReplayMarkers/TargetGoal")
            prim = stage.GetPrimAtPath(marker_path)
            if not prim:
                # Render as a flat ground pad at z=0.04m so the drone's mid-air depth camera
                # ([-0.5m, +0.5m] height band) and front ToF never mistake the visual beacon for an obstacle.
                pad = UsdGeom.Cylinder.Define(stage, marker_path)
                pad.GetRadiusAttr().Set(0.28)
                pad.GetHeightAttr().Set(0.04)
                pad.GetAxisAttr().Set("Z")
                pad.GetDisplayColorAttr().Set([Gf.Vec3f(1.0, 0.25, 0.85)])
                prim = pad.GetPrim()
                self._marker_prim_created = True
            xform = UsdGeom.XformCommonAPI(prim)
            xform.SetTranslate(Gf.Vec3d(float(goal[0]), float(goal[1]), 0.04))
        except Exception:
            return

    def _build_snapshot(self) -> ReplaySnapshot:
        state = self.env.last_state
        pos = tuple(float(v) for v in state.position_world_m) if state is not None else (0.0, 0.0, 0.0)
        vel = tuple(float(v) for v in state.velocity_world_mps) if state is not None else (0.0, 0.0, 0.0)
        yaw = yaw_from_quat_xyzw(state.orientation_world_xyzw) if state is not None else 0.0
        speed_xy = math.hypot(vel[0], vel[1])
        speed_3d = math.sqrt(vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2)
        speed_fwd = vel[0] * math.cos(yaw) + vel[1] * math.sin(yaw)

        plate_report = self._info.get("plate_report")
        plate_valid = bool(getattr(plate_report, "valid", False))
        plate_distance: float | None = None
        v_normal: float | None = None
        incidence_deg: float | None = None

        plate_pos = None
        plate_norm = None
        if plate_valid:
            plate_pos = plate_report.position_world
            plate_norm = plate_report.normal_world
        elif self.config.plate is not None:
            plate_pos = self.config.plate.pose.position_m
            plate_norm = self.config.plate.pose.normal

        if plate_pos is not None:
            plate_distance = math.dist(pos, tuple(float(v) for v in plate_pos))
        if plate_norm is not None:
            n = np.asarray(plate_norm, dtype=float)
            n_norm = float(np.linalg.norm(n))
            if n_norm > 1e-6:
                n = n / n_norm
                v_vec = np.asarray(vel, dtype=float)
                v_normal = -float(np.dot(v_vec, n))
                if speed_3d > 0.1:
                    cos_inc = float(np.clip(-np.dot(v_vec, n) / speed_3d, -1.0, 1.0))
                    incidence_deg = math.degrees(math.acos(cos_inc))

        sector_dists = tuple(float(v) for v in (self._info.get("sector_distance_m") or ()))
        sector_valid = tuple(bool(v) for v in (self._info.get("sector_valid") or ()))
        valid_vals = [d for d, ok in zip(sector_dists, sector_valid) if ok]
        min_sector = min(valid_vals) if valid_vals else None
        raw_tof = self._info.get("front_tof_distance_m")
        front_tof_m = float(raw_tof) if raw_tof is not None else 0.0

        dart_report = self._info.get("dart_report")
        dart_launched = bool(self._info.get("dart_launched", False))
        dart_active = bool(self._info.get("dart_active", False))
        raw_frame = getattr(self.env, "_frame", None)
        frame_dart_pos = (
            getattr(raw_frame, "dart_position_world", None)
            if raw_frame is not None and (dart_launched or dart_active)
            else None
        )
        if frame_dart_pos is not None:
            dart_pos = tuple(float(v) for v in frame_dart_pos)
        elif dart_report is not None and getattr(dart_report, "valid", False):
            dart_pos = tuple(float(v) for v in dart_report.position_world)
        else:
            dart_pos = None
        dart_plate_dist = self._info.get("dart_plate_distance_m")
        if dart_plate_dist is not None:
            dart_plate_dist = float(dart_plate_dist)
        dart_ttc = None
        if dart_report is not None and dart_plate_dist is not None and dart_active:
            dv = dart_report.velocity_world
            d_spd = math.sqrt(sum(float(c) ** 2 for c in dv))
            if d_spd > 0.2:
                dart_ttc = dart_plate_dist / d_spd

        metrics = self._info.get("metrics") or {}
        return_error = metrics.get("return_error_m")
        if return_error is not None:
            return_error = float(return_error)
        side_ratio = metrics.get("side_ratio")
        if side_ratio is not None:
            side_ratio = float(side_ratio)

        phase = str(self._info.get("phase", ""))
        waiting = (
            (self.config.task is Task.B and phase == "READY")
            or (self.config.task is Task.C and phase == "SEARCH" and not dart_launched)
        )
        if self._paused:
            banner = "PAUSED (Press Space to resume)"
        elif self.config.task is Task.A:
            banner = "Click 2D map to fly & retarget continuously"
        elif self.config.task is Task.B and phase == "READY":
            banner = "READY at dock - Press [G] / Start to launch strike"
        elif self.config.task is Task.C and not dart_launched:
            banner = "AIRBORNE at SEARCH - Press [F] / Fire to launch dart"
        elif self._terminated or self._truncated:
            reason = self._info.get("termination_reason") or "DONE"
            banner = f"ENDED ({reason}) - Press [R] to Reset"
        else:
            banner = f"ACTIVE: {phase}"

        return ReplaySnapshot(
            task=self.config.task.value,
            team=str(self._info.get("team", self.replay_cfg.team)),
            phase=phase,
            mode=str(self._info.get("mode", "")),
            time_s=float(self._info.get("time_s", 0.0)),
            paused=self._paused,
            waiting_for_trigger=waiting,
            terminated=self._terminated,
            truncated=self._truncated,
            position_m=pos,
            yaw_rad=yaw,
            velocity_world_mps=vel,
            speed_3d_mps=speed_3d,
            speed_xy_mps=speed_xy,
            speed_fwd_mps=speed_fwd,
            v_normal_to_plate_mps=v_normal,
            incidence_deg=incidence_deg,
            peak_speed_mps=self._peak_speed_mps,
            return_error_m=return_error,
            active_waypoint_world=self._info.get("safe_waypoint_world"),
            goal_world=self._goal_world,
            sub_waypoints=tuple(self._waypoint_queue),
            front_tof_m=front_tof_m,
            front_tof_valid=bool(self._info.get("front_tof_valid", False)),
            min_sector_m=min_sector,
            sector_distances=sector_dists,
            sector_valid=sector_valid,
            protection_reason=(
                str(self._info["protection_reason"])
                if self._info.get("protection_reason") is not None
                else None
            ),
            plate_valid=plate_valid,
            plate_distance_m=plate_distance,
            dart_launched=dart_launched,
            dart_active=dart_active,
            dart_position_world=dart_pos,
            dart_plate_distance_m=dart_plate_dist,
            dart_ttc_s=dart_ttc,
            side_ratio=side_ratio,
            recent_events=tuple(self._recent_events),
            status_banner=banner,
        )

    def world_to_pixel(self, x_m: float, y_m: float, width: int, height: int) -> tuple[int, int]:
        x_min, x_max, y_min, y_max = self.static_map.bounds_xy
        px = int(round((float(x_m) - x_min) / max(x_max - x_min, 1e-6) * (width - 1)))
        py = int(round((y_max - float(y_m)) / max(y_max - y_min, 1e-6) * (height - 1)))
        return max(0, min(width - 1, px)), max(0, min(height - 1, py))

    def pixel_to_world(self, px: float, py: float, width: int, height: int) -> tuple[float, float]:
        x_min, x_max, y_min, y_max = self.static_map.bounds_xy
        u = float(np.clip(px / max(width - 1, 1), 0.0, 1.0))
        v = float(np.clip(py / max(height - 1, 1), 0.0, 1.0))
        x_m = x_min + u * (x_max - x_min)
        y_m = y_max - v * (y_max - y_min)
        return float(x_m), float(y_m)

    def render_2d_map_rgba(self, width: int = 420, height: int = 240) -> np.ndarray:
        """Render the 2D static map + drone/sensor/waypoint overlay as RGBA uint8."""
        snap = self._last_snapshot or self._build_snapshot()
        buf = np.zeros((height, width, 4), dtype=np.uint8)
        buf[:, :] = (24, 29, 38, 255)

        # Map StaticArenaMap occupancy (ix -> X across columns, iy -> Y flipped vertically).
        raw = self.static_map.raw_grid
        inflated = self.static_map.inflated_grid
        xs = np.linspace(0, raw.shape[0] - 1, width).astype(int)
        ys = np.linspace(raw.shape[1] - 1, 0, height).astype(int)
        raw_img = raw[xs[:, None], ys[None, :]].T
        inf_img = inflated[xs[:, None], ys[None, :]].T
        buf[inf_img & ~raw_img] = (48, 56, 74, 255)
        buf[raw_img] = (118, 128, 148, 255)

        # Draw subtle 2 m arena grid lines.
        x_min, x_max, y_min, y_max = self.static_map.bounds_xy
        for gx in range(int(math.ceil(x_min)), int(math.floor(x_max)) + 1, 2):
            px, _ = self.world_to_pixel(gx, 0.0, width, height)
            buf[:, px] = np.maximum(buf[:, px], np.array([34, 41, 53, 255], dtype=np.uint8))
        for gy in range(int(math.ceil(y_min)), int(math.floor(y_max)) + 1, 2):
            _, py = self.world_to_pixel(0.0, gy, width, height)
            buf[py, :] = np.maximum(buf[py, :], np.array([34, 41, 53, 255], dtype=np.uint8))

        # Draw planned A* sub-waypoint polyline.
        dx_m, dy_m, _ = snap.position_m
        d_px, d_py = self.world_to_pixel(dx_m, dy_m, width, height)
        if snap.sub_waypoints:
            prev = (d_px, d_py)
            for wp in snap.sub_waypoints:
                wpx, wpy = self.world_to_pixel(wp[0], wp[1], width, height)
                _draw_line(buf, prev[0], prev[1], wpx, wpy, (64, 210, 255, 255), thickness=2)
                _draw_filled_circle(buf, wpx, wpy, 3, (120, 235, 255, 255))
                prev = (wpx, wpy)

        if snap.goal_world is not None:
            gpx, gpy = self.world_to_pixel(snap.goal_world[0], snap.goal_world[1], width, height)
            _draw_filled_circle(buf, gpx, gpy, 5, (255, 70, 210, 255))

        # Draw target plate and dart launch line / trail for Tasks B and C.
        if self.config.plate is not None:
            pp = self.config.plate.pose.position_m
            ppx, ppy = self.world_to_pixel(pp[0], pp[1], width, height)
            _draw_filled_circle(buf, ppx, ppy, 5, (255, 195, 45, 255))
        if self.config.launch is not None and self.config.plate is not None:
            lp = self.config.launch.position_m
            pp = self.config.plate.pose.position_m
            lpx, lpy = self.world_to_pixel(lp[0], lp[1], width, height)
            ppx, ppy = self.world_to_pixel(pp[0], pp[1], width, height)
            _draw_line(buf, lpx, lpy, ppx, ppy, (180, 120, 45, 255), thickness=1)

        if len(self._dart_trail) >= 2:
            pts = [self.world_to_pixel(x, y, width, height) for x, y in self._dart_trail]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                _draw_line(buf, p0[0], p0[1], p1[0], p1[1], (255, 110, 70, 255), thickness=2)
        if snap.dart_position_world is not None:
            ddx, ddy = self.world_to_pixel(
                snap.dart_position_world[0], snap.dart_position_world[1], width, height
            )
            _draw_filled_circle(buf, ddx, ddy, 4, (255, 65, 55, 255))

        # Draw valid 24-sector depth hits within local 5m around the drone.
        fov_half_rad = math.radians(30.0)
        n_sec = len(snap.sector_distances)
        if n_sec > 0:
            for idx, (dist_m, valid) in enumerate(zip(snap.sector_distances, snap.sector_valid)):
                if not valid or dist_m <= 0.05:
                    continue
                frac = (idx + 0.5) / n_sec
                rel_angle = -fov_half_rad + (1.0 - frac) * (2.0 * fov_half_rad)
                ray_angle = snap.yaw_rad + rel_angle
                hit_x = dx_m + dist_m * math.cos(ray_angle)
                hit_y = dy_m + dist_m * math.sin(ray_angle)
                hpx, hpy = self.world_to_pixel(hit_x, hit_y, width, height)
                dot_color = (255, 80, 80, 255) if dist_m < 1.1 else (75, 240, 145, 255)
                _draw_filled_circle(buf, hpx, hpy, 2, dot_color)

        # Draw drone heading ray & body dot on top.
        hx = dx_m + 0.85 * math.cos(snap.yaw_rad)
        hy = dy_m + 0.85 * math.sin(snap.yaw_rad)
        hpx, hpy = self.world_to_pixel(hx, hy, width, height)
        _draw_line(buf, d_px, d_py, hpx, hpy, (255, 255, 255, 255), thickness=2)
        _draw_filled_circle(buf, d_px, d_py, 5, (80, 185, 255, 255))
        return buf


def evaluate_task_b_demo_outcome(
    snap: ReplaySnapshot,
    *,
    steps_run: int,
    max_steps: int,
    saw_landed_event: bool,
    termination_reason: str | None = None,
) -> tuple[bool, str]:
    """Strict acceptance verdict for Task B scripted replay demo.

    Passes ONLY when ``snap.phase == "COMPLETE"`` AND a verified ``LANDED`` event
    occurred during the episode. Aborts, timeouts, step-budget exhaustion, or
    completion without a verified landing event all fail with an explicit reason.
    """
    term = termination_reason or "none"
    if snap.phase == "COMPLETE" and saw_landed_event:
        return True, "COMPLETE_LANDED"
    if snap.phase == "ABORT":
        return (
            False,
            f"aborted phase=ABORT term={term} peak_speed={snap.peak_speed_mps:.2f} "
            f"events={snap.recent_events}",
        )
    if snap.truncated or term in ("TIME_LIMIT", "DEADLINE_EXCEEDED"):
        return (
            False,
            f"timed_out phase={snap.phase} term={term} peak_speed={snap.peak_speed_mps:.2f} "
            f"events={snap.recent_events}",
        )
    if snap.phase != "COMPLETE":
        return (
            False,
            f"exhausted_steps steps={steps_run}/{max_steps} phase={snap.phase} term={term} "
            f"peak_speed={snap.peak_speed_mps:.2f} events={snap.recent_events}",
        )
    return (
        False,
        f"missing_verified_landed_event phase={snap.phase} term={term} events={snap.recent_events}",
    )
