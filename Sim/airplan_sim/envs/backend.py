"""Backend protocol and a pure smoke backend for contract tests."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.core.frames import rotation_world_bh
from airplan_sim.envs.scenario import ScenarioLayout
from airplan_sim.mission.b_strike import StrikeContact
from airplan_sim.mission.c_intercept import DartContact


@dataclass(frozen=True, slots=True)
class BackendFrame:
    state: StateEstimate
    sector_distance_m: tuple[float, ...]
    sector_valid: tuple[bool, ...]
    closure_speed_mps: tuple[float, ...]
    closure_valid: tuple[bool, ...]
    depth_valid: bool
    depth_age_s: float
    strike_contact: StrikeContact | None = None
    front_tof_distance_m: float | None = None
    front_tof_valid: bool = False
    contact_peak_n: float | None = None
    dart_position_world: tuple[float, float, float] | None = None
    dart_velocity_world: tuple[float, float, float] | None = None
    dart_launched: bool = False
    dart_active: bool = False
    dart_contact: DartContact | None = None
    dart_plate_hit: bool = False
    dart_plate_distance_m: float | None = None
    dart_direction_change_rad: float = 0.0
    depth_points_bh: np.ndarray | None = None
    depth_clear_dirs_bh: np.ndarray | None = None


class Backend(Protocol):
    def reset(self, layout: ScenarioLayout) -> BackendFrame:
        ...

    def step(
        self, v_fwd_mps: float, v_lat_mps: float, yaw_rate_rad_s: float
    ) -> BackendFrame:
        ...

    def close(self) -> None:
        ...


class SmokeBackend:
    """Kinematic placeholder: no physics, contacts or dart.

    It exists to validate reset/step/observation contracts before the Isaac
    backend is wired. Height is taken from world z and sectors are invalid.
    """

    def __init__(self, dt_s: float = 0.05) -> None:
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError(f"dt_s must be positive, got {dt_s!r}")
        self.dt_s = float(dt_s)
        self._layout: ScenarioLayout | None = None
        self._position = np.zeros(3)
        self._velocity = np.zeros(3)
        self._yaw = 0.0
        self._time_s = 0.0
        self._frame_id = 0
        self._reset_counter = 0

    def reset(self, layout: ScenarioLayout) -> BackendFrame:
        self._layout = layout
        self._position = np.asarray(layout.drone_start_position_world, dtype=float)
        self._velocity = np.zeros(3)
        self._yaw = float(layout.drone_start_yaw_rad)
        self._time_s = 0.0
        self._frame_id = 0
        self._reset_counter += 1
        return self._frame()

    def step(
        self, v_fwd_mps: float, v_lat_mps: float, yaw_rate_rad_s: float
    ) -> BackendFrame:
        if self._layout is None:
            raise RuntimeError("reset() must be called before step()")
        self._yaw += float(yaw_rate_rad_s) * self.dt_s
        rotation = rotation_world_bh(self._yaw)
        velocity = rotation @ np.array([v_fwd_mps, v_lat_mps, 0.0], dtype=float)
        self._position = self._position + velocity * self.dt_s
        self._velocity = velocity
        self._time_s += self.dt_s
        self._frame_id += 1
        return self._frame()

    def close(self) -> None:
        self._layout = None

    def _frame(self) -> BackendFrame:
        half = 0.5 * self._yaw
        orientation = (0.0, 0.0, math.sin(half), math.cos(half))
        height = float(self._position[2])
        state = StateEstimate(
            position_world_m=tuple(float(v) for v in self._position),
            velocity_world_mps=tuple(float(v) for v in self._velocity),
            orientation_world_xyzw=orientation,
            angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
            height_world_z_m=height,
            height_agl_down_tof_m=height,
            height_valid=True,
            position_precision_m=0.1,
            velocity_precision_mps=0.05,
            source=StateSource.SIM_IDEAL,
            capture_time_s=self._time_s,
            arrival_time_s=self._time_s,
            use_time_s=self._time_s,
            frame_id=self._frame_id,
            reset_counter=self._reset_counter,
            validity=True,
            quality={"backend": "smoke"},
        )
        return BackendFrame(
            state=state,
            sector_distance_m=(0.0,) * 24,
            sector_valid=(False,) * 24,
            closure_speed_mps=(0.0,) * 12,
            closure_valid=(False,) * 12,
            depth_valid=False,
            depth_age_s=self.dt_s,
        )
