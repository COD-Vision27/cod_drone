"""Read state and depth from a fixed-heading Isaac velocity environment."""

from __future__ import annotations

from dataclasses import replace
from math import dist, hypot, isfinite, remainder, tau
from typing import TYPE_CHECKING

import numpy as np

from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.core.frames import (
    quat_xyzw_to_matrix,
    world_to_body,
    yaw_from_quat_xyzw,
)
from airplan_sim.depth_sectors import AZIMUTH_BINS, HEIGHT_BANDS
from airplan_sim.envs.backend import BackendFrame
from airplan_sim.envs.scenario import ScenarioLayout
from airplan_sim.envs.strike_detection import detect_strike_contact
from airplan_sim.perception.local_grid import depth_image_to_points_bh

if TYPE_CHECKING:
    from airplan_sim.velocity_env import FlightState, VelocityEnv

SPAWN_TOLERANCE = 0.001  # The YAML rounds the authored spawn to millimeters.
SECTOR_COUNT = AZIMUTH_BINS * HEIGHT_BANDS
UNKNOWN_DEPTH_AGE_S = 0.25  # Saturated age in the observation contract.


class IsaacBackend:
    """Wrap a loaded VelocityEnv and leave the Isaac app lifetime with its caller."""

    def __init__(
        self,
        env: VelocityEnv,
        *,
        max_depth_age_s: float = 0.12,
        strike_rect_m: tuple[float, float] | None = None,
        v_min_mps: float = 2.0,
        incidence_max_deg: float = 15.0,
        max_plane_distance_m: float = 0.08,
        strike_forward_offset_m: float = 0.0,
        min_contact_force_n: float = 0.0,
        allow_dynamic_spawn: bool = False,
    ) -> None:
        if not isfinite(max_depth_age_s) or max_depth_age_s < 0.0:
            raise ValueError("Depth age limit must be finite and nonnegative.")
        if not isfinite(strike_forward_offset_m) or strike_forward_offset_m < 0.0:
            raise ValueError("Strike forward offset must be finite and nonnegative.")
        if not isfinite(min_contact_force_n) or min_contact_force_n < 0.0:
            raise ValueError("Minimum contact force must be finite and nonnegative.")
        if not isfinite(v_min_mps) or v_min_mps < 0.0:
            raise ValueError("Strike speed minimum must be finite and nonnegative.")
        if not isfinite(incidence_max_deg) or incidence_max_deg < 0.0:
            raise ValueError("Strike incidence maximum must be finite and nonnegative.")
        if not isfinite(max_plane_distance_m) or max_plane_distance_m <= 0.0:
            raise ValueError("Strike plane distance must be finite and positive.")
        if strike_rect_m is not None:
            if len(strike_rect_m) != 2:
                raise ValueError("strike_rect_m must contain width and height.")
            width, height = float(strike_rect_m[0]), float(strike_rect_m[1])
            if not all(isfinite(value) and value > 0.0 for value in (width, height)):
                raise ValueError("strike_rect_m must be positive and finite.")
            strike_rect_m = (width, height)
        self._env: VelocityEnv | None = env
        self._max_depth_age_s = max_depth_age_s
        self._strike_rect_m = strike_rect_m
        self._v_min_mps = float(v_min_mps)
        self._incidence_max_deg = float(incidence_max_deg)
        self._max_plane_distance_m = float(max_plane_distance_m)
        self._strike_forward_offset_m = float(strike_forward_offset_m)
        self._min_contact_force_n = float(min_contact_force_n)
        self._allow_dynamic_spawn = bool(allow_dynamic_spawn)
        self._reset_counter = 0
        self._frame_id = 0
        self._ready = False
        self._last_depth_id = -1
        self._last_depth_time_s: float | None = None
        self._target_plate = None
        self._strike_reported = False
        self._last_velocity_world = (0.0, 0.0, 0.0)

    def reset(self, layout: ScenarioLayout) -> BackendFrame:
        """Reset the authored spawn and acquire depth with one zero-velocity step."""
        env = self._env
        if env is None:
            raise RuntimeError("The Isaac backend is closed.")
        self._ready = False
        if self._allow_dynamic_spawn and hasattr(env, "set_spawn_pose"):
            env.set_spawn_pose(
                layout.drone_start_position_world,
                layout.drone_start_yaw_rad,
            )
        start = env.reset()
        yaw_error = yaw_from_quat_xyzw(start.orientation_w_xyzw) - layout.drone_start_yaw_rad
        if (
            dist(start.position_w_m, layout.drone_start_position_world) > SPAWN_TOLERANCE
            or abs(remainder(yaw_error, tau)) > SPAWN_TOLERANCE
        ):
            raise ValueError("The layout spawn differs from the authored Isaac scene spawn.")

        self._last_depth_id = -1
        self._last_depth_time_s = None
        self._frame_id = 0
        self._reset_counter += 1
        self._target_plate = layout.target_plate()
        self._strike_reported = False
        self._last_velocity_world = (0.0, 0.0, 0.0)
        frame = self._pack(env.step(0.0, 0.0, allow_missing_depth=True))
        self._ready = True
        return frame

    def step(
        self, v_fwd_mps: float, v_lat_mps: float, yaw_rate_rad_s: float,
    ) -> BackendFrame:
        """Advance one horizontal control period at the scene's fixed heading."""
        if self._env is None or not self._ready:
            raise RuntimeError("Reset an open Isaac backend before stepping.")
        flight = self._env.step(
            v_fwd_mps,
            v_lat_mps,
            yaw_rate_rad_s,
            allow_missing_depth=True,
        )
        self._frame_id += 1
        return self._pack(flight)

    def set_target_height(self, height_w_m: float) -> None:
        """Forward target world height [m] to the flight controller when active."""
        if self._env is not None and hasattr(self._env, "set_target_height"):
            self._env.set_target_height(height_w_m)

    def set_target_vertical_velocity(self, vz_w_mps: float | None) -> None:
        """Forward optional world-Z velocity [m/s] (3D dive) to the flight controller."""
        if self._env is not None and hasattr(self._env, "set_target_vertical_velocity"):
            self._env.set_target_vertical_velocity(vz_w_mps)

    def set_horizontal_accel_limit(self, accel_mps2: float | None) -> None:
        """Forward optional mode-specific horizontal acceleration cap [m/s^2] to the flight controller."""
        if self._env is not None and hasattr(self._env, "set_horizontal_accel_limit"):
            self._env.set_horizontal_accel_limit(accel_mps2)

    def close(self) -> None:
        """Release the backend's reference to the caller-owned simulator."""
        self._env = None
        self._ready = False

    def _pack(self, flight: FlightState) -> BackendFrame:
        state = StateEstimate(
            position_world_m=flight.position_w_m,
            velocity_world_mps=flight.velocity_w_mps,
            orientation_world_xyzw=flight.orientation_w_xyzw,
            angular_velocity_body_rad_s=tuple(world_to_body(
                flight.angular_velocity_world_rad_s, flight.orientation_w_xyzw,
            )),
            height_world_z_m=flight.position_w_m[2],
            height_agl_down_tof_m=None,
            height_valid=False,
            position_precision_m=None,
            velocity_precision_mps=None,
            source=StateSource.SIM_IDEAL,
            capture_time_s=flight.time_s,
            arrival_time_s=flight.time_s,
            use_time_s=flight.time_s,
            frame_id=self._frame_id,
            reset_counter=self._reset_counter,
            validity=True,
            quality={"backend": "isaac"},
        )
        depth = flight.depth_frame
        fresh_sample = (
            depth is not None
            and depth.frame_id > self._last_depth_id
            and 0.0 <= depth.capture_time_s <= state.use_time_s
            and (
                self._last_depth_time_s is None
                or depth.capture_time_s > self._last_depth_time_s
            )
        )
        if fresh_sample:
            self._last_depth_id = depth.frame_id
            self._last_depth_time_s = depth.capture_time_s

        age_s = UNKNOWN_DEPTH_AGE_S
        if self._last_depth_time_s is not None:
            age_s = state.use_time_s - self._last_depth_time_s
        depth_valid = fresh_sample and age_s <= self._max_depth_age_s
        distances = (0.0,) * SECTOR_COUNT
        valid = (False,) * SECTOR_COUNT
        depth_points_bh = None
        depth_clear_dirs_bh = None
        if depth_valid and depth is not None:
            distances = tuple(float(value) for value in depth.sectors.distance_m.reshape(-1))
            valid = tuple(bool(value) for value in depth.sectors.valid.reshape(-1))
            raw_depth = getattr(depth, "depth_m", None)
            opt_rot = getattr(depth, "optical_to_world_rotation", None)
            cam_pos = getattr(depth, "camera_position_w_m", None)
            intr = getattr(depth, "intrinsics", None)
            if raw_depth is not None and opt_rot is not None and cam_pos is not None and intr is not None:
                yaw = yaw_from_quat_xyzw(state.orientation_world_xyzw)
                cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
                w_to_bh = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                cam_to_bh_rot = w_to_bh @ np.asarray(opt_rot, dtype=np.float64)
                cam_to_bh_trans = w_to_bh @ (
                    np.asarray(cam_pos, dtype=np.float64)
                    - np.asarray(state.position_world_m, dtype=np.float64)
                )
                depth_points_bh, depth_clear_dirs_bh = depth_image_to_points_bh(
                    raw_depth,
                    fx=intr.fx,
                    fy=intr.fy,
                    cx=intr.cx,
                    cy=intr.cy,
                    cam_to_bh_rot=cam_to_bh_rot,
                    cam_to_bh_trans=cam_to_bh_trans,
                    stride=2,
                    max_range_m=3.0,
                )
        strike_contact = None
        contact_peak = getattr(flight, "contact_peak_n", None)
        contact_force_ok = (
            self._min_contact_force_n <= 0.0
            or (contact_peak is not None and float(contact_peak) >= self._min_contact_force_n)
        )
        if (
            not self._strike_reported
            and contact_force_ok
            and self._strike_rect_m is not None
            and self._target_plate is not None
        ):
            velocity = flight.velocity_w_mps
            last_velocity = self._last_velocity_world
            if hypot(*velocity) < self._v_min_mps and hypot(*last_velocity) > hypot(*velocity):
                velocity = last_velocity
            strike_state = state
            if self._strike_forward_offset_m > 0.0:
                rotation = quat_xyzw_to_matrix(state.orientation_world_xyzw)
                tip = np.asarray(state.position_world_m) + rotation @ np.array(
                    [self._strike_forward_offset_m, 0.0, 0.0]
                )
                strike_state = replace(
                    state, position_world_m=tuple(float(v) for v in tip)
                )
            strike_contact = detect_strike_contact(
                strike_state,
                self._target_plate.center_world,
                self._target_plate.normal_world,
                self._strike_rect_m,
                v_min_mps=self._v_min_mps,
                incidence_max_deg=self._incidence_max_deg,
                max_plane_distance_m=self._max_plane_distance_m,
                velocity_world_mps=velocity,
            )
            if strike_contact is not None:
                self._strike_reported = True
        self._last_velocity_world = tuple(float(value) for value in flight.velocity_w_mps)
        range_sample = getattr(flight, "forward_range", None)
        front_distance = (
            getattr(range_sample, "distance_m", None) if range_sample is not None else None
        )
        front_valid = (
            bool(getattr(range_sample, "valid", False)) if range_sample is not None else False
        )
        return BackendFrame(
            state=state,
            sector_distance_m=distances,
            sector_valid=valid,
            closure_speed_mps=(0.0,) * AZIMUTH_BINS,
            closure_valid=(False,) * AZIMUTH_BINS,
            depth_valid=depth_valid,
            depth_age_s=age_s,
            strike_contact=strike_contact,
            front_tof_distance_m=front_distance,
            front_tof_valid=front_valid,
            contact_peak_n=getattr(flight, "contact_peak_n", None),
            depth_points_bh=depth_points_bh,
            depth_clear_dirs_bh=depth_clear_dirs_bh,
        )
