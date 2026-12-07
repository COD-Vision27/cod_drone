"""Downward visual landing marker observer, precision dock landing servo, and 3D slanted dive guidance.

Designed as a clean sim-to-real boundary:
- ``observe_dock_landing_marker`` produces the exact body-frame relative pose ``(dx, dy, dz, dyaw)``
  that an onboard downward camera + AprilTag/ArUco detector provides when hovering above the dock pad.
- ``DownwardLandingServo`` aligns XY (<= 4 cm) and heading to ``takeoff_yaw`` (<= 3.5 deg) at safe
  overhead clearance, then descends smoothly straight into the dock slot while maintaining alignment
  and enforcing marker observation freshness (freezing descent immediately on occlusion and requiring
  consecutive re-acquisition frames after sustained marker loss).
- ``compute_slanted_dive_vz`` tracks the 3D normal glide-slope onto a tilted armor plate while the RL
  policy controls horizontal velocity and yaw through the standard 3-dim action contract.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

DOWNWARD_CAMERA_HALF_FOV_RAD = math.radians(52.0)
DOWNWARD_CAMERA_MAX_RANGE_M = 2.60
LANDING_OVERHEAD_OFFSET_M = 0.34
LANDING_ALIGN_XY_M = 0.04
LANDING_ALIGN_YAW_RAD = math.radians(3.5)
LANDING_ALIGN_SPEED_MPS = 0.18
LANDING_DESCENT_SPEED_MPS = 0.38
LANDING_SEATED_XY_M = 0.055
LANDING_SEATED_Z_TOL_M = 0.045
LANDING_SEATED_YAW_RAD = math.radians(5.0)
LANDING_SEATED_SPEED_MPS = 0.18
# Sustained physical dock contact / weight-bearing threshold (Micro150 weight = 1.47 N;
# hovering even 1 mm above the dock floor measures 0.000 N; gentle touchdown measures ~0.30 N).
LANDING_SEATED_MIN_CONTACT_N = 0.15
LANDING_TOUCHDOWN_TARGET_OFFSET_M = -0.35
# Marker observation freshness guard:
# - Frame 1 of marker loss immediately pauses descent & zeroes stale XY/yaw chase.
# - Sustained loss >= 0.15 s (3 frames at 20 Hz) resets descending=False and requires
#   LANDING_MARKER_REACQUIRE_HITS consecutive valid aligned frames before resuming descent.
LANDING_MARKER_MAX_LOST_S = 0.15
LANDING_MARKER_REACQUIRE_HITS = 3


def wrap_angle_rad(angle: float) -> float:
    """Wrap angle to ``[-pi, pi]``."""
    return float(math.atan2(math.sin(angle), math.cos(angle)))


@dataclass(frozen=True, slots=True)
class LandingMarkerReport:
    """Downward-camera visual fiducial detection of the dock takeoff marker."""

    visible: bool
    dx_body_m: float
    dy_body_m: float
    dz_above_m: float
    yaw_error_rad: float
    horiz_error_m: float


def observe_dock_landing_marker(
    position_world_m: Sequence[float],
    yaw_rad: float,
    marker_world_m: Sequence[float],
    marker_yaw_rad: float,
    *,
    half_fov_rad: float = DOWNWARD_CAMERA_HALF_FOV_RAD,
    max_range_m: float = DOWNWARD_CAMERA_MAX_RANGE_M,
) -> LandingMarkerReport:
    """Simulate a downward-facing camera detecting the dock visual landing marker."""
    dx_w = float(marker_world_m[0]) - float(position_world_m[0])
    dy_w = float(marker_world_m[1]) - float(position_world_m[1])
    dz_above = float(position_world_m[2]) - float(marker_world_m[2])
    horiz = math.hypot(dx_w, dy_w)

    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    dx_b = c * dx_w + s * dy_w
    dy_b = -s * dx_w + c * dy_w
    yaw_err = wrap_angle_rad(float(marker_yaw_rad) - float(yaw_rad))

    # Marker is visible when drone is within downward camera FOV cone above the pad
    # (or nearly seated right over the pad where close-range optical/AprilTag tracking stays locked).
    fov_radius = max(0.18, max(dz_above, 0.05) * math.tan(half_fov_rad))
    visible = (
        -0.08 <= dz_above <= max_range_m
        and horiz <= fov_radius
    )
    return LandingMarkerReport(
        visible=visible,
        dx_body_m=dx_b,
        dy_body_m=dy_b,
        dz_above_m=dz_above,
        yaw_error_rad=yaw_err,
        horiz_error_m=horiz,
    )


class DownwardLandingServo:
    """Two-stage downward-camera visual servo for precision dock-slot landing."""

    def __init__(self) -> None:
        self._descending: bool = False
        self._target_z_m: float | None = None
        self._lost_time_s: float = 0.0
        self._valid_streak: int = 0
        self._needs_reacquire: bool = False

    def reset(self) -> None:
        self._descending = False
        self._target_z_m = None
        self._lost_time_s = 0.0
        self._valid_streak = 0
        self._needs_reacquire = False

    @property
    def descending(self) -> bool:
        return self._descending

    @property
    def lost_time_s(self) -> float:
        return self._lost_time_s

    @property
    def valid_streak(self) -> int:
        return self._valid_streak

    @property
    def target_z_m(self) -> float | None:
        return self._target_z_m

    def pause_descent(self, hold_height_m: float | None = None) -> None:
        """Freeze vertical target (e.g., when SafetyGate triggers POSE_LOST)."""
        self._descending = False
        self._valid_streak = 0
        self._needs_reacquire = True
        if hold_height_m is not None and math.isfinite(float(hold_height_m)):
            self._target_z_m = float(hold_height_m)

    def step(
        self,
        marker: LandingMarkerReport,
        vel_world_mps: Sequence[float],
        yaw_rad: float,
        takeoff_z_m: float,
        dt_s: float = 0.05,
        *,
        require_dock_contact: bool = True,
        contact_peak_n: float | None = None,
    ) -> tuple[float, float, float, float, bool]:
        """Return ``(vx_bh_mps, vy_bh_mps, yaw_rate_rad_s, target_height_m, seated)``."""
        c = math.cos(float(yaw_rad))
        s = math.sin(float(yaw_rad))
        vx_w = float(vel_world_mps[0])
        vy_w = float(vel_world_mps[1])
        vz_w = float(vel_world_mps[2])
        vx_b = c * vx_w + s * vy_w
        vy_b = -s * vx_w + c * vy_w
        speed_xy = math.hypot(vx_w, vy_w)
        speed_3d = math.sqrt(vx_w * vx_w + vy_w * vy_w + vz_w * vz_w)

        overhead_z = float(takeoff_z_m) + LANDING_OVERHEAD_OFFSET_M
        if self._target_z_m is None:
            if marker.visible and marker.horiz_error_m > 0.22:
                self._target_z_m = max(
                    overhead_z,
                    min(float(takeoff_z_m) + 1.90, float(takeoff_z_m) + float(marker.dz_above_m)),
                )
            else:
                self._target_z_m = overhead_z

        # Observation freshness guard: never chase stale readings or keep lowering target_z
        # when the downward visual marker is occluded or lost.
        if not marker.visible:
            self._lost_time_s += float(dt_s)
            self._valid_streak = 0
            if self._lost_time_s >= LANDING_MARKER_MAX_LOST_S - 1e-9:
                self._descending = False
                self._needs_reacquire = True
            return 0.0, 0.0, 0.0, float(self._target_z_m), False

        # Valid marker observation received.
        self._lost_time_s = 0.0
        self._valid_streak += 1

        # Symmetric body-frame PD visual servo on downward marker (allows micro-reversing by a few cm).
        vx_cmd = float(np.clip(2.2 * marker.dx_body_m - 0.55 * vx_b, -0.55, 0.55))
        vy_cmd = float(np.clip(2.2 * marker.dy_body_m - 0.55 * vy_b, -0.55, 0.55))
        yaw_cmd = float(np.clip(2.4 * marker.yaw_error_rad, -1.2, 1.2))

        aligned_now = (
            marker.horiz_error_m <= LANDING_ALIGN_XY_M
            and abs(marker.yaw_error_rad) <= LANDING_ALIGN_YAW_RAD
            and speed_xy <= LANDING_ALIGN_SPEED_MPS
        )
        can_start_descent = (
            (not self._needs_reacquire)
            or (self._valid_streak >= LANDING_MARKER_REACQUIRE_HITS)
        )
        if aligned_now and can_start_descent:
            self._descending = True
            self._needs_reacquire = False
        elif marker.horiz_error_m > 0.11 or abs(marker.yaw_error_rad) > math.radians(10.0):
            # Re-hold overhead if disturbed before entering the dock cradle.
            if marker.dz_above_m > 0.12:
                self._descending = False

        # When landing on a physical dock floor, gently step target_z below takeoff_z once skids
        # reach the pad so the quadrotor transfers weight onto the dock cradle (measurable contact_peak_n).
        floor_target_z = (
            float(takeoff_z_m) + LANDING_TOUCHDOWN_TARGET_OFFSET_M
            if require_dock_contact
            else float(takeoff_z_m)
        )
        if self._descending:
            self._target_z_m = max(
                floor_target_z,
                self._target_z_m - LANDING_DESCENT_SPEED_MPS * float(dt_s),
            )
        elif not self._needs_reacquire:
            # While horizontal offset exceeds the obstacle-free dock chimney (r <= 0.22 m), hold
            # altitude high enough to keep both the marker in FOV and clearance above adjacent
            # Big Rune overhangs; once centered inside 0.22 m, relax cleanly to overhead_z (+0.34 m).
            if marker.horiz_error_m > 0.22:
                fov_margin_offset = (
                    marker.horiz_error_m / math.tan(DOWNWARD_CAMERA_HALF_FOV_RAD)
                ) * 1.35
                hold_z = float(takeoff_z_m) + max(
                    LANDING_OVERHEAD_OFFSET_M, min(1.90, fov_margin_offset)
                )
                self._target_z_m = max(float(self._target_z_m), hold_z)
            else:
                self._target_z_m = overhead_z

        pose_aligned = (
            marker.horiz_error_m <= LANDING_SEATED_XY_M
            and abs(marker.dz_above_m) <= LANDING_SEATED_Z_TOL_M
            and abs(marker.yaw_error_rad) <= LANDING_SEATED_YAW_RAD
            and speed_3d <= LANDING_SEATED_SPEED_MPS
        )
        grounded = (not require_dock_contact) or (
            contact_peak_n is not None
            and math.isfinite(float(contact_peak_n))
            and float(contact_peak_n) >= LANDING_SEATED_MIN_CONTACT_N
        )
        seated = pose_aligned and grounded
        if seated:
            vx_cmd = 0.0
            vy_cmd = 0.0
            yaw_cmd = 0.0
            self._target_z_m = floor_target_z

        return vx_cmd, vy_cmd, yaw_cmd, float(self._target_z_m), seated


from airplan_sim.mission.strike_servo import compute_slanted_dive_vz_relative


def compute_slanted_dive_vz(
    position_world_m: Sequence[float],
    velocity_world_mps: Sequence[float],
    plate_center_world: Sequence[float],
    plate_normal_world: Sequence[float],
    *,
    min_vz_mps: float = -4.2,
    max_vz_mps: float = 1.5,
) -> float | None:
    """Compute world-Z dive velocity [m/s] tracking the 3D normal line of a slanted plate.

    Delegates to pure relative-frame ``compute_slanted_dive_vz_relative`` (yaw=0 frame) so
    world-frame legacy callers and relative-frame PnP callers share identical glide-slope math.
    """
    pos_rel = (
        float(plate_center_world[0]) - float(position_world_m[0]),
        float(plate_center_world[1]) - float(position_world_m[1]),
        float(plate_center_world[2]) - float(position_world_m[2]),
    )
    return compute_slanted_dive_vz_relative(
        pos_rel,
        velocity_world_mps,
        plate_normal_world,
        min_vz_mps=min_vz_mps,
        max_vz_mps=max_vz_mps,
    )
