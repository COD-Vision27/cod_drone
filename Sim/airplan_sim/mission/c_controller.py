"""Task C mission state machine: search, track, intercept, verify, recover."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from airplan_sim.config.schema import MissionConfig, Task
from airplan_sim.contracts.action import ActionMode
from airplan_sim.contracts.events import ControllerEvent, EventType
from airplan_sim.contracts.reports import DartReport, PoseHealth
from airplan_sim.contracts.state import StateEstimate
from airplan_sim.contracts.types import Vec3
from airplan_sim.core.errors import ConfigError
from airplan_sim.core.frames import quat_xyzw_to_matrix, world_to_bh, yaw_from_quat_xyzw
from airplan_sim.mission.c_ballistics import (
    DEFAULT_AMBUSH_ALTITUDE_M,
    DEFAULT_AMBUSH_SIDE_OFFSET_M,
    DEFAULT_DART_DRAG_CDA_M2,
    DEFAULT_DART_MASS_KG,
    REFERENCE_AMBUSH_ELEVATION_DEG,
    compute_terminal_ambush_station,
)
from airplan_sim.mission.c_intercept import (
    DartContact,
    DartDeflection,
    evaluate_intercept,
)
from airplan_sim.mission.phases import CPhase

SEARCH_SIDE_OFFSET_M = DEFAULT_AMBUSH_SIDE_OFFSET_M
SEARCH_ALTITUDE_M = DEFAULT_AMBUSH_ALTITUDE_M
INTERCEPT_SIDE_OFFSET_M = 0.42
INTERCEPT_LEAD_S = 0.18
TRACK_TO_INTERCEPT_M = 2.2
TRACK_TO_INTERCEPT_TCPA_S = 1.65
INTERCEPT_TO_STRIKE_M = 1.50
INTERCEPT_TO_STRIKE_TCPA_S = 0.35
RECOVERY_SPEED_MPS = 0.5
RECOVERY_HOLD_S = 0.5
RECOVERY_MAX_TILT_DEG = 30.0
RETURN_RADIUS_M = 0.25
RETURN_SPEED_MPS = 0.25
RETURN_HOLD_S = 0.5
RETURN_OVERHEAD_RADIUS_M = 0.38
RETURN_MARKER_CAPTURE_RADIUS_M = 0.95
RETURN_OVERHEAD_SPEED_MPS = 0.50
RETURN_OVERHEAD_HOLD_S = 0.20
LAND_COMPLETE_S = 1.0
LAND_SEATED_HOLD_S = 0.35


@dataclass(frozen=True, slots=True)
class CControllerOutput:
    phase: CPhase
    mode: ActionMode
    safe_waypoint_world: Vec3
    strike_permission: bool
    events: tuple[ControllerEvent, ...]
    failure: EventType | None


_PHASE_MODE = {
    CPhase.READY: ActionMode.NAV_TRAIN,
    CPhase.TAKEOFF: ActionMode.NAV_TRAIN,
    CPhase.SEARCH: ActionMode.NAV_TRAIN,
    CPhase.DETECT: ActionMode.NAV_TRAIN,
    CPhase.TRACK: ActionMode.NAV_TRAIN,
    CPhase.INTERCEPT: ActionMode.INTERCEPT,
    CPhase.STRIKE: ActionMode.INTERCEPT,
    CPhase.VERIFY: ActionMode.RECOVER,
    CPhase.RECOVER: ActionMode.RECOVER,
    CPhase.RETURN: ActionMode.RETURN,
    CPhase.LAND: ActionMode.RECOVER,
    CPhase.COMPLETE: ActionMode.RECOVER,
    CPhase.EVADE: ActionMode.OBSERVE,
    CPhase.ABORT: ActionMode.RECOVER,
}

_TIMEOUT_KEY = {
    CPhase.SEARCH: "search_s",
    CPhase.DETECT: "track_s",
    CPhase.TRACK: "track_s",
    CPhase.INTERCEPT: "intercept_s",
    CPhase.STRIKE: "strike_s",
    CPhase.VERIFY: "verify_s",
    CPhase.RECOVER: "recover_s",
    CPhase.RETURN: "return_s",
    CPhase.LAND: "land_s",
}


class CController:
    """C: search by vision, side-intercept the dart, verify deflection, return."""

    def __init__(self, config: MissionConfig, *, hold_search_until_launch: bool = False) -> None:
        if config.task is not Task.C:
            raise ConfigError("CController requires a task C config")
        if (
            config.plate is None
            or config.launch is None
            or config.drone_start is None
            or config.intercept is None
            or config.deflection is None
            or config.detection is None
        ):
            raise ConfigError("task C requires plate, launch, intercept, deflection and detection")
        self.config = config
        self._hold_search_until_launch = bool(hold_search_until_launch)
        self._plate = tuple(float(v) for v in config.plate.pose.position_m)
        self._normal = tuple(float(v) for v in config.plate.pose.normal)
        self._launch = tuple(float(v) for v in config.launch.position_m)
        self._takeoff = tuple(float(v) for v in config.drone_start.position_m)
        self._takeoff_yaw: float | None = None
        self._require_dock_contact: bool = False
        self._intercept = config.intercept
        self._deflection = config.deflection
        self._detection = config.detection
        self._search_waypoint, self._search_look_yaw, self._side_sign = self._make_search_station()
        self._post_impact_hover: Vec3 = self._search_waypoint
        self._phase = CPhase.READY
        self._phase_started_s = 0.0
        self._confirm_hits = 0
        self._last_report_time: float | None = None
        self._wait_start_s: float | None = None
        self._wait_time_s = 0.0
        self._contact: DartContact | None = None
        self._contact_time_s: float | None = None
        self._return_hold_start: float | None = None
        self._land_seated_start: float | None = None
        self._failure: EventType | None = None
        self._last_state: StateEstimate | None = None
        self._last_dart: DartReport | None = None

    @property
    def phase(self) -> CPhase:
        return self._phase

    @property
    def search_waypoint_world(self) -> Vec3:
        return self._search_waypoint

    @property
    def search_look_yaw_rad(self) -> float:
        """Face back along the incoming parabolic dart line toward the launcher."""
        return float(self._search_look_yaw)

    def reset(
        self,
        now_s: float = 0.0,
        *,
        takeoff_position: Vec3 | None = None,
        takeoff_yaw: float | None = None,
        require_dock_contact: bool = False,
        plate_center: Vec3 | None = None,
        plate_normal: Vec3 | None = None,
        launch_position: Vec3 | None = None,
    ) -> CControllerOutput:
        if takeoff_position is not None:
            self._takeoff = tuple(float(v) for v in takeoff_position)
        self._takeoff_yaw = None if takeoff_yaw is None else float(takeoff_yaw)
        self._require_dock_contact = bool(require_dock_contact)
        if plate_center is not None:
            self._plate = tuple(float(v) for v in plate_center)
        if plate_normal is not None:
            self._normal = tuple(float(v) for v in plate_normal)
        if launch_position is not None:
            self._launch = tuple(float(v) for v in launch_position)
        self._search_waypoint, self._search_look_yaw, self._side_sign = self._make_search_station()
        self._post_impact_hover = self._search_waypoint
        self._phase = CPhase.SEARCH
        self._phase_started_s = float(now_s)
        self._confirm_hits = 0
        self._last_report_time = None
        self._wait_start_s = None
        self._wait_time_s = 0.0
        self._contact = None
        self._contact_time_s = None
        self._return_hold_start = None
        self._land_seated_start = None
        self._failure = None
        self._last_state = None
        self._last_dart = None
        event = ControllerEvent(
            EventType.TAKEOFF_COMPLETE,
            {
                "time_s": float(now_s),
                "position_world": self._takeoff,
                "fc_mode": "sim_airborne",
            },
            float(now_s),
        )
        return self._output((event,), None)

    def update(
        self,
        state: StateEstimate,
        dart: DartReport,
        pose_health: PoseHealth,
        contact: DartContact | None,
        dart_plate_hit: bool,
        dart_plate_distance_m: float | None,
        direction_change_rad: float,
        now_s: float,
        *,
        dart_launched: bool = True,
        contact_peak_n: float | None = None,
        landing_marker_visible: bool | None = None,
    ) -> CControllerOutput:
        if not math.isfinite(now_s):
            raise ConfigError("now_s must be finite")
        if self._phase in (CPhase.COMPLETE, CPhase.ABORT):
            return self._output((), self._failure)
        px, py, pz = state.position_world_m
        if abs(float(px)) > 14.2 or abs(float(py)) > 7.7 or float(pz) > 8.5 or float(pz) < -0.5:
            return self._abort(
                EventType.CRASH,
                {
                    "impact_speed": self._speed(state),
                    "contact_point": tuple(float(v) for v in state.position_world_m),
                    "reason": "out_of_arena_bounds",
                },
                now_s,
            )
        if self._phase in (CPhase.INTERCEPT, CPhase.STRIKE, CPhase.VERIFY, CPhase.RECOVER) and float(pz) < 0.22:
            # Strict Sim2Real anti-crash redline: slamming into the arena floor during intercept or
            # post-impact recovery is a real crash and must never be masked by bouncing back up.
            return self._abort(
                EventType.CRASH,
                {
                    "impact_speed": self._speed(state),
                    "contact_point": tuple(float(v) for v in state.position_world_m),
                    "reason": "floor_impact",
                },
                now_s,
            )
        if dart_plate_hit and self._phase is not CPhase.VERIFY:
            return self._abort(
                EventType.DART_HIT_PLATE,
                self._plate_hit_payload(now_s),
                now_s,
            )
        if (
            self._hold_search_until_launch
            and self._phase is CPhase.SEARCH
            and not dart_launched
        ):
            self._phase_started_s = float(now_s)
        timeout_key = _TIMEOUT_KEY.get(self._phase)
        if timeout_key is not None:
            timeout = self.config.timeouts.get(timeout_key)
            if timeout is None:
                raise ConfigError(f"missing timeout {timeout_key}")
            if now_s > self._phase_started_s + timeout:
                failure = (
                    EventType.RECOVERY_FAILED
                    if self._phase is CPhase.RECOVER
                    else EventType.DEADLINE_EXCEEDED
                )
                return self._abort(
                    failure,
                    {"deadline": self._phase_started_s + timeout, "phase": self._phase.value},
                    now_s,
                )

        self._last_state = state
        report_valid = self._report_valid(dart, now_s)
        if report_valid:
            self._last_report_time = now_s
            self._last_dart = dart
        pre_impact_phase = self._phase in (
            CPhase.SEARCH,
            CPhase.DETECT,
            CPhase.TRACK,
            CPhase.INTERCEPT,
            CPhase.STRIKE,
        )
        wait_event = self._update_wait(state, dart, now_s) if (report_valid and pre_impact_phase) else None
        if wait_event is not None:
            return self._abort(
                EventType.VIOLATION_WAIT,
                wait_event,
                now_s,
            )

        events: list[ControllerEvent] = []
        # Fast ballistic darts (20 m/s = 1.0 m/tick) can strike during DETECT/TRACK/INTERCEPT/STRIKE;
        # capture and formally evaluate contact across all active engagement phases so no hit slips.
        if (
            contact is not None
            and self._phase in (CPhase.DETECT, CPhase.TRACK, CPhase.INTERCEPT, CPhase.STRIKE)
        ):
            return self._handle_dart_contact(state, contact, now_s)

        if self._phase is CPhase.SEARCH:
            if report_valid:
                self._phase = CPhase.DETECT
                self._phase_started_s = now_s
                self._confirm_hits = 1
                events.append(self._detected_event(state, dart, now_s))
        elif self._phase is CPhase.DETECT:
            if report_valid:
                self._confirm_hits += 1
                if self._confirm_hits >= self._detection.confirm_hits:
                    self._phase = CPhase.TRACK
                    self._phase_started_s = now_s
                    distance = self._target_distance(state, dart)
                    t_cpa = self._target_tcpa_s(state, dart)
                    if distance <= INTERCEPT_TO_STRIKE_M or (0.0 <= t_cpa <= INTERCEPT_TO_STRIKE_TCPA_S):
                        self._phase = CPhase.STRIKE
                    elif distance <= TRACK_TO_INTERCEPT_M or (0.0 <= t_cpa <= TRACK_TO_INTERCEPT_TCPA_S):
                        self._phase = CPhase.INTERCEPT
            elif self._confirm_hits == 0:
                self._phase = CPhase.SEARCH
                self._phase_started_s = now_s
            else:
                self._confirm_hits = 0
        elif self._phase is CPhase.TRACK:
            if report_valid:
                distance = self._target_distance(state, dart)
                t_cpa = self._target_tcpa_s(state, dart)
                if distance <= INTERCEPT_TO_STRIKE_M or (0.0 <= t_cpa <= INTERCEPT_TO_STRIKE_TCPA_S):
                    self._phase = CPhase.STRIKE
                    self._phase_started_s = now_s
                elif distance <= TRACK_TO_INTERCEPT_M or (0.0 <= t_cpa <= TRACK_TO_INTERCEPT_TCPA_S):
                    self._phase = CPhase.INTERCEPT
                    self._phase_started_s = now_s
            if self._phase is CPhase.TRACK and now_s - (self._last_report_time or 0.0) > 0.5:
                self._phase = CPhase.SEARCH
                self._phase_started_s = now_s
                self._confirm_hits = 0
        elif self._phase is CPhase.INTERCEPT:
            distance = self._coasted_distance(state, dart, report_valid, now_s)
            t_cpa = self._target_tcpa_s(state, dart) if report_valid else float("inf")
            if (distance is not None and distance <= INTERCEPT_TO_STRIKE_M) or (
                0.0 <= t_cpa <= INTERCEPT_TO_STRIKE_TCPA_S
            ):
                self._phase = CPhase.STRIKE
                self._phase_started_s = now_s
            if (
                self._phase is CPhase.INTERCEPT
                and now_s - (self._last_report_time or 0.0) > 0.45
            ):
                self._phase = CPhase.TRACK
                self._phase_started_s = now_s
        elif self._phase is CPhase.STRIKE:
            if dart_plate_hit:
                return self._abort(
                    EventType.DART_HIT_PLATE,
                    self._plate_hit_payload(now_s),
                    now_s,
                )
            if now_s - (self._last_report_time or 0.0) > 0.35:
                self._phase = CPhase.INTERCEPT
                self._phase_started_s = now_s
        elif self._phase is CPhase.VERIFY:
            if dart_plate_hit:
                return self._abort(
                    EventType.DART_HIT_PLATE,
                    self._plate_hit_payload(now_s),
                    now_s,
                )
            if now_s - (self._contact_time_s or now_s) >= self._deflection.verify_horizon_s:
                minimum = (
                    dart_plate_distance_m
                    if dart_plate_distance_m is not None
                    else float("inf")
                )
                if minimum <= self._deflection.plate_margin_m:
                    return self._abort(
                        EventType.DART_HIT_PLATE,
                        self._plate_hit_payload(now_s),
                        now_s,
                    )
                events.append(
                    ControllerEvent(
                        EventType.DART_DEFLECTED,
                        {
                            "plate_miss_distance_m": float(minimum),
                            "direction_change_rad": float(direction_change_rad),
                            "time_s": now_s,
                        },
                        now_s,
                    )
                )
                self._phase = CPhase.RECOVER
                self._phase_started_s = now_s
        elif self._phase is CPhase.RECOVER:
            if not pose_health.valid:
                return self._abort(
                    EventType.POSE_LOST,
                    {"reason": pose_health.loss_reason.value, "age_s": pose_health.age_s or 0.0},
                    now_s,
                )
            if (
                now_s - self._phase_started_s >= RECOVERY_HOLD_S
                and self._speed(state) <= RECOVERY_SPEED_MPS
                and self._tilt_deg(state) <= RECOVERY_MAX_TILT_DEG
            ):
                events.append(
                    ControllerEvent(
                        EventType.RECOVERY_OK,
                        {
                            "recovery_time_s": now_s - self._phase_started_s,
                            "attitude": state.orientation_world_xyzw,
                            "vio_state": pose_health.valid,
                        },
                        now_s,
                    )
                )
                self._phase = CPhase.RETURN
                self._phase_started_s = now_s
                self._return_hold_start = None
        elif self._phase is CPhase.RETURN:
            speed = self._speed(state)
            if self._takeoff_yaw is not None:
                horiz_dist = math.hypot(
                    float(state.position_world_m[0]) - float(self._takeoff[0]),
                    float(state.position_world_m[1]) - float(self._takeoff[1]),
                )
                above_dock = float(state.position_world_m[2]) >= float(self._takeoff[2]) + 0.10
                if landing_marker_visible is False:
                    # Never enter LAND blindly while the downward landing marker is not visible
                    # (e.g. VIO drift shifted the drone outside the low-altitude FOV cone); hold
                    # RETURN while climbing slightly to widen the FOV and acquire the marker.
                    in_zone = False
                else:
                    capture_radius = (
                        RETURN_MARKER_CAPTURE_RADIUS_M
                        if landing_marker_visible is True
                        else RETURN_OVERHEAD_RADIUS_M
                    )
                    in_zone = (
                        above_dock
                        and horiz_dist <= capture_radius
                        and speed <= RETURN_OVERHEAD_SPEED_MPS
                    )
                req_hold = RETURN_OVERHEAD_HOLD_S
                reported_err = horiz_dist
            else:
                distance = self._distance(state.position_world_m, self._takeoff)
                in_zone = distance <= RETURN_RADIUS_M and speed <= RETURN_SPEED_MPS
                req_hold = RETURN_HOLD_S
                reported_err = distance
            if in_zone:
                if self._return_hold_start is None:
                    self._return_hold_start = now_s
                elif now_s - self._return_hold_start >= req_hold:
                    events.append(
                        ControllerEvent(
                            EventType.RETURN_REACHED,
                            {
                                "position_error_m": reported_err,
                                "speed_mps": speed,
                                "duration_s": now_s - self._return_hold_start,
                            },
                            now_s,
                        )
                    )
                    self._phase = CPhase.LAND
                    self._phase_started_s = now_s
                    self._return_hold_start = None
                    self._land_seated_start = None
            else:
                self._return_hold_start = None
        elif self._phase is CPhase.LAND:
            if self._takeoff_yaw is not None:
                from airplan_sim.mission.landing_servo import (
                    LANDING_SEATED_MIN_CONTACT_N,
                    LANDING_SEATED_SPEED_MPS,
                    LANDING_SEATED_XY_M,
                    LANDING_SEATED_YAW_RAD,
                    LANDING_SEATED_Z_TOL_M,
                    wrap_angle_rad,
                )

                horiz_err = math.hypot(
                    float(state.position_world_m[0]) - float(self._takeoff[0]),
                    float(state.position_world_m[1]) - float(self._takeoff[1]),
                )
                z_err = abs(float(state.position_world_m[2]) - float(self._takeoff[2]))
                yaw = yaw_from_quat_xyzw(state.orientation_world_xyzw)
                yaw_err = abs(wrap_angle_rad(self._takeoff_yaw - yaw))
                speed = self._speed(state)
                pose_aligned = (
                    horiz_err <= LANDING_SEATED_XY_M
                    and z_err <= LANDING_SEATED_Z_TOL_M
                    and yaw_err <= LANDING_SEATED_YAW_RAD
                    and speed <= LANDING_SEATED_SPEED_MPS
                )
                grounded = (not self._require_dock_contact) or (
                    contact_peak_n is not None
                    and math.isfinite(float(contact_peak_n))
                    and float(contact_peak_n) >= LANDING_SEATED_MIN_CONTACT_N
                )
                if pose_aligned and grounded:
                    if self._land_seated_start is None:
                        self._land_seated_start = now_s
                    elif now_s - self._land_seated_start >= LAND_SEATED_HOLD_S:
                        distance = self._distance(state.position_world_m, self._takeoff)
                        events.append(
                            ControllerEvent(
                                EventType.LANDED,
                                {
                                    "position_error_m": distance,
                                    "horiz_error_m": horiz_err,
                                    "z_error_m": z_err,
                                    "yaw_error_deg": math.degrees(yaw_err),
                                    "contact_peak_n": (
                                        float(contact_peak_n) if contact_peak_n is not None else 0.0
                                    ),
                                    "touchdown_time_s": now_s,
                                },
                                now_s,
                            )
                        )
                        self._phase = CPhase.COMPLETE
                        self._phase_started_s = now_s
                else:
                    self._land_seated_start = None
            elif now_s - self._phase_started_s >= LAND_COMPLETE_S:
                distance = self._distance(state.position_world_m, self._takeoff)
                events.append(
                    ControllerEvent(
                        EventType.LANDED,
                        {"position_error_m": distance, "touchdown_time_s": now_s},
                        now_s,
                    )
                )
                self._phase = CPhase.COMPLETE
                self._phase_started_s = now_s

        return self._output(tuple(events), None)

    def _handle_dart_contact(
        self, state: StateEstimate, contact: DartContact, now_s: float
    ) -> CControllerOutput:
        evaluation = evaluate_intercept(contact, self._intercept)
        if evaluation.wait_violation or evaluation.head_on:
            failure = (
                EventType.VIOLATION_WAIT
                if evaluation.wait_violation
                else EventType.VIOLATION_HEADON
            )
            return self._abort(
                failure,
                {
                    "side_ratio": contact.side_ratio,
                    "relative_velocity": contact.relative_velocity_world,
                    "contact_normal": contact.contact_normal_world,
                }
                if failure is EventType.VIOLATION_HEADON
                else {
                    "hover_time_s": contact.pre_contact_hover_s,
                    "line_distance_m": 0.0,
                    "speed_mps": contact.active_speed_mps,
                },
                now_s,
            )
        if not evaluation.valid:
            return self._abort(
                EventType.STRIKE_INVALID,
                {
                    "failed_checks": list(evaluation.failed_checks),
                    "measured_speed": contact.active_speed_mps,
                    "measured_incidence": contact.side_ratio,
                },
                now_s,
            )
        self._contact = contact
        self._contact_time_s = now_s
        self._post_impact_hover = (
            float(state.position_world_m[0]),
            float(state.position_world_m[1]),
            max(2.2, min(7.8, float(state.position_world_m[2]))),
        )
        event = ControllerEvent(
            EventType.DART_CONTACT,
            {
                "relative_velocity": contact.relative_velocity_world,
                "rel_speed_mps": float(
                    np.linalg.norm(np.asarray(contact.relative_velocity_world, dtype=float))
                ),
                "impulse_ns": float(contact.impulse_ns),
                "is_wake_deflection": bool(contact.is_wake_deflection),
                "side_ratio": contact.side_ratio,
                "contact_normal": contact.contact_normal_world,
                "pre_contact_hover_s": self._wait_time_s,
                "contact_point": contact.contact_point_world,
                "impact_tilt_deg": self._tilt_deg(state),
                "impact_angular_speed_rad_s": max(
                    float(np.linalg.norm(state.angular_velocity_body_rad_s)),
                    float(contact.impact_angular_speed_rad_s),
                ),
            },
            now_s,
        )
        self._phase = CPhase.VERIFY
        self._phase_started_s = now_s
        return self._output((event,), None)

    def _report_valid(self, dart: DartReport, now_s: float) -> bool:
        if not dart.valid:
            return False
        try:
            age = dart.age_s(now_s)
        except Exception:
            return False
        max_age = max(float(self._detection.latency_s) + 0.06, 0.35)
        return (
            age <= max_age
            and dart.confidence >= self._detection.min_confidence
        )

    @staticmethod
    def _target_tcpa_s(state: StateEstimate, dart: DartReport) -> float:
        rel = np.asarray(dart.position_world, dtype=float) - np.asarray(
            state.position_world_m, dtype=float
        )
        vel = np.asarray(dart.velocity_world, dtype=float)
        v_sq = float(np.dot(vel, vel))
        if v_sq < 0.25:
            return float("inf")
        return -float(np.dot(rel, vel)) / v_sq

    def _target_distance(self, state: StateEstimate, dart: DartReport) -> float:
        return float(
            np.linalg.norm(
                np.asarray(dart.position_world, dtype=float)
                - np.asarray(state.position_world_m, dtype=float)
            )
        )

    def _coasted_distance(
        self,
        state: StateEstimate,
        dart: DartReport,
        report_valid: bool,
        now_s: float,
    ) -> float | None:
        """Use the last report for a short coast when the dart leaves the FOV."""
        if report_valid:
            return self._target_distance(state, dart)
        if (
            self._last_dart is None
            or self._last_report_time is None
            or now_s - self._last_report_time > 0.4
        ):
            return None
        predicted = np.asarray(self._last_dart.position_world, dtype=float) + np.asarray(
            self._last_dart.velocity_world, dtype=float
        ) * (now_s - self._last_report_time)
        return float(
            np.linalg.norm(predicted - np.asarray(state.position_world_m, dtype=float))
        )

    def _detected_event(
        self, state: StateEstimate, dart: DartReport, now_s: float
    ) -> ControllerEvent:
        yaw = yaw_from_quat_xyzw(state.orientation_world_xyzw)
        relative = np.asarray(dart.position_world) - np.asarray(state.position_world_m)
        relative_bh = world_to_bh(tuple(float(v) for v in relative), yaw)
        bearing = math.atan2(float(relative_bh[1]), float(relative_bh[0]))
        return ControllerEvent(
            EventType.DART_DETECTED,
            {
                "range_m": float(np.linalg.norm(relative)),
                "bearing_rad": bearing,
                "capture_time_s": dart.capture_time_s,
                "confidence": dart.confidence,
            },
            now_s,
        )

    def _update_wait(
        self, state: StateEstimate, dart: DartReport, now_s: float
    ) -> dict[str, object] | None:
        speed = self._speed(state)
        point = np.asarray(state.position_world_m, dtype=float)
        dart_position = np.asarray(dart.position_world, dtype=float)
        velocity = np.asarray(dart.velocity_world, dtype=float)
        norm = float(np.linalg.norm(velocity))
        if norm < 1e-9:
            return None
        unit = velocity / norm
        delta = point - dart_position
        line_distance = float(np.linalg.norm(delta - np.dot(delta, unit) * unit))
        in_tube = (
            speed < self._intercept.active_speed_min_mps
            and line_distance < self._intercept.wait_tube_radius_m
        )
        if in_tube:
            if self._wait_start_s is None:
                self._wait_start_s = now_s
            self._wait_time_s = now_s - self._wait_start_s
        else:
            self._wait_start_s = None
            self._wait_time_s = 0.0
        if self._wait_time_s > self._intercept.wait_time_max_s:
            return {
                "hover_time_s": self._wait_time_s,
                "line_distance_m": line_distance,
                "speed_mps": speed,
            }
        return None

    def _plate_hit_payload(self, now_s: float) -> dict[str, object]:
        return {
            "hit_point": self._plate,
            "time_s": now_s,
            "speed_mps": 0.0,
        }

    def _make_search_station(self) -> tuple[Vec3, float, float]:
        launch = np.asarray(self._launch, dtype=float)
        plate = np.asarray(self._plate, dtype=float)
        if float(np.linalg.norm(plate - launch)) < 1e-9:
            raise ConfigError("dart launch coincides with plate")
        launch_cfg = self.config.launch
        cda = (
            float(launch_cfg.drag_cda_m2)
            if launch_cfg is not None and launch_cfg.drag_cda_m2 > 0.0
            else DEFAULT_DART_DRAG_CDA_M2
        )
        mass = float(launch_cfg.dart_mass_kg) if launch_cfg is not None else DEFAULT_DART_MASS_KG
        return compute_terminal_ambush_station(
            self._launch,
            self._plate,
            self._takeoff,
            reference_elevation_deg=REFERENCE_AMBUSH_ELEVATION_DEG,
            ambush_altitude_m=SEARCH_ALTITUDE_M,
            drag_cda_m2=cda,
            dart_mass_kg=mass,
            side_offset_m=SEARCH_SIDE_OFFSET_M,
        )

    def _intercept_waypoint(
        self, state: StateEstimate, dart: DartReport, *, strike: bool
    ) -> Vec3:
        position = np.asarray(dart.position_world, dtype=float)
        velocity = np.asarray(dart.velocity_world, dtype=float)
        speed = float(np.linalg.norm(velocity))
        if strike and self._last_state is not None:
            # Cross-cut at the drone's current station instead of chasing the
            # dart downrange; this makes the contact velocity lateral.
            return (
                float(self._last_state.position_world_m[0]),
                float(position[1]),
                float(position[2]),
            )
        lead = INTERCEPT_LEAD_S
        point = position + velocity * lead
        if speed > 1e-9:
            unit = velocity / speed
            tangent = np.cross(np.array([0.0, 0.0, 1.0]), unit)
            tangent_norm = float(np.linalg.norm(tangent))
            if tangent_norm > 1e-6:
                tangent = tangent / tangent_norm
                point = point + tangent * (self._side_sign * INTERCEPT_SIDE_OFFSET_M)
        return tuple(float(v) for v in point)

    def _output(
        self, events: tuple[ControllerEvent, ...], failure: EventType | None
    ) -> CControllerOutput:
        mode = _PHASE_MODE[self._phase]
        if self._phase in (CPhase.SEARCH, CPhase.DETECT):
            waypoint = self._search_waypoint
        elif self._phase in (CPhase.COMPLETE, CPhase.ABORT):
            waypoint = self._takeoff
        elif self._phase in (CPhase.VERIFY, CPhase.RECOVER):
            waypoint = self._post_impact_hover
        elif self._phase is CPhase.RETURN:
            if self._takeoff_yaw is not None:
                waypoint = (
                    float(self._takeoff[0]),
                    float(self._takeoff[1]),
                    float(self._takeoff[2]) + 0.34,
                )
            else:
                waypoint = self._takeoff
        elif self._phase is CPhase.LAND:
            waypoint = self._takeoff
        elif self._phase is CPhase.EVADE:
            waypoint = self._search_waypoint
        elif (
            self._phase in (CPhase.TRACK, CPhase.INTERCEPT, CPhase.STRIKE)
            and self._last_dart is not None
            and self._last_state is not None
        ):
            waypoint = self._intercept_waypoint(
                self._last_state,
                self._last_dart,
                strike=self._phase is CPhase.STRIKE,
            )
        else:
            waypoint = self._search_waypoint
        permission = self._phase in (CPhase.INTERCEPT, CPhase.STRIKE)
        return CControllerOutput(
            phase=self._phase,
            mode=mode,
            safe_waypoint_world=waypoint,
            strike_permission=permission,
            events=events,
            failure=failure,
        )

    def _abort(
        self, failure: EventType, payload: dict[str, object], now_s: float
    ) -> CControllerOutput:
        self._phase = CPhase.ABORT
        self._phase_started_s = now_s
        self._failure = failure
        event = ControllerEvent(failure, payload, now_s)
        return self._output((event,), failure)

    @staticmethod
    def _distance(first: Vec3, second: Vec3) -> float:
        return float(np.linalg.norm(np.asarray(first) - np.asarray(second)))

    @staticmethod
    def _speed(state: StateEstimate) -> float:
        return float(np.linalg.norm(np.asarray(state.velocity_world_mps)))

    @staticmethod
    def _tilt_deg(state: StateEstimate) -> float:
        rotation = quat_xyzw_to_matrix(state.orientation_world_xyzw)
        return float(
            math.degrees(math.acos(max(-1.0, min(1.0, float(rotation[2, 2])))))
        )
