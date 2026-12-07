"""Task B mission state machine."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from airplan_sim.config.schema import MissionConfig, Task
from airplan_sim.contracts.action import ActionMode
from airplan_sim.contracts.events import ControllerEvent, EventType
from airplan_sim.contracts.reports import PlateReport, PoseHealth
from airplan_sim.contracts.state import StateEstimate
from airplan_sim.contracts.types import Vec3
from airplan_sim.core.errors import ConfigError, ContractError
from airplan_sim.core.frames import quat_xyzw_to_matrix, world_to_bh, yaw_from_quat_xyzw
from airplan_sim.mission.b_strike import StrikeContact, evaluate_strike
from airplan_sim.mission.phases import BPhase

ARRIVAL_RADIUS_M = 0.3
ARRIVAL_SPEED_MPS = 0.5
RECOVERY_SPEED_MPS = 0.5
RECOVERY_HOLD_S = 0.5
RECOVERY_MAX_TILT_DEG = 30.0
RETURN_RADIUS_M = 0.25
RETURN_SPEED_MPS = 0.25
RETURN_HOLD_S = 0.5
RETURN_OVERHEAD_RADIUS_M = 0.45
RETURN_OVERHEAD_SPEED_MPS = 0.90
RETURN_OVERHEAD_HOLD_S = 0.15
LAND_COMPLETE_S = 1.0
LAND_SEATED_HOLD_S = 0.35


@dataclass(frozen=True, slots=True)
class BControllerOutput:
    phase: BPhase
    mode: ActionMode
    safe_waypoint_world: Vec3
    strike_permission: bool
    events: tuple[ControllerEvent, ...]
    failure: EventType | None


_PHASE_MODE = {
    BPhase.READY: ActionMode.NAV_TRAIN,
    BPhase.TAKEOFF: ActionMode.NAV_TRAIN,
    BPhase.OUTBOUND: ActionMode.NAV_TRAIN,
    BPhase.OBSERVE: ActionMode.OBSERVE,
    BPhase.STRIKE: ActionMode.STRIKE,
    BPhase.RECOVER: ActionMode.RECOVER,
    BPhase.RETURN: ActionMode.RETURN,
    BPhase.LAND: ActionMode.RECOVER,
    BPhase.COMPLETE: ActionMode.RECOVER,
    BPhase.ABORT: ActionMode.RECOVER,
}

_TIMEOUT_KEY = {
    BPhase.OUTBOUND: "outbound_s",
    BPhase.OBSERVE: "observe_s",
    BPhase.STRIKE: "strike_s",
    BPhase.RECOVER: "recover_s",
    BPhase.RETURN: "return_s",
    BPhase.LAND: "land_s",
}


class BController:
    """B: outbound -> observe -> strike -> recover -> return -> land."""

    def __init__(self, config: MissionConfig, *, wait_for_start: bool = False) -> None:
        if config.task is not Task.B:
            raise ConfigError("BController requires a task B config")
        if config.plate is None or config.observation is None:
            raise ConfigError("task B requires plate and observation config")
        if config.strike is None or config.drone_start is None:
            raise ConfigError("task B requires strike and drone_start config")
        self.config = config
        self._wait_for_start = bool(wait_for_start)
        self._target = config.plate.target
        self._center = tuple(config.plate.pose.position_m)
        self._normal = tuple(config.plate.pose.normal)
        self._observation = config.observation
        self._strike = config.strike
        self._takeoff = tuple(config.drone_start.position_m)
        center = np.asarray(self._center, dtype=float)
        normal = np.asarray(self._normal, dtype=float)
        waypoint = center + normal * config.observation.standoff_m
        waypoint[2] = config.observation.height_m
        self._observation_waypoint = tuple(float(v) for v in waypoint)
        self._phase = BPhase.READY
        self._phase_started_s = 0.0
        self._confirm_hits = 0
        self._strike_attempts = 0
        self._strike_permission = False
        self._return_hold_start: float | None = None
        self._land_seated_start: float | None = None
        self._takeoff_yaw: float | None = None
        self._require_dock_contact: bool = False
        self._failure: EventType | None = None
        self._last_state: StateEstimate | None = None

    @property
    def phase(self) -> BPhase:
        return self._phase

    @property
    def observation_waypoint_world(self) -> Vec3:
        return self._observation_waypoint

    def reset(
        self,
        now_s: float = 0.0,
        *,
        takeoff_position: Vec3 | None = None,
        takeoff_yaw: float | None = None,
        require_dock_contact: bool | None = None,
        target=None,
        plate_center: Vec3 | None = None,
        plate_normal: Vec3 | None = None,
    ) -> BControllerOutput:
        if takeoff_position is not None:
            self._takeoff = tuple(float(v) for v in takeoff_position)
        self._takeoff_yaw = None if takeoff_yaw is None else float(takeoff_yaw)
        self._require_dock_contact = (
            (self._takeoff_yaw is not None)
            if require_dock_contact is None
            else bool(require_dock_contact)
        )
        if target is not None:
            self._target = target
        if plate_center is not None:
            self._center = tuple(float(v) for v in plate_center)
        if plate_normal is not None:
            self._normal = tuple(float(v) for v in plate_normal)
        center = np.asarray(self._center, dtype=float)
        normal = np.asarray(self._normal, dtype=float)
        waypoint = center + normal * self._observation.standoff_m
        waypoint[2] = self._observation.height_m
        self._observation_waypoint = tuple(float(v) for v in waypoint)
        self._phase = BPhase.READY if self._wait_for_start else BPhase.OUTBOUND
        self._phase_started_s = float(now_s)
        self._confirm_hits = 0
        self._strike_attempts = 0
        self._strike_permission = False
        self._return_hold_start = None
        self._land_seated_start = None
        self._failure = None
        self._last_state = None
        self._last_time_s = float(now_s)
        if self._wait_for_start:
            return self._output((), None)
        event = ControllerEvent(
            event=EventType.TAKEOFF_COMPLETE,
            payload={
                "time_s": float(now_s),
                "position_world": self._takeoff,
                "fc_mode": "sim_airborne",
            },
            t_s=float(now_s),
        )
        return self._output((event,), None)

    def start_mission(self, now_s: float | None = None) -> BControllerOutput:
        """Start Task B from READY (used by interactive replay hotkey)."""
        start_s = self._last_time_s if now_s is None else float(now_s)
        if self._phase is not BPhase.READY:
            return self._output((), self._failure)
        self._phase = BPhase.OUTBOUND
        self._phase_started_s = start_s
        event = ControllerEvent(
            event=EventType.TAKEOFF_COMPLETE,
            payload={
                "time_s": start_s,
                "position_world": self._takeoff,
                "fc_mode": "sim_airborne",
            },
            t_s=start_s,
        )
        return self._output((event,), None)

    def update(
        self,
        state: StateEstimate,
        plate: PlateReport,
        pose_health: PoseHealth,
        contact: StrikeContact | None,
        now_s: float,
        *,
        contact_peak_n: float | None = None,
    ) -> BControllerOutput:
        if not math.isfinite(now_s):
            raise ConfigError("now_s must be finite")
        self._last_state = state
        self._last_time_s = float(now_s)
        if self._phase in (BPhase.READY, BPhase.COMPLETE, BPhase.ABORT):
            return self._output((), self._failure)

        timeout_key = _TIMEOUT_KEY.get(self._phase)
        if timeout_key is not None:
            timeout = self.config.timeouts.get(timeout_key)
            if timeout is None:
                raise ConfigError(f"missing timeout {timeout_key}")
            deadline = self._phase_started_s + timeout
            if now_s > deadline:
                failure = (
                    EventType.RECOVERY_FAILED
                    if self._phase is BPhase.RECOVER
                    else EventType.DEADLINE_EXCEEDED
                )
                return self._abort(
                    failure,
                    {"deadline": deadline, "phase": self._phase.value},
                    now_s,
                )

        events: list[ControllerEvent] = []
        if self._phase is BPhase.OUTBOUND:
            distance = self._distance(state.position_world_m, self._observation_waypoint)
            if distance <= ARRIVAL_RADIUS_M and self._speed(state) <= ARRIVAL_SPEED_MPS:
                self._phase = BPhase.OBSERVE
                self._phase_started_s = now_s
                self._confirm_hits = 0
        elif self._phase is BPhase.OBSERVE:
            if self._plate_matches(plate, state):
                self._confirm_hits += 1
                if self._confirm_hits >= self._observation.confirm_hits:
                    yaw = yaw_from_quat_xyzw(state.orientation_world_xyzw)
                    relative = np.asarray(plate.position_world) - np.asarray(
                        state.position_world_m
                    )
                    relative_bh = world_to_bh(tuple(float(v) for v in relative), yaw)
                    events.append(
                        ControllerEvent(
                            EventType.RECOGNITION_CONFIRMED,
                            {
                                "plate_id": plate.plate_id,
                                "team": plate.team.value,
                                "confidence": plate.confidence,
                                "capture_time_s": plate.capture_time_s,
                                "relative_pose": tuple(float(v) for v in relative_bh),
                            },
                            now_s,
                        )
                    )
                    self._phase = BPhase.STRIKE
                    self._phase_started_s = now_s
                    self._strike_permission = True
            else:
                self._confirm_hits = 0
        elif self._phase is BPhase.STRIKE:
            self._strike_permission = plate.valid and pose_health.valid
            if not pose_health.valid:
                return self._abort(
                    EventType.POSE_LOST,
                    {"reason": pose_health.loss_reason.value, "age_s": pose_health.age_s or 0.0},
                    now_s,
                )
            if contact is not None:
                events.append(
                    ControllerEvent(
                        EventType.STRIKE_CONTACT,
                        {
                            "relative_velocity": contact.relative_velocity_world,
                            "normal_speed": contact.normal_speed_mps,
                            "incidence_angle": contact.incidence_deg,
                            "contact_point": contact.contact_point_world,
                            "impulse": contact.impulse_ns,
                        },
                        now_s,
                    )
                )
                evaluation = evaluate_strike(
                    contact, self._strike, self._center, self._normal
                )
                if evaluation.valid:
                    events.append(
                        ControllerEvent(
                            EventType.STRIKE_VALID,
                            {
                                "v_min_mps": self._strike.v_min_mps,
                                "incidence_max_deg": self._strike.incidence_max_deg,
                            },
                            now_s,
                        )
                    )
                    self._phase = BPhase.RECOVER
                    self._phase_started_s = now_s
                    self._strike_permission = False
                else:
                    events.append(
                        ControllerEvent(
                            EventType.STRIKE_INVALID,
                            {
                                "failed_checks": list(evaluation.failed_checks),
                                "measured_speed": contact.normal_speed_mps,
                                "measured_incidence": contact.incidence_deg,
                            },
                            now_s,
                        )
                    )
                    self._strike_attempts += 1
                    self._strike_permission = False
                    if self._strike_attempts > self._strike.retry:
                        return self._abort(
                            EventType.STRIKE_INVALID,
                            {
                                "failed_checks": list(evaluation.failed_checks),
                                "measured_speed": contact.normal_speed_mps,
                                "measured_incidence": contact.incidence_deg,
                            },
                            now_s,
                        )
                    self._phase = BPhase.OBSERVE
                    self._phase_started_s = now_s
                    self._confirm_hits = 0
        elif self._phase is BPhase.RECOVER:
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
                self._phase = BPhase.RETURN
                self._phase_started_s = now_s
                self._return_hold_start = None
        elif self._phase is BPhase.RETURN:
            speed = self._speed(state)
            if self._takeoff_yaw is not None:
                # Visual-marker precision landing: arrive overhead inside downward camera FOV.
                horiz_dist = math.hypot(
                    float(state.position_world_m[0]) - float(self._takeoff[0]),
                    float(state.position_world_m[1]) - float(self._takeoff[1]),
                )
                in_zone = horiz_dist <= RETURN_OVERHEAD_RADIUS_M and speed <= RETURN_OVERHEAD_SPEED_MPS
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
                    self._phase = BPhase.LAND
                    self._phase_started_s = now_s
                    self._return_hold_start = None
                    self._land_seated_start = None
            else:
                self._return_hold_start = None
        elif self._phase is BPhase.LAND:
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
                seated = pose_aligned and grounded
                if seated:
                    if self._land_seated_start is None:
                        self._land_seated_start = now_s
                    elif now_s - self._land_seated_start >= LAND_SEATED_HOLD_S:
                        distance = self._distance(state.position_world_m, self._takeoff)
                        events.append(
                            ControllerEvent(
                                EventType.LANDED,
                                {
                                    "position_error_m": distance,
                                    "yaw_error_deg": math.degrees(yaw_err),
                                    "contact_peak_n": (
                                        None if contact_peak_n is None else float(contact_peak_n)
                                    ),
                                    "grounded": bool(grounded),
                                    "touchdown_time_s": now_s,
                                },
                                now_s,
                            )
                        )
                        self._phase = BPhase.COMPLETE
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
                self._phase = BPhase.COMPLETE
                self._phase_started_s = now_s

        return self._output(tuple(events), None)

    def _plate_matches(self, plate: PlateReport, state: StateEstimate) -> bool:
        if not plate.valid:
            return False
        if plate.plate_id != self._target.plate_id:
            return False
        if plate.team.value != self._target.team:
            return False
        if plate.size_class.value != self._target.size_class:
            return False
        if plate.confidence < self._observation.confirm_min_confidence:
            return False
        try:
            age = plate.age_s(state.use_time_s)
        except ContractError:
            return False
        return age <= self._observation.confirm_max_age_s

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

    def _output(
        self, events: tuple[ControllerEvent, ...], failure: EventType | None
    ) -> BControllerOutput:
        mode = _PHASE_MODE[self._phase]
        is_slanted = float(self._normal[2]) > 0.20
        if self._phase is BPhase.STRIKE:
            if is_slanted:
                # Native RMUC2027 slanted upper base armor: dive straight into the slanted face center.
                waypoint = (float(self._center[0]), float(self._center[1]), float(self._center[2]))
            else:
                # Legacy vertical plate: aim 5 cm below center to clear base canopy lip.
                waypoint = (self._center[0], self._center[1], float(self._center[2]) - 0.05)
        elif self._phase is BPhase.OBSERVE:
            if is_slanted:
                waypoint = self._observation_waypoint
            else:
                waypoint = (
                    self._observation_waypoint[0],
                    self._observation_waypoint[1],
                    float(self._center[2]) - 0.05,
                )
        elif self._phase is BPhase.OUTBOUND:
            waypoint = self._observation_waypoint
            obs_horiz = math.hypot(
                self._observation_waypoint[0] - self._takeoff[0],
                self._observation_waypoint[1] - self._takeoff[1],
            )
            near_dock = self._last_state is None or math.hypot(
                self._last_state.position_world_m[0] - self._takeoff[0],
                self._last_state.position_world_m[1] - self._takeoff[1],
            ) < 0.85
            if obs_horiz > 0.85 and near_dock:
                waypoint = (
                    waypoint[0],
                    waypoint[1],
                    max(float(waypoint[2]), float(self._takeoff[2]) + 0.22),
                )
        elif self._phase is BPhase.RECOVER:
            if is_slanted:
                # Pull straight up and back along the slanted normal into clear sky above the base.
                waypoint = (
                    float(self._center[0]) + float(self._normal[0]) * 0.90,
                    float(self._center[1]) + float(self._normal[1]) * 0.90,
                    float(self._center[2]) + float(self._normal[2]) * 0.90,
                )
            else:
                waypoint = (
                    float(self._center[0]) + float(self._normal[0]) * 0.80,
                    float(self._center[1]) + float(self._normal[1]) * 0.80,
                    max(0.80, float(self._center[2]) - 0.25),
                )
        else:
            waypoint = self._takeoff
            if self._phase is BPhase.RETURN:
                if is_slanted or self._takeoff_yaw is not None:
                    # Fly fast directly overhead the dock takeoff slot (+0.34 m clearance)
                    # so the downward visual landing marker enters the camera FOV cleanly.
                    waypoint = (
                        float(self._takeoff[0]),
                        float(self._takeoff[1]),
                        float(self._takeoff[2]) + 0.34,
                    )
                elif self._last_state is not None:
                    plate_clear = (
                        (self._last_state.position_world_m[0] - self._center[0]) * self._normal[0]
                        + (self._last_state.position_world_m[1] - self._center[1]) * self._normal[1]
                    )
                    return_horiz = math.hypot(
                        self._last_state.position_world_m[0] - self._takeoff[0],
                        self._last_state.position_world_m[1] - self._takeoff[1],
                    )
                    if plate_clear < 0.85:
                        waypoint = (
                            waypoint[0],
                            waypoint[1],
                            max(0.80, float(self._center[2]) - 0.25),
                        )
                    elif return_horiz > 0.65:
                        waypoint = (
                            waypoint[0],
                            waypoint[1],
                            max(float(self._takeoff[2]) + 0.25, 2.04),
                        )
        return BControllerOutput(
            phase=self._phase,
            mode=mode,
            safe_waypoint_world=tuple(float(v) for v in waypoint),
            strike_permission=self._strike_permission,
            events=events,
            failure=failure,
        )

    def _abort(
        self,
        failure: EventType,
        payload: Mapping[str, object],
        now_s: float,
    ) -> BControllerOutput:
        self._phase = BPhase.ABORT
        self._phase_started_s = now_s
        self._strike_permission = False
        self._failure = failure
        event = ControllerEvent(failure, payload, now_s)
        return self._output((event,), failure)
