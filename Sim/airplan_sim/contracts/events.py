"""Event envelope, event types and termination classification."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from airplan_sim.core.errors import ContractError
from airplan_sim.core.math import as_finite_scalar


class EventType(str, Enum):
    TAKEOFF_COMPLETE = "TAKEOFF_COMPLETE"
    RECOGNITION_CONFIRMED = "RECOGNITION_CONFIRMED"
    RECOGNITION_REJECTED = "RECOGNITION_REJECTED"
    STRIKE_WINDOW_OPEN = "STRIKE_WINDOW_OPEN"
    STRIKE_WINDOW_CLOSE = "STRIKE_WINDOW_CLOSE"
    STRIKE_CONTACT = "STRIKE_CONTACT"
    STRIKE_VALID = "STRIKE_VALID"
    STRIKE_INVALID = "STRIKE_INVALID"
    DART_DETECTED = "DART_DETECTED"
    DART_CONTACT = "DART_CONTACT"
    DART_DEFLECTED = "DART_DEFLECTED"
    PLATE_HIT = "PLATE_HIT"
    RECOVERY_OK = "RECOVERY_OK"
    RECOVERY_FAILED = "RECOVERY_FAILED"
    RETURN_REACHED = "RETURN_REACHED"
    LANDED = "LANDED"
    VIOLATION_HEADON = "VIOLATION_HEADON"
    VIOLATION_WAIT = "VIOLATION_WAIT"
    ABORT = "ABORT"
    DEADLINE_EXCEEDED = "DEADLINE_EXCEEDED"
    TIME_LIMIT = "TIME_LIMIT"
    TRAIN_STEP_LIMIT = "TRAIN_STEP_LIMIT"
    TASK_COMPLETE = "TASK_COMPLETE"
    CRASH = "CRASH"
    OUT_OF_BOUNDS = "OUT_OF_BOUNDS"
    POSE_LOST = "POSE_LOST"
    WRONG_TARGET = "WRONG_TARGET"
    DART_HIT_PLATE = "DART_HIT_PLATE"


EVENT_PAYLOAD_KEYS: dict[EventType, tuple[str, ...]] = {
    EventType.TAKEOFF_COMPLETE: ("time_s", "position_world", "fc_mode"),
    EventType.RECOGNITION_CONFIRMED: (
        "plate_id",
        "team",
        "confidence",
        "capture_time_s",
        "relative_pose",
    ),
    EventType.RECOGNITION_REJECTED: ("reason", "candidate_id", "confidence", "capture_time_s"),
    EventType.STRIKE_WINDOW_OPEN: ("mode", "geometry", "pose_health"),
    EventType.STRIKE_WINDOW_CLOSE: ("reason",),
    EventType.STRIKE_CONTACT: (
        "relative_velocity",
        "normal_speed",
        "incidence_angle",
        "contact_point",
        "impulse",
    ),
    EventType.STRIKE_VALID: ("v_min_mps", "incidence_max_deg"),
    EventType.STRIKE_INVALID: ("failed_checks", "measured_speed", "measured_incidence"),
    EventType.DART_DETECTED: ("range_m", "bearing_rad", "capture_time_s", "confidence"),
    EventType.DART_CONTACT: (
        "relative_velocity",
        "side_ratio",
        "contact_normal",
        "pre_contact_hover_s",
    ),
    EventType.DART_DEFLECTED: ("plate_miss_distance_m", "direction_change_rad", "time_s"),
    EventType.PLATE_HIT: ("hit_point", "time_s", "speed_mps"),
    EventType.RECOVERY_OK: ("recovery_time_s", "attitude", "vio_state"),
    EventType.RECOVERY_FAILED: ("reason", "attitude", "vio_state"),
    EventType.RETURN_REACHED: ("position_error_m", "speed_mps", "duration_s"),
    EventType.LANDED: ("position_error_m", "touchdown_time_s"),
    EventType.VIOLATION_HEADON: ("side_ratio", "relative_velocity", "contact_normal"),
    EventType.VIOLATION_WAIT: ("hover_time_s", "line_distance_m", "speed_mps"),
    EventType.ABORT: ("reason", "phase"),
    EventType.DEADLINE_EXCEEDED: ("deadline", "phase"),
    EventType.TIME_LIMIT: ("limit_s", "phase"),
    EventType.TRAIN_STEP_LIMIT: ("limit_steps", "phase"),
    EventType.TASK_COMPLETE: ("task", "time_s"),
    EventType.CRASH: ("impact_speed", "contact_point"),
    EventType.OUT_OF_BOUNDS: ("position_world", "boundary"),
    EventType.POSE_LOST: ("reason", "age_s"),
    EventType.WRONG_TARGET: ("confirmed_id", "expected_id"),
    EventType.DART_HIT_PLATE: ("hit_point", "time_s", "speed_mps"),
}

TERMINATED_EVENTS = frozenset(
    {
        EventType.TASK_COMPLETE,
        EventType.CRASH,
        EventType.OUT_OF_BOUNDS,
        EventType.POSE_LOST,
        EventType.WRONG_TARGET,
        EventType.STRIKE_INVALID,
        EventType.DART_HIT_PLATE,
        EventType.RECOVERY_FAILED,
        EventType.ABORT,
        EventType.DEADLINE_EXCEEDED,
    }
)
TRUNCATED_EVENTS = frozenset({EventType.TIME_LIMIT, EventType.TRAIN_STEP_LIMIT})


@dataclass(frozen=True, slots=True)
class ControllerEvent:
    """A task event before episode-envelope hashes are attached."""

    event: EventType
    payload: Mapping[str, object]
    t_s: float


@dataclass(frozen=True, slots=True)
class Event:
    """One structured episode event."""

    episode_id: str
    t_s: float
    frame_id: int
    task: str
    phase: str
    mode: str
    event: EventType
    payload: Mapping[str, object]
    config_hash: str
    schema_id: str
    policy_hash: str
    asset_hashes: Mapping[str, str] | None = None
    protection_reason: str | None = None

    def __post_init__(self) -> None:
        try:
            event_type = EventType(self.event)
        except ValueError as exc:
            raise ContractError(f"unknown event type {self.event!r}") from exc
        object.__setattr__(self, "event", event_type)
        for name in (
            "episode_id",
            "task",
            "phase",
            "mode",
            "config_hash",
            "schema_id",
            "policy_hash",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ContractError(f"{name} must be a nonempty string")
        object.__setattr__(self, "t_s", as_finite_scalar(self.t_s, "t_s"))
        if not isinstance(self.frame_id, int) or self.frame_id < 0:
            raise ContractError("frame_id must be a nonnegative int")
        if not isinstance(self.payload, Mapping):
            raise ContractError("payload must be a mapping")
        missing = set(EVENT_PAYLOAD_KEYS[event_type]) - set(self.payload)
        if missing:
            raise ContractError(f"{event_type.value} payload missing {sorted(missing)}")
        if self.asset_hashes is not None and not isinstance(self.asset_hashes, Mapping):
            raise ContractError("asset_hashes must be a mapping or None")
        try:
            payload = dict(self.payload)
        except (TypeError, ValueError) as exc:
            raise ContractError("payload must be a simple mapping") from exc
        object.__setattr__(self, "payload", payload)

    def is_terminated(self) -> bool:
        return self.event in TERMINATED_EVENTS

    def is_truncated(self) -> bool:
        return self.event in TRUNCATED_EVENTS

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready dictionary with enum values resolved."""
        result: dict[str, object] = {
            "episode_id": self.episode_id,
            "t_s": self.t_s,
            "frame_id": self.frame_id,
            "task": self.task,
            "phase": self.phase,
            "mode": self.mode,
            "event": self.event.value,
            "payload": dict(self.payload),
            "config_hash": self.config_hash,
            "schema_id": self.schema_id,
            "policy_hash": self.policy_hash,
        }
        if self.asset_hashes is not None:
            result["asset_hashes"] = dict(self.asset_hashes)
        if self.protection_reason is not None:
            result["protection_reason"] = self.protection_reason
        return result
