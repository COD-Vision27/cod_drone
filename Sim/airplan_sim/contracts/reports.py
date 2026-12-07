"""Plate, dart and pose-health report contracts (mirrors Sim/schemas/reports.yaml)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from airplan_sim.contracts.types import Vec3
from airplan_sim.core.errors import ContractError
from airplan_sim.core.math import as_finite_scalar, as_finite_vector, normalize
from airplan_sim.core.time import age_s, transport_latency_s


class Team(str, Enum):
    RED = "red"
    BLUE = "blue"
    UNKNOWN = "unknown"


class SizeClass(str, Enum):
    SMALL = "small"
    LARGE = "large"
    UNKNOWN = "unknown"


class ReportSource(str, Enum):
    SIM_IDEAL = "sim_ideal"
    SIM_VISION = "sim_vision"


class LossReason(str, Enum):
    NONE = "none"
    TIMEOUT = "timeout"
    DISAGREEMENT = "disagreement"
    RESET = "reset"
    OUTLIER = "outlier"


def _enum_value(enum_type, value, name: str):
    try:
        return enum_type(value)
    except ValueError as exc:
        raise ContractError(f"unknown {name} {value!r}") from exc


@dataclass(frozen=True, slots=True)
class PlateReport:
    """One armor-plate observation."""

    plate_id: int
    team: Team
    size_class: SizeClass
    position_world: Vec3
    normal_world: Vec3
    confidence: float
    capture_time_s: float
    valid: bool
    source: ReportSource
    arrival_time_s: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.plate_id, int) or not 0 <= self.plate_id <= 5:
            raise ContractError(f"plate_id must be 0-5, got {self.plate_id!r}")
        if self.valid and self.plate_id == 0:
            raise ContractError("a valid plate report needs plate_id 1-5")
        object.__setattr__(self, "team", _enum_value(Team, self.team, "team"))
        object.__setattr__(
            self, "size_class", _enum_value(SizeClass, self.size_class, "size_class")
        )
        object.__setattr__(
            self, "source", _enum_value(ReportSource, self.source, "source")
        )
        position = as_finite_vector(self.position_world, 3, "position_world")
        normal = as_finite_vector(self.normal_world, 3, "normal_world")
        if self.valid:
            normal = normalize(normal, "normal_world")
        object.__setattr__(self, "position_world", tuple(float(v) for v in position))
        object.__setattr__(self, "normal_world", tuple(float(v) for v in normal))
        confidence = as_finite_scalar(self.confidence, "confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ContractError(f"confidence must be in [0, 1], got {confidence}")
        object.__setattr__(self, "confidence", confidence)
        capture = as_finite_scalar(self.capture_time_s, "capture_time_s")
        object.__setattr__(self, "capture_time_s", capture)
        if self.arrival_time_s is not None:
            arrival = as_finite_scalar(self.arrival_time_s, "arrival_time_s")
            transport_latency_s(capture, arrival)
            object.__setattr__(self, "arrival_time_s", arrival)

    def age_s(self, use_time_s: float) -> float:
        """Staleness at use: use_time - capture_time."""
        return age_s(self.capture_time_s, use_time_s)

    def transport_latency_s(self) -> float | None:
        """Transport latency, when an arrival time is present."""
        if self.arrival_time_s is None:
            return None
        return transport_latency_s(self.capture_time_s, self.arrival_time_s)


@dataclass(frozen=True, slots=True)
class DartReport:
    """One dart observation."""

    position_world: Vec3
    velocity_world: Vec3
    confidence: float
    capture_time_s: float
    valid: bool
    source: ReportSource
    arrival_time_s: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "source", _enum_value(ReportSource, self.source, "source")
        )
        position = as_finite_vector(self.position_world, 3, "position_world")
        velocity = as_finite_vector(self.velocity_world, 3, "velocity_world")
        object.__setattr__(self, "position_world", tuple(float(v) for v in position))
        object.__setattr__(self, "velocity_world", tuple(float(v) for v in velocity))
        confidence = as_finite_scalar(self.confidence, "confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ContractError(f"confidence must be in [0, 1], got {confidence}")
        object.__setattr__(self, "confidence", confidence)
        capture = as_finite_scalar(self.capture_time_s, "capture_time_s")
        object.__setattr__(self, "capture_time_s", capture)
        if self.arrival_time_s is not None:
            arrival = as_finite_scalar(self.arrival_time_s, "arrival_time_s")
            transport_latency_s(capture, arrival)
            object.__setattr__(self, "arrival_time_s", arrival)

    def age_s(self, use_time_s: float) -> float:
        """Staleness at use: use_time - capture_time."""
        return age_s(self.capture_time_s, use_time_s)

    def transport_latency_s(self) -> float | None:
        """Transport latency, when an arrival time is present."""
        if self.arrival_time_s is None:
            return None
        return transport_latency_s(self.capture_time_s, self.arrival_time_s)


@dataclass(frozen=True, slots=True)
class PoseHealth:
    """Pose trust for protection and mission decisions."""

    valid: bool
    age_s: float | None
    precision_m: float | None
    loss_reason: LossReason
    drift_m_sim_only: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "loss_reason", _enum_value(LossReason, self.loss_reason, "loss_reason")
        )
        for name in ("age_s", "precision_m", "drift_m_sim_only"):
            value = getattr(self, name)
            if value is not None:
                scalar = as_finite_scalar(value, name)
                if scalar < 0.0:
                    raise ContractError(f"{name} must be nonnegative")
                object.__setattr__(self, name, scalar)


@dataclass(frozen=True, slots=True)
class ObserverOutput:
    """Observer result for one frame."""

    plate: PlateReport
    dart: DartReport
    pose_health: PoseHealth
    frame_id: int
    capture_time_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.plate, PlateReport):
            raise ContractError("plate must be a PlateReport")
        if not isinstance(self.dart, DartReport):
            raise ContractError("dart must be a DartReport")
        if not isinstance(self.pose_health, PoseHealth):
            raise ContractError("pose_health must be a PoseHealth")
        if not isinstance(self.frame_id, int) or self.frame_id < 0:
            raise ContractError("frame_id must be a nonnegative int")
        object.__setattr__(
            self, "capture_time_s", as_finite_scalar(self.capture_time_s, "capture_time_s")
        )
