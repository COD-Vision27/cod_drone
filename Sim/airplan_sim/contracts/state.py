"""State estimate contract (mirrors Sim/schemas/state.yaml)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum

from airplan_sim.contracts.types import Quat, Vec3
from airplan_sim.core.errors import ContractError
from airplan_sim.core.math import as_finite_scalar, as_finite_vector, safe_norm
from airplan_sim.core.time import age_s, is_stale, transport_latency_s, validate_time_order


class StateSource(str, Enum):
    SIM_IDEAL = "sim_ideal"
    SIM_VISION = "sim_vision"
    FC = "fc"
    REPLAY = "replay"


@dataclass(frozen=True, slots=True)
class StateEstimate:
    """Pose/velocity/health sample with explicit capture, arrival and use times."""

    position_world_m: Vec3
    velocity_world_mps: Vec3
    orientation_world_xyzw: Quat
    angular_velocity_body_rad_s: Vec3
    height_world_z_m: float
    height_agl_down_tof_m: float | None
    height_valid: bool
    position_precision_m: float | None
    velocity_precision_mps: float | None
    source: StateSource
    capture_time_s: float
    arrival_time_s: float
    use_time_s: float
    frame_id: int
    reset_counter: int
    validity: bool
    quality: Mapping[str, float | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        position = as_finite_vector(self.position_world_m, 3, "position_world_m")
        velocity = as_finite_vector(self.velocity_world_mps, 3, "velocity_world_mps")
        orientation = as_finite_vector(
            self.orientation_world_xyzw, 4, "orientation_world_xyzw"
        )
        angular = as_finite_vector(
            self.angular_velocity_body_rad_s, 3, "angular_velocity_body_rad_s"
        )
        if safe_norm(orientation, "orientation_world_xyzw") < 1e-9:
            raise ContractError("orientation_world_xyzw has (near) zero norm")
        object.__setattr__(self, "position_world_m", tuple(float(v) for v in position))
        object.__setattr__(self, "velocity_world_mps", tuple(float(v) for v in velocity))
        object.__setattr__(
            self, "orientation_world_xyzw", tuple(float(v) for v in orientation)
        )
        object.__setattr__(
            self,
            "angular_velocity_body_rad_s",
            tuple(float(v) for v in angular),
        )

        object.__setattr__(
            self, "height_world_z_m", as_finite_scalar(self.height_world_z_m, "height_world_z_m")
        )
        if self.height_agl_down_tof_m is not None:
            object.__setattr__(
                self,
                "height_agl_down_tof_m",
                as_finite_scalar(self.height_agl_down_tof_m, "height_agl_down_tof_m"),
            )
        for name in ("position_precision_m", "velocity_precision_mps"):
            value = getattr(self, name)
            if value is not None:
                scalar = as_finite_scalar(value, name)
                if scalar < 0.0:
                    raise ContractError(f"{name} must be nonnegative")
                object.__setattr__(self, name, scalar)

        try:
            source = StateSource(self.source)
        except ValueError as exc:
            raise ContractError(f"unknown state source {self.source!r}") from exc
        object.__setattr__(self, "source", source)

        validate_time_order(self.capture_time_s, self.arrival_time_s, self.use_time_s)
        for name in ("frame_id", "reset_counter"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ContractError(f"{name} must be a nonnegative int, got {value!r}")

    def age_s(self) -> float:
        """Staleness at use: use_time - capture_time."""
        return age_s(self.capture_time_s, self.use_time_s)

    def transport_latency_s(self) -> float:
        """Transport latency: arrival_time - capture_time."""
        return transport_latency_s(self.capture_time_s, self.arrival_time_s)

    def is_fresh(self, max_age_s: float) -> bool:
        """Return True when the sample is not older than max_age_s."""
        return not is_stale(self.age_s(), max_age_s)
