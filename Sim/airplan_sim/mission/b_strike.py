"""Task B strike contact evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from airplan_sim.config.schema import StrikeConfig
from airplan_sim.contracts.types import Vec3
from airplan_sim.core.errors import ContractError
from airplan_sim.core.math import as_finite_scalar, as_finite_vector


@dataclass(frozen=True, slots=True)
class StrikeContact:
    t_s: float
    relative_velocity_world: Vec3
    normal_speed_mps: float
    incidence_deg: float
    contact_point_world: Vec3
    impulse_ns: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "t_s", as_finite_scalar(self.t_s, "t_s"))
        object.__setattr__(
            self,
            "relative_velocity_world",
            tuple(
                float(v)
                for v in as_finite_vector(
                    self.relative_velocity_world, 3, "relative_velocity_world"
                )
            ),
        )
        object.__setattr__(
            self,
            "contact_point_world",
            tuple(
                float(v)
                for v in as_finite_vector(
                    self.contact_point_world, 3, "contact_point_world"
                )
            ),
        )
        object.__setattr__(
            self,
            "normal_speed_mps",
            as_finite_scalar(self.normal_speed_mps, "normal_speed_mps"),
        )
        object.__setattr__(
            self, "incidence_deg", as_finite_scalar(self.incidence_deg, "incidence_deg")
        )
        impulse = as_finite_scalar(self.impulse_ns, "impulse_ns")
        if impulse < 0.0:
            raise ContractError("impulse_ns must be nonnegative")
        object.__setattr__(self, "impulse_ns", impulse)


@dataclass(frozen=True, slots=True)
class StrikeEvaluation:
    valid: bool
    failed_checks: tuple[str, ...]


def _normal_basis(normal: Vec3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unit = np.asarray(normal, dtype=float)
    length = float(np.linalg.norm(unit))
    if length < 1e-9:
        raise ContractError("plate normal has (near) zero norm")
    unit = unit / length
    tangent = np.cross(np.array([0.0, 0.0, 1.0]), unit)
    if float(np.linalg.norm(tangent)) < 1e-6:
        tangent = np.array([0.0, 1.0, 0.0])
    tangent = tangent / np.linalg.norm(tangent)
    bitangent = np.cross(unit, tangent)
    return unit, tangent, bitangent


def evaluate_strike(
    contact: StrikeContact,
    config: StrikeConfig,
    plate_center: Vec3,
    plate_normal: Vec3,
) -> StrikeEvaluation:
    """Check speed, incidence and contact point against the plate rectangle."""
    failures: list[str] = []
    if contact.normal_speed_mps <= config.v_min_mps:
        failures.append("normal_speed")
    if contact.incidence_deg > config.incidence_max_deg:
        failures.append("incidence")
    _, tangent, bitangent = _normal_basis(plate_normal)
    center = np.asarray(plate_center, dtype=float)
    point = np.asarray(contact.contact_point_world, dtype=float)
    delta = point - center
    lateral = abs(float(np.dot(delta, tangent)))
    vertical = abs(float(np.dot(delta, bitangent)))
    width, height = config.contact_rect_m
    if lateral > width / 2.0 or vertical > height / 2.0:
        failures.append("contact_point")
    return StrikeEvaluation(valid=not failures, failed_checks=tuple(failures))
