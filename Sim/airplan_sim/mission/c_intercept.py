"""Task C dart contact, intercept geometry and deflection evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from airplan_sim.config.schema import InterceptConfig
from airplan_sim.contracts.types import Vec3
from airplan_sim.core.errors import ContractError
from airplan_sim.core.math import as_finite_scalar, as_finite_vector


@dataclass(frozen=True, slots=True)
class DartContact:
    """One drone-dart physical contact, with pre-contact velocities."""

    t_s: float
    drone_velocity_world: Vec3
    dart_velocity_world: Vec3
    relative_velocity_world: Vec3
    contact_normal_world: Vec3
    side_ratio: float
    active_speed_mps: float
    pre_contact_hover_s: float
    contact_point_world: Vec3
    impulse_ns: float
    impact_angular_speed_rad_s: float = 0.0
    is_wake_deflection: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "t_s", as_finite_scalar(self.t_s, "t_s"))
        for name in (
            "drone_velocity_world",
            "dart_velocity_world",
            "relative_velocity_world",
            "contact_normal_world",
            "contact_point_world",
        ):
            object.__setattr__(
                self,
                name,
                tuple(
                    float(v)
                    for v in as_finite_vector(getattr(self, name), 3, name)
                ),
            )
        for name in (
            "side_ratio",
            "active_speed_mps",
            "pre_contact_hover_s",
            "impulse_ns",
            "impact_angular_speed_rad_s",
        ):
            value = as_finite_scalar(getattr(self, name), name)
            if value < 0.0:
                raise ContractError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "is_wake_deflection", bool(self.is_wake_deflection))


@dataclass(frozen=True, slots=True)
class InterceptEvaluation:
    valid: bool
    failed_checks: tuple[str, ...]
    head_on: bool
    wait_violation: bool


@dataclass(frozen=True, slots=True)
class DartDeflection:
    """Post-contact dart outcome relative to the protected plate."""

    deflected: bool
    plate_hit: bool
    min_plate_distance_m: float | None
    direction_change_rad: float
    elapsed_s: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "elapsed_s", as_finite_scalar(self.elapsed_s, "elapsed_s"))
        object.__setattr__(
            self,
            "direction_change_rad",
            as_finite_scalar(self.direction_change_rad, "direction_change_rad"),
        )
        if self.min_plate_distance_m is not None:
            value = as_finite_scalar(self.min_plate_distance_m, "min_plate_distance_m")
            if value < 0.0:
                raise ContractError("min_plate_distance_m must be nonnegative")
            object.__setattr__(self, "min_plate_distance_m", value)


def side_ratio(drone_velocity: Vec3, dart_velocity: Vec3) -> float:
    """Return the drone speed component lateral to the dart direction / speed."""
    v_p = np.asarray(as_finite_vector(drone_velocity, 3, "drone_velocity"), dtype=float)
    v_d = np.asarray(as_finite_vector(dart_velocity, 3, "dart_velocity"), dtype=float)
    speed = float(np.linalg.norm(v_p))
    dart_speed = float(np.linalg.norm(v_d))
    if dart_speed < 1e-9:
        raise ContractError("dart_velocity must be nonzero")
    if speed < 1e-9:
        return 0.0
    unit = v_d / dart_speed
    along = float(np.dot(v_p, unit))
    lateral = v_p - along * unit
    return float(np.linalg.norm(lateral) / speed)


def evaluate_intercept(
    contact: DartContact, config: InterceptConfig
) -> InterceptEvaluation:
    """Check active speed, side approach and pre-contact waiting."""
    failures: list[str] = []
    v_p = np.asarray(contact.drone_velocity_world, dtype=float)
    v_d = np.asarray(contact.dart_velocity_world, dtype=float)
    dart_speed = float(np.linalg.norm(v_d))
    if dart_speed < 1e-9:
        raise ContractError("dart velocity must be nonzero at contact")
    unit_d = v_d / dart_speed
    side = (
        contact.side_ratio
        if math.isfinite(contact.side_ratio)
        else side_ratio(contact.drone_velocity_world, contact.dart_velocity_world)
    )
    active_speed = float(np.linalg.norm(v_p))
    along = float(np.dot(v_p, unit_d))
    head_on = along < 0.0 and side < config.approach_side_ratio_min
    wait_violation = contact.pre_contact_hover_s > config.wait_time_max_s

    if active_speed < config.active_speed_min_mps:
        failures.append("active_speed")
    if side < config.approach_side_ratio_min:
        failures.append("side_ratio")
    if head_on:
        failures.append("head_on")
    if wait_violation:
        failures.append("wait")
    # Sim2Real micro150 survivability hard redlines on physical contact (non-contact downwash
    # wake deflections impart zero rigid-body shock to the airframe).
    if not contact.is_wake_deflection:
        rel_speed = float(np.linalg.norm(np.asarray(contact.relative_velocity_world, dtype=float)))
        if (
            config.max_impact_impulse_ns is not None
            and contact.impulse_ns > config.max_impact_impulse_ns
        ):
            failures.append("impulse_limit")
        if (
            config.max_impact_rel_speed_mps is not None
            and rel_speed > config.max_impact_rel_speed_mps
        ):
            failures.append("rel_speed_limit")
        if (
            config.max_impact_angular_speed_rad_s is not None
            and contact.impact_angular_speed_rad_s > config.max_impact_angular_speed_rad_s
        ):
            failures.append("angular_speed_limit")
    return InterceptEvaluation(
        valid=not failures,
        failed_checks=tuple(failures),
        head_on=head_on,
        wait_violation=wait_violation,
    )


def point_plate_distance(
    point_world: Vec3,
    plate_center_world: Vec3,
    plate_normal_world: Vec3,
    hit_rect_m: tuple[float, float],
) -> float:
    """Shortest distance from a point to the plate's hit rectangle (not the plane)."""
    point = np.asarray(as_finite_vector(point_world, 3, "point_world"), dtype=float)
    center = np.asarray(
        as_finite_vector(plate_center_world, 3, "plate_center_world"), dtype=float
    )
    normal = np.asarray(
        as_finite_vector(plate_normal_world, 3, "plate_normal_world"), dtype=float
    )
    norm = float(np.linalg.norm(normal))
    if norm < 1e-9:
        raise ContractError("plate normal has (near) zero norm")
    normal = normal / norm
    tangent = np.cross(np.array([0.0, 0.0, 1.0]), normal)
    if float(np.linalg.norm(tangent)) < 1e-6:
        tangent = np.array([0.0, 1.0, 0.0])
    tangent = tangent / np.linalg.norm(tangent)
    bitangent = np.cross(normal, tangent)
    width = as_finite_scalar(hit_rect_m[0], "hit_rect_m[0]")
    height = as_finite_scalar(hit_rect_m[1], "hit_rect_m[1]")
    if width <= 0.0 or height <= 0.0:
        raise ContractError("hit_rect_m must be positive")
    delta = point - center
    plane = abs(float(np.dot(delta, normal)))
    lateral = max(abs(float(np.dot(delta, tangent))) - width / 2.0, 0.0)
    vertical = max(abs(float(np.dot(delta, bitangent))) - height / 2.0, 0.0)
    return math.sqrt(lateral * lateral + vertical * vertical + plane * plane)


def direction_change_angle(before: Vec3, after: Vec3) -> float:
    """Angle in radians between two nonzero velocity directions."""
    first = np.asarray(as_finite_vector(before, 3, "before"), dtype=float)
    second = np.asarray(as_finite_vector(after, 3, "after"), dtype=float)
    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    if first_norm < 1e-9 or second_norm < 1e-9:
        return 0.0
    cosine = float(np.clip(np.dot(first, second) / (first_norm * second_norm), -1.0, 1.0))
    return math.acos(cosine)
