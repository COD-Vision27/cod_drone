"""Pure geometric strike detection for the simulation backend."""

from __future__ import annotations

import math

import numpy as np

from airplan_sim.contracts.state import StateEstimate
from airplan_sim.contracts.types import Vec3
from airplan_sim.core.errors import ContractError
from airplan_sim.core.math import as_finite_scalar, as_finite_vector
from airplan_sim.mission.b_strike import StrikeContact


def detect_strike_contact(
    state: StateEstimate,
    plate_center_world: Vec3,
    plate_normal_world: Vec3,
    hit_rect_m: tuple[float, float],
    *,
    v_min_mps: float = 2.0,
    incidence_max_deg: float = 15.0,
    max_plane_distance_m: float = 0.08,
    velocity_world_mps: Vec3 | None = None,
) -> StrikeContact | None:
    """Return a StrikeContact when the body crosses the plate face fast enough.

    This is a simulation-side geometric decision; it does not claim that the
    contact sensor identified the plate. The optional velocity override lets the
    caller use the pre-impact velocity when PhysX has already reduced the
    post-step velocity.
    """
    if not isinstance(state, StateEstimate):
        raise ContractError("state must be a StateEstimate")
    if not state.validity:
        return None
    center = as_finite_vector(plate_center_world, 3, "plate_center_world")
    normal = np.asarray(
        as_finite_vector(plate_normal_world, 3, "plate_normal_world"), dtype=float
    )
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm < 1e-9:
        raise ContractError("plate_normal_world has (near) zero norm")
    normal = normal / normal_norm
    width = as_finite_scalar(hit_rect_m[0], "hit_rect_m[0]")
    height = as_finite_scalar(hit_rect_m[1], "hit_rect_m[1]")
    if width <= 0.0 or height <= 0.0:
        raise ContractError("hit_rect_m must be positive")
    minimum_speed = as_finite_scalar(v_min_mps, "v_min_mps")
    incidence_limit = as_finite_scalar(incidence_max_deg, "incidence_max_deg")
    plane_limit = as_finite_scalar(max_plane_distance_m, "max_plane_distance_m")
    if minimum_speed < 0.0 or incidence_limit < 0.0 or plane_limit <= 0.0:
        raise ContractError("strike thresholds must be nonnegative")

    position = np.asarray(state.position_world_m, dtype=float)
    velocity_source = state.velocity_world_mps if velocity_world_mps is None else velocity_world_mps
    velocity = as_finite_vector(velocity_source, 3, "velocity_world_mps")
    delta = position - center
    plane_distance = float(np.dot(delta, normal))
    if abs(plane_distance) > plane_limit:
        return None

    tangent = np.cross(np.array([0.0, 0.0, 1.0]), normal)
    if float(np.linalg.norm(tangent)) < 1e-6:
        tangent = np.array([0.0, 1.0, 0.0])
    tangent = tangent / np.linalg.norm(tangent)
    bitangent = np.cross(normal, tangent)
    lateral = abs(float(np.dot(delta, tangent)))
    vertical = abs(float(np.dot(delta, bitangent)))
    if lateral > width / 2.0 or vertical > height / 2.0:
        return None

    speed = float(np.linalg.norm(velocity))
    if speed < 1e-9:
        return None
    normal_speed = -float(np.dot(velocity, normal))
    if normal_speed <= minimum_speed:
        return None
    incidence = math.degrees(math.acos(max(-1.0, min(1.0, normal_speed / speed))))
    if incidence > incidence_limit:
        return None

    contact_point = position - normal * plane_distance
    return StrikeContact(
        t_s=state.use_time_s,
        relative_velocity_world=tuple(float(v) for v in velocity),
        normal_speed_mps=normal_speed,
        incidence_deg=incidence,
        contact_point_world=tuple(float(v) for v in contact_point),
        impulse_ns=0.0,
    )
