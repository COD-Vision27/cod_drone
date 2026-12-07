"""Coordinate frames and conversions.

Conventions:
- world: Z up, right-handed.
- body: FLU (x forward, y left, z up); orientation quaternion maps body to world.
- bh: heading-aligned horizontal frame; x along the heading, y left, z up.
"""

from __future__ import annotations

import math

import numpy as np

from airplan_sim.core.errors import ContractError
from airplan_sim.core.math import as_finite_vector, normalize


def quat_xyzw_to_matrix(quat_xyzw: tuple[float, float, float, float]) -> np.ndarray:
    """Return ``R_world_body`` for an xyzw quaternion."""
    q = as_finite_vector(quat_xyzw, 4, "orientation_world_xyzw")
    norm = float(np.linalg.norm(q))
    if norm < 1e-9:
        raise ContractError("orientation quaternion has (near) zero norm")
    x, y, z, w = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def yaw_from_quat_xyzw(quat_xyzw: tuple[float, float, float, float]) -> float:
    """Return the heading yaw of body +X in the world horizontal plane."""
    rotation = quat_xyzw_to_matrix(quat_xyzw)
    forward = rotation[:, 0]
    horizontal = float(math.hypot(forward[0], forward[1]))
    if horizontal < 1e-9:
        raise ContractError("body +X is vertical; heading yaw is undefined")
    return math.atan2(forward[1], forward[0])


def rotation_world_bh(yaw_rad: float) -> np.ndarray:
    """Return ``R_world_bh`` for a heading yaw (positive left)."""
    yaw = float(yaw_rad)
    if not math.isfinite(yaw):
        raise ContractError("yaw_rad must be finite")
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def world_to_bh(vector_world: tuple[float, float, float], yaw_rad: float) -> np.ndarray:
    """Rotate a world vector into the heading horizontal frame."""
    vector = as_finite_vector(vector_world, 3, "vector_world")
    return rotation_world_bh(yaw_rad).T @ vector


def bh_to_world(vector_bh: tuple[float, float, float], yaw_rad: float) -> np.ndarray:
    """Rotate a heading-frame vector into the world frame."""
    vector = as_finite_vector(vector_bh, 3, "vector_bh")
    return rotation_world_bh(yaw_rad) @ vector


def body_to_world(
    vector_body: tuple[float, float, float],
    orientation_world_xyzw: tuple[float, float, float, float],
) -> np.ndarray:
    """Rotate a body-frame vector into the world frame."""
    vector = as_finite_vector(vector_body, 3, "vector_body")
    return quat_xyzw_to_matrix(orientation_world_xyzw) @ vector


def world_to_body(
    vector_world: tuple[float, float, float],
    orientation_world_xyzw: tuple[float, float, float, float],
) -> np.ndarray:
    """Rotate a world vector into the body frame."""
    vector = as_finite_vector(vector_world, 3, "vector_world")
    return quat_xyzw_to_matrix(orientation_world_xyzw).T @ vector


def unit_normal(vector: tuple[float, float, float], name: str = "normal") -> np.ndarray:
    """Return a normalized 3-vector."""
    return normalize(as_finite_vector(vector, 3, name), name)
