"""Small finite-value, clipping, normalization and angle helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from airplan_sim.core.errors import ContractError


def as_finite_scalar(value: float, name: str) -> float:
    """Return a finite Python float or raise ContractError."""
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(scalar):
        raise ContractError(f"{name} must be finite, got {scalar!r}")
    return scalar


def as_finite_vector(values: Sequence[float], length: int, name: str) -> np.ndarray:
    """Return a finite float64 vector with exactly ``length`` elements."""
    if length <= 0:
        raise ContractError(f"{name}: length must be positive")
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{name} must be a numeric sequence") from exc
    if array.ndim != 1 or array.shape[0] != length:
        raise ContractError(f"{name} must have length {length}, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ContractError(f"{name} contains NaN or Inf")
    return array


def clip_scalar(value: float, low: float, high: float, name: str = "value") -> float:
    """Clip a finite scalar to ``[low, high]``."""
    lo = as_finite_scalar(low, f"{name}.low")
    hi = as_finite_scalar(high, f"{name}.high")
    if lo > hi:
        raise ContractError(f"{name}: low {lo} > high {hi}")
    scalar = as_finite_scalar(value, name)
    return max(lo, min(hi, scalar))


def clip_array(
    values: Sequence[float],
    low: float,
    high: float,
    name: str = "values",
) -> np.ndarray:
    """Clip a finite array to ``[low, high]``."""
    lo = as_finite_scalar(low, f"{name}.low")
    hi = as_finite_scalar(high, f"{name}.high")
    if lo > hi:
        raise ContractError(f"{name}: low {lo} > high {hi}")
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ContractError(f"{name} contains NaN or Inf")
    return np.clip(array, lo, hi)


def safe_norm(values: Sequence[float], name: str = "vector") -> float:
    """Return the Euclidean norm of a finite vector."""
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ContractError(f"{name} contains NaN or Inf")
    return float(np.linalg.norm(array))


def normalize(values: Sequence[float], name: str = "vector") -> np.ndarray:
    """Return a unit vector; reject zero or non-finite vectors."""
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ContractError(f"{name} contains NaN or Inf")
    norm = float(np.linalg.norm(array))
    if norm < 1e-9:
        raise ContractError(f"{name} has (near) zero norm")
    return array / norm


def wrap_angle(angle_rad: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""
    angle = as_finite_scalar(angle_rad, "angle_rad")
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
