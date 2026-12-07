"""Action contract and normalized-action to physical-command mapping."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from airplan_sim.core.errors import ContractError
from airplan_sim.core.math import as_finite_scalar, as_finite_vector


class ActionMode(str, Enum):
    NAV_TRAIN = "NAV_TRAIN"
    NAV_FLIGHT = "NAV_FLIGHT"
    OBSERVE = "OBSERVE"
    STRIKE = "STRIKE"
    INTERCEPT = "INTERCEPT"
    RECOVER = "RECOVER"
    RETURN = "RETURN"


@dataclass(frozen=True, slots=True)
class ModeLimits:
    v_fwd_max_mps: float
    v_lat_max_mps: float
    yaw_max_rad_s: float
    v_combined_max_mps: float

    def __post_init__(self) -> None:
        for name in (
            "v_fwd_max_mps",
            "v_lat_max_mps",
            "yaw_max_rad_s",
            "v_combined_max_mps",
        ):
            value = as_finite_scalar(getattr(self, name), name)
            if value < 0.0:
                raise ContractError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)


MODE_LIMITS: dict[ActionMode, ModeLimits] = {
    ActionMode.NAV_TRAIN: ModeLimits(4.0, 1.0, 1.5, 4.0),
    ActionMode.NAV_FLIGHT: ModeLimits(0.5, 0.25, 0.6, 0.5),
    ActionMode.OBSERVE: ModeLimits(0.8, 0.4, 0.6, 0.8),
    ActionMode.STRIKE: ModeLimits(3.0, 0.8, 0.6, 3.0),
    ActionMode.INTERCEPT: ModeLimits(6.0, 2.0, 1.5, 6.0),
    ActionMode.RECOVER: ModeLimits(0.8, 0.5, 0.6, 0.8),
    ActionMode.RETURN: ModeLimits(4.0, 1.0, 1.5, 4.0),
}

FLIGHT_FIRST = ModeLimits(0.5, 0.25, 0.6, 0.5)
FLIGHT_FIRST_VERTICAL_SPEED_MAX_MPS = 0.25


def _limits(mode: ActionMode | str) -> ModeLimits:
    try:
        key = ActionMode(mode)
    except ValueError as exc:
        raise ContractError(f"unknown action mode {mode!r}") from exc
    return MODE_LIMITS[key]


def map_action(raw_action, mode: ActionMode | str) -> np.ndarray:
    """Map a 3-dim normalized action to ``[v_fwd, v_lat, yaw_rate]``.

    ``v_fwd`` uses ``clip(a0, 0, 1)``; lateral and yaw are symmetric.
    The forward/lateral pair is scaled equally when it exceeds the mode cap.
    """
    action = as_finite_vector(raw_action, 3, "raw_action")
    if np.any(action < -1.0 - 1e-9) or np.any(action > 1.0 + 1e-9):
        raise ContractError(f"raw_action must be in [-1, 1], got {action}")
    action = np.clip(action, -1.0, 1.0)
    limits = _limits(mode)
    v_fwd = float(np.clip(action[0], 0.0, 1.0)) * limits.v_fwd_max_mps
    v_lat = float(action[1]) * limits.v_lat_max_mps
    yaw = float(action[2]) * limits.yaw_max_rad_s
    horizontal = math.hypot(v_fwd, v_lat)
    if horizontal > limits.v_combined_max_mps:
        scale = limits.v_combined_max_mps / horizontal
        v_fwd *= scale
        v_lat *= scale
    return np.array([v_fwd, v_lat, yaw], dtype=float)


def encode_executed_action(
    v_fwd_mps: float,
    v_lat_mps: float,
    yaw_rad_s: float,
    mode: ActionMode | str,
) -> tuple[float, float, float]:
    """Inverse-scale an executed command for the observation history."""
    limits = _limits(mode)
    forward = as_finite_scalar(v_fwd_mps, "v_fwd_mps")
    lateral = as_finite_scalar(v_lat_mps, "v_lat_mps")
    yaw = as_finite_scalar(yaw_rad_s, "yaw_rad_s")
    return (
        float(np.clip(forward / limits.v_fwd_max_mps, 0.0, 1.0)),
        float(np.clip(lateral / limits.v_lat_max_mps, -1.0, 1.0)),
        float(np.clip(yaw / limits.yaw_max_rad_s, -1.0, 1.0)),
    )
