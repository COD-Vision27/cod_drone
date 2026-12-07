"""Deterministic safety gate: mode limits, strike window and near-obstacle stop."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from airplan_sim.contracts.action import ActionMode, map_action
from airplan_sim.contracts.reports import PoseHealth
from airplan_sim.core.errors import ContractError


class SafetyReason(str, Enum):
    NONE = "none"
    MODE_LIMIT = "mode_limit"
    STRIKE_WINDOW_CLOSED = "strike_window_closed"
    POSE_LOST = "pose_lost"
    FRONT_TOF_STOP = "front_tof_stop"
    SECTOR_STOP = "sector_stop"


@dataclass(frozen=True, slots=True)
class SafetyInput:
    raw_action: tuple[float, float, float]
    mode: ActionMode
    strike_permission: bool
    pose_health: PoseHealth
    front_tof_distance_m: float | None
    front_tof_valid: bool
    target_plate_in_front: bool
    sector_distance_m: tuple[float, ...]
    sector_valid: tuple[bool, ...]
    sim_target_plate_exemption: bool = False
    sim_landing_zone_exemption: bool = False
    sim_dart_exemption: bool = False


@dataclass(frozen=True, slots=True)
class SafetyOutput:
    executed_action: np.ndarray
    reason: SafetyReason
    strike_window_open: bool


class SafetyGate:
    """Pure gate used before the backend; it never reads simulation truth."""

    def __init__(self, front_stop_m: float = 0.4, sector_stop_m: float = 0.5) -> None:
        if not math.isfinite(front_stop_m) or front_stop_m <= 0.0:
            raise ContractError("front_stop_m must be positive")
        if not math.isfinite(sector_stop_m) or sector_stop_m <= 0.0:
            raise ContractError("sector_stop_m must be positive")
        self.front_stop_m = float(front_stop_m)
        self.sector_stop_m = float(sector_stop_m)

    def apply(self, inputs: SafetyInput) -> SafetyOutput:
        try:
            mode = ActionMode(inputs.mode)
        except ValueError as exc:
            raise ContractError(f"unknown action mode {inputs.mode!r}") from exc
        if len(inputs.sector_distance_m) != 24 or len(inputs.sector_valid) != 24:
            raise ContractError("safety gate expects 24 sectors")
        if any(not math.isfinite(float(value)) for value in inputs.sector_distance_m):
            raise ContractError("sector distances must be finite")

        reason = SafetyReason.NONE
        window = inputs.strike_permission and inputs.pose_health.valid
        if mode in (ActionMode.STRIKE, ActionMode.INTERCEPT) and not inputs.strike_permission:
            mode = ActionMode.OBSERVE
            reason = SafetyReason.STRIKE_WINDOW_CLOSED
            window = False
        if not inputs.pose_health.valid:
            return SafetyOutput(
                executed_action=np.zeros(3, dtype=float),
                reason=SafetyReason.POSE_LOST,
                strike_window_open=False,
            )
        target_exempt = inputs.sim_target_plate_exemption and inputs.target_plate_in_front
        clearance_exempt = (
            target_exempt
            or inputs.sim_landing_zone_exemption
            or inputs.sim_dart_exemption
        )
        action = map_action(inputs.raw_action, mode)
        if (
            not clearance_exempt
            and inputs.front_tof_valid
            and inputs.front_tof_distance_m is not None
            and inputs.front_tof_distance_m < self.front_stop_m
            and not inputs.target_plate_in_front
        ):
            # Stop all translation (v_fwd=0, v_lat=0) while allowing in-place yaw rotation
            # so a symmetric quadrotor can turn away from a close obstacle instead of deadlocking.
            return SafetyOutput(
                executed_action=np.array([0.0, 0.0, float(action[2])], dtype=float),
                reason=SafetyReason.FRONT_TOF_STOP,
                strike_window_open=False,
            )
        if not clearance_exempt:
            for distance, valid in zip(inputs.sector_distance_m, inputs.sector_valid):
                if valid and distance < self.sector_stop_m:
                    return SafetyOutput(
                        executed_action=np.array([0.0, 0.0, float(action[2])], dtype=float),
                        reason=SafetyReason.SECTOR_STOP,
                        strike_window_open=False,
                    )
        if mode is not inputs.mode and reason is SafetyReason.NONE:
            reason = SafetyReason.MODE_LIMIT
        return SafetyOutput(
            executed_action=action,
            reason=reason,
            strike_window_open=window,
        )
