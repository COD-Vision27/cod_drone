"""Task A/B/C reward terms for the simulation loop."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import atan2, cos, hypot, sin, sqrt

from airplan_sim.contracts.events import ControllerEvent, EventType
from airplan_sim.contracts.state import StateEstimate
from airplan_sim.contracts.types import Vec3
from airplan_sim.core.errors import ContractError
from airplan_sim.core.frames import yaw_from_quat_xyzw
from airplan_sim.core.math import as_finite_scalar


def _distance_potential(
    state: StateEstimate, safe_waypoint_world: Vec3, scale_m: float, clip: float
) -> float:
    distance = float(
        hypot(
            state.position_world_m[0] - safe_waypoint_world[0],
            state.position_world_m[1] - safe_waypoint_world[1],
            state.position_world_m[2] - safe_waypoint_world[2],
        )
    )
    scale = as_finite_scalar(scale_m, "potential_scale_m")
    if scale <= 0.0:
        raise ValueError("potential_scale_m must be positive")
    return -min(distance / scale, clip)


@dataclass(frozen=True, slots=True)
class ARewardConfig:
    potential_weight: float = 2.5
    gamma: float = 1.0
    potential_scale_m: float = 1.0
    potential_clip: float = 40.0
    takeoff_bonus: float = 1.0
    arrived_bonus: float = 40.0
    time_efficiency_bonus: float = 25.0
    heading_align_weight: float = 0.04
    heading_sin_penalty_weight: float = -0.03
    lateral_speed_penalty_weight: float = -0.04
    align_min_distance_m: float = 0.50
    lateral_avoid_exempt_m: float = 1.1
    action_delta_penalty_weight: float = -0.04
    action_delta_lat_yaw_scale: float = 1.5
    lateral_action_penalty_weight: float = -0.025
    yaw_action_penalty_weight: float = -0.025
    near_goal_yaw_distance_m: float = 1.2
    near_goal_yaw_penalty_weight: float = -0.04
    wrong_way_speed_penalty_weight: float = -0.08
    fwd_brake_horizon_m: float = 2.65
    fwd_brake_stop_m: float = 0.85
    fwd_brake_accel_mps2: float = 1.8
    fwd_overspeed_penalty_weight: float = -0.35
    crash_penalty: float = -50.0
    out_of_bounds_penalty: float = -20.0
    pose_lost_penalty: float = -20.0
    time_limit_penalty: float = -5.0
    clearance_threshold_m: float = 1.05
    clearance_penalty_weight: float = -0.22
    protection_penalty: float = -0.15
    step_penalty: float = -0.08


_A_EVENT_TERMS = {
    EventType.TAKEOFF_COMPLETE: "takeoff_complete",
    EventType.TASK_COMPLETE: "task_complete",
    EventType.CRASH: "crash",
    EventType.OUT_OF_BOUNDS: "out_of_bounds",
    EventType.POSE_LOST: "pose_lost",
    EventType.TIME_LIMIT: "time_limit",
}


class AReward:
    """Task A waypoint progress potential plus obstacle-clearance and safety penalties."""

    def __init__(self, config: ARewardConfig | None = None) -> None:
        self.config = config or ARewardConfig()
        self._previous_potential = 0.0

    def reset(self, state: StateEstimate, safe_waypoint_world: Vec3) -> None:
        self._previous_potential = _distance_potential(
            state,
            safe_waypoint_world,
            self.config.potential_scale_m,
            self.config.potential_clip,
        )

    def step(
        self,
        state: StateEstimate,
        safe_waypoint_world: Vec3,
        events: Sequence[ControllerEvent],
        terminated: bool,
        failure: EventType | None = None,
        *,
        min_sector_distance_m: float | None = None,
        min_fwd_sector_distance_m: float | None = None,
        protection_intervened: bool = False,
        episode_timeout_s: float = 30.0,
        executed_action: tuple[float, float, float] | None = None,
        prev_executed_action: tuple[float, float, float] | None = None,
    ) -> tuple[float, dict[str, float]]:
        del terminated  # Always evaluate potential at actual terminal state (no crash progress exploit).
        terms: dict[str, float] = {}
        next_potential = _distance_potential(
            state,
            safe_waypoint_world,
            self.config.potential_scale_m,
            self.config.potential_clip,
        )
        terms["progress"] = self.config.potential_weight * (
            self.config.gamma * next_potential - self._previous_potential
        )
        self._previous_potential = next_potential

        event_values = {
            "takeoff_complete": self.config.takeoff_bonus,
            "task_complete": self.config.arrived_bonus,
            "crash": self.config.crash_penalty,
            "out_of_bounds": self.config.out_of_bounds_penalty,
            "pose_lost": self.config.pose_lost_penalty,
            "time_limit": self.config.time_limit_penalty,
        }
        for event in events:
            term = _A_EVENT_TERMS.get(event.event)
            if term is not None:
                terms[term] = terms.get(term, 0.0) + event_values[term]
                if event.event is EventType.TASK_COMPLETE and episode_timeout_s > 0.0:
                    rem_frac = max(0.0, min(1.0, 1.0 - float(state.use_time_s) / float(episode_timeout_s)))
                    terms["time_efficiency"] = self.config.time_efficiency_bonus * rem_frac
        if failure is not None and not any(event.event is failure for event in events):
            term = _A_EVENT_TERMS.get(failure)
            if term is not None:
                terms[term] = terms.get(term, 0.0) + event_values[term]

        dx = float(safe_waypoint_world[0]) - float(state.position_world_m[0])
        dy = float(safe_waypoint_world[1]) - float(state.position_world_m[1])
        horiz_dist = hypot(dx, dy)
        near_obstacle = (
            min_sector_distance_m is not None
            and min_sector_distance_m < self.config.lateral_avoid_exempt_m
        )
        obstacle_ahead = (
            min_fwd_sector_distance_m is not None
            and min_fwd_sector_distance_m < self.config.fwd_brake_horizon_m
        )
        avoid_exempt = near_obstacle or obstacle_ahead
        v_fwd_val: float | None = None
        try:
            yaw = yaw_from_quat_xyzw(state.orientation_world_xyzw)
            c, s = cos(yaw), sin(yaw)
            vx, vy = float(state.velocity_world_mps[0]), float(state.velocity_world_mps[1])
            v_fwd_val = c * vx + s * vy
            v_lat_val = -s * vx + c * vy
            if horiz_dist > self.config.align_min_distance_m:
                cos_err = (c * dx + s * dy) / horiz_dist
                sin_err = (-s * dx + c * dy) / horiz_dist
                if not obstacle_ahead:
                    terms["heading_align"] = self.config.heading_align_weight * cos_err
                if not avoid_exempt:
                    terms["heading_sin_penalty"] = self.config.heading_sin_penalty_weight * abs(sin_err)
                    terms["lateral_penalty"] = self.config.lateral_speed_penalty_weight * abs(v_lat_val)
                    if cos_err < 0.5 and v_fwd_val > 0.0:
                        terms["wrong_way_speed"] = (
                            self.config.wrong_way_speed_penalty_weight * v_fwd_val * (0.5 - cos_err)
                        )
        except ContractError:
            pass

        if obstacle_ahead and v_fwd_val is not None:
            v_safe = sqrt(
                2.0
                * self.config.fwd_brake_accel_mps2
                * max(0.0, float(min_fwd_sector_distance_m) - self.config.fwd_brake_stop_m)
            )
            if v_fwd_val > v_safe:
                terms["fwd_overspeed"] = self.config.fwd_overspeed_penalty_weight * (v_fwd_val - v_safe)

        if executed_action is not None:
            a_fwd, a_lat, a_yaw = (
                float(executed_action[0]),
                float(executed_action[1]),
                float(executed_action[2]),
            )
            if prev_executed_action is not None:
                da_fwd = abs(a_fwd - float(prev_executed_action[0]))
                da_lat = abs(a_lat - float(prev_executed_action[1]))
                da_yaw = abs(a_yaw - float(prev_executed_action[2]))
                terms["action_smoothness"] = self.config.action_delta_penalty_weight * (
                    da_fwd + self.config.action_delta_lat_yaw_scale * (da_lat + da_yaw)
                )
            if not avoid_exempt:
                yaw_w = (
                    self.config.near_goal_yaw_penalty_weight
                    if horiz_dist <= self.config.near_goal_yaw_distance_m
                    else self.config.yaw_action_penalty_weight
                )
                terms["action_effort"] = (
                    self.config.lateral_action_penalty_weight * abs(a_lat)
                    + yaw_w * abs(a_yaw)
                )

        if (
            min_sector_distance_m is not None
            and min_sector_distance_m < self.config.clearance_threshold_m
        ):
            margin = max(0.0, self.config.clearance_threshold_m - min_sector_distance_m)
            terms["clearance"] = (
                self.config.clearance_penalty_weight
                * (margin / self.config.clearance_threshold_m)
            )
        if protection_intervened:
            terms["protection"] = self.config.protection_penalty
        terms["step"] = self.config.step_penalty
        return float(sum(terms.values())), terms


@dataclass(frozen=True, slots=True)
class BRewardConfig:
    potential_weight: float = 4.0
    gamma: float = 1.0
    potential_scale_m: float = 5.0
    potential_clip: float | None = None
    recognition_bonus: float = 5.0
    wrong_target_penalty: float = -10.0
    valid_strike_bonus: float = 30.0
    invalid_strike_penalty: float = -12.0
    strike_invalid_speed_credit_weight: float = 4.0
    timeout_penalty: float = -15.0
    recovery_bonus: float = 10.0
    return_bonus: float = 15.0
    landed_bonus: float = 40.0
    crash_penalty: float = -35.0
    pose_lost_penalty: float = -20.0
    step_penalty: float = -0.04
    strike_step_penalty: float = -0.20
    heading_align_weight: float = 0.04
    strike_speed_threshold_mps: float = 1.5
    strike_speed_weight: float = 0.50
    strike_lateral_gate_m: float = 0.25
    strike_lateral_penalty_weight: float = -0.35
    clearance_threshold_m: float = 1.05
    clearance_penalty_weight: float = -0.30
    protection_penalty: float = -0.45
    action_delta_penalty_weight: float = -0.02


_EVENT_TERMS = {
    EventType.RECOGNITION_CONFIRMED: "recognition_confirmed",
    EventType.WRONG_TARGET: "wrong_target",
    EventType.STRIKE_VALID: "strike_valid",
    EventType.STRIKE_INVALID: "strike_invalid",
    EventType.RECOVERY_OK: "recovery_ok",
    EventType.RETURN_REACHED: "return_reached",
    EventType.LANDED: "landed",
    EventType.POSE_LOST: "pose_lost",
    EventType.CRASH: "crash",
    EventType.DEADLINE_EXCEEDED: "deadline_exceeded",
}

_EVENT_VALUES = {
    "recognition_confirmed": BRewardConfig.recognition_bonus,
    "wrong_target": BRewardConfig.wrong_target_penalty,
    "strike_valid": BRewardConfig.valid_strike_bonus,
    "strike_invalid": BRewardConfig.invalid_strike_penalty,
    "recovery_ok": BRewardConfig.recovery_bonus,
    "return_reached": BRewardConfig.return_bonus,
    "landed": BRewardConfig.landed_bonus,
    "pose_lost": BRewardConfig.pose_lost_penalty,
    "crash": BRewardConfig.crash_penalty,
    "deadline_exceeded": BRewardConfig.timeout_penalty,
}


@dataclass(frozen=True, slots=True)
class CRewardConfig:
    potential_weight: float = 2.0
    gamma: float = 0.99
    potential_scale_m: float = 5.0
    potential_clip: float = 2.0
    detection_bonus: float = 2.0
    contact_bonus: float = 5.0
    side_ratio_min: float = 0.5
    side_ratio_bonus: float = 3.0
    impact_tilt_penalty_per_deg: float = -0.05
    impact_angular_penalty_per_rad_s: float = -0.2
    deflected_bonus: float = 20.0
    plate_hit_penalty: float = -20.0
    violation_penalty: float = -15.0
    recovery_bonus: float = 2.0
    return_bonus: float = 5.0
    landed_bonus: float = 10.0
    crash_penalty: float = -25.0
    pose_lost_penalty: float = -15.0
    step_penalty: float = -0.01


_C_EVENT_TERMS = {
    EventType.DART_DETECTED: "dart_detected",
    EventType.DART_CONTACT: "dart_contact",
    EventType.DART_DEFLECTED: "dart_deflected",
    EventType.PLATE_HIT: "plate_hit",
    EventType.DART_HIT_PLATE: "plate_hit",
    EventType.VIOLATION_HEADON: "violation",
    EventType.VIOLATION_WAIT: "violation",
    EventType.RECOVERY_OK: "recovery_ok",
    EventType.RETURN_REACHED: "return_reached",
    EventType.LANDED: "landed",
    EventType.POSE_LOST: "pose_lost",
    EventType.CRASH: "crash",
    EventType.STRIKE_INVALID: "strike_invalid",
}


class CReward:
    """Task C progress potential plus interception and safety event terms."""

    def __init__(self, config: CRewardConfig | None = None) -> None:
        self.config = config or CRewardConfig()
        self._previous_potential = 0.0

    def reset(self, state: StateEstimate, safe_waypoint_world: Vec3) -> None:
        self._previous_potential = self._potential(state, safe_waypoint_world)

    def step(
        self,
        state: StateEstimate,
        safe_waypoint_world: Vec3,
        events: Sequence[ControllerEvent],
        terminated: bool,
        failure: EventType | None = None,
    ) -> tuple[float, dict[str, float]]:
        terms: dict[str, float] = {}
        next_potential = 0.0 if terminated else self._potential(state, safe_waypoint_world)
        terms["progress"] = self.config.potential_weight * (
            self.config.gamma * next_potential - self._previous_potential
        )
        self._previous_potential = next_potential
        for event in events:
            term = _C_EVENT_TERMS.get(event.event)
            if term is not None:
                terms[term] = terms.get(term, 0.0) + self._event_value(term)
            if event.event is EventType.DART_CONTACT:
                self._add_contact_quality(event, terms)
        if failure is not None and not any(event.event is failure for event in events):
            term = _C_EVENT_TERMS.get(failure)
            if term is not None:
                terms[term] = terms.get(term, 0.0) + self._event_value(term)
        terms["step"] = self.config.step_penalty
        return float(sum(terms.values())), terms

    def _potential(self, state: StateEstimate, safe_waypoint_world: Vec3) -> float:
        distance = float(
            hypot(
                state.position_world_m[0] - safe_waypoint_world[0],
                state.position_world_m[1] - safe_waypoint_world[1],
                state.position_world_m[2] - safe_waypoint_world[2],
            )
        )
        scale = as_finite_scalar(self.config.potential_scale_m, "potential_scale_m")
        if scale <= 0.0:
            raise ValueError("potential_scale_m must be positive")
        return -min(distance / scale, self.config.potential_clip)

    def _add_contact_quality(
        self, event: ControllerEvent, terms: dict[str, float]
    ) -> None:
        """Shape the impact attitude, not a hard-coded contact coordinate."""
        payload = event.payload
        side = float(payload.get("side_ratio", 0.0))
        tilt = float(payload.get("impact_tilt_deg", 0.0))
        angular = float(payload.get("impact_angular_speed_rad_s", 0.0))
        if side >= self.config.side_ratio_min:
            terms["contact_side_ratio"] = (
                terms.get("contact_side_ratio", 0.0) + self.config.side_ratio_bonus
            )
        terms["contact_impact"] = terms.get("contact_impact", 0.0) + (
            self.config.impact_tilt_penalty_per_deg * tilt
            + self.config.impact_angular_penalty_per_rad_s * angular
        )

    def _event_value(self, term: str) -> float:
        config = self.config
        return {
            "dart_detected": config.detection_bonus,
            "dart_contact": config.contact_bonus,
            "dart_deflected": config.deflected_bonus,
            "plate_hit": config.plate_hit_penalty,
            "violation": config.violation_penalty,
            "recovery_ok": config.recovery_bonus,
            "return_reached": config.return_bonus,
            "landed": config.landed_bonus,
            "pose_lost": config.pose_lost_penalty,
            "crash": config.crash_penalty,
            "strike_invalid": config.violation_penalty,
        }[term]


class BReward:
    """Anti-hover-hack progress potential plus strike alignment, clearance, and milestone terms."""

    def __init__(self, config: BRewardConfig | None = None) -> None:
        self.config = config or BRewardConfig()
        self._previous_potential = 0.0
        self._last_waypoint: Vec3 | None = None

    def reset(self, state: StateEstimate, safe_waypoint_world: Vec3) -> None:
        self._last_waypoint = tuple(float(v) for v in safe_waypoint_world)
        self._previous_potential = self._potential(state, safe_waypoint_world)

    def step(
        self,
        state: StateEstimate,
        safe_waypoint_world: Vec3,
        events: Sequence[ControllerEvent],
        terminated: bool,
        failure: EventType | None = None,
        *,
        phase: str | None = None,
        plate_center: Vec3 | None = None,
        plate_normal: Vec3 | None = None,
        min_sector_distance_m: float | None = None,
        protection_intervened: bool = False,
        executed_action: Vec3 | None = None,
        prev_executed_action: Vec3 | None = None,
    ) -> tuple[float, dict[str, float]]:
        terms: dict[str, float] = {}
        wp = tuple(float(v) for v in safe_waypoint_world)
        next_potential = self._potential(state, wp)
        if self._last_waypoint is not None and (
            hypot(
                wp[0] - self._last_waypoint[0],
                wp[1] - self._last_waypoint[1],
                wp[2] - self._last_waypoint[2],
            )
            > 0.50
        ):
            # Re-anchor potential on phase waypoint switches so phase transitions never inject artificial cliffs.
            terms["progress"] = 0.0
        else:
            terms["progress"] = self.config.potential_weight * (
                self.config.gamma * next_potential - self._previous_potential
            )
        self._previous_potential = next_potential
        self._last_waypoint = wp

        dx = wp[0] - float(state.position_world_m[0])
        dy = wp[1] - float(state.position_world_m[1])
        horiz_dist = hypot(dx, dy)
        if phase in (None, "OUTBOUND", "OBSERVE", "STRIKE", "RETURN") and horiz_dist > 0.35:
            try:
                yaw = yaw_from_quat_xyzw(state.orientation_world_xyzw)
                hdg_err = atan2(dy, dx) - yaw
                terms["heading_align"] = self.config.heading_align_weight * cos(hdg_err)
            except ContractError:
                pass

        if phase == "STRIKE" and plate_center is not None and plate_normal is not None:
            nx, ny, nz = float(plate_normal[0]), float(plate_normal[1]), float(plate_normal[2])
            nn = max(hypot(nx, ny, nz), 1e-6)
            nx, ny, nz = nx / nn, ny / nn, nz / nn
            vx, vy, vz = state.velocity_world_mps
            v_normal = -(vx * nx + vy * ny + vz * nz)
            # Cross-track lateral error from the plate centerline (works for both vertical & slanted plates).
            px = float(state.position_world_m[0]) - float(plate_center[0])
            py = float(state.position_world_m[1]) - float(plate_center[1])
            n_xy = max(hypot(nx, ny), 1e-6)
            ux, uy = nx / n_xy, ny / n_xy
            dot_n = px * ux + py * uy
            lat_err = hypot(px - dot_n * ux, py - dot_n * uy)
            excess_v = max(0.0, min(v_normal - self.config.strike_speed_threshold_mps, 1.5))
            speed_term = (
                self.config.strike_speed_weight * excess_v
                if lat_err <= self.config.strike_lateral_gate_m
                else 0.0
            )
            terms["strike_align"] = (
                self.config.strike_step_penalty
                + speed_term
                + self.config.strike_lateral_penalty_weight * min(lat_err, 1.5)
            )

        exempt_clearance = phase in ("STRIKE", "RECOVER", "LAND")
        if (
            not exempt_clearance
            and min_sector_distance_m is not None
            and min_sector_distance_m < self.config.clearance_threshold_m
        ):
            margin = max(0.0, self.config.clearance_threshold_m - min_sector_distance_m)
            terms["clearance"] = (
                self.config.clearance_penalty_weight
                * (margin / self.config.clearance_threshold_m)
            )
        if protection_intervened and not exempt_clearance:
            terms["protection"] = self.config.protection_penalty

        if executed_action is not None and prev_executed_action is not None:
            da = (
                abs(float(executed_action[0]) - float(prev_executed_action[0]))
                + abs(float(executed_action[1]) - float(prev_executed_action[1]))
                + abs(float(executed_action[2]) - float(prev_executed_action[2]))
            )
            terms["action_smoothness"] = self.config.action_delta_penalty_weight * da

        for event in events:
            term = _EVENT_TERMS.get(event.event)
            if term is not None:
                terms[term] = terms.get(term, 0.0) + self._event_value(term)
        if failure is not None and not any(event.event is failure for event in events):
            term = _EVENT_TERMS.get(failure)
            if term is not None:
                terms[term] = terms.get(term, 0.0) + self._event_value(term)
        terms["step"] = self.config.step_penalty
        return float(sum(terms.values())), terms

    def _potential(self, state: StateEstimate, safe_waypoint_world: Vec3) -> float:
        distance = float(
            hypot(
                state.position_world_m[0] - safe_waypoint_world[0],
                state.position_world_m[1] - safe_waypoint_world[1],
                state.position_world_m[2] - safe_waypoint_world[2],
            )
        )
        scale = as_finite_scalar(self.config.potential_scale_m, "potential_scale_m")
        if scale <= 0.0:
            raise ValueError("potential_scale_m must be positive")
        ratio = distance / scale
        if self.config.potential_clip is not None:
            ratio = min(ratio, float(self.config.potential_clip))
        return -ratio

    def _event_value(self, term: str) -> float:
        base = _EVENT_VALUES[term]
        if term == "recognition_confirmed":
            return self.config.recognition_bonus
        if term == "wrong_target":
            return self.config.wrong_target_penalty
        if term == "strike_valid":
            return self.config.valid_strike_bonus
        if term == "strike_invalid":
            return self.config.invalid_strike_penalty
        if term == "recovery_ok":
            return self.config.recovery_bonus
        if term == "return_reached":
            return self.config.return_bonus
        if term == "landed":
            return self.config.landed_bonus
        if term == "pose_lost":
            return self.config.pose_lost_penalty
        if term == "crash":
            return self.config.crash_penalty
        if term == "deadline_exceeded":
            return self.config.timeout_penalty
        return float(base)
