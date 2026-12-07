"""Task A navigation and obstacle-avoidance state machine."""

from __future__ import annotations

import math
from dataclasses import dataclass

from airplan_sim.config.schema import MissionConfig, Task
from airplan_sim.contracts.action import ActionMode
from airplan_sim.contracts.events import ControllerEvent, EventType
from airplan_sim.contracts.reports import PoseHealth
from airplan_sim.contracts.state import StateEstimate
from airplan_sim.contracts.types import Vec3
from airplan_sim.core.errors import ConfigError
from airplan_sim.mission.phases import APhase

ARRIVAL_RADIUS_M = 0.35
ARRIVAL_SPEED_MPS = 0.50
TAKEOFF_CLEARANCE_M = 0.18
TAKEOFF_TARGET_OFFSET_M = 0.22
CRASH_FORCE_N = 3.0
DEFAULT_BOUNDS_MIN = (-14.1, -8.0, -0.15)
DEFAULT_BOUNDS_MAX = (14.1, 8.0, 4.5)


@dataclass(frozen=True, slots=True)
class AControllerOutput:
    phase: APhase
    mode: ActionMode
    safe_waypoint_world: Vec3
    strike_permission: bool
    events: tuple[ControllerEvent, ...]
    failure: EventType | None
    truncated: bool = False


class AController:
    """Task A state machine: dock takeoff -> obstacle-avoiding waypoint navigation."""

    def __init__(
        self,
        config: MissionConfig,
        *,
        arrival_radius_m: float = ARRIVAL_RADIUS_M,
        arrival_speed_mps: float = ARRIVAL_SPEED_MPS,
        takeoff_clearance_m: float = TAKEOFF_CLEARANCE_M,
        crash_force_n: float = CRASH_FORCE_N,
        bounds_min: Vec3 = DEFAULT_BOUNDS_MIN,
        bounds_max: Vec3 = DEFAULT_BOUNDS_MAX,
        continuous_retarget: bool = False,
    ) -> None:
        if config.task is not Task.A:
            raise ConfigError("AController requires a task A config")
        if config.drone_start is None or config.waypoint is None:
            raise ConfigError("task A requires drone_start and waypoint config")
        self.config = config
        self._episode_limit_s = float(config.timeouts["episode_s"])
        self._arrival_radius_m = float(arrival_radius_m)
        self._arrival_speed_mps = float(arrival_speed_mps)
        self._takeoff_clearance_m = float(takeoff_clearance_m)
        self._crash_force_n = float(crash_force_n)
        self._bounds_min = bounds_min
        self._bounds_max = bounds_max
        self._continuous_retarget = bool(continuous_retarget)

        self._takeoff = tuple(config.drone_start.position_m)
        self._waypoint = tuple(config.waypoint.position_m)
        self._phase = APhase.READY
        self._episode_started_s = 0.0
        self._arrived_current = False
        self._last_time_s = 0.0

    def reset(
        self,
        now_s: float,
        *,
        takeoff_position: Vec3 | None = None,
        waypoint: Vec3 | None = None,
    ) -> AControllerOutput:
        if takeoff_position is not None:
            self._takeoff = tuple(float(v) for v in takeoff_position)
        elif self.config.drone_start is not None:
            self._takeoff = tuple(self.config.drone_start.position_m)
        if waypoint is not None:
            self._waypoint = tuple(float(v) for v in waypoint)
        elif self.config.waypoint is not None:
            self._waypoint = tuple(self.config.waypoint.position_m)

        self._phase = APhase.TAKEOFF
        self._episode_started_s = float(now_s)
        self._arrived_current = False
        self._last_time_s = float(now_s)
        return AControllerOutput(
            phase=self._phase,
            mode=ActionMode.NAV_TRAIN,
            safe_waypoint_world=self._safe_waypoint(),
            strike_permission=False,
            events=(),
            failure=None,
            truncated=False,
        )

    def set_waypoint(self, waypoint: Vec3, *, reset_timer: bool = True) -> AControllerOutput:
        """Update target waypoint online (used in interactive continuous replay)."""
        target = tuple(float(v) for v in waypoint)
        if len(target) != 3 or not all(math.isfinite(v) for v in target):
            raise ValueError("waypoint must be three finite numbers")
        if self._out_of_bounds(target):
            raise ValueError(f"waypoint {target} is outside arena bounds")
        self._waypoint = target
        self._arrived_current = False
        if reset_timer:
            self._episode_started_s = self._last_time_s
        if self._phase is APhase.COMPLETE:
            self._phase = APhase.NAVIGATE
        return self._output([], failure=None)

    def update(
        self,
        state: StateEstimate,
        pose_health: PoseHealth,
        contact_peak_n: float | None,
        now_s: float,
    ) -> AControllerOutput:
        self._last_time_s = float(now_s)
        if self._phase in (APhase.COMPLETE, APhase.ABORT):
            return AControllerOutput(
                phase=self._phase,
                mode=ActionMode.NAV_TRAIN,
                safe_waypoint_world=self._safe_waypoint(),
                strike_permission=False,
                events=(),
                failure=None,
                truncated=False,
            )

        events: list[ControllerEvent] = []
        if not pose_health.valid:
            self._phase = APhase.ABORT
            events.append(
                ControllerEvent(
                    EventType.POSE_LOST,
                    {"reason": pose_health.loss_reason.value, "age_s": pose_health.age_s},
                    now_s,
                )
            )
            return self._output(events, failure=EventType.POSE_LOST)

        pos = state.position_world_m
        if self._out_of_bounds(pos):
            self._phase = APhase.ABORT
            events.append(
                ControllerEvent(
                    EventType.OUT_OF_BOUNDS,
                    {"position_world": pos, "boundary": {"min": self._bounds_min, "max": self._bounds_max}},
                    now_s,
                )
            )
            return self._output(events, failure=EventType.OUT_OF_BOUNDS)

        # Ignore resting dock contact during TAKEOFF until the airframe lifts clear of the slot rim.
        if (
            self._phase is APhase.NAVIGATE
            and contact_peak_n is not None
            and contact_peak_n > self._crash_force_n
        ):
            speed = math.sqrt(sum(v * v for v in state.velocity_world_mps))
            self._phase = APhase.ABORT
            events.append(
                ControllerEvent(
                    EventType.CRASH,
                    {"impact_speed": speed, "contact_point": pos},
                    now_s,
                )
            )
            return self._output(events, failure=EventType.CRASH)

        if self._phase is APhase.TAKEOFF:
            if pos[2] >= self._takeoff[2] + self._takeoff_clearance_m:
                self._phase = APhase.NAVIGATE
                events.append(
                    ControllerEvent(
                        EventType.TAKEOFF_COMPLETE,
                        {"time_s": now_s, "position_world": pos, "fc_mode": "NAV_TRAIN"},
                        now_s,
                    )
                )

        if self._phase is APhase.NAVIGATE:
            dx = pos[0] - self._waypoint[0]
            dy = pos[1] - self._waypoint[1]
            dz = pos[2] - self._waypoint[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            speed = math.sqrt(sum(v * v for v in state.velocity_world_mps))
            if dist <= self._arrival_radius_m and speed <= self._arrival_speed_mps:
                if self._continuous_retarget:
                    if not self._arrived_current:
                        self._arrived_current = True
                        events.append(
                            ControllerEvent(
                                EventType.TASK_COMPLETE,
                                {"task": "A", "time_s": now_s, "retarget_ready": True},
                                now_s,
                            )
                        )
                else:
                    self._phase = APhase.COMPLETE
                    events.append(
                        ControllerEvent(
                            EventType.TASK_COMPLETE,
                            {"task": "A", "time_s": now_s},
                            now_s,
                        )
                    )
                    return self._output(events, failure=None)

        if not self._continuous_retarget and (now_s - self._episode_started_s) >= self._episode_limit_s:
            events.append(
                ControllerEvent(
                    EventType.TIME_LIMIT,
                    {"limit_s": self._episode_limit_s, "phase": self._phase.value},
                    now_s,
                )
            )
            return self._output(events, failure=None, truncated=True)

        return self._output(events, failure=None)

    def _safe_waypoint(self) -> Vec3:
        if self._phase in (APhase.READY, APhase.TAKEOFF):
            return (
                self._takeoff[0],
                self._takeoff[1],
                max(self._takeoff[2] + TAKEOFF_TARGET_OFFSET_M, self._waypoint[2]),
            )
        return self._waypoint

    def _out_of_bounds(self, pos: Vec3) -> bool:
        return any(
            pos[i] < self._bounds_min[i] or pos[i] > self._bounds_max[i]
            for i in range(3)
        )

    def _output(
        self,
        events: list[ControllerEvent],
        *,
        failure: EventType | None,
        truncated: bool = False,
    ) -> AControllerOutput:
        return AControllerOutput(
            phase=self._phase,
            mode=ActionMode.NAV_TRAIN,
            safe_waypoint_world=self._safe_waypoint(),
            strike_permission=False,
            events=tuple(events),
            failure=failure,
            truncated=truncated,
        )
