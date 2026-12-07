"""Unit tests for the Task A navigation state machine."""

from __future__ import annotations

from pathlib import Path

from airplan_sim.config.loader import load_mission_config
from airplan_sim.contracts.events import EventType
from airplan_sim.contracts.reports import LossReason, PoseHealth
from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.mission.a_controller import AController
from airplan_sim.mission.phases import APhase

SIM_ROOT = Path(__file__).resolve().parents[3]
A_CONFIG = SIM_ROOT / "config/missions/a_nav.yaml"


def _state(position, now: float, velocity=(0.0, 0.0, 0.0)) -> StateEstimate:
    return StateEstimate(
        position_world_m=tuple(float(v) for v in position),
        velocity_world_mps=tuple(float(v) for v in velocity),
        orientation_world_xyzw=(0.0, 0.0, 0.0, 1.0),
        angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
        height_world_z_m=float(position[2]),
        height_agl_down_tof_m=float(position[2]),
        height_valid=True,
        position_precision_m=0.1,
        velocity_precision_mps=0.05,
        source=StateSource.SIM_IDEAL,
        capture_time_s=now,
        arrival_time_s=now,
        use_time_s=now,
        frame_id=0,
        reset_counter=0,
        validity=True,
    )


def _pose(valid: bool = True) -> PoseHealth:
    return PoseHealth(
        valid=valid,
        age_s=0.0,
        precision_m=0.1,
        loss_reason=LossReason.NONE if valid else LossReason.TIMEOUT,
    )


def test_task_a_takeoff_and_arrival() -> None:
    config = load_mission_config(A_CONFIG, SIM_ROOT)
    ctrl = AController(config)
    start = (1.0, 1.0, 1.785)
    waypoint = (3.5, 1.5, 1.80)
    out = ctrl.reset(0.0, takeoff_position=start, waypoint=waypoint)
    assert out.phase is APhase.TAKEOFF
    assert out.safe_waypoint_world[2] >= 2.0

    # Gentle dock floor contact before clearance does not abort.
    out = ctrl.update(_state((1.0, 1.0, 1.85), 0.1), _pose(), 1.5, 0.1)
    assert out.phase is APhase.TAKEOFF

    # Lift clear -> TAKEOFF_COMPLETE -> NAVIGATE to target waypoint.
    out = ctrl.update(_state((1.0, 1.0, 1.98), 0.2), _pose(), 0.0, 0.2)
    assert out.phase is APhase.NAVIGATE
    assert out.safe_waypoint_world == waypoint
    assert [e.event for e in out.events] == [EventType.TAKEOFF_COMPLETE]

    # Arrives within radius and low speed -> COMPLETE.
    out = ctrl.update(_state((3.4, 1.5, 1.80), 2.0, velocity=(0.2, 0.0, 0.0)), _pose(), 0.0, 2.0)
    assert out.phase is APhase.COMPLETE
    assert out.failure is None
    assert out.truncated is False
    assert [e.event for e in out.events] == [EventType.TASK_COMPLETE]


def test_task_a_crash_oob_pose_and_timeout() -> None:
    config = load_mission_config(A_CONFIG, SIM_ROOT)
    ctrl = AController(config)
    ctrl.reset(0.0, takeoff_position=(0.0, 0.0, 1.0), waypoint=(5.0, 0.0, 1.5))
    ctrl.update(_state((0.0, 0.0, 1.3), 0.1), _pose(), 0.0, 0.1)

    crash_out = ctrl.update(_state((1.0, 0.0, 1.5), 0.5), _pose(), 6.0, 0.5)
    assert crash_out.phase is APhase.ABORT
    assert crash_out.failure is EventType.CRASH

    ctrl.reset(0.0, takeoff_position=(0.0, 0.0, 1.0), waypoint=(5.0, 0.0, 1.5))
    ctrl.update(_state((0.0, 0.0, 1.3), 0.1), _pose(), 0.0, 0.1)
    oob_out = ctrl.update(_state((15.0, 0.0, 1.5), 0.5), _pose(), 0.0, 0.5)
    assert oob_out.phase is APhase.ABORT
    assert oob_out.failure is EventType.OUT_OF_BOUNDS

    ctrl.reset(0.0, takeoff_position=(0.0, 0.0, 1.0), waypoint=(5.0, 0.0, 1.5))
    pose_out = ctrl.update(_state((0.0, 0.0, 1.0), 0.1), _pose(valid=False), 0.0, 0.1)
    assert pose_out.phase is APhase.ABORT
    assert pose_out.failure is EventType.POSE_LOST

    ctrl.reset(0.0, takeoff_position=(0.0, 0.0, 1.0), waypoint=(5.0, 0.0, 1.5))
    t_limit = config.timeouts["episode_s"] + 0.1
    to_out = ctrl.update(_state((0.0, 0.0, 1.3), t_limit), _pose(), 0.0, t_limit)
    assert to_out.truncated is True
    assert to_out.failure is None
    assert any(e.event is EventType.TIME_LIMIT for e in to_out.events)
