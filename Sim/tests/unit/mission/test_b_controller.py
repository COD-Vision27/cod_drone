"""Unit tests for the task B mission controller."""

from __future__ import annotations

from pathlib import Path

from airplan_sim.config.loader import load_mission_config
from airplan_sim.contracts.events import EventType
from airplan_sim.contracts.reports import (
    LossReason,
    PlateReport,
    PoseHealth,
    ReportSource,
    SizeClass,
    Team,
)
from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.mission.b_strike import StrikeContact
from airplan_sim.mission.controller import BController

SIM_ROOT = Path(__file__).resolve().parents[3]
MISSIONS = SIM_ROOT / "config" / "missions"


def _config():
    return load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)


def _state(position, now: float, velocity=(0.0, 0.0, 0.0)):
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


def _plate(config, now: float, plate_id: int = 3, confidence: float = 1.0) -> PlateReport:
    return PlateReport(
        plate_id=plate_id,
        team=Team(config.plate.target.team),
        size_class=SizeClass(config.plate.target.size_class),
        position_world=config.plate.pose.position_m,
        normal_world=config.plate.pose.normal,
        confidence=confidence,
        capture_time_s=now,
        arrival_time_s=now,
        valid=True,
        source=ReportSource.SIM_IDEAL,
    )


def _pose(valid: bool = True) -> PoseHealth:
    return PoseHealth(
        valid=valid,
        age_s=0.0,
        precision_m=0.1,
        loss_reason=LossReason.NONE if valid else LossReason.TIMEOUT,
    )


def _contact(
    config,
    now: float,
    normal_speed: float = 2.5,
    incidence: float = 5.0,
) -> StrikeContact:
    return StrikeContact(
        t_s=now,
        relative_velocity_world=(0.0, 0.0, -normal_speed),
        normal_speed_mps=normal_speed,
        incidence_deg=incidence,
        contact_point_world=config.plate.pose.position_m,
        impulse_ns=0.2,
    )


def _reach_strike(controller: BController, config, now: float):
    state = _state(controller.observation_waypoint_world, now + 0.1)
    output = controller.reset(now)
    assert output.phase.value == "OUTBOUND"
    output = controller.update(state, _plate(config, now + 0.1), _pose(), None, now + 0.1)
    assert output.phase.value == "OBSERVE"
    for i in range(config.observation.confirm_hits):
        t_s = now + 0.2 + i * 0.05
        output = controller.update(
            _state(controller.observation_waypoint_world, t_s),
            _plate(config, t_s),
            _pose(),
            None,
            t_s,
        )
    assert output.phase.value == "STRIKE"
    assert output.strike_permission is True
    return output


def test_happy_path_reaches_complete() -> None:
    config = _config()
    controller = BController(config)
    strike_output = _reach_strike(controller, config, 0.0)
    assert any(event.event is EventType.RECOGNITION_CONFIRMED for event in strike_output.events)

    takeoff = config.drone_start.position_m
    contact = _contact(config, 0.5)
    output = controller.update(
        _state(config.plate.pose.position_m, 0.5),
        _plate(config, 0.5),
        _pose(),
        contact,
        0.5,
    )
    assert output.phase.value == "RECOVER"
    assert output.strike_permission is False
    assert [event.event for event in output.events] == [
        EventType.STRIKE_CONTACT,
        EventType.STRIKE_VALID,
    ]

    output = controller.update(_state(takeoff, 1.2), _plate(config, 1.2), _pose(), None, 1.2)
    assert output.phase.value == "RETURN"
    assert any(event.event is EventType.RECOVERY_OK for event in output.events)

    output = controller.update(_state(takeoff, 1.3), _plate(config, 1.3), _pose(), None, 1.3)
    assert output.phase.value == "RETURN"
    output = controller.update(_state(takeoff, 1.9), _plate(config, 1.9), _pose(), None, 1.9)
    assert output.phase.value == "LAND"
    assert any(event.event is EventType.RETURN_REACHED for event in output.events)

    output = controller.update(_state(takeoff, 3.0), _plate(config, 3.0), _pose(), None, 3.0)
    assert output.phase.value == "COMPLETE"
    assert output.failure is None
    assert any(event.event is EventType.LANDED for event in output.events)


def test_wrong_target_times_out() -> None:
    config = _config()
    controller = BController(config)
    controller.reset(0.0)
    output = controller.update(
        _state(controller.observation_waypoint_world, 0.1),
        _plate(config, 0.1, plate_id=1),
        _pose(),
        None,
        0.1,
    )
    assert output.phase.value == "OBSERVE"
    output = controller.update(
        _state(controller.observation_waypoint_world, 10.2),
        _plate(config, 10.2, plate_id=1),
        _pose(),
        None,
        10.2,
    )
    assert output.phase.value == "ABORT"
    assert output.failure is EventType.DEADLINE_EXCEEDED
    assert any(event.event is EventType.DEADLINE_EXCEEDED for event in output.events)


def test_invalid_strike_aborts_without_retry() -> None:
    config = _config()
    controller = BController(config)
    _reach_strike(controller, config, 0.0)
    contact = _contact(config, 0.5, normal_speed=1.0)
    output = controller.update(
        _state(config.plate.pose.position_m, 0.5),
        _plate(config, 0.5),
        _pose(),
        contact,
        0.5,
    )
    assert output.phase.value == "ABORT"
    assert output.failure is EventType.STRIKE_INVALID
    assert any(event.event is EventType.STRIKE_INVALID for event in output.events)


def test_pose_lost_in_strike_aborts() -> None:
    config = _config()
    controller = BController(config)
    _reach_strike(controller, config, 0.0)
    output = controller.update(
        _state(config.plate.pose.position_m, 0.5),
        _plate(config, 0.5),
        _pose(valid=False),
        None,
        0.5,
    )
    assert output.phase.value == "ABORT"
    assert output.failure is EventType.POSE_LOST
    assert any(event.event is EventType.POSE_LOST for event in output.events)


def test_b_controller_dual_team_reset_and_dock_clearance() -> None:
    from airplan_sim.config.schema import PlateSpec

    config = _config()
    controller = BController(config)
    red_override = config.teams["red"]
    out = controller.reset(
        0.0,
        takeoff_position=red_override.drone_start.position_m,
        target=PlateSpec(3, "blue", "large"),
        plate_center=red_override.plate.pose.position_m,
        plate_normal=red_override.plate.pose.normal,
    )
    # Near Red dock at start, safe_waypoint climbs >= dock_z + 0.22 to clear 20mm rim.
    assert out.safe_waypoint_world[2] >= red_override.drone_start.position_m[2] + 0.22 - 1e-6
    assert controller.observation_waypoint_world[0] > 0.0


if __name__ == "__main__":
    test_happy_path_reaches_complete()
    test_wrong_target_times_out()
    test_invalid_strike_aborts_without_retry()
    test_pose_lost_in_strike_aborts()
    print("mission.controller tests: OK")
