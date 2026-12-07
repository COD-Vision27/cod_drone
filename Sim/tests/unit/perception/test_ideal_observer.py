"""Unit tests for the sim_ideal observer."""

from __future__ import annotations

from pathlib import Path

from airplan_sim.config.loader import load_mission_config
from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.envs.scenario import ScenarioGenerator
from airplan_sim.perception.ideal import IdealObserver

SIM_ROOT = Path(__file__).resolve().parents[3]
MISSIONS = SIM_ROOT / "config" / "missions"


def _state(position, now: float = 1.0) -> StateEstimate:
    return StateEstimate(
        position_world_m=tuple(float(v) for v in position),
        velocity_world_mps=(0.0, 0.0, 0.0),
        orientation_world_xyzw=(0.0, 0.0, 0.0, 1.0),
        angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
        height_world_z_m=position[2],
        height_agl_down_tof_m=None,
        height_valid=False,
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


def test_ideal_observer_target_truth() -> None:
    config = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    layout = ScenarioGenerator(config).generate(3)
    target = layout.target_plate()
    assert target is not None
    output = IdealObserver().observe(_state(layout.observation_waypoint_world), layout, 1.0)
    assert output.plate.valid
    assert output.plate.plate_id == target.plate_id
    assert output.plate.team.value == target.team
    assert output.plate.size_class.value == target.size_class
    assert tuple(round(v, 6) for v in output.plate.position_world) == tuple(
        round(v, 6) for v in target.center_world
    )
    assert output.plate.source.value == "sim_ideal"
    assert output.dart.valid is False
    assert output.pose_health.valid is True


if __name__ == "__main__":
    test_ideal_observer_target_truth()
    print("perception.ideal tests: OK")
