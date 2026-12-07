"""Unit tests for deterministic scenario generation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from airplan_sim.config.loader import load_mission_config
from airplan_sim.config.schema import Task
from airplan_sim.core.errors import ConfigError
from airplan_sim.envs.scenario import ScenarioGenerator

SIM_ROOT = Path(__file__).resolve().parents[3]
MISSIONS = SIM_ROOT / "config" / "missions"


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def test_task_a_layout() -> None:
    config = load_mission_config(MISSIONS / "a_nav.yaml", SIM_ROOT)
    layout = ScenarioGenerator(config).generate(3)
    assert layout.task.value == "A"
    assert layout.plates == ()
    assert layout.dart_velocity_world is None
    assert np.allclose(layout.observation_waypoint_world, config.waypoint.position_m)


def test_task_b_layout() -> None:
    config = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    layout = ScenarioGenerator(config).generate(7)
    assert len(layout.plates) == 1
    target = layout.target_plate()
    assert target is not None and target.is_target and target.plate_id == 3
    assert sum(plate.is_target for plate in layout.plates) == 1
    assert {plate.plate_id for plate in layout.plates} == {3}
    offset = np.asarray(layout.observation_waypoint_world) - np.asarray(
        target.center_world
    )
    assert np.isclose(np.linalg.norm(offset), config.observation.standoff_m, atol=1e-2)
    assert np.isclose(layout.observation_waypoint_world[2], config.observation.height_m)
    start = np.asarray(config.drone_start.position_m)
    center = np.asarray(target.center_world)
    assert float(np.dot(target.normal_world, start - center)) > 0.0


def test_task_c_layout() -> None:
    from airplan_sim.mission.c_ballistics import solve_ballistic_launch

    config = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    layout = ScenarioGenerator(config).generate(11)
    assert len(layout.plates) == 1
    target = layout.target_plate()
    assert target is not None and target.plate_id == 3
    assert layout.dart_launch_world is not None
    assert layout.dart_velocity_world is not None
    velocity = np.asarray(layout.dart_velocity_world)
    assert np.isclose(layout.dart_gravity_mps2, 9.81)
    assert layout.dart_drag_k_inv_m > 0.0
    assert layout.dart_elevation_deg is not None and np.isclose(layout.dart_elevation_deg, 42.0, atol=1e-3)
    assert velocity[2] > 0.0
    direction = np.asarray(target.center_world) - np.asarray(layout.dart_launch_world)
    # Horizontal velocity points straight along horizontal direction to target, and high-arc
    # aerodynamic trajectory clears the 3.50 m Big Rune and lands dead-center on the target!
    assert np.allclose(
        velocity[:2] / np.linalg.norm(velocity[:2]),
        direction[:2] / np.linalg.norm(direction[:2]),
    )
    traj = solve_ballistic_launch(
        layout.dart_launch_world,
        target.center_world,
        speed_mps=None,
        elevation_deg=config.launch.elevation_deg,
        drag_cda_m2=config.launch.drag_cda_m2,
        dart_mass_kg=config.launch.dart_mass_kg,
    )
    assert traj.apex_pos[2] > 5.5
    assert np.allclose(traj.launch_velocity, velocity, atol=1e-6)
    assert np.allclose(traj.position_at(traj.flight_time_s), np.asarray(target.center_world), atol=1e-3)
    assert np.allclose(layout.observation_waypoint_world, config.drone_start.position_m)
    launch = np.asarray(layout.dart_launch_world)
    assert float(np.dot(target.normal_world, launch - np.asarray(target.center_world))) > 0.0


def test_plate_normal_must_face_approach() -> None:
    config = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    bad_pose = replace(config.plate.pose, normal=(-1.0, 0.0, 0.0))
    bad_plate = replace(config.plate, pose=bad_pose)
    _raises(
        ConfigError,
        lambda: ScenarioGenerator(replace(config, plate=bad_plate)).generate(0),
    )

    config_c = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    bad_pose_c = replace(config_c.plate.pose, normal=(1.0, 0.0, 0.0))
    bad_plate_c = replace(config_c.plate, pose=bad_pose_c)
    _raises(
        ConfigError,
        lambda: ScenarioGenerator(replace(config_c, plate=bad_plate_c)).generate(0),
    )


def test_task_c_drone_on_line_rejected() -> None:
    config = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    launch = np.asarray(config.launch.position_m)
    plate = np.asarray(config.plate.pose.position_m)
    direction = (plate - launch) / np.linalg.norm(plate - launch)
    bad_start = tuple(float(v) for v in launch + direction * 2.0)
    bad_drone = replace(config.drone_start, position_m=bad_start)
    bad_config = replace(config, drone_start=bad_drone)
    _raises(ConfigError, lambda: ScenarioGenerator(bad_config).generate(0))


def test_seed_determinism() -> None:
    config = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    generator = ScenarioGenerator(config)
    first = generator.generate(42)
    second = generator.generate(42)
    assert first == second
    assert first.scene_id == "b_plate:42"
    other = generator.generate(43)
    assert other.seed == 43
    assert other.scene_id == "b_plate:43"
    assert other.plates == first.plates


def test_dual_team_layouts() -> None:
    for name in ("a_nav.yaml", "b_strike.yaml", "c_intercept.yaml"):
        cfg = load_mission_config(MISSIONS / name, SIM_ROOT)
        gen = ScenarioGenerator(cfg)
        blue = gen.generate(0, team="blue")
        red = gen.generate(1, team="red")
        assert blue.team == "blue" and blue.drone_start_position_world[0] > 0.0
        assert red.team == "red" and red.drone_start_position_world[0] < 0.0
        assert gen.generate(0, team="auto") == blue
        assert gen.generate(1, team="auto") == red
        if cfg.task is Task.B:
            assert blue.target_plate().team == "red"
            assert red.target_plate().team == "blue"
        elif cfg.task is Task.C:
            assert blue.target_plate().team == "blue"
            assert red.target_plate().team == "red"
            assert blue.dart_launch_world[0] < 0.0
            assert red.dart_launch_world[0] > 0.0
        elif cfg.task is Task.A:
            for stage in ("clear_short", "midfield_gantry", "full_arena"):
                b_stage = gen.generate(0, team="blue", stage=stage)
                r_stage = gen.generate(1, team="red", stage=stage)
                assert b_stage.observation_waypoint_world != r_stage.observation_waypoint_world


def test_task_b_stages_and_c_dart_speed_curriculum() -> None:
    cfg_b = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    gen_b = ScenarioGenerator(cfg_b)
    align_b = gen_b.generate(0, team="blue", stage="strike_align")
    mid_b = gen_b.generate(0, team="blue", stage="midfield_strike")
    full_b = gen_b.generate(0, team="blue", stage="full_mission")
    assert np.allclose(align_b.drone_start_position_world, align_b.observation_waypoint_world)
    assert not np.allclose(mid_b.drone_start_position_world, full_b.drone_start_position_world)

    cfg_c = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    gen_c = ScenarioGenerator(cfg_c)
    still = gen_c.generate(0, team="red", dart_speed_mps=0.0)
    slow = gen_c.generate(0, team="red", dart_speed_mps=2.0)
    assert np.allclose(still.dart_velocity_world, (0.0, 0.0, 0.0))
    assert np.isclose(np.linalg.norm(slow.dart_velocity_world), 2.0)


if __name__ == "__main__":
    test_task_a_layout()
    test_task_b_layout()
    test_task_c_layout()
    test_task_c_drone_on_line_rejected()
    test_plate_normal_must_face_approach()
    test_seed_determinism()
    test_dual_team_layouts()
    print("envs.scenario tests: OK")
