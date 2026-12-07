"""Exercise state and depth adaptation without loading Isaac or a renderer."""

from dataclasses import replace
from math import isclose, sqrt
from types import SimpleNamespace

import numpy as np

from airplan_sim.config.loader import load_mission_config
from airplan_sim.contracts.state import StateSource
from airplan_sim.envs.isaac_backend import IsaacBackend
from airplan_sim.envs.scenario import ScenarioGenerator
from airplan_sim.envs.scene_builder import DEFAULT_MISSION, SIM_ROOT


def _sample(time_s: float, depth=None) -> SimpleNamespace:
    return SimpleNamespace(
        position_w_m=(-12.5, 3.84, 1.026),
        velocity_w_mps=(0.0, 0.0, 0.0),
        orientation_w_xyzw=(0.0, 0.0, 0.0, 1.0),
        angular_velocity_world_rad_s=(1.0, 0.0, 0.0),
        time_s=time_s,
        depth_frame=depth,
    )


def _depth(frame_id: int, capture_time_s: float) -> SimpleNamespace:
    return SimpleNamespace(
        frame_id=frame_id,
        capture_time_s=capture_time_s,
        sectors=SimpleNamespace(distance_m=np.ones(24), valid=np.ones(24, dtype=bool)),
    )


class StubVelocityEnv:
    def __init__(self, samples) -> None:
        self.samples = iter(samples)
        self.commands = []

    def reset(self):
        return _sample(0.0)

    def step(self, vx, vy, yaw_rate_rad_s=0.0, *, allow_missing_depth):
        assert allow_missing_depth
        self.commands.append((vx, vy, yaw_rate_rad_s))
        return next(self.samples)


def _layout():
    layout = ScenarioGenerator(load_mission_config(DEFAULT_MISSION, SIM_ROOT)).generate(0)
    # This test uses a synthetic spawn; the backend only checks layout/scene agreement.
    return replace(
        layout,
        drone_start_position_world=(-12.5, 3.84, 1.026),
        drone_start_yaw_rad=0.0,
    )


def test_state_and_first_depth_frame() -> None:
    first = _sample(0.05, _depth(1, 0.05))
    half = sqrt(0.5)
    first.orientation_w_xyzw = (0.0, 0.0, half, half)
    env = StubVelocityEnv([first, _sample(0.10, _depth(2, 0.10))])
    backend = IsaacBackend(env)
    initial = backend.reset(_layout())
    assert env.commands == [(0.0, 0.0, 0.0)]
    assert initial.depth_valid and initial.depth_age_s == 0.0
    assert initial.sector_valid == (True,) * 24
    assert initial.sector_distance_m == (1.0,) * 24
    assert initial.closure_valid == (False,) * 12
    assert initial.state.frame_id == 0 and initial.state.reset_counter == 1
    assert initial.state.source is StateSource.SIM_IDEAL
    assert initial.state.capture_time_s == initial.state.arrival_time_s == 0.05
    assert initial.state.use_time_s == 0.05
    assert initial.state.height_world_z_m == 1.026
    assert initial.state.height_agl_down_tof_m is None and not initial.state.height_valid
    assert np.allclose(initial.state.angular_velocity_body_rad_s, (0.0, -1.0, 0.0))
    assert backend.step(0.0, 0.2, 0.0).state.frame_id == 1
    assert env.commands[-1] == (0.0, 0.2, 0.0)
    backend.close()


def test_strike_offset_moves_contact_to_probe_tip() -> None:
    layout = _layout()
    plate = layout.target_plate()
    assert plate is not None
    normal = plate.normal_world
    root = (
        plate.center_world[0] + 0.12,
        plate.center_world[1],
        plate.center_world[2],
    )
    flight = _sample(1.0)
    flight.position_w_m = root
    flight.velocity_w_mps = (-2.1 * normal[0], -2.1 * normal[1], -2.1 * normal[2])
    # Nose faces -X; probe extends 0.13 m forward along -X onto the slanted plate face.
    flight.orientation_w_xyzw = (0.0, 0.0, 1.0, 0.0)
    kwargs = dict(
        strike_rect_m=(0.135, 0.125),
        v_min_mps=2.0,
        incidence_max_deg=15.0,
        max_plane_distance_m=0.02,
    )
    no_probe = IsaacBackend(StubVelocityEnv([_sample(1.05)]), **kwargs)
    no_probe.reset(layout)
    assert no_probe._pack(flight).strike_contact is None
    no_probe.close()

    with_probe = IsaacBackend(
        StubVelocityEnv([_sample(1.05)]),
        strike_forward_offset_m=0.13,
        **kwargs,
    )
    with_probe.reset(layout)
    contact = with_probe._pack(flight).strike_contact
    assert contact is not None
    assert isclose(contact.normal_speed_mps, 2.1, rel_tol=1e-6)
    assert isclose(contact.contact_point_world[0], plate.center_world[0], abs_tol=0.02)
    with_probe.close()


def test_model_surface_strike_requires_physical_contact_force() -> None:
    layout = _layout()
    plate = layout.target_plate()
    assert plate is not None
    normal = plate.normal_world
    # Real Micro150 body center stops ~0.047 m in front of plate face along +normal on impact.
    flight_air = _sample(1.0)
    flight_air.position_w_m = tuple(
        plate.center_world[i] + 0.05 * normal[i] for i in range(3)
    )
    flight_air.velocity_w_mps = tuple(-2.2 * normal[i] for i in range(3))
    flight_air.orientation_w_xyzw = (0.0, 0.0, 1.0, 0.0)
    flight_air.contact_peak_n = 0.0

    flight_hit = _sample(1.05)
    flight_hit.position_w_m = tuple(
        plate.center_world[i] + 0.047 * normal[i] for i in range(3)
    )
    flight_hit.velocity_w_mps = (-0.05, 0.0, 0.0)  # post-impact bounce
    flight_hit.orientation_w_xyzw = (0.0, 0.0, 1.0, 0.0)
    flight_hit.contact_peak_n = 55.0

    backend = IsaacBackend(
        StubVelocityEnv([_sample(0.95)]),
        strike_rect_m=(0.230, 0.127),
        v_min_mps=2.0,
        incidence_max_deg=15.0,
        max_plane_distance_m=0.14,
        min_contact_force_n=2.0,
    )
    backend.reset(layout)
    # Without physical contact force, no phantom air-strike fires!
    assert backend._pack(flight_air).strike_contact is None
    # On physical PhysX impact (55 N), pre-impact velocity (-2.2 m/s along normal) triggers real STRIKE_CONTACT!
    hit = backend._pack(flight_hit).strike_contact
    assert hit is not None
    assert isclose(hit.normal_speed_mps, 2.2, rel_tol=1e-6)
    backend.close()


def test_missing_duplicate_and_stale_depth() -> None:
    original = _depth(2, 0.05)
    delayed = _depth(3, 0.08)
    env = StubVelocityEnv([
        _sample(0.05, original),
        _sample(0.10),
        _sample(0.15, original),
        _sample(0.20, _depth(1, 0.20)),
        _sample(0.25, delayed),
        _sample(0.30, _depth(4, 0.30)),
        _sample(0.05, _depth(1, 0.05)),
    ])
    backend = IsaacBackend(env)
    assert backend.reset(_layout()).depth_valid
    for expected_age in (0.05, 0.10, 0.15, 0.17):
        frame = backend.step(0.0, 0.0, 0.0)
        assert not frame.depth_valid
        assert frame.sector_distance_m == (0.0,) * 24
        assert frame.sector_valid == (False,) * 24
        assert isclose(frame.depth_age_s, expected_age)
    assert backend.step(0.0, 0.0, 0.0).depth_valid
    reset = backend.reset(_layout())
    assert reset.depth_valid and reset.state.reset_counter == 2
    assert reset.state.frame_id == 0


if __name__ == "__main__":
    test_state_and_first_depth_frame()
    test_strike_offset_moves_contact_to_probe_tip()
    test_missing_duplicate_and_stale_depth()
    print("isaac_backend tests: OK")
