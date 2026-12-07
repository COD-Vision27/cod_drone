"""Pure tests for geometric strike detection."""

from __future__ import annotations

import math

from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.core.errors import ContractError
from airplan_sim.envs.strike_detection import detect_strike_contact

CENTER = (0.0, 0.0, 1.2)
NORMAL = (-1.0, 0.0, 0.0)
RECT = (0.135, 0.125)


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def _state(position, velocity, now: float = 1.0) -> StateEstimate:
    return StateEstimate(
        position_world_m=tuple(float(v) for v in position),
        velocity_world_mps=tuple(float(v) for v in velocity),
        orientation_world_xyzw=(0.0, 0.0, 0.0, 1.0),
        angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
        height_world_z_m=position[2],
        height_agl_down_tof_m=None,
        height_valid=False,
        position_precision_m=None,
        velocity_precision_mps=None,
        source=StateSource.SIM_IDEAL,
        capture_time_s=now,
        arrival_time_s=now,
        use_time_s=now,
        frame_id=0,
        reset_counter=0,
        validity=True,
    )


def test_valid_geometric_strike() -> None:
    contact = detect_strike_contact(
        _state((-0.05, 0.0, 1.2), (2.5, 0.0, 0.0)),
        CENTER,
        NORMAL,
        RECT,
    )
    assert contact is not None
    assert math.isclose(contact.normal_speed_mps, 2.5, abs_tol=1e-9)
    assert math.isclose(contact.incidence_deg, 0.0, abs_tol=1e-9)
    assert contact.contact_point_world == (0.0, 0.0, 1.2)
    assert contact.relative_velocity_world == (2.5, 0.0, 0.0)


def test_off_rect_or_too_far_is_not_a_strike() -> None:
    assert (
        detect_strike_contact(
            _state((-0.05, 0.1, 1.2), (2.5, 0.0, 0.0)),
            CENTER,
            NORMAL,
            RECT,
        )
        is None
    )
    assert (
        detect_strike_contact(
            _state((-0.2, 0.0, 1.2), (2.5, 0.0, 0.0)),
            CENTER,
            NORMAL,
            RECT,
        )
        is None
    )


def test_speed_and_incidence_thresholds() -> None:
    assert (
        detect_strike_contact(
            _state((-0.05, 0.0, 1.2), (2.0, 0.0, 0.0)),
            CENTER,
            NORMAL,
            RECT,
        )
        is None
    )
    assert (
        detect_strike_contact(
            _state((-0.05, 0.0, 1.2), (2.5, 0.8, 0.0)),
            CENTER,
            NORMAL,
            RECT,
        )
        is None
    )


def test_velocity_override_uses_pre_impact_speed() -> None:
    contact = detect_strike_contact(
        _state((-0.05, 0.0, 1.2), (0.0, 0.0, 0.0)),
        CENTER,
        NORMAL,
        RECT,
        velocity_world_mps=(2.5, 0.0, 0.0),
    )
    assert contact is not None
    assert contact.normal_speed_mps == 2.5


def test_invalid_geometry() -> None:
    _raises(
        ContractError,
        lambda: detect_strike_contact(
            _state((-0.05, 0.0, 1.2), (2.5, 0.0, 0.0)),
            CENTER,
            (0.0, 0.0, 0.0),
            RECT,
        ),
    )
    _raises(
        ContractError,
        lambda: detect_strike_contact(
            _state((-0.05, 0.0, 1.2), (2.5, 0.0, 0.0)),
            CENTER,
            NORMAL,
            (0.0, 0.125),
        ),
    )


if __name__ == "__main__":
    test_valid_geometric_strike()
    test_off_rect_or_too_far_is_not_a_strike()
    test_speed_and_incidence_thresholds()
    test_velocity_override_uses_pre_impact_speed()
    test_invalid_geometry()
    print("strike detection tests: OK")
