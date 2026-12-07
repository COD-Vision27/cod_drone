"""Unit tests for strike contact evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from airplan_sim.config.loader import load_mission_config
from airplan_sim.core.errors import ContractError
from airplan_sim.mission.b_strike import StrikeContact, evaluate_strike

SIM_ROOT = Path(__file__).resolve().parents[3]
MISSIONS = SIM_ROOT / "config" / "missions"


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def test_valid_strike() -> None:
    config = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    center = config.plate.pose.position_m
    contact = StrikeContact(
        t_s=1.0,
        relative_velocity_world=(0.0, 0.0, -2.5),
        normal_speed_mps=2.5,
        incidence_deg=5.0,
        contact_point_world=center,
        impulse_ns=0.2,
    )
    result = evaluate_strike(contact, config.strike, center, config.plate.pose.normal)
    assert result.valid
    assert result.failed_checks == ()


def test_invalid_strike_checks() -> None:
    config = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    center = config.plate.pose.position_m
    normal = np.asarray(config.plate.pose.normal)
    tangent = np.cross(np.array([0.0, 0.0, 1.0]), normal)
    tangent = tangent / np.linalg.norm(tangent)

    slow = StrikeContact(1.0, (0.0, 0.0, -2.0), 2.0, 5.0, center, 0.2)
    assert "normal_speed" in evaluate_strike(
        slow, config.strike, center, tuple(normal)
    ).failed_checks

    steep = StrikeContact(1.0, (0.0, 0.0, -2.5), 2.5, 20.0, center, 0.2)
    assert "incidence" in evaluate_strike(steep, config.strike, center, tuple(normal)).failed_checks

    off_plate = StrikeContact(
        1.0,
        (0.0, 0.0, -2.5),
        2.5,
        5.0,
        tuple(float(v) for v in np.asarray(center) + tangent * 0.2),
        0.2,
    )
    assert "contact_point" in evaluate_strike(
        off_plate, config.strike, center, tuple(normal)
    ).failed_checks


def test_contact_validation() -> None:
    _raises(
        ContractError,
        lambda: StrikeContact(1.0, (0.0, 0.0), 2.0, 5.0, (0.0, 0.0, 0.0), 0.1),
    )
    _raises(
        ContractError,
        lambda: StrikeContact(1.0, (0.0, 0.0, 0.0), 2.0, 5.0, (0.0, 0.0, 0.0), -0.1),
    )


if __name__ == "__main__":
    test_valid_strike()
    test_invalid_strike_checks()
    test_contact_validation()
    print("mission.b_strike tests: OK")
