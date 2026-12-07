"""Unit tests for contracts.state."""

from __future__ import annotations

import math
from dataclasses import fields
from pathlib import Path

import yaml

from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.core.errors import ContractError

SIM_ROOT = Path(__file__).resolve().parents[3]


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def _state(**overrides) -> StateEstimate:
    values = dict(
        position_world_m=(1.0, 2.0, 3.0),
        velocity_world_mps=(0.0, 0.0, 0.0),
        orientation_world_xyzw=(0.0, 0.0, 0.0, 1.0),
        angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
        height_world_z_m=1.0,
        height_agl_down_tof_m=0.8,
        height_valid=True,
        position_precision_m=0.1,
        velocity_precision_mps=0.05,
        source=StateSource.SIM_IDEAL,
        capture_time_s=1.0,
        arrival_time_s=1.01,
        use_time_s=1.1,
        frame_id=3,
        reset_counter=0,
        validity=True,
    )
    values.update(overrides)
    return StateEstimate(**values)


def test_time_queries() -> None:
    state = _state()
    assert math.isclose(state.age_s(), 0.1, abs_tol=1e-12)
    assert math.isclose(state.transport_latency_s(), 0.01, abs_tol=1e-12)
    assert state.is_fresh(0.2)
    assert not state.is_fresh(0.05)


def test_optional_fields() -> None:
    state = _state(
        height_agl_down_tof_m=None,
        position_precision_m=None,
        velocity_precision_mps=None,
    )
    assert state.height_agl_down_tof_m is None
    assert state.position_precision_m is None


def test_invalid_values() -> None:
    _raises(ContractError, lambda: _state(position_world_m=(float("nan"), 0.0, 0.0)))
    _raises(ContractError, lambda: _state(use_time_s=0.9))
    _raises(ContractError, lambda: _state(arrival_time_s=1.2))
    _raises(ContractError, lambda: _state(source="not_a_source"))
    _raises(ContractError, lambda: _state(frame_id=-1))
    _raises(ContractError, lambda: _state(position_precision_m=-0.1))
    _raises(ContractError, lambda: _state(orientation_world_xyzw=(0.0, 0.0, 0.0, 0.0)))


def test_state_fields_match_yaml() -> None:
    with (SIM_ROOT / "schemas" / "state.yaml").open(encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    assert {field.name for field in fields(StateEstimate)} == set(doc["fields"])


if __name__ == "__main__":
    test_time_queries()
    test_optional_fields()
    test_invalid_values()
    test_state_fields_match_yaml()
    print("contracts.state tests: OK")
