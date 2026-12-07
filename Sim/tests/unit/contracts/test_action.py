"""Unit tests for action mapping and schema alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from airplan_sim.contracts.action import (
    FLIGHT_FIRST,
    FLIGHT_FIRST_VERTICAL_SPEED_MAX_MPS,
    MODE_LIMITS,
    ActionMode,
    encode_executed_action,
    map_action,
)
from airplan_sim.core.errors import ContractError

SIM_ROOT = Path(__file__).resolve().parents[3]


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def test_zero_and_axis_actions() -> None:
    assert np.allclose(map_action((0.0, 0.0, 0.0), ActionMode.NAV_TRAIN), (0.0, 0.0, 0.0))
    assert np.allclose(map_action((1.0, 0.0, 0.0), ActionMode.NAV_TRAIN), (4.0, 0.0, 0.0))
    assert np.allclose(map_action((1.0, 0.0, 0.0), ActionMode.NAV_FLIGHT), (0.5, 0.0, 0.0))
    assert np.allclose(map_action((0.0, -1.0, 0.0), ActionMode.NAV_TRAIN), (0.0, -1.0, 0.0))
    assert np.allclose(map_action((0.0, 0.0, 1.0), ActionMode.NAV_TRAIN), (0.0, 0.0, 1.5))
    assert np.allclose(map_action((-1.0, 0.0, 0.0), ActionMode.NAV_TRAIN), (0.0, 0.0, 0.0))


def test_combined_limit() -> None:
    result = map_action((1.0, 1.0, 0.0), ActionMode.NAV_TRAIN)
    scale = 4.0 / np.hypot(4.0, 1.0)
    expected_fwd = 4.0 * scale
    expected_lat = 1.0 * scale
    assert np.allclose(result, (expected_fwd, expected_lat, 0.0))
    assert np.hypot(result[0], result[1]) <= MODE_LIMITS[ActionMode.NAV_TRAIN].v_combined_max_mps + 1e-9


def test_invalid_actions() -> None:
    _raises(ContractError, lambda: map_action((1.2, 0.0, 0.0), ActionMode.NAV_TRAIN))
    _raises(ContractError, lambda: map_action((0.0, 0.0), ActionMode.NAV_TRAIN))
    _raises(ContractError, lambda: map_action((float("nan"), 0.0, 0.0), ActionMode.NAV_TRAIN))
    _raises(ContractError, lambda: map_action((0.0, 0.0, 0.0), "NOT_A_MODE"))


def test_encode_executed_action() -> None:
    assert np.allclose(
        encode_executed_action(0.5, 0.0, 0.0, ActionMode.NAV_FLIGHT),
        (1.0, 0.0, 0.0),
    )
    assert np.allclose(
        encode_executed_action(0.25, -0.125, 0.3, ActionMode.NAV_FLIGHT),
        (0.5, -0.5, 0.5),
    )
    _raises(ContractError, lambda: encode_executed_action(0.0, 0.0, 0.0, "NOT_A_MODE"))


def test_python_limits_match_yaml() -> None:
    with (SIM_ROOT / "schemas" / "action.yaml").open(encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    assert doc["size"] == 3
    assert set(doc["modes"]) == {mode.value for mode in ActionMode}
    for mode in ActionMode:
        expected = doc["modes"][mode.value]
        actual = MODE_LIMITS[mode]
        assert actual.v_fwd_max_mps == expected["v_fwd_max_mps"]
        assert actual.v_lat_max_mps == expected["v_lat_max_mps"]
        assert actual.yaw_max_rad_s == expected["yaw_max_rad_s"]
        assert actual.v_combined_max_mps == expected["v_combined_max_mps"]
    flight = doc["flight_first"]
    assert FLIGHT_FIRST.v_fwd_max_mps == flight["v_forward_max_mps"]
    assert FLIGHT_FIRST.v_lat_max_mps == flight["v_lateral_max_mps"]
    assert FLIGHT_FIRST.v_combined_max_mps == flight["v_combined_max_mps"]
    assert FLIGHT_FIRST_VERTICAL_SPEED_MAX_MPS == flight["vertical_speed_max_mps"]


if __name__ == "__main__":
    test_zero_and_axis_actions()
    test_combined_limit()
    test_invalid_actions()
    test_encode_executed_action()
    test_python_limits_match_yaml()
    print("contracts.action tests: OK")
