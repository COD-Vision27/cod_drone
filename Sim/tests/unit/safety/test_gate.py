"""Unit tests for the deterministic safety gate."""

from __future__ import annotations

import numpy as np

from airplan_sim.contracts.action import ActionMode
from airplan_sim.contracts.reports import LossReason, PoseHealth
from airplan_sim.core.errors import ContractError
from airplan_sim.safety.gate import SafetyGate, SafetyInput, SafetyReason


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def _pose(valid: bool = True) -> PoseHealth:
    return PoseHealth(
        valid=valid,
        age_s=0.0,
        precision_m=0.1,
        loss_reason=LossReason.NONE if valid else LossReason.TIMEOUT,
    )


def _input(**overrides) -> SafetyInput:
    values = dict(
        raw_action=(1.0, 0.0, 0.0),
        mode=ActionMode.NAV_TRAIN,
        strike_permission=False,
        pose_health=_pose(),
        front_tof_distance_m=None,
        front_tof_valid=False,
        target_plate_in_front=False,
        sector_distance_m=(3.0,) * 24,
        sector_valid=(False,) * 24,
    )
    values.update(overrides)
    return SafetyInput(**values)


def test_normal_mapping() -> None:
    output = SafetyGate().apply(_input())
    assert np.allclose(output.executed_action, (4.0, 0.0, 0.0))
    assert output.reason is SafetyReason.NONE
    assert output.strike_window_open is False


def test_strike_window_closed_falls_back_to_observe() -> None:
    output = SafetyGate().apply(_input(mode=ActionMode.STRIKE, strike_permission=False))
    assert np.allclose(output.executed_action, (0.8, 0.0, 0.0))
    assert output.reason is SafetyReason.STRIKE_WINDOW_CLOSED
    assert output.strike_window_open is False


def test_strike_window_open() -> None:
    output = SafetyGate().apply(_input(mode=ActionMode.STRIKE, strike_permission=True))
    assert np.allclose(output.executed_action, (3.0, 0.0, 0.0))
    assert output.strike_window_open is True
    assert output.reason is SafetyReason.NONE


def test_pose_loss_stops() -> None:
    output = SafetyGate().apply(_input(pose_health=_pose(valid=False)))
    assert np.allclose(output.executed_action, (0.0, 0.0, 0.0))
    assert output.reason is SafetyReason.POSE_LOST


def test_front_tof_stop_and_target_exemption() -> None:
    stopped = SafetyGate().apply(
        _input(front_tof_distance_m=0.3, front_tof_valid=True)
    )
    assert np.allclose(stopped.executed_action, (0.0, 0.0, 0.0))
    assert stopped.reason is SafetyReason.FRONT_TOF_STOP
    exempt = SafetyGate().apply(
        _input(
            front_tof_distance_m=0.3,
            front_tof_valid=True,
            target_plate_in_front=True,
        )
    )
    assert np.allclose(exempt.executed_action, (4.0, 0.0, 0.0))
    assert exempt.reason is SafetyReason.NONE


def test_sector_stop() -> None:
    distances = list((0.4,) + (3.0,) * 23)
    valid = [True] + [False] * 23
    output = SafetyGate().apply(
        _input(sector_distance_m=tuple(distances), sector_valid=tuple(valid))
    )
    assert np.allclose(output.executed_action, (0.0, 0.0, 0.0))
    assert output.reason is SafetyReason.SECTOR_STOP

    # Anti-deadlock in-place yaw escape: translation stays strictly zero, yaw is preserved.
    yaw_escape = SafetyGate().apply(
        _input(
            raw_action=(1.0, 0.8, -1.0),
            sector_distance_m=tuple(distances),
            sector_valid=tuple(valid),
        )
    )
    assert np.allclose(yaw_escape.executed_action, (0.0, 0.0, -1.5))
    assert yaw_escape.reason is SafetyReason.SECTOR_STOP
    assert yaw_escape.strike_window_open is False

    # Pose loss still hard-zeros all 3 axes including yaw.
    pose_lost = SafetyGate().apply(
        _input(raw_action=(1.0, 0.8, -1.0), pose_health=_pose(valid=False))
    )
    assert np.allclose(pose_lost.executed_action, (0.0, 0.0, 0.0))
    assert pose_lost.reason is SafetyReason.POSE_LOST


def test_invalid_gate_inputs() -> None:
    _raises(ContractError, lambda: SafetyGate(front_stop_m=0.0))
    _raises(ContractError, lambda: SafetyGate().apply(_input(mode="BAD")))
    _raises(
        ContractError,
        lambda: SafetyGate().apply(
            _input(sector_distance_m=(3.0,) * 23, sector_valid=(False,) * 23)
        ),
    )


if __name__ == "__main__":
    test_normal_mapping()
    test_strike_window_closed_falls_back_to_observe()
    test_strike_window_open()
    test_pose_loss_stops()
    test_front_tof_stop_and_target_exemption()
    test_sector_stop()
    test_invalid_gate_inputs()
    print("safety.gate tests: OK")
