"""Unit tests for contracts.reports."""

from __future__ import annotations

import math
from dataclasses import fields
from pathlib import Path

import numpy as np
import yaml

from airplan_sim.contracts.reports import (
    DartReport,
    LossReason,
    ObserverOutput,
    PlateReport,
    PoseHealth,
    ReportSource,
    SizeClass,
    Team,
)
from airplan_sim.core.errors import ContractError

SIM_ROOT = Path(__file__).resolve().parents[3]


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def _plate(**overrides) -> PlateReport:
    values = dict(
        plate_id=3,
        team=Team.RED,
        size_class=SizeClass.SMALL,
        position_world=(1.0, 2.0, 3.0),
        normal_world=(2.0, 0.0, 0.0),
        confidence=0.9,
        capture_time_s=1.0,
        arrival_time_s=1.02,
        valid=True,
        source=ReportSource.SIM_VISION,
    )
    values.update(overrides)
    return PlateReport(**values)


def _dart(**overrides) -> DartReport:
    values = dict(
        position_world=(4.0, 0.0, 1.0),
        velocity_world=(-10.0, 0.0, 0.0),
        confidence=0.8,
        capture_time_s=2.0,
        arrival_time_s=2.01,
        valid=True,
        source=ReportSource.SIM_VISION,
    )
    values.update(overrides)
    return DartReport(**values)


def test_plate_report() -> None:
    plate = _plate()
    assert np.allclose(plate.normal_world, (1.0, 0.0, 0.0))
    assert math.isclose(plate.age_s(1.5), 0.5, abs_tol=1e-12)
    assert math.isclose(plate.transport_latency_s(), 0.02, abs_tol=1e-12)
    invalid = _plate(plate_id=0, valid=False, normal_world=(0.0, 0.0, 0.0), arrival_time_s=None)
    assert invalid.plate_id == 0
    assert invalid.transport_latency_s() is None


def test_plate_invalid_values() -> None:
    _raises(ContractError, lambda: _plate(plate_id=0))
    _raises(ContractError, lambda: _plate(confidence=1.2))
    _raises(ContractError, lambda: _plate(normal_world=(0.0, 0.0, 0.0)))
    _raises(ContractError, lambda: _plate(team="green"))
    _raises(ContractError, lambda: _plate(arrival_time_s=0.5))


def test_dart_report() -> None:
    dart = _dart()
    assert math.isclose(dart.age_s(2.5), 0.5, abs_tol=1e-12)
    assert math.isclose(dart.transport_latency_s(), 0.01, abs_tol=1e-12)
    _raises(ContractError, lambda: _dart(confidence=-0.1))
    _raises(ContractError, lambda: _dart(velocity_world=(0.0, 0.0)))


def test_pose_health_and_observer_output() -> None:
    health = PoseHealth(valid=True, age_s=0.05, precision_m=0.1, loss_reason=LossReason.NONE)
    output = ObserverOutput(
        plate=_plate(),
        dart=_dart(),
        pose_health=health,
        frame_id=7,
        capture_time_s=1.0,
    )
    assert output.frame_id == 7
    _raises(
        ContractError,
        lambda: PoseHealth(
            valid=False,
            age_s=-1.0,
            precision_m=None,
            loss_reason=LossReason.TIMEOUT,
        ),
    )
    _raises(
        ContractError,
        lambda: PoseHealth(
            valid=True,
            age_s=None,
            precision_m=None,
            loss_reason="bad",
        ),
    )


def test_report_fields_match_yaml() -> None:
    with (SIM_ROOT / "schemas" / "reports.yaml").open(encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    assert {field.name for field in fields(PlateReport)} == set(doc["plate_report"]["fields"])
    assert {field.name for field in fields(DartReport)} == set(doc["dart_report"]["fields"])
    assert {field.name for field in fields(PoseHealth)} == set(doc["pose_health"]["fields"])
    assert {field.name for field in fields(ObserverOutput)} == set(
        doc["observer_output"]["fields"]
    )


if __name__ == "__main__":
    test_plate_report()
    test_plate_invalid_values()
    test_dart_report()
    test_pose_health_and_observer_output()
    test_report_fields_match_yaml()
    print("contracts.reports tests: OK")
