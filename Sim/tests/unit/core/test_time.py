"""Unit tests for core.time."""

from __future__ import annotations

import math

from airplan_sim.core.errors import ContractError
from airplan_sim.core.time import (
    ManualClock,
    age_s,
    is_stale,
    transport_latency_s,
    validate_time_order,
)


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def test_manual_clock() -> None:
    clock = ManualClock()
    assert math.isclose(clock.now_s(), 0.0)
    clock.advance(0.5)
    assert math.isclose(clock.now_s(), 0.5)
    _raises(ContractError, lambda: clock.advance(-0.1))
    _raises(ContractError, lambda: clock.advance(float("nan")))


def test_age_and_latency_are_distinct() -> None:
    capture, arrival, use = 10.0, 10.015, 10.3
    assert math.isclose(age_s(capture, use), 0.3, abs_tol=1e-12)
    assert math.isclose(transport_latency_s(capture, arrival), 0.015, abs_tol=1e-12)
    assert not math.isclose(age_s(capture, use), transport_latency_s(capture, arrival))
    validate_time_order(capture, arrival, use)
    _raises(ContractError, lambda: validate_time_order(capture, use, arrival))
    _raises(ContractError, lambda: age_s(use, capture))


def test_staleness() -> None:
    assert is_stale(0.3, 0.25)
    assert not is_stale(0.2, 0.25)
    _raises(ContractError, lambda: is_stale(-0.1, 0.25))


if __name__ == "__main__":
    test_manual_clock()
    test_age_and_latency_are_distinct()
    test_staleness()
    print("core.time tests: OK")
