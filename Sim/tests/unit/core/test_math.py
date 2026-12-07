"""Unit tests for core.math."""

from __future__ import annotations

import math

import numpy as np

from airplan_sim.core.errors import ContractError
from airplan_sim.core.math import (
    as_finite_scalar,
    as_finite_vector,
    clip_array,
    clip_scalar,
    normalize,
    safe_norm,
    wrap_angle,
)


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def test_scalars_and_vectors() -> None:
    assert as_finite_scalar(1.5, "x") == 1.5
    _raises(ContractError, lambda: as_finite_scalar(float("nan"), "x"))
    vector = as_finite_vector((1.0, 2.0, 3.0), 3, "v")
    assert np.allclose(vector, (1.0, 2.0, 3.0))
    _raises(ContractError, lambda: as_finite_vector((1.0, 2.0), 3, "v"))
    _raises(ContractError, lambda: as_finite_vector((1.0, float("inf"), 3.0), 3, "v"))


def test_clip_and_normalize() -> None:
    assert clip_scalar(2.0, 0.0, 1.0) == 1.0
    assert clip_scalar(-1.0, 0.0, 1.0) == 0.0
    assert np.allclose(clip_array((-1.0, 0.5, 2.0), 0.0, 1.0), (0.0, 0.5, 1.0))
    unit = normalize((3.0, 4.0, 0.0))
    assert np.allclose(unit, (0.6, 0.8, 0.0))
    assert math.isclose(safe_norm((3.0, 4.0, 0.0)), 5.0)
    _raises(ContractError, lambda: normalize((0.0, 0.0, 0.0)))


def test_wrap_angle() -> None:
    assert math.isclose(wrap_angle(0.0), 0.0)
    assert math.isclose(wrap_angle(3.0 * math.pi), -math.pi, abs_tol=1e-12)
    assert math.isclose(wrap_angle(1.5 * math.pi), -0.5 * math.pi, abs_tol=1e-12)


if __name__ == "__main__":
    test_scalars_and_vectors()
    test_clip_and_normalize()
    test_wrap_angle()
    print("core.math tests: OK")
