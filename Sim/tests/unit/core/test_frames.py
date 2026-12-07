"""Unit tests for core.frames."""

from __future__ import annotations

import math

import numpy as np

from airplan_sim.core.errors import ContractError
from airplan_sim.core.frames import (
    bh_to_world,
    body_to_world,
    quat_xyzw_to_matrix,
    rotation_world_bh,
    world_to_bh,
    world_to_body,
    yaw_from_quat_xyzw,
)


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def test_identity_and_yaw() -> None:
    identity = quat_xyzw_to_matrix((0.0, 0.0, 0.0, 1.0))
    assert np.allclose(identity, np.eye(3))
    assert math.isclose(yaw_from_quat_xyzw((0.0, 0.0, 0.0, 1.0)), 0.0, abs_tol=1e-12)
    quat = _yaw_quat(math.pi / 2.0)
    assert math.isclose(yaw_from_quat_xyzw(quat), math.pi / 2.0, abs_tol=1e-12)
    assert np.allclose(
        rotation_world_bh(math.pi / 2.0),
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    )


def test_world_bh_round_trip() -> None:
    yaw = math.pi / 3.0
    world = np.array([1.0, 2.0, 3.0])
    bh = world_to_bh(tuple(world), yaw)
    back = bh_to_world(tuple(bh), yaw)
    assert np.allclose(back, world)
    assert np.allclose(world_to_bh((1.0, 0.0, 0.0), math.pi / 2.0), (0.0, -1.0, 0.0))
    assert np.allclose(bh_to_world((0.0, 1.0, 0.0), math.pi / 2.0), (-1.0, 0.0, 0.0))


def test_body_rotations() -> None:
    identity = (0.0, 0.0, 0.0, 1.0)
    assert np.allclose(body_to_world((1.0, 2.0, 3.0), identity), (1.0, 2.0, 3.0))
    assert np.allclose(world_to_body((1.0, 2.0, 3.0), identity), (1.0, 2.0, 3.0))
    quat = _yaw_quat(math.pi / 2.0)
    assert np.allclose(body_to_world((1.0, 0.0, 0.0), quat), (0.0, 1.0, 0.0))


def test_invalid_inputs() -> None:
    _raises(ContractError, lambda: quat_xyzw_to_matrix((0.0, 0.0, 0.0, 0.0)))
    _raises(ContractError, lambda: world_to_bh((1.0, 2.0), 0.0))
    _raises(ContractError, lambda: rotation_world_bh(float("nan")))
    pitch = (0.0, math.sin(math.pi / 4.0), 0.0, math.cos(math.pi / 4.0))
    _raises(ContractError, lambda: yaw_from_quat_xyzw(pitch))


if __name__ == "__main__":
    test_identity_and_yaw()
    test_world_bh_round_trip()
    test_body_rotations()
    test_invalid_inputs()
    print("core.frames tests: OK")
