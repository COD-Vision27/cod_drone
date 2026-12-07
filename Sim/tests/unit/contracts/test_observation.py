"""Unit tests for observation packing and schema alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from airplan_sim.contracts.observation import (
    EGO_VELOCITY_SCALE_VEL5,
    OBSERVATION_SCHEMA_V1,
    OBSERVATION_SCHEMA_V1_VEL5,
    OBSERVATION_V1_SIZE,
    OBSERVATION_V2_SIZE,
    V1_SEGMENTS,
    V2_SEGMENTS,
    ObservationV1Inputs,
    ObservationV2Inputs,
    pack_observation_v1,
    pack_observation_v2,
    resolve_ego_velocity_scale,
)
from airplan_sim.core.errors import ContractError

SIM_ROOT = Path(__file__).resolve().parents[3]


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def _v1(**overrides) -> ObservationV1Inputs:
    values = dict(
        target_rel_bh_m=(2.5, 0.0, 0.0),
        target_horizontal_distance_m=3.0,
        velocity_bh_mps=(3.0, 0.0, 0.0),
        gravity_body_unit=(0.0, 0.0, 1.0),
        angular_velocity_body_rad_s=(4.0, 0.0, 0.0),
        height_agl_m=1.0,
        vertical_velocity_world_mps=1.0,
        executed_actions=((0.5, 0.0, 0.0), (0.0, 0.5, 0.0)),
        pose_valid=True,
        depth_valid=True,
        height_valid=True,
        pose_age_s=0.125,
        depth_age_s=0.25,
        fc_position_precision_m=0.5,
        fc_velocity_precision_mps=None,
        sector_distance_m=(3.0,) * 24,
        sector_valid=(True,) * 24,
        closure_speed_mps=(1.5,) * 12,
        closure_valid=(True,) * 12,
    )
    values.update(overrides)
    return ObservationV1Inputs(**values)


def _v2(**overrides) -> ObservationV2Inputs:
    values = dict(
        v1=_v1(),
        plate_relative_bh_m=(5.0, 0.0, 0.0),
        plate_normal_bh=(1.0, 0.0, 0.0),
        plate_valid=True,
        plate_confidence=1.0,
        plate_age_s=0.25,
        plate_distance_m=5.0,
        plate_facing_cos=1.0,
        dart_relative_bh_m=(-5.0, 0.0, 0.0),
        dart_relative_velocity_bh_mps=(25.0, 0.0, 0.0),
        dart_ttc_s=2.5,
        dart_valid=True,
        dart_confidence=0.5,
        dart_age_s=0.5,
        phase_onehot=(1.0, 0.0, 0.0, 0.0),
        engage_speed_margin=1.5,
        engagement_cosine=0.5,
    )
    values.update(overrides)
    return ObservationV2Inputs(**values)


def test_v1_pack() -> None:
    obs = pack_observation_v1(_v1())
    assert obs.shape == (OBSERVATION_V1_SIZE,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.allclose(obs[0:4], (0.5, 0.0, 0.0, 0.6), atol=1e-6)
    assert np.allclose(obs[4:7], (1.0, 0.0, 0.0), atol=1e-6)
    assert np.allclose(obs[7:10], (0.0, 0.0, 1.0), atol=1e-6)
    assert np.allclose(obs[10:13], (1.0, 0.0, 0.0), atol=1e-6)
    assert np.isclose(obs[13], 0.5, atol=1e-6)
    assert np.isclose(obs[14], 1.0, atol=1e-6)
    assert np.isclose(obs[15], 0.5, atol=1e-6)
    assert np.isclose(obs[19], 0.5, atol=1e-6)
    assert np.allclose(obs[21:24], (1.0, 1.0, 1.0), atol=1e-6)
    assert np.isclose(obs[24], 0.5, atol=1e-6)
    assert np.isclose(obs[25], 1.0, atol=1e-6)
    assert np.isclose(obs[26], 0.5, atol=1e-6)
    assert np.isclose(obs[27], 1.0, atol=1e-6)
    assert np.allclose(obs[28:52], 1.0, atol=1e-6)
    assert np.allclose(obs[52:76], 1.0, atol=1e-6)
    assert np.allclose(obs[76:88], 0.5, atol=1e-6)
    assert np.allclose(obs[88:100], 1.0, atol=1e-6)


def test_v1_rejects_invalid_inputs() -> None:
    _raises(ContractError, lambda: _v1(target_rel_bh_m=(float("nan"), 0.0, 0.0)))
    _raises(ContractError, lambda: _v1(target_horizontal_distance_m=-1.0))
    _raises(ContractError, lambda: _v1(sector_distance_m=(3.0,) * 23))
    _raises(ContractError, lambda: _v1(sector_valid=(0.5,) + (True,) * 23))
    _raises(ContractError, lambda: _v1(fc_position_precision_m=-0.1))


def test_v2_pack() -> None:
    inputs = _v2()
    obs = pack_observation_v2(inputs)
    assert obs.shape == (OBSERVATION_V2_SIZE,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.allclose(obs[:OBSERVATION_V1_SIZE], pack_observation_v1(inputs.v1))
    assert np.allclose(obs[100:103], (0.5, 0.0, 0.0), atol=1e-6)
    assert np.allclose(obs[103:106], (1.0, 0.0, 0.0), atol=1e-6)
    assert np.isclose(obs[106], 1.0, atol=1e-6)
    assert np.isclose(obs[107], 1.0, atol=1e-6)
    assert np.isclose(obs[108], 0.5, atol=1e-6)
    assert np.isclose(obs[109], 0.5, atol=1e-6)
    assert np.isclose(obs[110], 1.0, atol=1e-6)
    assert np.allclose(obs[111:114], (-0.5, 0.0, 0.0), atol=1e-6)
    assert np.allclose(obs[114:117], (1.0, 0.0, 0.0), atol=1e-6)
    assert np.isclose(obs[117], 0.5, atol=1e-6)
    assert np.isclose(obs[118], 1.0, atol=1e-6)
    assert np.isclose(obs[119], 0.5, atol=1e-6)
    assert np.isclose(obs[120], 1.0, atol=1e-6)
    assert np.allclose(obs[121:125], (1.0, 0.0, 0.0, 0.0), atol=1e-6)
    assert np.isclose(obs[125], 1.0, atol=1e-6)
    assert np.isclose(obs[126], 0.5, atol=1e-6)
    assert np.isclose(obs[127], 0.0, atol=1e-6)


def test_v2_rejects_invalid_inputs() -> None:
    _raises(ContractError, lambda: _v2(phase_onehot=(0.5, 0.0, 0.0, 0.0)))
    _raises(ContractError, lambda: _v2(phase_onehot=(1.0, 1.0, 0.0, 0.0)))
    _raises(ContractError, lambda: _v2(plate_normal_bh=(0.0, 0.0, 0.0)))
    _raises(ContractError, lambda: _v2(plate_confidence=1.2))
    _raises(ContractError, lambda: _v2(plate_distance_m=-1.0))
    _raises(ContractError, lambda: _v2(dart_ttc_s=-1.0))
    _raises(ContractError, lambda: _v2(engagement_cosine=1.5))


def test_python_segments_match_yaml() -> None:
    with (SIM_ROOT / "schemas" / "observation_v1.yaml").open(encoding="utf-8") as fh:
        v1 = yaml.safe_load(fh)
    assert v1["size"] == OBSERVATION_V1_SIZE
    for segment in v1["segments"]:
        expected = V1_SEGMENTS[segment["name"]]
        assert tuple(segment["range"]) == (expected.start, expected.stop - 1)

    with (SIM_ROOT / "schemas" / "observation_v2.yaml").open(encoding="utf-8") as fh:
        v2 = yaml.safe_load(fh)
    assert v2["size"] == OBSERVATION_V2_SIZE
    for segment in v2["segments"]:
        expected = V2_SEGMENTS[segment["name"]]
        assert tuple(segment["range"]) == (expected.start, expected.stop - 1)


def test_observation_v1_vel5_unclips_3_to_4_mps_while_preserving_v1() -> None:
    assert resolve_ego_velocity_scale(OBSERVATION_SCHEMA_V1) == 3.0
    assert resolve_ego_velocity_scale(OBSERVATION_SCHEMA_V1_VEL5) == EGO_VELOCITY_SCALE_VEL5 == 5.0
    _raises(ContractError, lambda: resolve_ego_velocity_scale("observation_unknown"))

    obs_v1_3 = pack_observation_v1(_v1(velocity_bh_mps=(3.0, 0.0, 0.0)))
    obs_v1_4 = pack_observation_v1(_v1(velocity_bh_mps=(4.0, 0.0, 0.0)))
    assert np.isclose(obs_v1_3[4], 1.0, atol=1e-6)
    assert np.isclose(obs_v1_4[4], 1.0, atol=1e-6)

    obs_vel5_3 = pack_observation_v1(
        _v1(velocity_bh_mps=(3.0, 0.0, 0.0)), ego_velocity_scale=EGO_VELOCITY_SCALE_VEL5
    )
    obs_vel5_4 = pack_observation_v1(
        _v1(velocity_bh_mps=(4.0, 0.0, 0.0)), ego_velocity_scale=EGO_VELOCITY_SCALE_VEL5
    )
    assert np.isclose(obs_vel5_3[4], 0.60, atol=1e-6)
    assert np.isclose(obs_vel5_4[4], 0.80, atol=1e-6)
    assert obs_vel5_4[4] > obs_vel5_3[4] + 0.19


if __name__ == "__main__":
    test_v1_pack()
    test_v1_rejects_invalid_inputs()
    test_v2_pack()
    test_v2_rejects_invalid_inputs()
    test_python_segments_match_yaml()
    print("contracts.observation tests: OK")
