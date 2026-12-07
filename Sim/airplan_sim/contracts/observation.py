"""Observation packing for the frozen v1 layout and the v2 extension."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from airplan_sim.contracts.types import Vec3
from airplan_sim.core.errors import ContractError
from airplan_sim.core.math import (
    as_finite_scalar,
    as_finite_vector,
    normalize,
    safe_norm,
)

OBSERVATION_V1_SIZE = 100
OBSERVATION_V2_SIZE = 128

OBSERVATION_SCHEMA_V1 = "observation_v1"
OBSERVATION_SCHEMA_V1_VEL5 = "observation_v1_vel5"
OBSERVATION_SCHEMA_V2 = "observation_v2"
OBSERVATION_SCHEMA_V2_VEL5 = "observation_v2_vel5"

V1_TARGET = slice(0, 4)
V1_EGO_MOTION = slice(4, 13)
V1_HEIGHT = slice(13, 15)
V1_EXECUTED_ACTIONS = slice(15, 21)
V1_HEALTH = slice(21, 26)
V1_PRECISION = slice(26, 28)
V1_SECTOR_DISTANCES = slice(28, 52)
V1_SECTOR_VALID = slice(52, 76)
V1_CLOSURE_SPEEDS = slice(76, 88)
V1_CLOSURE_VALID = slice(88, 100)

V2_PLATE_RELATIVE_POSITION = slice(100, 103)
V2_PLATE_NORMAL = slice(103, 106)
V2_PLATE_TRACKING = slice(106, 111)
V2_DART_RELATIVE_POSITION = slice(111, 114)
V2_DART_RELATIVE_VELOCITY = slice(114, 117)
V2_DART_TRACKING = slice(117, 121)
V2_MISSION_PHASE_ONEHOT = slice(121, 125)
V2_ENGAGEMENT = slice(125, 128)

V1_SEGMENTS = {
    "target": V1_TARGET,
    "ego_motion": V1_EGO_MOTION,
    "height": V1_HEIGHT,
    "executed_actions": V1_EXECUTED_ACTIONS,
    "health": V1_HEALTH,
    "precision": V1_PRECISION,
    "sector_distances": V1_SECTOR_DISTANCES,
    "sector_valid": V1_SECTOR_VALID,
    "closure_speeds": V1_CLOSURE_SPEEDS,
    "closure_valid": V1_CLOSURE_VALID,
}

V2_SEGMENTS = {
    "plate_relative_position": V2_PLATE_RELATIVE_POSITION,
    "plate_normal": V2_PLATE_NORMAL,
    "plate_tracking": V2_PLATE_TRACKING,
    "dart_relative_position": V2_DART_RELATIVE_POSITION,
    "dart_relative_velocity": V2_DART_RELATIVE_VELOCITY,
    "dart_tracking": V2_DART_TRACKING,
    "mission_phase_onehot": V2_MISSION_PHASE_ONEHOT,
    "engagement": V2_ENGAGEMENT,
}

TARGET_SCALES = (5.0, 5.0, 2.0)
TARGET_DISTANCE_SCALE = 5.0
EGO_VELOCITY_SCALE = 3.0
EGO_VELOCITY_SCALE_VEL5 = 5.0
OBSERVATION_SCHEMA_VELOCITY_SCALES: dict[str, float] = {
    OBSERVATION_SCHEMA_V1: EGO_VELOCITY_SCALE,
    OBSERVATION_SCHEMA_V1_VEL5: EGO_VELOCITY_SCALE_VEL5,
    OBSERVATION_SCHEMA_V2: EGO_VELOCITY_SCALE,
    OBSERVATION_SCHEMA_V2_VEL5: EGO_VELOCITY_SCALE_VEL5,
}


def resolve_ego_velocity_scale(schema_id: str) -> float:
    """Return the body-horizontal ego velocity normalization scale for a schema version."""
    if schema_id not in OBSERVATION_SCHEMA_VELOCITY_SCALES:
        raise ContractError(
            f"Unsupported observation schema {schema_id!r}; expected one of "
            f"{sorted(OBSERVATION_SCHEMA_VELOCITY_SCALES)}"
        )
    return OBSERVATION_SCHEMA_VELOCITY_SCALES[schema_id]
EGO_ANGULAR_SCALE = 4.0
HEIGHT_SCALE = 2.0
VERTICAL_VELOCITY_SCALE = 1.0
AGE_SCALE = 0.25
PRECISION_SCALE = 1.0
SECTOR_DISTANCE_SCALE = 3.0
CLOSURE_SPEED_SCALE = 3.0
PLATE_POSITION_SCALE = 10.0
DART_POSITION_SCALE = 10.0
DART_VELOCITY_SCALE = 25.0
TTC_SCALE = 5.0
REPORT_AGE_SCALE = 0.5


def _bool_tuple(values, length: int, name: str) -> tuple[bool, ...]:
    items = tuple(values)
    if len(items) != length:
        raise ContractError(f"{name} must have length {length}, got {len(items)}")
    if any(item not in (0, 1, False, True) for item in items):
        raise ContractError(f"{name} must contain only 0/1 or bool")
    return tuple(bool(item) for item in items)


def _vec3(value, name: str) -> tuple[float, float, float]:
    return tuple(float(v) for v in as_finite_vector(value, 3, name))


def _scaled(value: float, scale: float, low: float, high: float, name: str) -> float:
    scalar = as_finite_scalar(value, name)
    if scale <= 0.0:
        raise ContractError(f"{name}: scale must be positive")
    return float(np.clip(scalar / scale, low, high))


def _scaled_vec(
    values,
    scales: tuple[float, ...],
    low: float,
    high: float,
    name: str,
) -> np.ndarray:
    scale_array = np.asarray(scales, dtype=float)
    if scale_array.ndim != 1 or scale_array.size == 0 or np.any(scale_array <= 0.0):
        raise ContractError(f"{name}: scales must be a nonempty positive vector")
    vector = as_finite_vector(values, int(scale_array.size), name)
    return np.clip(vector / scale_array, low, high)


@dataclass(frozen=True, slots=True)
class ObservationV1Inputs:
    """Inputs for the frozen 100-dim observation."""

    target_rel_bh_m: Vec3
    target_horizontal_distance_m: float
    velocity_bh_mps: Vec3
    gravity_body_unit: Vec3
    angular_velocity_body_rad_s: Vec3
    height_agl_m: float
    vertical_velocity_world_mps: float
    executed_actions: tuple[Vec3, Vec3]
    pose_valid: bool
    depth_valid: bool
    height_valid: bool
    pose_age_s: float
    depth_age_s: float
    fc_position_precision_m: float | None
    fc_velocity_precision_mps: float | None
    sector_distance_m: tuple[float, ...]
    sector_valid: tuple[bool, ...]
    closure_speed_mps: tuple[float, ...]
    closure_valid: tuple[bool, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_rel_bh_m", _vec3(self.target_rel_bh_m, "target_rel_bh_m"))
        object.__setattr__(self, "velocity_bh_mps", _vec3(self.velocity_bh_mps, "velocity_bh_mps"))
        gravity = as_finite_vector(self.gravity_body_unit, 3, "gravity_body_unit")
        object.__setattr__(self, "gravity_body_unit", tuple(float(v) for v in normalize(gravity)))
        object.__setattr__(
            self,
            "angular_velocity_body_rad_s",
            _vec3(self.angular_velocity_body_rad_s, "angular_velocity_body_rad_s"),
        )

        actions = tuple(self.executed_actions)
        if len(actions) != 2:
            raise ContractError("executed_actions must contain two 3-vectors")
        object.__setattr__(
            self,
            "executed_actions",
            (_vec3(actions[0], "executed_actions[0]"), _vec3(actions[1], "executed_actions[1]")),
        )

        distance = as_finite_scalar(
            self.target_horizontal_distance_m, "target_horizontal_distance_m"
        )
        if distance < 0.0:
            raise ContractError("target_horizontal_distance_m must be nonnegative")
        object.__setattr__(self, "target_horizontal_distance_m", distance)
        height = as_finite_scalar(self.height_agl_m, "height_agl_m")
        if height < 0.0:
            raise ContractError("height_agl_m must be nonnegative")
        object.__setattr__(self, "height_agl_m", height)
        object.__setattr__(
            self,
            "vertical_velocity_world_mps",
            as_finite_scalar(self.vertical_velocity_world_mps, "vertical_velocity_world_mps"),
        )
        for name in ("pose_age_s", "depth_age_s"):
            age = as_finite_scalar(getattr(self, name), name)
            if age < 0.0:
                raise ContractError(f"{name} must be nonnegative")
            object.__setattr__(self, name, age)
        for name in ("fc_position_precision_m", "fc_velocity_precision_mps"):
            value = getattr(self, name)
            if value is not None:
                scalar = as_finite_scalar(value, name)
                if scalar < 0.0:
                    raise ContractError(f"{name} must be nonnegative")
                object.__setattr__(self, name, scalar)

        distances = as_finite_vector(self.sector_distance_m, 24, "sector_distance_m")
        closures = as_finite_vector(self.closure_speed_mps, 12, "closure_speed_mps")
        object.__setattr__(self, "sector_distance_m", tuple(float(v) for v in distances))
        object.__setattr__(self, "closure_speed_mps", tuple(float(v) for v in closures))
        object.__setattr__(
            self, "sector_valid", _bool_tuple(self.sector_valid, 24, "sector_valid")
        )
        object.__setattr__(
            self, "closure_valid", _bool_tuple(self.closure_valid, 12, "closure_valid")
        )


def pack_observation_v1(
    inputs: ObservationV1Inputs,
    *,
    ego_velocity_scale: float = EGO_VELOCITY_SCALE,
) -> np.ndarray:
    """Pack the 100-dim FP32 observation; all values are finite and clipped."""
    obs = np.zeros(OBSERVATION_V1_SIZE, dtype=np.float32)
    obs[0:3] = _scaled_vec(inputs.target_rel_bh_m, TARGET_SCALES, -1.0, 1.0, "target_rel_bh_m")
    obs[3] = _scaled(
        inputs.target_horizontal_distance_m,
        TARGET_DISTANCE_SCALE,
        0.0,
        1.0,
        "target_horizontal_distance_m",
    )
    obs[4:7] = _scaled_vec(
        inputs.velocity_bh_mps,
        (float(ego_velocity_scale),) * 3,
        -1.0,
        1.0,
        "velocity_bh_mps",
    )
    obs[7:10] = _scaled_vec(
        inputs.gravity_body_unit,
        (1.0, 1.0, 1.0),
        -1.0,
        1.0,
        "gravity_body_unit",
    )
    obs[10:13] = _scaled_vec(
        inputs.angular_velocity_body_rad_s,
        (EGO_ANGULAR_SCALE,) * 3,
        -1.0,
        1.0,
        "angular_velocity_body_rad_s",
    )
    obs[13] = _scaled(inputs.height_agl_m, HEIGHT_SCALE, 0.0, 1.0, "height_agl_m")
    obs[14] = _scaled(
        inputs.vertical_velocity_world_mps,
        VERTICAL_VELOCITY_SCALE,
        -1.0,
        1.0,
        "vertical_velocity_world_mps",
    )
    obs[15:18] = np.clip(np.asarray(inputs.executed_actions[0], dtype=float), -1.0, 1.0)
    obs[18:21] = np.clip(np.asarray(inputs.executed_actions[1], dtype=float), -1.0, 1.0)
    obs[21] = 1.0 if inputs.pose_valid else 0.0
    obs[22] = 1.0 if inputs.depth_valid else 0.0
    obs[23] = 1.0 if inputs.height_valid else 0.0
    obs[24] = _scaled(inputs.pose_age_s, AGE_SCALE, 0.0, 1.0, "pose_age_s")
    obs[25] = _scaled(inputs.depth_age_s, AGE_SCALE, 0.0, 1.0, "depth_age_s")
    position_precision = inputs.fc_position_precision_m
    velocity_precision = inputs.fc_velocity_precision_mps
    obs[26] = _scaled(
        1.0 if position_precision is None else position_precision,
        PRECISION_SCALE,
        0.0,
        1.0,
        "fc_position_precision_m",
    )
    obs[27] = _scaled(
        1.0 if velocity_precision is None else velocity_precision,
        PRECISION_SCALE,
        0.0,
        1.0,
        "fc_velocity_precision_mps",
    )
    obs[28:52] = _scaled_vec(
        inputs.sector_distance_m,
        (SECTOR_DISTANCE_SCALE,) * 24,
        0.0,
        1.0,
        "sector_distance_m",
    )
    obs[52:76] = np.asarray(inputs.sector_valid, dtype=float)
    obs[76:88] = _scaled_vec(
        inputs.closure_speed_mps,
        (CLOSURE_SPEED_SCALE,) * 12,
        -1.0,
        1.0,
        "closure_speed_mps",
    )
    obs[88:100] = np.asarray(inputs.closure_valid, dtype=float)
    if not np.all(np.isfinite(obs)):
        raise ContractError("observation_v1 contains NaN or Inf")
    return obs


@dataclass(frozen=True, slots=True)
class ObservationV2Inputs:
    """Inputs for the 128-dim B/C observation (v1 + extension)."""

    v1: ObservationV1Inputs
    plate_relative_bh_m: Vec3
    plate_normal_bh: Vec3
    plate_valid: bool
    plate_confidence: float
    plate_age_s: float
    plate_distance_m: float
    plate_facing_cos: float
    dart_relative_bh_m: Vec3
    dart_relative_velocity_bh_mps: Vec3
    dart_ttc_s: float
    dart_valid: bool
    dart_confidence: float
    dart_age_s: float
    phase_onehot: tuple[float, float, float, float]
    engage_speed_margin: float
    engagement_cosine: float

    def __post_init__(self) -> None:
        if not isinstance(self.v1, ObservationV1Inputs):
            raise ContractError("v1 must be an ObservationV1Inputs")
        object.__setattr__(
            self, "plate_relative_bh_m", _vec3(self.plate_relative_bh_m, "plate_relative_bh_m")
        )
        normal = as_finite_vector(self.plate_normal_bh, 3, "plate_normal_bh")
        if self.plate_valid and safe_norm(normal, "plate_normal_bh") < 1e-9:
            raise ContractError("valid plate_normal_bh must be nonzero")
        object.__setattr__(self, "plate_normal_bh", tuple(float(v) for v in normal))
        object.__setattr__(
            self,
            "dart_relative_bh_m",
            _vec3(self.dart_relative_bh_m, "dart_relative_bh_m"),
        )
        object.__setattr__(
            self,
            "dart_relative_velocity_bh_mps",
            _vec3(self.dart_relative_velocity_bh_mps, "dart_relative_velocity_bh_mps"),
        )
        for name, low, high in (
            ("plate_confidence", 0.0, 1.0),
            ("dart_confidence", 0.0, 1.0),
        ):
            value = as_finite_scalar(getattr(self, name), name)
            if not low <= value <= high:
                raise ContractError(f"{name} must be in [{low}, {high}], got {value}")
            object.__setattr__(self, name, value)
        for name in ("plate_age_s", "dart_age_s", "dart_ttc_s", "plate_distance_m"):
            value = as_finite_scalar(getattr(self, name), name)
            if value < 0.0:
                raise ContractError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)
        for name in ("plate_facing_cos", "engagement_cosine"):
            value = as_finite_scalar(getattr(self, name), name)
            if not -1.0 <= value <= 1.0:
                raise ContractError(f"{name} must be in [-1, 1]")
            object.__setattr__(self, name, value)
        phase = as_finite_vector(self.phase_onehot, 4, "phase_onehot")
        if not np.all((phase == 0.0) | (phase == 1.0)):
            raise ContractError("phase_onehot must contain only 0 or 1")
        if float(np.sum(phase)) > 1.0:
            raise ContractError("phase_onehot must be one-hot or all zero")
        object.__setattr__(self, "phase_onehot", tuple(float(v) for v in phase))
        object.__setattr__(
            self,
            "engage_speed_margin",
            as_finite_scalar(self.engage_speed_margin, "engage_speed_margin"),
        )


def pack_observation_v2(
    inputs: ObservationV2Inputs,
    *,
    ego_velocity_scale: float = EGO_VELOCITY_SCALE,
) -> np.ndarray:
    """Pack the 128-dim FP32 B/C observation."""
    obs = np.zeros(OBSERVATION_V2_SIZE, dtype=np.float32)
    obs[:OBSERVATION_V1_SIZE] = pack_observation_v1(
        inputs.v1, ego_velocity_scale=ego_velocity_scale
    )
    obs[100:103] = _scaled_vec(
        inputs.plate_relative_bh_m,
        (PLATE_POSITION_SCALE,) * 3,
        -1.0,
        1.0,
        "plate_relative_bh_m",
    )
    if inputs.plate_valid:
        normal = normalize(inputs.plate_normal_bh, "plate_normal_bh")
    else:
        normal = np.asarray(inputs.plate_normal_bh, dtype=float)
    obs[103:106] = np.clip(normal, -1.0, 1.0)
    obs[106] = 1.0 if inputs.plate_valid else 0.0
    obs[107] = inputs.plate_confidence
    obs[108] = _scaled(inputs.plate_age_s, REPORT_AGE_SCALE, 0.0, 1.0, "plate_age_s")
    obs[109] = _scaled(inputs.plate_distance_m, PLATE_POSITION_SCALE, 0.0, 1.0, "plate_distance_m")
    obs[110] = inputs.plate_facing_cos
    obs[111:114] = _scaled_vec(
        inputs.dart_relative_bh_m,
        (DART_POSITION_SCALE,) * 3,
        -1.0,
        1.0,
        "dart_relative_bh_m",
    )
    obs[114:117] = _scaled_vec(
        inputs.dart_relative_velocity_bh_mps,
        (DART_VELOCITY_SCALE,) * 3,
        -1.0,
        1.0,
        "dart_relative_velocity_bh_mps",
    )
    obs[117] = _scaled(inputs.dart_ttc_s, TTC_SCALE, 0.0, 1.0, "dart_ttc_s")
    obs[118] = 1.0 if inputs.dart_valid else 0.0
    obs[119] = inputs.dart_confidence
    obs[120] = _scaled(inputs.dart_age_s, REPORT_AGE_SCALE, 0.0, 1.0, "dart_age_s")
    obs[121:125] = np.asarray(inputs.phase_onehot, dtype=float)
    obs[125] = float(np.clip(inputs.engage_speed_margin, 0.0, 1.0))
    obs[126] = inputs.engagement_cosine
    obs[127] = 0.0
    if not np.all(np.isfinite(obs)):
        raise ContractError("observation_v2 contains NaN or Inf")
    return obs
