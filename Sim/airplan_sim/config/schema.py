"""Validated mission configuration dataclasses."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from airplan_sim.contracts.types import Vec3


class Task(str, Enum):
    A = "A"
    B = "B"
    C = "C"


class DetectorMode(str, Enum):
    SIM_IDEAL = "sim_ideal"
    SIM_VISION = "sim_vision"


@dataclass(frozen=True, slots=True)
class PlateSpec:
    plate_id: int
    team: str
    size_class: str


@dataclass(frozen=True, slots=True)
class PlatePose:
    position_m: Vec3
    normal: Vec3
    tilt_deg: float = 0.0
    anchor: str | None = None


@dataclass(frozen=True, slots=True)
class PlateConfig:
    target: PlateSpec
    distractors: tuple[PlateSpec, ...]
    pose: PlatePose


@dataclass(frozen=True, slots=True)
class ObservationConfig:
    standoff_m: float
    height_m: float
    confirm_hits: int
    confirm_max_age_s: float
    confirm_min_confidence: float = 0.5


@dataclass(frozen=True, slots=True)
class StrikeConfig:
    v_min_mps: float
    incidence_max_deg: float
    contact_rect_m: tuple[float, float]
    retry: int
    contact_surface: str = "model"
    probe_forward_m: float = 0.0
    control_mode: str = "rl"


@dataclass(frozen=True, slots=True)
class LaunchConfig:
    position_m: Vec3
    delay_s: float
    speed_mps: float
    aim: str
    elevation_deg: float | None = None
    drag_cda_m2: float = 0.0
    dart_mass_kg: float = 0.15


@dataclass(frozen=True, slots=True)
class DroneStartConfig:
    position_m: Vec3
    yaw_rad: float
    mode: str


@dataclass(frozen=True, slots=True)
class InterceptConfig:
    approach_side_ratio_min: float
    active_speed_min_mps: float
    wait_tube_radius_m: float
    wait_time_max_s: float
    max_impact_impulse_ns: float | None = None
    max_impact_rel_speed_mps: float | None = None
    max_impact_angular_speed_rad_s: float | None = None
    downwash_wake_enabled: bool = False


@dataclass(frozen=True, slots=True)
class DeflectionConfig:
    plate_margin_m: float
    verify_horizon_s: float
    contact_surface: str = "model"
    probe_forward_m: float = 0.0
    probe_cross_m: float = 0.0


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    range_m: float
    horizontal_fov_deg: float
    vertical_fov_deg: float
    latency_s: float
    confirm_hits: int
    min_confidence: float
    camera_pitch_deg: float = 10.0
    sensor_mode: str = "tidesense_bearing_stereo"
    image_width_px: int = 640
    image_height_px: int = 400
    stereo_baseline_m: float = 0.050
    stereo_max_range_m: float = 5.5
    pixel_noise_px: float = 1.2
    disparity_noise_px: float = 0.5
    min_detect_px: float = 2.5


@dataclass(frozen=True, slots=True)
class WaypointConfig:
    position_m: Vec3
    yaw_rad: float = 0.0


@dataclass(frozen=True, slots=True)
class TeamOverride:
    """Per-side (red/blue) overrides for start dock, waypoint, armor plate, and dart launch."""

    team: str
    drone_start: DroneStartConfig
    waypoint: WaypointConfig | None = None
    plate: PlateConfig | None = None
    launch: LaunchConfig | None = None
    waypoint_stages: Mapping[str, tuple[WaypointConfig, ...]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MissionConfig:
    task: Task
    scene: str
    detector_mode: DetectorMode
    seed_range: tuple[int, int]
    assets: Mapping[str, Path]
    timeouts: Mapping[str, float]
    reward_profile: str
    config_hash: str
    plate: PlateConfig | None = None
    observation: ObservationConfig | None = None
    strike: StrikeConfig | None = None
    launch: LaunchConfig | None = None
    drone_start: DroneStartConfig | None = None
    intercept: InterceptConfig | None = None
    deflection: DeflectionConfig | None = None
    detection: DetectionConfig | None = None
    waypoint: WaypointConfig | None = None
    teams: Mapping[str, TeamOverride] = field(default_factory=dict)
