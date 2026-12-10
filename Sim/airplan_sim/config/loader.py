"""Load, validate and hash mission YAML files."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path

import yaml

from airplan_sim.config.schema import (
    DeflectionConfig,
    DetectionConfig,
    DetectorMode,
    DroneStartConfig,
    InterceptConfig,
    LaunchConfig,
    MissionConfig,
    ObservationConfig,
    PlateConfig,
    PlatePose,
    PlateSpec,
    StrikeConfig,
    Task,
    TeamOverride,
    WaypointConfig,
)
from airplan_sim.core.errors import ConfigError


def _mapping(value, path: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path}: expected a mapping")
    return value


def _require(mapping: Mapping, key: str, path: str):
    if key not in mapping:
        raise ConfigError(f"{path}.{key} is required")
    return mapping[key]


def _as_str(value, path: str, choices: tuple[str, ...] | None = None) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{path}: expected a nonempty string")
    if choices is not None and value not in choices:
        raise ConfigError(f"{path}: expected one of {choices}, got {value!r}")
    return value


def _as_int(value, path: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path}: expected an integer")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{path}: expected >= {minimum}, got {value}")
    return value


def _as_float(
    value,
    path: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path}: expected a number") from exc
    if not math.isfinite(scalar):
        raise ConfigError(f"{path}: expected a finite number")
    if minimum is not None and scalar < minimum:
        raise ConfigError(f"{path}: expected >= {minimum}, got {scalar}")
    if maximum is not None and scalar > maximum:
        raise ConfigError(f"{path}: expected <= {maximum}, got {scalar}")
    return scalar


def _as_vec3(value, path: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ConfigError(f"{path}: expected a 3-element list")
    return tuple(_as_float(item, f"{path}[{i}]") for i, item in enumerate(value))


def _as_unit(value, path: str) -> tuple[float, float, float]:
    vector = _as_vec3(value, path)
    norm = math.sqrt(sum(component * component for component in vector))
    if norm < 1e-9:
        raise ConfigError(f"{path}: normal has (near) zero norm")
    return tuple(component / norm for component in vector)


def _as_plate_spec(value, path: str) -> PlateSpec:
    mapping = _mapping(value, path)
    return PlateSpec(
        plate_id=_as_int(_require(mapping, "id", path), f"{path}.id", minimum=1),
        team=_as_str(_require(mapping, "team", path), f"{path}.team", ("red", "blue")),
        size_class=_as_str(
            _require(mapping, "size", path), f"{path}.size", ("small", "large")
        ),
    )


def _as_plate_pose(value, path: str) -> PlatePose:
    mapping = _mapping(value, path)
    anchor = mapping.get("anchor")
    if anchor is not None:
        anchor = _as_str(anchor, f"{path}.anchor")
    return PlatePose(
        position_m=_as_vec3(_require(mapping, "position_m", path), f"{path}.position_m"),
        normal=_as_unit(_require(mapping, "normal", path), f"{path}.normal"),
        tilt_deg=_as_float(mapping.get("tilt_deg", 0.0), f"{path}.tilt_deg", 0.0, 80.0),
        anchor=anchor,
    )


def _as_plate(value, path: str) -> PlateConfig:
    mapping = _mapping(value, path)
    has_target = "target" in mapping
    has_protected = "protected" in mapping
    if has_target == has_protected:
        raise ConfigError(f"{path}: exactly one of 'target' or 'protected' is required")
    target_raw = mapping["target"] if has_target else mapping["protected"]
    target = _as_plate_spec(target_raw, f"{path}.target")
    distractors_raw = mapping.get("distractors", [])
    if not isinstance(distractors_raw, (list, tuple)):
        raise ConfigError(f"{path}.distractors: expected a list")
    distractors = tuple(
        _as_plate_spec(item, f"{path}.distractors[{i}]")
        for i, item in enumerate(distractors_raw)
    )
    ids = [target.plate_id, *(spec.plate_id for spec in distractors)]
    if len(set(ids)) != len(ids):
        raise ConfigError(f"{path}: plate ids must be unique")
    pose = _as_plate_pose(_require(mapping, "pose", path), f"{path}.pose")
    return PlateConfig(target=target, distractors=distractors, pose=pose)


def _as_observation(value, path: str) -> ObservationConfig:
    mapping = _mapping(value, path)
    return ObservationConfig(
        standoff_m=_as_float(_require(mapping, "standoff_m", path), f"{path}.standoff_m", 0.1),
        height_m=_as_float(_require(mapping, "height_m", path), f"{path}.height_m"),
        confirm_hits=_as_int(
            _require(mapping, "confirm_hits", path), f"{path}.confirm_hits", minimum=1
        ),
        confirm_max_age_s=_as_float(
            _require(mapping, "confirm_max_age_s", path),
            f"{path}.confirm_max_age_s",
            0.0,
        ),
        confirm_min_confidence=_as_float(
            mapping.get("confirm_min_confidence", 0.5),
            f"{path}.confirm_min_confidence",
            0.0,
            1.0,
        ),
    )


def _as_strike(value, path: str) -> StrikeConfig:
    mapping = _mapping(value, path)
    rect = _require(mapping, "contact_rect_m", path)
    if not isinstance(rect, (list, tuple)) or len(rect) != 2:
        raise ConfigError(f"{path}.contact_rect_m: expected two positive numbers")
    width = _as_float(rect[0], f"{path}.contact_rect_m[0]", 1e-3)
    height = _as_float(rect[1], f"{path}.contact_rect_m[1]", 1e-3)
    return StrikeConfig(
        v_min_mps=_as_float(_require(mapping, "v_min_mps", path), f"{path}.v_min_mps", 0.1),
        incidence_max_deg=_as_float(
            _require(mapping, "incidence_max_deg", path),
            f"{path}.incidence_max_deg",
            0.0,
            90.0,
        ),
        contact_rect_m=(width, height),
        retry=_as_int(mapping.get("retry", 0), f"{path}.retry", minimum=0),
        contact_surface=_as_str(
            mapping.get("contact_surface", "model"),
            f"{path}.contact_surface",
            ("model", "probe"),
        ),
        probe_forward_m=_as_float(
            mapping.get("probe_forward_m", 0.0),
            f"{path}.probe_forward_m",
            0.0,
        ),
        control_mode=_as_str(
            mapping.get("control_mode", "rl"),
            f"{path}.control_mode",
            ("rl", "pbvs_downward"),
        ),
    )


def _as_launch(value, path: str) -> LaunchConfig:
    mapping = _mapping(value, path)
    raw_elev = mapping.get("elevation_deg")
    elevation_deg = (
        None
        if raw_elev is None
        else _as_float(raw_elev, f"{path}.elevation_deg", 1.0, 80.0)
    )
    return LaunchConfig(
        position_m=_as_vec3(_require(mapping, "position_m", path), f"{path}.position_m"),
        delay_s=_as_float(mapping.get("delay_s", 0.0), f"{path}.delay_s", 0.0),
        speed_mps=_as_float(_require(mapping, "speed_mps", path), f"{path}.speed_mps", 0.1),
        aim=_as_str(mapping.get("aim", "plate_center"), f"{path}.aim"),
        elevation_deg=elevation_deg,
        drag_cda_m2=_as_float(mapping.get("drag_cda_m2", 0.0), f"{path}.drag_cda_m2", 0.0),
        dart_mass_kg=_as_float(mapping.get("dart_mass_kg", 0.15), f"{path}.dart_mass_kg", 0.02),
    )


def _as_drone_start(value, path: str) -> DroneStartConfig:
    mapping = _mapping(value, path)
    return DroneStartConfig(
        position_m=_as_vec3(_require(mapping, "position_m", path), f"{path}.position_m"),
        yaw_rad=_as_float(mapping.get("yaw_rad", 0.0), f"{path}.yaw_rad"),
        mode=_as_str(mapping.get("mode", "airborne"), f"{path}.mode", ("airborne", "ground")),
    )


def _as_intercept(value, path: str) -> InterceptConfig:
    mapping = _mapping(value, path)
    raw_imp = mapping.get("max_impact_impulse_ns")
    raw_rel = mapping.get("max_impact_rel_speed_mps")
    raw_ang = mapping.get("max_impact_angular_speed_rad_s")
    return InterceptConfig(
        approach_side_ratio_min=_as_float(
            _require(mapping, "approach_side_ratio_min", path),
            f"{path}.approach_side_ratio_min",
            0.0,
            1.0,
        ),
        active_speed_min_mps=_as_float(
            _require(mapping, "active_speed_min_mps", path),
            f"{path}.active_speed_min_mps",
            0.0,
        ),
        wait_tube_radius_m=_as_float(
            _require(mapping, "wait_tube_radius_m", path),
            f"{path}.wait_tube_radius_m",
            0.1,
        ),
        wait_time_max_s=_as_float(
            _require(mapping, "wait_time_max_s", path),
            f"{path}.wait_time_max_s",
            0.0,
        ),
        max_impact_impulse_ns=(
            None
            if raw_imp is None
            else _as_float(raw_imp, f"{path}.max_impact_impulse_ns", 0.05)
        ),
        max_impact_rel_speed_mps=(
            None
            if raw_rel is None
            else _as_float(raw_rel, f"{path}.max_impact_rel_speed_mps", 0.5)
        ),
        max_impact_angular_speed_rad_s=(
            None
            if raw_ang is None
            else _as_float(raw_ang, f"{path}.max_impact_angular_speed_rad_s", 1.0)
        ),
        downwash_wake_enabled=bool(mapping.get("downwash_wake_enabled", False)),
    )


def _as_deflection(value, path: str) -> DeflectionConfig:
    mapping = _mapping(value, path)
    return DeflectionConfig(
        plate_margin_m=_as_float(
            _require(mapping, "plate_margin_m", path), f"{path}.plate_margin_m", 0.0
        ),
        verify_horizon_s=_as_float(
            _require(mapping, "verify_horizon_s", path),
            f"{path}.verify_horizon_s",
            0.1,
        ),
        contact_surface=_as_str(
            mapping.get("contact_surface", "model"),
            f"{path}.contact_surface",
            ("model", "probe"),
        ),
        probe_forward_m=_as_float(
            mapping.get("probe_forward_m", 0.0),
            f"{path}.probe_forward_m",
            0.0,
        ),
        probe_cross_m=_as_float(
            mapping.get("probe_cross_m", 0.0),
            f"{path}.probe_cross_m",
            0.0,
        ),
    )


def _as_detection(value, path: str) -> DetectionConfig:
    mapping = _mapping(value, path)
    return DetectionConfig(
        range_m=_as_float(
            _require(mapping, "range_m", path), f"{path}.range_m", 0.1
        ),
        horizontal_fov_deg=_as_float(
            _require(mapping, "horizontal_fov_deg", path),
            f"{path}.horizontal_fov_deg",
            1.0,
            170.0,
        ),
        vertical_fov_deg=_as_float(
            _require(mapping, "vertical_fov_deg", path),
            f"{path}.vertical_fov_deg",
            1.0,
            170.0,
        ),
        latency_s=_as_float(
            mapping.get("latency_s", 0.0), f"{path}.latency_s", 0.0
        ),
        confirm_hits=_as_int(
            _require(mapping, "confirm_hits", path),
            f"{path}.confirm_hits",
            minimum=1,
        ),
        min_confidence=_as_float(
            mapping.get("min_confidence", 0.5),
            f"{path}.min_confidence",
            0.0,
            1.0,
        ),
        camera_pitch_deg=_as_float(
            mapping.get("camera_pitch_deg", 10.0),
            f"{path}.camera_pitch_deg",
            -45.0,
            75.0,
        ),
        sensor_mode=_as_str(
            mapping.get("sensor_mode", "tidesense_bearing_stereo"),
            f"{path}.sensor_mode",
            ("tidesense_bearing_stereo", "legacy_3d"),
        ),
        image_width_px=_as_int(
            mapping.get("image_width_px", 640),
            f"{path}.image_width_px",
            minimum=64,
        ),
        image_height_px=_as_int(
            mapping.get("image_height_px", 400),
            f"{path}.image_height_px",
            minimum=64,
        ),
        stereo_baseline_m=_as_float(
            mapping.get("stereo_baseline_m", 0.050),
            f"{path}.stereo_baseline_m",
            0.005,
            1.0,
        ),
        stereo_max_range_m=_as_float(
            mapping.get("stereo_max_range_m", 5.5),
            f"{path}.stereo_max_range_m",
            0.0,
            30.0,
        ),
        pixel_noise_px=_as_float(
            mapping.get("pixel_noise_px", 1.2),
            f"{path}.pixel_noise_px",
            0.0,
            20.0,
        ),
        disparity_noise_px=_as_float(
            mapping.get("disparity_noise_px", 0.5),
            f"{path}.disparity_noise_px",
            0.0,
            10.0,
        ),
        min_detect_px=_as_float(
            mapping.get("min_detect_px", 2.5),
            f"{path}.min_detect_px",
            0.0,
            50.0,
        ),
    )


def _as_waypoint(value, path: str) -> WaypointConfig:
    mapping = _mapping(value, path)
    return WaypointConfig(
        position_m=_as_vec3(_require(mapping, "position_m", path), f"{path}.position_m"),
        yaw_rad=_as_float(mapping.get("yaw_rad", 0.0), f"{path}.yaw_rad"),
    )


def _as_waypoint_stages(value, path: str) -> dict[str, tuple[WaypointConfig, ...]]:
    mapping = _mapping(value, path)
    stages: dict[str, tuple[WaypointConfig, ...]] = {}
    for stage_name, items in mapping.items():
        name = _as_str(stage_name, f"{path} key")
        if not isinstance(items, (list, tuple)) or not items:
            raise ConfigError(f"{path}.{name}: expected a nonempty list of waypoints")
        stages[name] = tuple(
            _as_waypoint(item, f"{path}.{name}[{idx}]") for idx, item in enumerate(items)
        )
    return stages


def _as_teams(value, task: Task, path: str) -> dict[str, TeamOverride]:
    mapping = _mapping(value, path)
    teams: dict[str, TeamOverride] = {}
    for key, item in mapping.items():
        team = _as_str(key, f"{path} key", ("red", "blue"))
        sub_path = f"{path}.{team}"
        entry = _mapping(item, sub_path)
        drone_start = _as_drone_start(_require(entry, "drone_start", sub_path), f"{sub_path}.drone_start")
        waypoint = _as_waypoint(_require(entry, "waypoint", sub_path), f"{sub_path}.waypoint") if task is Task.A else None
        waypoint_stages = (
            _as_waypoint_stages(entry["waypoint_stages"], f"{sub_path}.waypoint_stages")
            if task is Task.A and "waypoint_stages" in entry and entry["waypoint_stages"] is not None
            else {}
        )
        plate = _as_plate(_require(entry, "plate", sub_path), f"{sub_path}.plate") if task in (Task.B, Task.C) else None
        launch = _as_launch(_require(entry, "launch", sub_path), f"{sub_path}.launch") if task is Task.C else None
        teams[team] = TeamOverride(
            team=team,
            drone_start=drone_start,
            waypoint=waypoint,
            plate=plate,
            launch=launch,
            waypoint_stages=waypoint_stages,
        )
    return teams


def _resolve_asset(sim_root: Path, value, path: str, require_assets: bool) -> Path:
    name = _as_str(value, path)
    candidate = Path(name)
    if candidate.is_absolute():
        raise ConfigError(f"{path}: asset paths must be relative to Sim/")
    resolved = (sim_root / candidate).resolve()
    try:
        resolved.relative_to(sim_root)
    except ValueError as exc:
        raise ConfigError(f"{path}: asset path escapes Sim/") from exc
    if require_assets and not resolved.exists():
        raise ConfigError(f"{path}: asset does not exist: {resolved}")
    return resolved


def _as_assets(sim_root: Path, value, path: str, require_assets: bool) -> dict[str, Path]:
    mapping = _mapping(value, path)
    assets: dict[str, Path] = {}
    for key, item in mapping.items():
        name = _as_str(key, f"{path} key")
        assets[name] = _resolve_asset(sim_root, item, f"{path}.{name}", require_assets)
    return assets


def _as_timeouts(value, path: str) -> dict[str, float]:
    mapping = _mapping(value, path)
    timeouts: dict[str, float] = {}
    for key, item in mapping.items():
        name = _as_str(key, f"{path} key")
        timeouts[name] = _as_float(item, f"{path}.{name}", 1e-6)
    if not timeouts:
        raise ConfigError(f"{path}: at least one timeout is required")
    return timeouts


def _as_seed_range(value, path: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"{path}: expected [min, max]")
    lo = _as_int(value[0], f"{path}[0]", minimum=0)
    hi = _as_int(value[1], f"{path}[1]", minimum=0)
    if lo > hi:
        raise ConfigError(f"{path}: min {lo} > max {hi}")
    return lo, hi


def _hash_config(raw: Mapping) -> str:
    payload = json.dumps(raw, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_mission_config(
    path: Path | str,
    sim_root: Path | str,
    *,
    require_assets: bool = False,
) -> MissionConfig:
    """Load a mission YAML, resolve asset paths and return a validated config."""
    sim_root = Path(sim_root).resolve()
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = (sim_root / config_path).resolve()
    try:
        with config_path.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except OSError as exc:
        raise ConfigError(f"cannot read {config_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path}: {exc}") from exc
    raw = _mapping(raw, str(config_path))

    try:
        task = Task(_as_str(_require(raw, "task", "root"), "root.task", ("A", "B", "C")))
    except ValueError as exc:
        raise ConfigError(f"root.task: unknown task") from exc
    scene = _as_str(_require(raw, "scene", "root"), "root.scene")
    detector_mode = DetectorMode(
        _as_str(
            _require(raw, "detector_mode", "root"),
            "root.detector_mode",
            ("sim_ideal", "sim_vision"),
        )
    )
    seed_range = _as_seed_range(_require(raw, "seed_range", "root"), "root.seed_range")
    assets = _as_assets(sim_root, _require(raw, "assets", "root"), "root.assets", require_assets)
    timeouts = _as_timeouts(_require(raw, "timeouts", "root"), "root.timeouts")
    required_timeouts = {
        Task.A: {"episode_s"},
        Task.B: {"outbound_s", "observe_s", "strike_s", "recover_s", "return_s", "land_s"},
        Task.C: {
            "search_s",
            "track_s",
            "intercept_s",
            "strike_s",
            "verify_s",
            "recover_s",
            "return_s",
            "land_s",
        },
    }[task]
    missing_timeouts = required_timeouts - set(timeouts)
    if missing_timeouts:
        raise ConfigError(f"root.timeouts: missing {sorted(missing_timeouts)}")
    reward = _mapping(_require(raw, "reward", "root"), "root.reward")
    reward_profile = _as_str(_require(reward, "profile", "root.reward"), "root.reward.profile")
    drone_start = _as_drone_start(_require(raw, "drone_start", "root"), "root.drone_start")

    plate = observation = strike = launch = intercept = deflection = waypoint = None
    detection = None
    if task is Task.A:
        waypoint = _as_waypoint(_require(raw, "waypoint", "root"), "root.waypoint")
    elif task is Task.B:
        plate = _as_plate(_require(raw, "plate", "root"), "root.plate")
        observation = _as_observation(
            _require(raw, "observation", "root"), "root.observation"
        )
        strike = _as_strike(_require(raw, "strike", "root"), "root.strike")
    elif task is Task.C:
        plate = _as_plate(_require(raw, "plate", "root"), "root.plate")
        launch = _as_launch(_require(raw, "launch", "root"), "root.launch")
        intercept = _as_intercept(
            _require(raw, "intercept", "root"), "root.intercept"
        )
        deflection = _as_deflection(
            _require(raw, "deflection", "root"), "root.deflection"
        )
        detection = _as_detection(
            _require(raw, "detection", "root"), "root.detection"
        )

    teams: dict[str, TeamOverride] = {}
    if "teams" in raw and raw["teams"] is not None:
        teams = _as_teams(raw["teams"], task, "root.teams")

    return MissionConfig(
        task=task,
        scene=scene,
        detector_mode=detector_mode,
        seed_range=seed_range,
        assets=assets,
        timeouts=timeouts,
        reward_profile=reward_profile,
        config_hash=_hash_config(raw),
        plate=plate,
        observation=observation,
        strike=strike,
        launch=launch,
        drone_start=drone_start,
        intercept=intercept,
        deflection=deflection,
        detection=detection,
        waypoint=waypoint,
        teams=teams,
    )
