"""Deterministic scenario layouts derived from a mission config."""

from __future__ import annotations

from dataclasses import dataclass

from math import atan2

import numpy as np

from airplan_sim.config.schema import MissionConfig, Task
from airplan_sim.contracts.types import Vec3
from airplan_sim.core.errors import ConfigError
from airplan_sim.mission.c_ballistics import GRAVITY_MPS2, solve_ballistic_launch


TASK_B_STAGES = ("strike_align", "midfield_strike", "full_mission")


@dataclass(frozen=True, slots=True)
class PlatePlacement:
    plate_id: int
    team: str
    size_class: str
    center_world: Vec3
    normal_world: Vec3
    is_target: bool
    tilt_deg: float = 0.0


@dataclass(frozen=True, slots=True)
class ScenarioLayout:
    task: Task
    scene: str
    seed: int
    config_hash: str
    drone_start_position_world: Vec3
    drone_start_yaw_rad: float
    observation_waypoint_world: Vec3
    plates: tuple[PlatePlacement, ...]
    dart_launch_world: Vec3 | None
    dart_velocity_world: Vec3 | None
    team: str = "blue"
    dart_gravity_mps2: float = 0.0
    dart_drag_k_inv_m: float = 0.0
    dart_elevation_deg: float | None = None

    @property
    def scene_id(self) -> str:
        return f"{self.scene}:{self.seed}"

    def target_plate(self) -> PlatePlacement | None:
        for plate in self.plates:
            if plate.is_target:
                return plate
        return None

    def to_dict(self) -> dict[str, object]:
        return {
            "task": self.task.value,
            "scene": self.scene,
            "seed": self.seed,
            "scene_id": self.scene_id,
            "team": self.team,
            "drone_start_position_world": self.drone_start_position_world,
            "drone_start_yaw_rad": self.drone_start_yaw_rad,
            "observation_waypoint_world": self.observation_waypoint_world,
            "plates": [
                {
                    "plate_id": plate.plate_id,
                    "team": plate.team,
                    "size_class": plate.size_class,
                    "center_world": plate.center_world,
                    "normal_world": plate.normal_world,
                    "is_target": plate.is_target,
                }
                for plate in self.plates
            ],
            "dart_launch_world": self.dart_launch_world,
            "dart_velocity_world": self.dart_velocity_world,
        }


def _tangent(normal: np.ndarray) -> np.ndarray:
    tangent = np.cross(np.array([0.0, 0.0, 1.0]), normal)
    norm = float(np.linalg.norm(tangent))
    if norm < 1e-6:
        tangent = np.array([0.0, 1.0, 0.0])
        norm = 1.0
    return tangent / norm


class ScenarioGenerator:
    """Build a deterministic layout for one episode."""

    def __init__(self, config: MissionConfig) -> None:
        self.config = config

    def generate(
        self,
        seed: int,
        *,
        team: str | None = None,
        stage: str | None = None,
        dart_speed_mps: float | None = None,
        dart_elevation_deg: float | None = None,
    ) -> ScenarioLayout:
        if not isinstance(seed, int) or seed < 0:
            raise ConfigError(f"seed must be a nonnegative int, got {seed!r}")
        config = self.config
        drone_start = config.drone_start
        waypoint_cfg = config.waypoint
        plate_cfg = config.plate
        launch_cfg = config.launch

        selected_team: str | None = team
        if team == "auto":
            if config.teams:
                available = tuple(sorted(config.teams))
                selected_team = available[seed % len(available)]
            else:
                selected_team = None
        override = None
        if selected_team is not None:
            if selected_team not in config.teams:
                raise ConfigError(f"team {selected_team!r} is not configured in root.teams")
            resolved_team = selected_team
            override = config.teams[selected_team]
            drone_start = override.drone_start
            waypoint_cfg = override.waypoint if config.task is Task.A else waypoint_cfg
            plate_cfg = override.plate if config.task in (Task.B, Task.C) else plate_cfg
            launch_cfg = override.launch if config.task is Task.C else launch_cfg
        else:
            if drone_start is None:
                raise ConfigError("drone_start is required")
            resolved_team = "blue" if drone_start.position_m[0] >= 0.0 else "red"

        if drone_start is None:
            raise ConfigError("drone_start is required")
        start = np.array(drone_start.position_m, dtype=float)
        yaw = drone_start.yaw_rad
        plates: list[PlatePlacement] = []
        waypoint: np.ndarray
        launch_world: tuple[float, float, float] | None = None
        dart_velocity: tuple[float, float, float] | None = None
        dart_gravity = 0.0
        dart_drag_k = 0.0
        resolved_dart_elev: float | None = None

        if config.task is Task.A:
            if stage is not None:
                stage_source = override or config.teams.get(resolved_team)
                if stage_source is None or not stage_source.waypoint_stages:
                    raise ConfigError(f"team {resolved_team!r} has no waypoint_stages")
                if stage == "all":
                    pool = [
                        wp
                        for name in sorted(stage_source.waypoint_stages)
                        for wp in stage_source.waypoint_stages[name]
                    ]
                elif stage in stage_source.waypoint_stages:
                    pool = list(stage_source.waypoint_stages[stage])
                else:
                    raise ConfigError(f"unknown task A stage {stage!r}")
                sample_idx = (seed // max(len(config.teams), 1)) % len(pool)
                waypoint_cfg = pool[sample_idx]
            if waypoint_cfg is None:
                raise ConfigError("task A requires a waypoint")
            waypoint = np.array(waypoint_cfg.position_m, dtype=float)
        else:
            if plate_cfg is None:
                raise ConfigError(f"task {config.task.value} requires a plate")
            target_spec = plate_cfg.target
            pose = plate_cfg.pose
            center = np.array(pose.position_m, dtype=float)
            normal = np.array(pose.normal, dtype=float)
            if config.task is Task.B:
                if float(np.dot(normal, start - center)) <= 0.0:
                    raise ConfigError(
                        "task B plate normal must point toward the drone start"
                    )
            else:
                if launch_cfg is not None:
                    launch = np.array(launch_cfg.position_m, dtype=float)
                    if float(np.dot(normal, launch - center)) <= 0.0:
                        raise ConfigError(
                            "task C plate normal must point toward the dart launch"
                        )
            plates.append(
                PlatePlacement(
                    plate_id=target_spec.plate_id,
                    team=target_spec.team,
                    size_class=target_spec.size_class,
                    center_world=tuple(float(v) for v in center),
                    normal_world=tuple(float(v) for v in normal),
                    is_target=True,
                    tilt_deg=pose.tilt_deg,
                )
            )
            tangent = _tangent(normal)
            for index, spec in enumerate(plate_cfg.distractors):
                side = 1.0 if index % 2 == 0 else -1.0
                offset = side * 0.6 * (index // 2 + 1)
                position = center + tangent * offset
                plates.append(
                    PlatePlacement(
                        plate_id=spec.plate_id,
                        team=spec.team,
                        size_class=spec.size_class,
                        center_world=tuple(float(v) for v in position),
                        normal_world=tuple(float(v) for v in normal),
                        is_target=False,
                        tilt_deg=pose.tilt_deg,
                    )
                )

            if config.task is Task.B:
                if config.observation is None:
                    raise ConfigError("task B requires observation config")
                waypoint = center + normal * config.observation.standoff_m
                waypoint[2] = config.observation.height_m
                if stage is not None:
                    active_stage = stage
                    if stage == "all":
                        active_stage = TASK_B_STAGES[
                            (seed // max(len(config.teams), 1)) % len(TASK_B_STAGES)
                        ]
                    elif stage not in TASK_B_STAGES:
                        raise ConfigError(f"unknown task B stage {stage!r}")
                    if active_stage == "strike_align":
                        start = waypoint.copy()
                        yaw = float(atan2(float(-normal[1]), float(-normal[0])))
                    elif active_stage == "midfield_strike":
                        if float(normal[2]) > 0.20:
                            n_xy = float(np.hypot(float(normal[0]), float(normal[1])))
                            u_xy = np.array(
                                [
                                    float(normal[0]) / max(n_xy, 1e-6),
                                    float(normal[1]) / max(n_xy, 1e-6),
                                    0.0,
                                ],
                                dtype=float,
                            )
                            start = waypoint + u_xy * 2.0
                            start[2] = 2.30
                        else:
                            start = center + normal * (config.observation.standoff_m + 1.5)
                            start[2] = 1.80
                        yaw = float(atan2(float(-normal[1]), float(-normal[0])))
            else:
                if launch_cfg is None or config.intercept is None:
                    raise ConfigError("task C requires launch and intercept config")
                launch = np.array(launch_cfg.position_m, dtype=float)
                delta = center - launch
                distance = float(np.linalg.norm(delta))
                if distance < 0.1:
                    raise ConfigError("dart launch point is too close to the plate")
                unit_dir = delta / distance
                resolved_elev = (
                    float(dart_elevation_deg)
                    if dart_elevation_deg is not None
                    else launch_cfg.elevation_deg
                )
                if dart_speed_mps is not None:
                    req_speed: float | None = float(dart_speed_mps)
                elif resolved_elev is not None:
                    req_speed = None
                else:
                    req_speed = float(launch_cfg.speed_mps)
                if req_speed is not None and req_speed < 0.0:
                    raise ConfigError("dart speed must be nonnegative")
                traj = solve_ballistic_launch(
                    launch,
                    center,
                    req_speed,
                    elevation_deg=resolved_elev,
                    gravity_mps2=GRAVITY_MPS2,
                    drag_cda_m2=launch_cfg.drag_cda_m2,
                    dart_mass_kg=launch_cfg.dart_mass_kg,
                )
                relative = start - launch
                projection = float(np.dot(relative, unit_dir))
                lateral = relative - projection * unit_dir
                line_distance = float(np.linalg.norm(lateral))
                threshold = max(config.intercept.wait_tube_radius_m + 0.2, 0.5)
                if line_distance < threshold:
                    raise ConfigError(
                        "drone start is too close to the dart line: "
                        f"{line_distance:.2f} m < {threshold:.2f} m"
                    )
                waypoint = start.copy()
                launch_world = tuple(float(v) for v in launch)
                dart_velocity = traj.launch_velocity
                dart_gravity = traj.gravity_mps2
                dart_drag_k = traj.drag_k_inv_m
                resolved_dart_elev = (
                    float(np.degrees(traj.elevation_rad))
                    if traj.speed_mps > 1e-6
                    else resolved_elev
                )

        return ScenarioLayout(
            task=config.task,
            scene=config.scene,
            seed=seed,
            config_hash=config.config_hash,
            drone_start_position_world=tuple(float(v) for v in start),
            drone_start_yaw_rad=yaw,
            observation_waypoint_world=tuple(float(v) for v in waypoint),
            plates=tuple(plates),
            dart_launch_world=launch_world,
            dart_velocity_world=dart_velocity,
            team=resolved_team,
            dart_gravity_mps2=dart_gravity,
            dart_drag_k_inv_m=dart_drag_k,
            dart_elevation_deg=resolved_dart_elev,
        )
