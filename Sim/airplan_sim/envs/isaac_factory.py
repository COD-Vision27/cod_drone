"""Shared Isaac Lab simulation and MissionEnv construction for Tasks A, B and C."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from airplan_sim.config.schema import MissionConfig, Task

if TYPE_CHECKING:
    from airplan_sim.envs.c_backend import CBackend
    from airplan_sim.envs.mission_env import MissionEnv
    from airplan_sim.velocity_env import VelocityEnv


def resolve_scene_team(config: MissionConfig, team: str | None, seed: int) -> str | None:
    """Resolve ``auto`` team selection deterministically from ``seed``."""
    if team == "auto" and config.teams:
        available = tuple(sorted(config.teams))
        return available[seed % len(available)]
    return team


def build_simulation_cfg(device: str = "cpu"):
    """Build the standard 200 Hz PhysX / 20 Hz control SimulationCfg."""
    from isaaclab.sim import SimulationCfg
    from isaaclab_physx.physics import PhysxCfg

    return SimulationCfg(
        device=device,
        dt=0.005,
        render_interval=10,
        enable_scene_query_support=True,
        physics=PhysxCfg(),
    )


def build_isaac_mission_env(
    config: MissionConfig,
    mission_path: Path,
    sim_cfg: Any,
    *,
    seed: int = 0,
    team: str | None = None,
    stage: str | None = None,
    dart_speed_mps: float | None = None,
    dart_elevation_deg: float | None = None,
    max_speed_mps: float = 4.0,
    max_horizontal_accel_mps2: float = 4.5,
    sim_root: Path | None = None,
    interactive_replay: bool = False,
    manual_launch: bool = False,
    obs_schema: str | None = None,
) -> tuple[MissionEnv, VelocityEnv, CBackend | None]:
    """Build ``(MissionEnv, VelocityEnv, optional CBackend)`` inside an active Kit session.

    Imports ``scene_builder`` and ``VelocityEnv`` (which pull in ``pxr``) inside
    this function so ``SimulationApp`` always initializes before OpenUSD loads.
    """
    from isaaclab.sim import SimulationContext

    from airplan_sim.airframe import read_airframe_config
    from airplan_sim.envs.c_backend import CBackend, DART_PRIM
    from airplan_sim.envs.isaac_backend import IsaacBackend
    from airplan_sim.envs.mission_env import MissionEnv
    from airplan_sim.envs.scene_builder import (
        SIM_ROOT as DEFAULT_SIM_ROOT,
        build_c_scene,
        build_nav_scene,
        build_strike_scene,
    )
    from airplan_sim.propulsion import PropulsionConfig
    from airplan_sim.velocity_env import VelocityEnv

    root = sim_root or DEFAULT_SIM_ROOT
    airframe = read_airframe_config(root / "config/micro150.yaml")
    propulsion = PropulsionConfig.from_file(root / "config/micro150_sim_propulsion.yaml")
    sim = SimulationContext(sim_cfg)

    if config.task is Task.A:
        scene_path, _ = build_nav_scene(mission_path, seed, team=team)
        flight_env = VelocityEnv(
            sim,
            scene_path,
            airframe,
            propulsion,
            enable_depth=True,
            monitor_contacts=True,
            max_speed_mps=float(max_speed_mps),
            max_horizontal_accel_mps2=float(max_horizontal_accel_mps2),
        )
        backend = IsaacBackend(flight_env, allow_dynamic_spawn=True)
        mission = MissionEnv(
            config,
            backend=backend,
            mission_loop=True,
            default_team=team,
            default_stage=stage,
            interactive_replay=interactive_replay,
            obs_schema=obs_schema,
        )
        return mission, flight_env, None

    if config.task is Task.B:
        if config.strike is None:
            raise ValueError("Task B requires strike config.")
        scene_team = resolve_scene_team(config, team, seed)
        probe = (
            config.strike.probe_forward_m
            if config.strike.contact_surface == "probe"
            else 0.0
        )
        scene_path, _ = build_strike_scene(mission_path, seed, team=scene_team)
        flight_env = VelocityEnv(
            sim,
            scene_path,
            airframe,
            propulsion,
            enable_depth=True,
            monitor_contacts=True,
            max_speed_mps=float(max_speed_mps),
            max_horizontal_accel_mps2=float(max_horizontal_accel_mps2),
            strike_probe_forward_m=probe,
        )
        is_model_surface = config.strike.contact_surface == "model"
        backend = IsaacBackend(
            flight_env,
            strike_rect_m=config.strike.contact_rect_m,
            v_min_mps=config.strike.v_min_mps,
            incidence_max_deg=config.strike.incidence_max_deg,
            max_plane_distance_m=0.14 if is_model_surface else 0.02,
            strike_forward_offset_m=probe,
            min_contact_force_n=2.0 if is_model_surface else 0.0,
            allow_dynamic_spawn=True,
        )
        mission = MissionEnv(
            config,
            backend=backend,
            mission_loop=True,
            default_team=scene_team,
            default_stage=stage,
            interactive_replay=interactive_replay,
            obs_schema=obs_schema,
        )
        return mission, flight_env, None

    if config.task is Task.C:
        if config.launch is None or config.deflection is None:
            raise ValueError("Task C requires launch and deflection config.")
        scene_team = resolve_scene_team(config, team, seed)
        probe_forward = (
            config.deflection.probe_forward_m
            if config.deflection.contact_surface == "probe"
            else 0.0
        )
        probe_cross = (
            config.deflection.probe_cross_m
            if config.deflection.contact_surface == "probe"
            else 0.0
        )
        scene_path, _ = build_c_scene(mission_path, seed, team=scene_team)
        flight_env = VelocityEnv(
            sim,
            scene_path,
            airframe,
            propulsion,
            enable_depth=True,
            monitor_contacts=True,
            max_speed_mps=float(max_speed_mps),
            max_horizontal_accel_mps2=float(max_horizontal_accel_mps2),
            strike_probe_forward_m=probe_forward,
            strike_probe_cross_m=probe_cross,
            extra_rigid_prims=(DART_PRIM,),
            extra_contact_prims=(DART_PRIM,),
        )
        backend = IsaacBackend(flight_env, allow_dynamic_spawn=True)
        c_backend = CBackend(
            backend,
            flight_env,
            launch_delay_s=config.launch.delay_s,
            manual_launch=manual_launch or interactive_replay,
            dart_mass_kg=float(config.launch.dart_mass_kg),
            downwash_wake_enabled=bool(
                config.intercept.downwash_wake_enabled if config.intercept is not None else False
            ),
        )
        mission = MissionEnv(
            config,
            backend=c_backend,
            mission_loop=True,
            default_team=scene_team,
            default_stage=stage,
            dart_speed_mps=dart_speed_mps,
            dart_elevation_deg=dart_elevation_deg,
            interactive_replay=interactive_replay,
            obs_schema=obs_schema,
        )
        return mission, flight_env, c_backend

    raise ValueError(f"Unsupported task {config.task!r}")
