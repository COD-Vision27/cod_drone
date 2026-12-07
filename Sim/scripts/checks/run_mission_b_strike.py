"""Verify task B strike assembly: speed envelope and geometric strike contact."""

from __future__ import annotations

import sys
from argparse import ArgumentParser
from math import hypot
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[2]
TRANSIT_SPEED_MPS = 1.0
STRIKE_SPEED_MPS = 2.5
MAX_SPEED_MPS = 3.0
MAX_HORIZONTAL_ACCEL_MPS2 = 2.5
TRANSIT_TIMEOUT_STEPS = 300
STRIKE_TIMEOUT_STEPS = 140
POSITION_TOLERANCE_M = 0.35


def _check_frame(frame, label: str) -> None:
    if not frame.state.validity or not frame.depth_valid:
        raise RuntimeError(f"{label}: invalid pose or depth frame.")
    if len(frame.sector_distance_m) != 24 or len(frame.sector_valid) != 24:
        raise RuntimeError(f"{label}: expected 24 distances and 24 validity flags.")
    if frame.state.height_valid or frame.state.height_agl_down_tof_m is not None:
        raise RuntimeError(f"{label}: expected unavailable down-ToF height.")
    print(
        f"{label}: t={frame.state.use_time_s:.2f}s "
        f"pos=({frame.state.position_world_m[0]:.2f},"
        f"{frame.state.position_world_m[1]:.2f},"
        f"{frame.state.position_world_m[2]:.2f}) "
        f"depth_age={frame.depth_age_s:.3f}s",
        flush=True,
    )


def _fly_to_xy(backend, frame, target_xy: tuple[float, float]):
    for _ in range(TRANSIT_TIMEOUT_STEPS):
        x, y = frame.state.position_world_m[:2]
        dx, dy = target_xy[0] - x, target_xy[1] - y
        if hypot(dx, dy) <= POSITION_TOLERANCE_M:
            return frame
        vx = min(max(0.8 * dx, 0.0), TRANSIT_SPEED_MPS)
        vy = min(max(0.8 * dy, -TRANSIT_SPEED_MPS), TRANSIT_SPEED_MPS)
        frame = backend.step(vx, vy, 0.0)
    raise RuntimeError(
        f"did not reach observation point; position={frame.state.position_world_m}"
    )


def _run(cfg, config_path: Path, seed: int) -> None:
    from airplan_sim.airframe import read_airframe_config
    from airplan_sim.config.loader import load_mission_config
    from airplan_sim.config.schema import Task
    from airplan_sim.envs.isaac_backend import IsaacBackend
    from airplan_sim.envs.scene_builder import build_strike_scene
    from airplan_sim.propulsion import PropulsionConfig
    from airplan_sim.velocity_env import VelocityEnv
    from isaaclab.sim import SimulationContext

    config_path = config_path or (SIM_ROOT / "config/missions/b_strike.yaml")
    config = load_mission_config(config_path, SIM_ROOT, require_assets=True)
    if config.task is not Task.B or config.strike is None:
        raise ValueError("This smoke requires task B and its strike config.")
    probe_forward = (
        config.strike.probe_forward_m
        if config.strike.contact_surface == "probe"
        else 0.0
    )
    scene_path, layout = build_strike_scene(config_path, seed)
    print(f"scene={scene_path}", flush=True)
    flight_env = VelocityEnv(
        SimulationContext(cfg),
        scene_path,
        read_airframe_config(SIM_ROOT / "config/micro150.yaml"),
        PropulsionConfig.from_file(SIM_ROOT / "config/micro150_sim_propulsion.yaml"),
        enable_depth=True,
        monitor_contacts=True,
        max_speed_mps=MAX_SPEED_MPS,
        max_horizontal_accel_mps2=MAX_HORIZONTAL_ACCEL_MPS2,
        strike_probe_forward_m=probe_forward,
    )
    backend = IsaacBackend(
        flight_env,
        strike_rect_m=config.strike.contact_rect_m,
        v_min_mps=config.strike.v_min_mps,
        incidence_max_deg=config.strike.incidence_max_deg,
        max_plane_distance_m=0.02,
        strike_forward_offset_m=probe_forward,
    )
    try:
        frame = backend.reset(layout)
        _check_frame(frame, "first frame")
        if frame.strike_contact is not None:
            raise RuntimeError("Strike contact reported at spawn.")
        flight_env.set_target_height(layout.observation_waypoint_world[2])
        frame = _fly_to_xy(
            backend, frame, layout.observation_waypoint_world[:2]
        )
        _check_frame(frame, "observation")
        plate = layout.target_plate()
        if plate is None:
            raise RuntimeError("The strike scene has no target plate.")
        flight_env.set_target_height(plate.center_world[2])
        peak_speed = 0.0
        contact = None
        for _ in range(STRIKE_TIMEOUT_STEPS):
            frame = backend.step(STRIKE_SPEED_MPS, 0.0, 0.0)
            peak_speed = max(
                peak_speed, hypot(*frame.state.velocity_world_mps[:2])
            )
            if frame.strike_contact is not None:
                contact = frame.strike_contact
                break
        if peak_speed < config.strike.v_min_mps:
            raise RuntimeError(f"peak horizontal speed only {peak_speed:.3f} m/s")
        if contact is None:
            pos = frame.state.position_world_m
            raise RuntimeError(f"no strike contact; final position={pos}")
        print(
            f"strike: t={contact.t_s:.2f}s normal_speed={contact.normal_speed_mps:.3f} "
            f"incidence={contact.incidence_deg:.2f}deg "
            f"contact_point={contact.contact_point_world}",
            flush=True,
        )
        print(f"measured peak horizontal speed: {peak_speed:.3f} m/s", flush=True)
        if contact.normal_speed_mps <= config.strike.v_min_mps:
            raise RuntimeError("normal strike speed is below the configured minimum")
        if contact.incidence_deg > config.strike.incidence_max_deg:
            raise RuntimeError("strike incidence exceeds the configured maximum")
        print("MISSION_B_STRIKE_ASSEMBLY_PASS", flush=True)
    finally:
        backend.close()


def main() -> None:
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab_physx.physics import PhysxCfg

    from airplan_sim.core.errors import AirplanError

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    add_launcher_args(parser)
    parser.set_defaults(device="cpu")
    args = parser.parse_args()
    args.enable_cameras = True
    cfg = SimulationCfg(
        device=args.device,
        dt=0.005,
        render_interval=10,
        enable_scene_query_support=True,
        physics=PhysxCfg(),
    )
    with launch_simulation(cfg, args):
        try:
            _run(cfg, args.config, args.seed)
        except (AirplanError, OSError, RuntimeError, ValueError) as error:
            print(f"MISSION_B_STRIKE_ASSEMBLY_FAIL: {error}", file=sys.stderr, flush=True)
            raise SystemExit(1) from error


if __name__ == "__main__":
    sys.path.insert(0, str(SIM_ROOT))
    main()
