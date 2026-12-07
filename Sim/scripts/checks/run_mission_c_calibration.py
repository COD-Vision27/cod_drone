"""Calibrate the C baseline: an untouched dart must hit the protected plate."""

from __future__ import annotations

import sys
from argparse import ArgumentParser
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[2]
MAX_STEPS = 240


def _run(cfg, config_path: Path | None, seed: int, team: str | None = None) -> None:
    from airplan_sim.airframe import read_airframe_config
    from airplan_sim.config.loader import load_mission_config
    from airplan_sim.config.schema import Task
    from airplan_sim.envs.c_backend import CBackend, DART_PRIM
    from airplan_sim.envs.isaac_backend import IsaacBackend
    from airplan_sim.envs.scene_builder import build_c_scene
    from airplan_sim.propulsion import PropulsionConfig
    from airplan_sim.velocity_env import VelocityEnv
    from isaaclab.sim import SimulationContext

    config_path = config_path or (SIM_ROOT / "config/missions/c_intercept.yaml")
    config = load_mission_config(config_path, SIM_ROOT, require_assets=True)
    if config.task is not Task.C or config.launch is None:
        raise ValueError("This calibration requires task C and its launch config.")
    scene_path, layout = build_c_scene(config_path, seed, team=team)
    print(f"scene={scene_path}", flush=True)
    flight_env = VelocityEnv(
        SimulationContext(cfg),
        scene_path,
        read_airframe_config(SIM_ROOT / "config/micro150.yaml"),
        PropulsionConfig.from_file(SIM_ROOT / "config/micro150_sim_propulsion.yaml"),
        enable_depth=False,
        monitor_contacts=True,
        extra_rigid_prims=(DART_PRIM,),
        extra_contact_prims=(DART_PRIM,),
    )
    backend = IsaacBackend(flight_env)
    c_backend = CBackend(
        backend, flight_env, launch_delay_s=config.launch.delay_s
    )
    try:
        frame = c_backend.reset(layout)
        print(
            f"reset: drone={frame.state.position_world_m} "
            f"dart={frame.dart_position_world} "
            f"launch={layout.dart_launch_world} velocity={layout.dart_velocity_world}",
            flush=True,
        )
        plate = layout.target_plate()
        if plate is None:
            raise RuntimeError("The C layout has no protected plate.")
        for step in range(MAX_STEPS):
            frame = c_backend.step(0.0, 0.0, 0.0)
            if step % 20 == 0 or frame.dart_plate_hit:
                print(
                    f"t={frame.state.use_time_s:.2f}s "
                    f"dart={frame.dart_position_world} "
                    f"plate_dist={frame.dart_plate_distance_m} "
                    f"hit={frame.dart_plate_hit}",
                    flush=True,
                )
            if frame.dart_contact is not None:
                raise RuntimeError(
                    "The untouched drone unexpectedly contacted the dart: "
                    f"{frame.dart_contact}"
                )
            if frame.dart_plate_hit:
                break
        print(
            f"final t={frame.state.use_time_s:.2f}s "
            f"dart={frame.dart_position_world} "
            f"min_plate_distance={frame.dart_plate_distance_m} "
            f"plate_hit={frame.dart_plate_hit}",
            flush=True,
        )
        if not frame.dart_plate_hit:
            raise RuntimeError("The untouched dart did not hit the protected plate.")
        if frame.dart_plate_distance_m is None or frame.dart_plate_distance_m > 0.30:
            raise RuntimeError("Dart plate distance is inconsistent with the contact.")
        print("MISSION_C_CALIBRATION_PASS", flush=True)
    finally:
        c_backend.close()


def main() -> None:
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab_physx.physics import PhysxCfg

    from airplan_sim.core.errors import AirplanError

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--team", choices=("blue", "red", "auto"), default=None)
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
            _run(cfg, args.config, args.seed, args.team)
        except (AirplanError, OSError, RuntimeError, ValueError) as error:
            print(f"MISSION_C_CALIBRATION_FAIL: {error}", file=sys.stderr, flush=True)
            raise SystemExit(1) from error


if __name__ == "__main__":
    sys.path.insert(0, str(SIM_ROOT))
    main()
