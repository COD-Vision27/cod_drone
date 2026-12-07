"""Verify the static marker scene and a short non-contact Isaac sensor run."""

import sys
from argparse import ArgumentParser
from math import hypot
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[2]
PLATFORM_CLEARANCE_M = 0.50
LATERAL_SPEED_MPS = 0.30


def _check_markers(stage, layout, marker_scope: str) -> None:
    from pxr import UsdShade

    path = marker_scope.replace("/World/", "/World/Arena/", 1)
    scope = stage.GetPrimAtPath(path)
    markers = tuple(scope.GetChildren()) if scope else ()
    if len(markers) != 3 or len(layout.plates) != 3:
        raise RuntimeError(f"Expected three composed markers, got {len(markers)}.")
    for marker, spec in zip(markers, layout.plates, strict=True):
        variants = marker.GetVariantSets()
        team = variants.GetVariantSelection("team")
        digit = variants.GetVariantSelection("digit")
        if (team, digit) != (spec.team, str(spec.plate_id)):
            raise RuntimeError(f"Unexpected variants on {marker.GetPath()}: {team}/{digit}.")
        for part, expected in (
            ("LightBarLeft", f"Team{team.title()}"),
            ("LightBarRight", f"Team{team.title()}"),
            ("DigitDecal", f"Digit{digit}"),
        ):
            bound, _ = UsdShade.MaterialBindingAPI(marker.GetChild(part)).ComputeBoundMaterial()
            if not bound or bound.GetPrim().GetName() != expected:
                raise RuntimeError(f"Unresolved marker material on {marker.GetPath()}/{part}.")
        print(f"{marker.GetPath()}: team={team} digit={digit}", flush=True)


def _check_frame(frame, label: str) -> None:
    if not frame.state.validity or not frame.depth_valid:
        raise RuntimeError(f"{label}: invalid pose or depth frame.")
    if len(frame.sector_distance_m) != 24 or len(frame.sector_valid) != 24:
        raise RuntimeError(f"{label}: expected 24 distances and 24 validity flags.")
    if frame.state.height_valid or frame.state.height_agl_down_tof_m is not None:
        raise RuntimeError(f"{label}: expected unavailable down-ToF height.")
    print(
        f"{label}: t={frame.state.use_time_s:.2f}s depth_age={frame.depth_age_s:.3f}s "
        f"sectors={sum(frame.sector_valid)}/24 z={frame.state.height_world_z_m:.3f}m "
        "agl=unavailable",
        flush=True,
    )


def main() -> None:
    """Compose the scene, then sample depth during a bounded platform maneuver."""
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
            _run_assembly(cfg, args.config, args.seed, args.team)
        except (AirplanError, OSError, RuntimeError, ValueError) as error:
            print(f"MISSION_B_OBSERVATION_ASSEMBLY_FAIL: {error}", file=sys.stderr, flush=True)
            raise SystemExit(1) from error
        print("MISSION_B_OBSERVATION_ASSEMBLY_PASS", flush=True)


def _run_assembly(cfg, config_path: Path | None, seed: int, team: str | None = None) -> None:
    # Import USD after Kit starts so it supplies the process's USD libraries.
    from isaaclab.sim import SimulationContext

    from airplan_sim.airframe import read_airframe_config
    from airplan_sim.envs.isaac_backend import IsaacBackend
    from airplan_sim.envs.scene_builder import (
        DEFAULT_MISSION,
        MARKER_SCOPE,
        build_observation_scene,
    )
    from airplan_sim.propulsion import PropulsionConfig
    from airplan_sim.velocity_env import VelocityEnv

    path, layout = build_observation_scene(config_path or DEFAULT_MISSION, seed, team=team)
    env = VelocityEnv(
        SimulationContext(cfg),
        path,
        read_airframe_config(SIM_ROOT / "config/micro150.yaml"),
        PropulsionConfig.from_file(SIM_ROOT / "config/micro150_sim_propulsion.yaml"),
        enable_depth=True,
        monitor_contacts=True,
    )
    _check_markers(env.sim.stage, layout, MARKER_SCOPE)
    backend = IsaacBackend(env)
    try:
        start = backend.reset(layout)
        _check_frame(start, "first frame")
        env.set_target_height(layout.drone_start_position_world[2] + PLATFORM_CLEARANCE_M)
        step = backend.step(0.0, 0.0, 0.0)
        _check_frame(step, "zero action")
        if step.state.frame_id != start.state.frame_id + 1:
            raise RuntimeError("The fixed-step state frame did not advance.")
        for _ in range(59):
            backend.step(0.0, 0.0, 0.0)
        maximum_speed = 0.0
        for _ in range(20):
            step = backend.step(0.0, LATERAL_SPEED_MPS, 0.0)
            maximum_speed = max(maximum_speed, hypot(*step.state.velocity_world_mps[:2]))
        _check_frame(step, "lateral motion")
        if maximum_speed < 0.2:
            raise RuntimeError(f"The lateral command reached only {maximum_speed:.3f} m/s.")
        print(f"Measured peak horizontal speed: {maximum_speed:.3f} m/s", flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    sys.path.insert(0, str(SIM_ROOT))
    main()
