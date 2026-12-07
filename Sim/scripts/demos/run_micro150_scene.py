"""Fly the micro150 in RMUC and exercise range, depth, or obstacle avoidance."""

import sys
from argparse import ArgumentParser
from math import atan2, degrees
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg
from isaaclab_physx.physics import PhysxCfg


SIM_ROOT = Path(__file__).resolve().parents[2]
CLIMB_M = 0.50
FORWARD_SPEED_MPS = 0.50
BRAKE_RANGE_M = 0.40


def _add_wall(stage, path, origin, heading, face_distance, size=(0.10, 1.0, 0.8)) -> None:
    from pxr import Gf, UsdGeom, UsdPhysics

    x, y, z = origin
    forward_x, forward_y = heading[:2]
    wall = UsdGeom.Cube.Define(stage, path)
    wall.CreateSizeAttr(1.0)
    center_distance = face_distance + size[0] / 2.0
    wall.AddTranslateOp().Set(Gf.Vec3d(x + center_distance * forward_x, y + center_distance * forward_y, z))
    wall.AddRotateZOp().Set(degrees(atan2(forward_y, forward_x)))
    wall.AddScaleOp().Set(Gf.Vec3f(*size))
    wall.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.2, 0.08)])
    UsdPhysics.CollisionAPI.Apply(wall.GetPrim())


def add_demo_wall(env, start) -> None:
    x, y, z = start.position_w_m
    _add_wall(env.sim.stage, "/World/RangeDemoWall", (x, y, z + CLIMB_M), env.heading_w.tolist(), 1.25)


def log_state(phase, vx, state, *, vy=0.0) -> None:
    x, y, z = state.position_w_m
    actual_vx, actual_vy, actual_vz = state.velocity_w_mps
    sample = state.forward_range
    if not sample.valid:
        reading = "invalid"
    elif sample.distance_m is None:
        reading = "clear"
    else:
        reading = f"{sample.distance_m:.3f}"
    print(
        f"{phase:8} {state.time_s:7.2f} {vx:6.2f} {vy:7.2f} "
        f"{x:9.3f} {y:9.3f} {z:8.3f} {actual_vx:6.3f} {actual_vy:6.3f} {actual_vz:6.3f} {reading:>9}",
        flush=True,
    )


def fly_phase(env, phase, vx, steps):
    for step in range(1, steps + 1):
        state = env.step(vx, 0.0)
        if step == 1 or step % 10 == 0:
            log_state(phase, vx, state)
    return state


def fly_range_demo(env, state) -> None:
    braking = False
    for step in range(1, 81):
        sample = state.forward_range
        if not braking:
            if not sample.valid:
                print(f"Brake trigger at {state.time_s:.2f} s: invalid range sample", flush=True)
                braking = True
            elif sample.distance_m is not None and sample.distance_m <= BRAKE_RANGE_M:
                print(f"Brake trigger at {state.time_s:.2f} s: forward range {sample.distance_m:.3f} m", flush=True)
                braking = True
        vx = 0.0 if braking else FORWARD_SPEED_MPS
        state = env.step(vx, 0.0)
        if step == 1 or step % 10 == 0:
            log_state("brake" if braking else "approach", vx, state)


def fly_depth_demo(env, state) -> None:
    import numpy as np

    from airplan_sim.depth_sectors import AZIMUTH_BINS

    origin = state.depth_frame.camera_position_w_m
    heading = np.asarray(env.heading_w.tolist())
    face_distance = 1.0
    face = origin + heading * face_distance
    _add_wall(env.sim.stage, "/World/DepthDemoWall", origin, heading, face_distance)

    def read_center(frame):
        intrinsics = frame.intrinsics
        row, col = intrinsics.height // 2, intrinsics.width // 2
        ray = np.array([(col - intrinsics.cx) / intrinsics.fx, (row - intrinsics.cy) / intrinsics.fy, 1.0])
        world_ray = frame.optical_to_world_rotation @ ray
        expected = float(((face - frame.camera_position_w_m) @ heading) / (world_ray @ heading))
        measured = float(frame.depth_m[row, col])
        if not np.isfinite(measured) or abs(measured - expected) > 0.02:
            raise RuntimeError(f"Center depth {measured:.3f} m differs from the expected {expected:.3f} m.")
        return measured

    before = env.step(0.0, 0.0).depth_frame
    initial_depth = read_center(before)
    if abs(initial_depth - face_distance) > 0.02:
        raise RuntimeError(f"Initial depth {initial_depth:.3f} m is outside the 1 m target tolerance.")
    after = before
    final_depth = initial_depth
    for _ in range(20):
        next_frame = env.step(FORWARD_SPEED_MPS, 0.0).depth_frame
        if next_frame.frame_id != after.frame_id + 1 or not np.isclose(
            next_frame.capture_time_s - after.capture_time_s, 0.05, atol=1e-6
        ):
            raise RuntimeError("Depth frame ID or capture time did not advance with the flight step.")
        after = next_frame
        final_depth = read_center(after)
    middle = slice(AZIMUTH_BINS // 2 - 1, AZIMUTH_BINS // 2 + 1)
    valid_before = before.sectors.valid.reshape(-1, AZIMUTH_BINS)[:, middle]
    valid_after = after.sectors.valid.reshape(-1, AZIMUTH_BINS)[:, middle]
    common = valid_before & valid_after
    distances_before = before.sectors.distance_m.reshape(-1, AZIMUTH_BINS)[:, middle][common]
    distances_after = after.sectors.distance_m.reshape(-1, AZIMUTH_BINS)[:, middle][common]
    if initial_depth - final_depth < 0.10 or not common.any() or not np.all(distances_before - distances_after > 0.10):
        raise RuntimeError("Forward flight did not reduce the measured depth and center sector distances.")
    print(f"DEPTH_DEMO_PASS {before.depth_m.shape[1]}x{before.depth_m.shape[0]}", flush=True)
    print(f"Frame {before.frame_id} at {before.capture_time_s:.2f} s: center {initial_depth:.3f} m", flush=True)
    print(f"Frame {after.frame_id} at {after.capture_time_s:.2f} s: center {final_depth:.3f} m", flush=True)
    print(f"Center sector distances (m): {distances_before.round(3)} -> {distances_after.round(3)}", flush=True)


def _collision_radius(env) -> float:
    from pxr import Gf, UsdGeom

    body = env.sim.stage.GetPrimAtPath(env.drone.root_view.prim_paths[0])
    collider = body.GetChild("collision_envelope")
    body_from_collider, _ = UsdGeom.XformCache().ComputeRelativeTransform(collider, body)
    return max(
        body_from_collider.Transform(Gf.Vec3d(point)).GetLength()
        for point in UsdGeom.Mesh(collider).GetPointsAttr().Get()
    )


def fly_avoidance_demo(env, state, obstacle_side: str) -> None:
    import numpy as np

    from airplan_sim.sector_avoidance import SectorAvoidance

    policy = SectorAvoidance(env.depth_camera.azimuth_edges)
    # Only the fixture and evaluation use the authored obstacle geometry.
    start = np.asarray(state.position_w_m)
    forward = np.asarray(env.heading_w.tolist())
    left = np.array([-forward[1], forward[0], 0.0])
    side_sign = 1.0 if obstacle_side == "left" else -1.0
    face_distance = 0.90
    size = (0.10, 0.44, 0.8)
    obstacle_origin = start + side_sign * 0.18 * left
    obstacle_center = obstacle_origin + (face_distance + size[0] / 2.0) * forward
    _add_wall(env.sim.stage, "/World/AvoidanceBoard", obstacle_origin, forward, face_distance, size)
    # This farther wall provides depth returns for the clear lanes.
    _add_wall(env.sim.stage, "/World/AvoidanceBackground", start, forward, 2.65, (0.10, 4.0, 0.8))
    half_size = np.asarray(size) / 2
    radius = _collision_radius(env)
    world_to_board = np.stack((forward, left, [0.0, 0.0, 1.0]))

    # Advance once so both panels are present in the first sensor observation.
    state = env.step(0.0, 0.0)
    minimum_clearance = float("inf")
    peak_contact = state.contact_peak_n
    first_turn = None
    for tick in range(120):
        vx, vy = policy.command(state.depth_frame.sectors, state.forward_range)
        if vy != 0.0 and first_turn is None:
            first_turn = "left" if vy > 0.0 else "right"
            print(f"First avoidance command: {first_turn} at {state.time_s:.2f} s", flush=True)
        state = env.step(vx, vy)
        local = world_to_board @ (np.asarray(state.position_w_m) - obstacle_center)
        clearance = float(np.linalg.norm(np.maximum(np.abs(local) - half_size, 0.0))) - radius
        minimum_clearance = min(minimum_clearance, clearance)
        peak_contact = max(peak_contact, state.contact_peak_n)
        if tick == 0 or (tick + 1) % 20 == 0:
            log_state("avoid", vx, state, vy=vy)

    progress = float((np.asarray(state.position_w_m) - start) @ forward)
    expected_turn = "right" if obstacle_side == "left" else "left"
    print(
        f"Board {obstacle_side}; direction={first_turn}; progress={progress:.3f} m; "
        f"clearance_lower_bound={minimum_clearance:.3f} m; peak_contact={peak_contact:.4f} N",
        flush=True,
    )
    if (
        first_turn != expected_turn
        or progress - radius <= face_distance + size[0]
        or minimum_clearance < 0.10
        or peak_contact > 1e-3
    ):
        raise RuntimeError("Avoidance demo did not meet the direction, passage, clearance, or contact criteria.")
    print(f"AVOIDANCE_DEMO_PASS {obstacle_side}", flush=True)


def main() -> None:
    from airplan_sim.rendered_depth import DEFAULT_DEPTH_CONFIG, ForwardDepthConfig

    parser = ArgumentParser(description=__doc__)
    demos = parser.add_mutually_exclusive_group()
    demos.add_argument("--range-demo", choices=("wall", "clear"), help="Fly under the same range rule with or without a wall.")
    demos.add_argument("--depth-demo", action="store_true", help="Validate RTX axial depth before and after a forward command.")
    demos.add_argument("--avoidance-demo", choices=("left", "right"), help="Avoid a board offset to the specified side.")
    parser.add_argument("--depth-config", type=Path, help="Override the front depth camera YAML for camera demos.")
    add_launcher_args(parser)
    parser.set_defaults(device="cpu")
    args = parser.parse_args()
    depth_config = None
    args.enable_cameras = args.depth_demo or args.avoidance_demo is not None
    if args.enable_cameras:
        try:
            depth_config = ForwardDepthConfig.from_file(args.depth_config or DEFAULT_DEPTH_CONFIG)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    elif args.depth_config is not None:
        parser.error("--depth-config requires --depth-demo or --avoidance-demo.")
    cfg = SimulationCfg(
        device=args.device, dt=0.005, render_interval=10, enable_scene_query_support=True, physics=PhysxCfg()
    )
    with launch_simulation(cfg, args):
        from isaaclab.sim import SimulationContext

        from airplan_sim.airframe import read_airframe_config
        from airplan_sim.propulsion import PropulsionConfig
        from airplan_sim.velocity_env import VelocityEnv

        env = VelocityEnv(
            SimulationContext(cfg),
            SIM_ROOT / "assets/scenes/micro150_rmuc2027_field.usda",
            read_airframe_config(SIM_ROOT / "config/micro150.yaml"),
            PropulsionConfig.from_file(SIM_ROOT / "config/micro150_sim_propulsion.yaml"),
            enable_depth=args.enable_cameras,
            depth_config=depth_config,
            monitor_contacts=args.avoidance_demo is not None,
        )
        start = env.reset()
        if args.range_demo == "wall":
            add_demo_wall(env, start)
        x, y, z = start.position_w_m
        print(f"Platform spawn (m): ({x:.3f}, {y:.3f}, {z:.3f})", flush=True)
        env.set_target_height(z + CLIMB_M)
        print("phase       t(s)  cmd_x   cmd_y      x(m)      y(m)     z(m)     vx     vy     vz  range(m)", flush=True)
        state = fly_phase(env, "climb", 0.0, 60)
        if args.depth_demo:
            fly_depth_demo(env, state)
        elif args.avoidance_demo is not None:
            fly_avoidance_demo(env, state, args.avoidance_demo)
        elif args.range_demo is None:
            fly_phase(env, "forward", FORWARD_SPEED_MPS, 40)
            fly_phase(env, "brake", 0.0, 40)
        else:
            fly_range_demo(env, state)


if __name__ == "__main__":
    if not __package__:
        # Add Sim/ to the import path when running this file directly.
        sys.path.insert(0, str(SIM_ROOT))
    main()
