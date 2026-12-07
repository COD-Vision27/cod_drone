"""Benchmark single-process InteractiveScene + TiledCamera GPU throughput for RMUC2027."""

from __future__ import annotations

from argparse import ArgumentParser
import math
from pathlib import Path
import sys
import time

SIM_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab_physx.physics import PhysxCfg

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--no-camera", action="store_true")
    add_launcher_args(parser)
    parser.set_defaults(device="cuda:0", visualizer="none")
    args = parser.parse_args()
    args.enable_cameras = not args.no_camera

    sim_cfg = SimulationCfg(
        device=args.device,
        dt=0.005,
        render_interval=10,
        enable_scene_query_support=True,
        physics=PhysxCfg(),
    )

    with launch_simulation(sim_cfg, args):
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg
        from isaaclab.sim import SimulationContext
        from isaaclab.utils import configclass
        from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg
        import torch

        from airplan_sim.airframe import read_airframe_config, read_mass_properties, read_rotor_layout
        from airplan_sim.propulsion import PropulsionConfig, QuadrotorPropulsion
        from airplan_sim.rendered_depth import DEFAULT_DEPTH_CONFIG, ForwardDepthConfig

        field_vis = str((SIM_ROOT / "assets/map/rmuc2027/rmuc2027_scene.usdc").resolve())
        field_col = str((SIM_ROOT / "assets/map/rmuc2027/rmuc2027_collision.usdc").resolve())
        drone_usd = str((SIM_ROOT / "assets/micro150/micro150.usdc").resolve())
        depth_cfg = ForwardDepthConfig.from_file(DEFAULT_DEPTH_CONFIG)
        half_fov = math.radians(depth_cfg.horizontal_fov_deg / 2.0)
        aperture = 24.0

        @configclass
        class VecNavSceneCfg(InteractiveSceneCfg):
            dome_light = AssetBaseCfg(
                prim_path="/World/Light",
                spawn=sim_utils.DomeLightCfg(intensity=1200.0),
            )
            field = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/Field",
                spawn=sim_utils.UsdFileCfg(usd_path=field_vis),
            )
            field_collision = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/FieldCollision",
                spawn=sim_utils.UsdFileCfg(usd_path=field_col, visible=False),
            )
            drone = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Micro150",
                spawn=sim_utils.UsdFileCfg(usd_path=drone_usd, activate_contact_sensors=True),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(1.03237595, 1.1366742, 1.78575),
                    rot=(0.92387953, 0.0, 0.0, 0.38268343),
                ),
            )
            contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Micro150/Geometry/base_link")
            depth_camera = (
                TiledCameraCfg(
                    prim_path="{ENV_REGEX_NS}/Micro150/Geometry/base_link/front_camera_mount/DepthCamera",
                    width=depth_cfg.width,
                    height=depth_cfg.height,
                    update_period=0.05,
                    data_types=["distance_to_image_plane"],
                    spawn=sim_utils.PinholeCameraCfg(
                        focal_length=aperture / (2.0 * math.tan(half_fov)),
                        horizontal_aperture=aperture,
                        clipping_range=depth_cfg.clipping_range_m,
                    ),
                    offset=TiledCameraCfg.OffsetCfg(
                        pos=depth_cfg.position_offset_m,
                        rot=depth_cfg.orientation_offset_xyzw,
                        convention="world",
                    ),
                    renderer_cfg=IsaacRtxRendererCfg(),
                )
                if not args.no_camera
                else None
            )

        sim = SimulationContext(sim_cfg)
        scene_cfg = VecNavSceneCfg(
            num_envs=args.num_envs,
            env_spacing=36.0,
            replicate_physics=True,
        )
        scene = InteractiveScene(scene_cfg)
        sim.reset()

        drone = scene["drone"]
        contact = scene["contact"]
        cam = scene["depth_camera"] if not args.no_camera else None

        airframe = read_airframe_config(SIM_ROOT / "config/micro150.yaml")
        motor = PropulsionConfig.from_file(SIM_ROOT / "config/micro150_sim_propulsion.yaml")
        layout = read_rotor_layout(
            sim.stage,
            "/World/envs/env_0/Micro150",
            "/World/envs/env_0/Micro150/Geometry/base_link",
            airframe.rotors,
        )
        propulsion = QuadrotorPropulsion(motor, layout, args.num_envs, sim.get_physics_dt(), sim.device)
        mass_kg = float(read_mass_properties(drone)["mass_kg"])
        com = drone.data.body_com_pose_b.torch[:, 0, :3]
        inv_mix = torch.linalg.inv(propulsion.thrust_allocation_matrix(com).cpu()).to(sim.device)  # (N, 4, 4)
        hover_wrench = torch.tensor([mass_kg * 9.81, 0.0, 0.0, 0.0], device=sim.device)
        hover_cmd = (
            torch.bmm(inv_mix, hover_wrench.view(1, 4, 1).expand(args.num_envs, -1, -1))
            .squeeze(-1)
            .clamp(0.0, motor.max_thrust_n)
            / motor.max_thrust_n
        ).sqrt()

        scene.reset()
        propulsion.reset()

        # Warmup 3 RL steps
        for _ in range(3):
            for _ in range(10):
                propulsion.queue_wrench(drone, hover_cmd)
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(sim.get_physics_dt())
            if sim.is_rendering:
                sim.render()
            if cam is not None:
                cam.update(0.05)

        t0 = time.monotonic()
        for _ in range(args.steps):
            for _ in range(10):
                propulsion.queue_wrench(drone, hover_cmd)
                scene.write_data_to_sim()
                sim.step(render=False)
                scene.update(sim.get_physics_dt())
            if sim.is_rendering:
                sim.render()
            if cam is not None:
                cam.update(0.05)
        elapsed = time.monotonic() - t0
        total_env_steps = args.steps * args.num_envs
        fps = total_env_steps / max(elapsed, 1e-6)
        z_local = (drone.data.root_link_pos_w.torch[:, 2] - scene.env_origins[:, 2]).mean().item()
        c_max = torch.linalg.vector_norm(contact.data.net_normal_forces_w.torch[:, 0], dim=-1).max().item()
        cam_shape = tuple(cam.data.output["distance_to_image_plane"].torch.shape) if cam is not None else None
        vram_mb = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        print(
            f"PROBE_VEC_PASS num_envs={args.num_envs} device={args.device} "
            f"steps={args.steps} elapsed_s={elapsed:.2f} total_env_fps={fps:.1f} "
            f"mean_z={z_local:.4f} max_contact_n={c_max:.3f} cam_shape={cam_shape} "
            f"torch_cuda_mb={vram_mb:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    sys.path.insert(0, str(SIM_ROOT))
    main()
