"""Single-process GPU-vectorized Task A (navigation + obstacle avoidance) SB3 VecEnv."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

from gymnasium import spaces
import numpy as np
from stable_baselines3.common.vec_env import VecEnv
import torch

from airplan_sim.config.schema import MissionConfig, Task
from airplan_sim.contracts.action import MODE_LIMITS, ActionMode
from airplan_sim.contracts.observation import (
    AGE_SCALE,
    EGO_ANGULAR_SCALE,
    EGO_VELOCITY_SCALE,
    HEIGHT_SCALE,
    OBSERVATION_SCHEMA_V1,
    OBSERVATION_V1_SIZE,
    PRECISION_SCALE,
    SECTOR_DISTANCE_SCALE,
    TARGET_DISTANCE_SCALE,
    TARGET_SCALES,
    VERTICAL_VELOCITY_SCALE,
    resolve_ego_velocity_scale,
)
from airplan_sim.mission.a_controller import (
    ARRIVAL_RADIUS_M,
    ARRIVAL_SPEED_MPS,
    CRASH_FORCE_N,
    DEFAULT_BOUNDS_MAX,
    DEFAULT_BOUNDS_MIN,
    TAKEOFF_CLEARANCE_M,
    TAKEOFF_TARGET_OFFSET_M,
)
from airplan_sim.envs.procedural_obstacles import (
    NUM_PROCEDURAL_OBSTACLES,
    OBSTACLE_SPECS,
    PARKED_Z_M,
    parked_obstacle_poses,
    sample_obstacle_course_episode,
)
from airplan_sim.perception.batch_depth import AZIMUTH_BINS, BatchDepthProjector
from airplan_sim.safety.clearance_envelope import apply_clearance_speed_envelope_batch
from airplan_sim.training.domain_randomization import Sim2RealDRConfig
from airplan_sim.training.rewards import ARewardConfig

CONTROL_STEPS = 10
UNKNOWN_DEPTH_AGE_S = 1.0
FRONT_STOP_M = 0.40
SECTOR_STOP_M = 0.50


@dataclass(frozen=True)
class VecNavStateMetrics:
    """Per-step aggregate counters across all parallel environments."""

    arrived: int = 0
    crashed: int = 0
    oob: int = 0
    timed_out: int = 0


def pack_observation_v1_batch(
    *,
    pos_local_m: torch.Tensor,
    vel_world_mps: torch.Tensor,
    quat_xyzw: torch.Tensor,
    ang_vel_world_rad_s: torch.Tensor,
    body_to_world: torch.Tensor,
    yaw_rad: torch.Tensor,
    safe_waypoint_local_m: torch.Tensor,
    executed_actions: torch.Tensor,
    prev_executed_actions: torch.Tensor,
    pose_valid: torch.Tensor,
    depth_valid: torch.Tensor,
    depth_age_s: torch.Tensor,
    sector_dist_m: torch.Tensor,
    sector_valid: torch.Tensor,
    ego_velocity_scale: float = EGO_VELOCITY_SCALE,
) -> np.ndarray:
    """Pack batched ``(N, 100)`` ObservationV1 tensors matching ``pack_observation_v1``."""
    n = pos_local_m.shape[0]
    dev = pos_local_m.device
    obs = torch.zeros((n, OBSERVATION_V1_SIZE), dtype=torch.float32, device=dev)

    delta = safe_waypoint_local_m - pos_local_m
    c = torch.cos(yaw_rad)
    s = torch.sin(yaw_rad)

    # world_to_bh rotation: [c*x + s*y, -s*x + c*y, z]
    tx_bh = c * delta[:, 0] + s * delta[:, 1]
    ty_bh = -s * delta[:, 0] + c * delta[:, 1]
    tz_bh = delta[:, 2]
    horiz_dist = torch.hypot(tx_bh, ty_bh)

    obs[:, 0] = (tx_bh / TARGET_SCALES[0]).clamp(-1.0, 1.0)
    obs[:, 1] = (ty_bh / TARGET_SCALES[1]).clamp(-1.0, 1.0)
    obs[:, 2] = (tz_bh / TARGET_SCALES[2]).clamp(-1.0, 1.0)
    obs[:, 3] = (horiz_dist / TARGET_DISTANCE_SCALE).clamp(0.0, 1.0)

    vx_bh = c * vel_world_mps[:, 0] + s * vel_world_mps[:, 1]
    vy_bh = -s * vel_world_mps[:, 0] + c * vel_world_mps[:, 1]
    vz_bh = vel_world_mps[:, 2]
    vel_scale = float(ego_velocity_scale)
    obs[:, 4] = (vx_bh / vel_scale).clamp(-1.0, 1.0)
    obs[:, 5] = (vy_bh / vel_scale).clamp(-1.0, 1.0)
    obs[:, 6] = (vz_bh / vel_scale).clamp(-1.0, 1.0)

    # gravity_body_unit = R^T @ (0, 0, -1) = -R[:, 2, :]
    grav_body = -body_to_world[:, 2, :]
    grav_norm = torch.linalg.vector_norm(grav_body, dim=-1, keepdim=True).clamp_min(1e-6)
    obs[:, 7:10] = (grav_body / grav_norm).clamp(-1.0, 1.0)

    # angular velocity in body frame = R^T @ omega_w
    ang_body = torch.bmm(body_to_world.transpose(-2, -1), ang_vel_world_rad_s.unsqueeze(-1)).squeeze(-1)
    obs[:, 10:13] = (ang_body / EGO_ANGULAR_SCALE).clamp(-1.0, 1.0)

    # IsaacBackend passes height_agl_down_tof_m=None -> 0.0 and height_valid=False.
    obs[:, 13] = 0.0
    obs[:, 14] = (vel_world_mps[:, 2] / VERTICAL_VELOCITY_SCALE).clamp(-1.0, 1.0)
    obs[:, 15:18] = prev_executed_actions.clamp(-1.0, 1.0)
    obs[:, 18:21] = executed_actions.clamp(-1.0, 1.0)

    obs[:, 21] = pose_valid.float()
    obs[:, 22] = depth_valid.float()
    obs[:, 23] = 0.0
    obs[:, 24] = 0.0
    obs[:, 25] = (depth_age_s / AGE_SCALE).clamp(0.0, 1.0)
    obs[:, 26] = min(1.0 / PRECISION_SCALE, 1.0)
    obs[:, 27] = min(1.0 / PRECISION_SCALE, 1.0)
    obs[:, 28:52] = (sector_dist_m / SECTOR_DISTANCE_SCALE).clamp(0.0, 1.0)
    obs[:, 52:76] = sector_valid.float()
    # IsaacBackend sets closure speeds to 0 and closure_valid to False (obs[:, 76:100] = 0.0).
    return obs.detach().cpu().numpy().astype(np.float32, copy=False)


def compute_task_a_reward_batch(
    *,
    pos_local_m: torch.Tensor,
    vel_world_mps: torch.Tensor,
    yaw_rad: torch.Tensor,
    safe_waypoint_local_m: torch.Tensor,
    prev_potential: torch.Tensor,
    just_took_off: torch.Tensor,
    arrived: torch.Tensor,
    crashed: torch.Tensor,
    oob: torch.Tensor,
    timed_out: torch.Tensor,
    min_sector_m: torch.Tensor,
    has_sector_valid: torch.Tensor,
    protection_intervened: torch.Tensor,
    ep_time_s: torch.Tensor,
    episode_timeout_s: float,
    cfg: ARewardConfig,
    executed_actions: torch.Tensor | None = None,
    prev_executed_actions: torch.Tensor | None = None,
    min_fwd_sector_m: torch.Tensor | None = None,
    has_fwd_sector_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute batched Task A rewards matching ``AReward.step`` exactly."""
    dist = torch.linalg.vector_norm(pos_local_m - safe_waypoint_local_m, dim=-1)
    next_potential = -torch.clamp(dist / cfg.potential_scale_m, max=cfg.potential_clip)
    reward = cfg.potential_weight * (cfg.gamma * next_potential - prev_potential)

    reward = reward + torch.where(just_took_off, cfg.takeoff_bonus, 0.0)
    if episode_timeout_s > 0.0:
        rem_frac = (1.0 - ep_time_s / float(episode_timeout_s)).clamp(0.0, 1.0)
        arr_bonus = cfg.arrived_bonus + cfg.time_efficiency_bonus * rem_frac
    else:
        arr_bonus = torch.full_like(reward, cfg.arrived_bonus)
    reward = reward + torch.where(arrived, arr_bonus, 0.0)
    reward = reward + torch.where(crashed, cfg.crash_penalty, 0.0)
    reward = reward + torch.where(oob, cfg.out_of_bounds_penalty, 0.0)
    reward = reward + torch.where(timed_out, cfg.time_limit_penalty, 0.0)

    dx = safe_waypoint_local_m[:, 0] - pos_local_m[:, 0]
    dy = safe_waypoint_local_m[:, 1] - pos_local_m[:, 1]
    horiz_dist = torch.hypot(dx, dy)
    far = horiz_dist > cfg.align_min_distance_m
    c = torch.cos(yaw_rad)
    s = torch.sin(yaw_rad)
    cos_err = (c * dx + s * dy) / horiz_dist.clamp_min(1e-6)
    sin_err = (-s * dx + c * dy) / horiz_dist.clamp_min(1e-6)
    near_obstacle = has_sector_valid & (min_sector_m < cfg.lateral_avoid_exempt_m)
    if min_fwd_sector_m is not None and has_fwd_sector_valid is not None:
        obstacle_ahead = has_fwd_sector_valid & (min_fwd_sector_m < cfg.fwd_brake_horizon_m)
    else:
        obstacle_ahead = torch.zeros_like(near_obstacle)
    avoid_exempt = near_obstacle | obstacle_ahead

    reward = reward + torch.where(far & (~obstacle_ahead), cfg.heading_align_weight * cos_err, 0.0)

    v_fwd = c * vel_world_mps[:, 0] + s * vel_world_mps[:, 1]
    v_lat = -s * vel_world_mps[:, 0] + c * vel_world_mps[:, 1]
    apply_lat = far & (~avoid_exempt)
    reward = reward + torch.where(apply_lat, cfg.heading_sin_penalty_weight * torch.abs(sin_err), 0.0)
    reward = reward + torch.where(apply_lat, cfg.lateral_speed_penalty_weight * torch.abs(v_lat), 0.0)
    wrong_way = apply_lat & (cos_err < 0.5) & (v_fwd > 0.0)
    reward = reward + torch.where(
        wrong_way,
        cfg.wrong_way_speed_penalty_weight * v_fwd * (0.5 - cos_err),
        0.0,
    )
    if min_fwd_sector_m is not None and has_fwd_sector_valid is not None:
        v_safe = torch.sqrt(
            2.0 * cfg.fwd_brake_accel_mps2 * (min_fwd_sector_m - cfg.fwd_brake_stop_m).clamp_min(0.0)
        )
        overspeed = (v_fwd - v_safe).clamp_min(0.0)
        reward = reward + torch.where(
            obstacle_ahead & (overspeed > 0.0),
            cfg.fwd_overspeed_penalty_weight * overspeed,
            0.0,
        )

    if executed_actions is not None:
        if prev_executed_actions is not None:
            da = torch.abs(executed_actions - prev_executed_actions)
            smooth_cost = da[:, 0] + cfg.action_delta_lat_yaw_scale * (da[:, 1] + da[:, 2])
            reward = reward + cfg.action_delta_penalty_weight * smooth_cost
        yaw_w = torch.where(
            horiz_dist <= cfg.near_goal_yaw_distance_m,
            cfg.near_goal_yaw_penalty_weight,
            cfg.yaw_action_penalty_weight,
        )
        effort = (
            cfg.lateral_action_penalty_weight * torch.abs(executed_actions[:, 1])
            + yaw_w * torch.abs(executed_actions[:, 2])
        )
        reward = reward + torch.where(~avoid_exempt, effort, 0.0)

    in_clearance = has_sector_valid & (min_sector_m < cfg.clearance_threshold_m)
    margin = (cfg.clearance_threshold_m - min_sector_m).clamp_min(0.0)
    reward = reward + torch.where(
        in_clearance,
        cfg.clearance_penalty_weight * (margin / cfg.clearance_threshold_m),
        0.0,
    )
    reward = reward + torch.where(protection_intervened, cfg.protection_penalty, 0.0)
    reward = reward + cfg.step_penalty
    return reward, next_potential


def _load_free_arena_xy(npz_path: Path) -> np.ndarray:
    """Return ``(K, 2)`` collision-free arena coordinates from ``nav_grid_2d.npz``."""
    if not npz_path.exists():
        return np.zeros((0, 2), dtype=np.float32)
    with np.load(npz_path) as data:
        inflated = np.asarray(data["inflated_grid"], dtype=bool)
        origin = np.asarray(data["origin_xy"], dtype=np.float32)
        res = float(data["resolution_m"])
    free_ix, free_iy = np.nonzero(~inflated)
    if len(free_ix) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    wx = origin[0] + (free_ix.astype(np.float32) + 0.5) * res
    wy = origin[1] + (free_iy.astype(np.float32) + 0.5) * res
    mask = (np.abs(wx) <= 12.2) & (np.abs(wy) <= 6.2)
    return np.stack((wx[mask], wy[mask]), axis=-1).astype(np.float32, copy=False)


def _sample_random_free_goal(
    free_xy: np.ndarray,
    start_xy: tuple[float, float],
    rng: np.random.Generator,
    *,
    min_dist_m: float = 1.5,
    max_dist_m: float = 13.5,
    z_range_m: tuple[float, float] = (1.45, 1.95),
) -> tuple[float, float, float]:
    """Sample a collision-free random goal reachable within one episode."""
    sx, sy = float(start_xy[0]), float(start_xy[1])
    for _ in range(32):
        gx, gy = free_xy[int(rng.integers(0, len(free_xy)))]
        d = math.hypot(float(gx) - sx, float(gy) - sy)
        if min_dist_m <= d <= max_dist_m:
            gz = float(rng.uniform(z_range_m[0], z_range_m[1]))
            return (float(gx), float(gy), gz)
    gx, gy = free_xy[int(rng.integers(0, len(free_xy)))]
    return (float(gx), float(gy), float(rng.uniform(z_range_m[0], z_range_m[1])))


def map_and_encode_nav_action_batch(
    raw_actions: torch.Tensor,
    stop_mask: torch.Tensor,
    *,
    v_fwd_max_mps: float,
    v_lat_max_mps: float,
    yaw_max_rad_s: float,
    v_combined_max_mps: float,
    translation_stop_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map batched normalized actions matching ``contracts.action.map_action`` & ``SafetyGate``."""
    clamped = raw_actions.clamp(-1.0, 1.0)
    zeroed = torch.where(stop_mask.unsqueeze(-1), 0.0, clamped)
    v_fwd = zeroed[:, 0].clamp(0.0, 1.0) * float(v_fwd_max_mps)
    v_lat = zeroed[:, 1] * float(v_lat_max_mps)
    yaw_rate = zeroed[:, 2] * float(yaw_max_rad_s)
    horiz = torch.hypot(v_fwd, v_lat)
    mode_scale = (horiz / float(v_combined_max_mps)).clamp_min(1.0)
    v_fwd = v_fwd / mode_scale
    v_lat = v_lat / mode_scale
    if translation_stop_mask is not None:
        v_fwd = torch.where(translation_stop_mask, 0.0, v_fwd)
        v_lat = torch.where(translation_stop_mask, 0.0, v_lat)
    encoded = torch.stack(
        (
            (v_fwd / float(v_fwd_max_mps)).clamp(0.0, 1.0),
            (v_lat / float(v_lat_max_mps)).clamp(-1.0, 1.0),
            (yaw_rate / float(yaw_max_rad_s)).clamp(-1.0, 1.0),
        ),
        dim=-1,
    )
    return v_fwd, v_lat, yaw_rate, encoded


class VectorizedTaskAVecEnv(VecEnv):
    """Single-process IsaacLab ``InteractiveScene`` + ``TiledCamera`` VecEnv for Task A."""

    def __init__(
        self,
        config: MissionConfig,
        sim_cfg: Any,
        *,
        num_envs: int,
        team: str = "auto",
        stage: str | None = "clear_short",
        max_speed_mps: float = 4.0,
        max_horizontal_accel_mps2: float = 4.5,
        seed: int = 0,
        sim_root: Path | None = None,
        reward_config: ARewardConfig | None = None,
        enable_procedural_obstacles: bool | None = None,
        enable_clearance_envelope: bool = True,
        obs_schema: str = OBSERVATION_SCHEMA_V1,
        dr_config: Sim2RealDRConfig | None = None,
    ) -> None:
        if config.task is not Task.A:
            raise ValueError("VectorizedTaskAVecEnv supports only Task A.")
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")

        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg
        from isaaclab.sim import SimulationContext
        from isaaclab.utils import configclass
        from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg
        from isaaclab.utils.math import matrix_from_quat
        from pxr import UsdGeom

        from airplan_sim.airframe import read_airframe_config, read_mass_properties, read_rotor_layout
        from airplan_sim.propulsion import PropulsionConfig, QuadrotorPropulsion
        from airplan_sim.rendered_depth import DEFAULT_DEPTH_CONFIG, ForwardDepthConfig

        obs_space = spaces.Box(-1.0, 1.0, shape=(OBSERVATION_V1_SIZE,), dtype=np.float32)
        act_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        super().__init__(num_envs, obs_space, act_space)

        self.config = config
        self.reward_cfg = reward_config or ARewardConfig()
        self._matrix_from_quat = matrix_from_quat
        self._max_speed_mps = float(max_speed_mps)
        self._max_accel_mps2 = float(max_horizontal_accel_mps2)
        self._episode_s = float(config.timeouts.get("episode_s", 30.0))
        self._rng = np.random.default_rng(int(seed))
        self._team_arg = team or "auto"
        self._stage = stage
        self._enable_procedural_obstacles = (
            (stage == "obstacle_course")
            if enable_procedural_obstacles is None
            else bool(enable_procedural_obstacles)
        )
        self._enable_clearance_envelope = bool(enable_clearance_envelope)
        self._obs_schema = str(obs_schema)
        self._ego_velocity_scale = resolve_ego_velocity_scale(self._obs_schema)
        self._dr = dr_config if dr_config is not None else Sim2RealDRConfig()
        self._forced_archetype: str | None = None

        root = sim_root or Path(__file__).resolve().parents[2]
        field_vis = str((root / "assets/map/rmuc2027/rmuc2027_scene.usdc").resolve())
        field_col = str((root / "assets/map/rmuc2027/rmuc2027_collision.usdc").resolve())
        drone_usd = str((root / "assets/micro150/micro150.usdc").resolve())
        depth_cfg = ForwardDepthConfig.from_file(DEFAULT_DEPTH_CONFIG)
        half_fov = math.radians(depth_cfg.horizontal_fov_deg / 2.0)
        aperture = 24.0
        ox, oy, oz, ow = depth_cfg.orientation_offset_xyzw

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
            depth_camera = TiledCameraCfg(
                prim_path="{ENV_REGEX_NS}/Micro150/Geometry/base_link/front_camera_mount/DepthCamera",
                width=depth_cfg.width,
                height=depth_cfg.height,
                update_period=CONTROL_STEPS * float(sim_cfg.dt),
                data_types=["distance_to_image_plane"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=aperture / (2.0 * math.tan(half_fov)),
                    horizontal_aperture=aperture,
                    clipping_range=depth_cfg.clipping_range_m,
                ),
                offset=TiledCameraCfg.OffsetCfg(
                    pos=depth_cfg.position_offset_m,
                    rot=(ow, ox, oy, oz),
                    convention="world",
                ),
                renderer_cfg=IsaacRtxRendererCfg(),
            )

        if self._enable_procedural_obstacles:
            obs_dict = {}
            for spec in OBSTACLE_SPECS:
                obs_dict[spec.name] = RigidObjectCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/TrainObs_{spec.name}",
                    spawn=sim_utils.CuboidCfg(
                        size=spec.size_xyz,
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(
                            kinematic_enabled=True,
                            disable_gravity=True,
                        ),
                        collision_props=sim_utils.CollisionPropertiesCfg(),
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=spec.color_rgb,
                        ),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=(0.0, 0.0, PARKED_Z_M),
                        rot=(1.0, 0.0, 0.0, 0.0),
                    ),
                )

            @configclass
            class VecNavObstacleSceneCfg(VecNavSceneCfg):
                obstacles = RigidObjectCollectionCfg(rigid_objects=obs_dict)

            scene_cfg = VecNavObstacleSceneCfg(num_envs=num_envs, env_spacing=36.0, replicate_physics=True)
        else:
            scene_cfg = VecNavSceneCfg(num_envs=num_envs, env_spacing=36.0, replicate_physics=True)

        self.sim = SimulationContext(sim_cfg)
        self.scene = InteractiveScene(scene_cfg)
        self.sim.reset()

        self.drone = self.scene["drone"]
        self.contact = self.scene["contact"]
        self.cam = self.scene["depth_camera"]
        self.obstacles = self.scene["obstacles"] if self._enable_procedural_obstacles else None
        self.device = torch.device(self.sim.device)
        self.physics_dt = float(self.sim.get_physics_dt())
        self.control_dt = CONTROL_STEPS * self.physics_dt

        airframe = read_airframe_config(root / "config/micro150.yaml")
        motor = PropulsionConfig.from_file(root / "config/micro150_sim_propulsion.yaml")
        body_path = "/World/envs/env_0/Micro150/Geometry/base_link"
        cam_path = f"{body_path}/front_camera_mount/DepthCamera"
        layout = read_rotor_layout(self.sim.stage, "/World/envs/env_0/Micro150", body_path, airframe.rotors)
        self.propulsion = QuadrotorPropulsion(motor, layout, num_envs, self.physics_dt, self.device)
        mass_props = read_mass_properties(self.drone)
        self.mass = float(mass_props["mass_kg"])
        self.gravity = float(-self.sim.cfg.gravity[2])
        self.inertia = torch.tensor(mass_props["inertia_about_com_body_kg_m2"], device=self.device, dtype=torch.float32)
        com = self.drone.data.body_com_pose_b.torch[:, 0, :3]
        self.motor_mix = torch.linalg.inv(self.propulsion.thrust_allocation_matrix(com)[0].cpu()).to(self.device)
        self.max_thrust = float(motor.max_thrust_n)

        body_prim = self.sim.stage.GetPrimAtPath(body_path)
        cam_prim = self.sim.stage.GetPrimAtPath(cam_path)
        relative, _ = UsdGeom.XformCache().ComputeRelativeTransform(cam_prim, body_prim)
        cam_to_body = np.asarray(relative, dtype=np.float32).T @ np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
        az_edges = np.linspace(-half_fov, half_fov, AZIMUTH_BINS + 1, dtype=np.float32)
        self.projector = BatchDepthProjector(
            width=depth_cfg.width,
            height=depth_cfg.height,
            intrinsics_matrix=self.cam.data.intrinsic_matrices.torch[0],
            camera_to_body=torch.from_numpy(cam_to_body),
            azimuth_edges_rad=torch.from_numpy(az_edges),
            height_edges_m=depth_cfg.sector_height_edges_m,
            device=self.device,
        )

        # Build team starts and per-team waypoint pools.
        self._team_names: list[str] = []
        self._team_start_pos: dict[str, tuple[float, float, float]] = {}
        self._team_start_yaw: dict[str, float] = {}
        self._team_pools: dict[str, dict[str, list[tuple[float, float, float]]]] = {}
        self._free_arena_xy: np.ndarray = _load_free_arena_xy(
            root / "assets/map/rmuc2027/nav_grid_2d.npz"
        )
        self._prepare_team_tables()

        n = num_envs
        self.env_origins = self.scene.env_origins.to(self.device, dtype=torch.float32)
        self._env_teams: list[str] = [
            self._resolve_env_team(i) for i in range(n)
        ]
        self._env_archetypes: list[str] = ["rmuc_native"] * n
        self._start_pos_local = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._start_yaw = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._heading_w = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._waypoint_local = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._safe_waypoint_local = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._target_height_local = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._phase_navigate = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self._ep_time_s = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._ep_len = torch.zeros((n,), device=self.device, dtype=torch.long)
        self._ep_reward = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._prev_potential = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._prev_actions = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._last_actions = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._depth_valid = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self._depth_age_s = torch.full((n,), UNKNOWN_DEPTH_AGE_S, device=self.device, dtype=torch.float32)
        self._sector_dist = torch.zeros((n, 24), device=self.device, dtype=torch.float32)
        self._sector_valid = torch.zeros((n, 24), device=self.device, dtype=torch.bool)
        self._front_tof_m = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._front_tof_hit = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self._odom_pos_bias_xy = torch.zeros((n, 2), device=self.device, dtype=torch.float32)
        self._odom_yaw_bias = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._thrust_scale = torch.ones((n, 1), device=self.device, dtype=torch.float32)
        self._accel_scale = torch.ones((n, 1), device=self.device, dtype=torch.float32)
        self._wind_accel_xy = torch.zeros((n, 2), device=self.device, dtype=torch.float32)
        self._pending_actions: np.ndarray | None = None
        self._zero_vel = torch.zeros((n, 6), device=self.device, dtype=torch.float32)
        self._limits = MODE_LIMITS[ActionMode.NAV_TRAIN]
        self._bounds_min = torch.tensor(DEFAULT_BOUNDS_MIN, device=self.device, dtype=torch.float32)
        self._bounds_max = torch.tensor(DEFAULT_BOUNDS_MAX, device=self.device, dtype=torch.float32)

    def _prepare_team_tables(self) -> None:
        if self.config.teams:
            for tname, tcfg in self.config.teams.items():
                self._team_names.append(tname)
                self._team_start_pos[tname] = tuple(float(v) for v in tcfg.drone_start.position_m)
                self._team_start_yaw[tname] = float(tcfg.drone_start.yaw_rad)
                pools: dict[str, list[tuple[float, float, float]]] = {}
                for sname, wps in (tcfg.waypoint_stages or {}).items():
                    pools[sname] = [tuple(float(v) for v in wp.position_m) for wp in wps]
                if not pools and tcfg.waypoint is not None:
                    pools["default"] = [tuple(float(v) for v in tcfg.waypoint.position_m)]
                pools["all"] = [wp for lst in pools.values() for wp in lst]
                self._team_pools[tname] = pools
        else:
            start = tuple(float(v) for v in self.config.drone_start.position_m)
            tname = "blue" if start[0] >= 0.0 else "red"
            self._team_names = [tname]
            self._team_start_pos[tname] = start
            self._team_start_yaw[tname] = float(self.config.drone_start.yaw_rad)
            wp = tuple(float(v) for v in self.config.waypoint.position_m)
            self._team_pools[tname] = {"default": [wp], "all": [wp]}

    def _resolve_env_team(self, idx: int) -> str:
        if self._team_arg == "auto":
            names = sorted(self._team_names)
            return names[idx % len(names)]
        if self._team_arg in self._team_pools:
            return self._team_arg
        return self._team_names[0]

    def _sample_waypoints(self, env_ids: Sequence[int]) -> torch.Tensor:
        out = np.zeros((len(env_ids), 3), dtype=np.float32)
        stage_key = self._stage or "default"
        for k, idx in enumerate(env_ids):
            tname = self._env_teams[idx]
            pools = self._team_pools[tname]
            if stage_key == "mixed_arena":
                u = float(self._rng.random())
                if u < 0.20 and pools.get("clear_short"):
                    candidates = pools["clear_short"]
                    out[k] = candidates[int(self._rng.integers(0, len(candidates)))]
                elif u < 0.45 and pools.get("midfield_gantry"):
                    candidates = pools["midfield_gantry"]
                    out[k] = candidates[int(self._rng.integers(0, len(candidates)))]
                elif u < 0.80 and pools.get("full_arena"):
                    candidates = pools["full_arena"]
                    out[k] = candidates[int(self._rng.integers(0, len(candidates)))]
                elif len(self._free_arena_xy) > 0:
                    start_xy = self._team_start_pos[tname][:2]
                    out[k] = _sample_random_free_goal(self._free_arena_xy, start_xy, self._rng)
                else:
                    candidates = pools.get("all") or next(iter(pools.values()))
                    out[k] = candidates[int(self._rng.integers(0, len(candidates)))]
            else:
                candidates = pools.get(stage_key) or pools.get("all") or next(iter(pools.values()))
                out[k] = candidates[int(self._rng.integers(0, len(candidates)))]
        return torch.from_numpy(out).to(device=self.device, dtype=torch.float32)

    def set_curriculum_stage(self, stage: str | None, *, dart_speed_mps: float | None = None) -> None:
        del dart_speed_mps
        self._stage = stage

    def _reset_envs(self, env_ids: torch.Tensor) -> None:
        ids_list = env_ids.tolist()
        if not ids_list:
            return
        n_res = len(ids_list)
        starts = np.zeros((n_res, 3), dtype=np.float32)
        yaws = np.zeros((n_res,), dtype=np.float32)
        wps = np.zeros((n_res, 3), dtype=np.float32)
        airborne_mask = np.zeros((n_res,), dtype=bool)
        pos_bias = np.zeros((n_res, 2), dtype=np.float32)
        yaw_bias = np.zeros((n_res,), dtype=np.float32)

        stage_key = self._stage or "default"
        obs_poses_local = np.zeros((n_res, NUM_PROCEDURAL_OBSTACLES, 7), dtype=np.float32)
        obs_poses_local[:, :, 2] = PARKED_Z_M
        obs_poses_local[:, :, 6] = 1.0

        for k, idx in enumerate(ids_list):
            tname = self._env_teams[idx]
            pools = self._team_pools[tname]
            if stage_key == "obstacle_course":
                archetype, sp_xyz, sp_yaw, wp_xyz, is_air, ep_obs = sample_obstacle_course_episode(
                    self._free_arena_xy,
                    self._rng,
                    dock_start_pos=self._team_start_pos[tname],
                    dock_start_yaw=self._team_start_yaw[tname],
                    dock_pools=pools,
                    archetype=self._forced_archetype,
                )
                self._env_archetypes[idx] = archetype
                starts[k] = sp_xyz
                yaws[k] = sp_yaw
                wps[k] = wp_xyz
                airborne_mask[k] = is_air
                obs_poses_local[k] = ep_obs
                pos_bias[k] = self._rng.uniform(-0.45, 0.45, size=(2,)).astype(np.float32)
                yaw_bias[k] = float(self._rng.uniform(-0.07, 0.07))
                continue

            self._env_archetypes[idx] = "rmuc_native"
            use_random_airborne = (
                stage_key == "robust_arena"
                and len(self._free_arena_xy) > 0
                and float(self._rng.random()) < 0.60
            )
            if use_random_airborne:
                sx, sy = self._free_arena_xy[int(self._rng.integers(0, len(self._free_arena_xy)))]
                sz = float(self._rng.uniform(1.45, 1.95))
                starts[k] = (float(sx), float(sy), sz)
                yaws[k] = float(self._rng.uniform(-math.pi, math.pi))
                # Half the random airborne episodes cross x=0 (Big Rune / midfield) to train map-free detouring.
                prefer_cross = float(self._rng.random()) < 0.50
                chosen_goal = _sample_random_free_goal(
                    self._free_arena_xy, (float(sx), float(sy)), self._rng, min_dist_m=1.8, max_dist_m=14.5
                )
                if prefer_cross:
                    for _ in range(24):
                        cand = _sample_random_free_goal(
                            self._free_arena_xy, (float(sx), float(sy)), self._rng, min_dist_m=2.5, max_dist_m=14.5
                        )
                        if cand[0] * float(sx) <= 0.0:
                            chosen_goal = cand
                            break
                wps[k] = chosen_goal
                airborne_mask[k] = True
            else:
                starts[k] = self._team_start_pos[tname]
                yaws[k] = self._team_start_yaw[tname]
                if stage_key in ("mixed_arena", "robust_arena"):
                    u = float(self._rng.random())
                    if u < 0.20 and pools.get("clear_short"):
                        cands = pools["clear_short"]
                        wps[k] = cands[int(self._rng.integers(0, len(cands)))]
                    elif u < 0.45 and pools.get("midfield_gantry"):
                        cands = pools["midfield_gantry"]
                        wps[k] = cands[int(self._rng.integers(0, len(cands)))]
                    elif u < 0.80 and pools.get("full_arena"):
                        cands = pools["full_arena"]
                        wps[k] = cands[int(self._rng.integers(0, len(cands)))]
                    elif len(self._free_arena_xy) > 0:
                        wps[k] = _sample_random_free_goal(
                            self._free_arena_xy, self._team_start_pos[tname][:2], self._rng
                        )
                    else:
                        cands = pools.get("all") or next(iter(pools.values()))
                        wps[k] = cands[int(self._rng.integers(0, len(cands)))]
                else:
                    cands = pools.get(stage_key) or pools.get("all") or next(iter(pools.values()))
                    wps[k] = cands[int(self._rng.integers(0, len(cands)))]

            if stage_key == "robust_arena":
                pos_bias[k] = self._rng.uniform(-0.45, 0.45, size=(2,)).astype(np.float32)
                yaw_bias[k] = float(self._rng.uniform(-0.07, 0.07))

        starts_t = torch.from_numpy(starts).to(device=self.device, dtype=torch.float32)
        yaws_t = torch.from_numpy(yaws).to(device=self.device, dtype=torch.float32)
        wps_t = torch.from_numpy(wps).to(device=self.device, dtype=torch.float32)
        airborne_t = torch.from_numpy(airborne_mask).to(device=self.device, dtype=torch.bool)
        self._odom_pos_bias_xy[env_ids] = torch.from_numpy(pos_bias).to(device=self.device, dtype=torch.float32)
        self._odom_yaw_bias[env_ids] = torch.from_numpy(yaw_bias).to(device=self.device, dtype=torch.float32)
        if self._dr.enabled:
            if self._dr.vio_pos_drift_xy_m > 0.0:
                dr_pos = self._rng.uniform(
                    -self._dr.vio_pos_drift_xy_m,
                    self._dr.vio_pos_drift_xy_m,
                    size=(n_res, 2),
                ).astype(np.float32)
                self._odom_pos_bias_xy[env_ids] = torch.from_numpy(dr_pos).to(
                    device=self.device, dtype=torch.float32
                )
            if self._dr.vio_yaw_drift_rad > 0.0:
                dr_yaw = self._rng.uniform(
                    -self._dr.vio_yaw_drift_rad,
                    self._dr.vio_yaw_drift_rad,
                    size=(n_res,),
                ).astype(np.float32)
                self._odom_yaw_bias[env_ids] = torch.from_numpy(dr_yaw).to(
                    device=self.device, dtype=torch.float32
                )
            if self._dr.thrust_scale_jitter > 0.0:
                ts = self._rng.uniform(
                    1.0 - self._dr.thrust_scale_jitter,
                    1.0 + self._dr.thrust_scale_jitter,
                    size=(n_res, 1),
                ).astype(np.float32)
                self._thrust_scale[env_ids] = torch.from_numpy(ts).to(
                    device=self.device, dtype=torch.float32
                )
            else:
                self._thrust_scale[env_ids] = 1.0
            if self._dr.accel_scale_jitter > 0.0:
                asc = self._rng.uniform(
                    1.0 - self._dr.accel_scale_jitter,
                    1.0 + self._dr.accel_scale_jitter,
                    size=(n_res, 1),
                ).astype(np.float32)
                self._accel_scale[env_ids] = torch.from_numpy(asc).to(
                    device=self.device, dtype=torch.float32
                )
            else:
                self._accel_scale[env_ids] = 1.0
            if self._dr.wind_accel_xy_mps2 > 0.0:
                wxy = self._rng.uniform(
                    -self._dr.wind_accel_xy_mps2,
                    self._dr.wind_accel_xy_mps2,
                    size=(n_res, 2),
                ).astype(np.float32)
                self._wind_accel_xy[env_ids] = torch.from_numpy(wxy).to(
                    device=self.device, dtype=torch.float32
                )
            else:
                self._wind_accel_xy[env_ids] = 0.0
        else:
            self._thrust_scale[env_ids] = 1.0
            self._accel_scale[env_ids] = 1.0
            self._wind_accel_xy[env_ids] = 0.0

        self._start_pos_local[env_ids] = starts_t
        self._start_yaw[env_ids] = yaws_t
        self._waypoint_local[env_ids] = wps_t

        half = 0.5 * yaws_t
        pose_w = torch.zeros((n_res, 7), device=self.device, dtype=torch.float32)
        pose_w[:, :3] = self.env_origins[env_ids] + starts_t
        pose_w[:, 5] = torch.sin(half)
        pose_w[:, 6] = torch.cos(half)

        self.drone.reset(env_ids=env_ids)
        self.drone.write_root_link_pose_to_sim(pose_w, env_ids=env_ids)
        self.drone.write_root_com_velocity_to_sim(self._zero_vel[env_ids], env_ids=env_ids)
        if self.obstacles is not None:
            obs_t = torch.from_numpy(obs_poses_local).to(device=self.device, dtype=torch.float32)
            obs_t[:, :, :3] = obs_t[:, :, :3] + self.env_origins[env_ids].unsqueeze(1)
            self.obstacles.write_object_pose_to_sim(obs_t, env_ids=env_ids)
        self.propulsion.reset(env_ids)
        self.contact.reset(env_ids=env_ids)
        self.cam.reset(env_ids=env_ids)

        self._heading_w[env_ids, 0] = torch.cos(yaws_t)
        self._heading_w[env_ids, 1] = torch.sin(yaws_t)
        self._heading_w[env_ids, 2] = 0.0

        takeoff_wp = starts_t.clone()
        takeoff_wp[:, 2] = starts_t[:, 2] + TAKEOFF_TARGET_OFFSET_M
        safe_wp = torch.where(airborne_t.unsqueeze(-1), wps_t, takeoff_wp)
        self._safe_waypoint_local[env_ids] = safe_wp
        self._target_height_local[env_ids] = safe_wp[:, 2]
        self._phase_navigate[env_ids] = airborne_t
        self._ep_time_s[env_ids] = 0.0
        self._ep_len[env_ids] = 0
        self._ep_reward[env_ids] = 0.0
        dist = torch.linalg.vector_norm(starts_t - safe_wp, dim=-1)
        self._prev_potential[env_ids] = -torch.clamp(
            dist / self.reward_cfg.potential_scale_m, max=self.reward_cfg.potential_clip
        )
        self._prev_actions[env_ids] = 0.0
        self._last_actions[env_ids] = 0.0
        self._depth_valid[env_ids] = False
        self._depth_age_s[env_ids] = UNKNOWN_DEPTH_AGE_S
        self._sector_dist[env_ids] = 0.0
        self._sector_valid[env_ids] = False
        self._front_tof_m[env_ids] = 0.0
        self._front_tof_hit[env_ids] = False

    def reset(self) -> np.ndarray:
        all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self.scene.reset()
        self._reset_envs(all_ids)
        self.scene.write_data_to_sim()
        self.sim.render()
        self.cam.update(self.control_dt)
        return self._pack_obs()

    def _motor_commands(self, target_b: torch.Tensor) -> torch.Tensor:
        pose = self.drone.data.root_link_pose_w.torch
        vel = self.drone.data.root_com_vel_w.torch
        pos_local_z = pose[:, 2] - self.env_origins[:, 2]
        rot = self._matrix_from_quat(pose[:, 3:])  # (N, 3, 3)

        fwd = rot[:, :2, 0]
        fwd = fwd / torch.linalg.vector_norm(fwd, dim=-1, keepdim=True).clamp_min(1e-6)
        left = torch.stack((-fwd[:, 1], fwd[:, 0]), dim=-1)
        target_xy = target_b[:, 0:1] * fwd + target_b[:, 1:2] * left
        accel_xy = 3.0 * (target_xy - vel[:, :2])
        accel_norm = torch.linalg.vector_norm(accel_xy, dim=-1, keepdim=True)
        accel_cap = self._max_accel_mps2 * self._accel_scale
        accel_xy = accel_xy / (accel_norm / accel_cap).clamp_min(1.0)
        if self._dr.enabled and self._dr.wind_accel_xy_mps2 > 0.0:
            accel_xy = accel_xy + self._wind_accel_xy

        height_err = self._target_height_local - pos_local_z
        accel_z = (6.0 * height_err - 4.0 * vel[:, 2]).clamp(-2.0, 2.0)
        desired_accel = torch.cat((accel_xy, (self.gravity + accel_z).unsqueeze(-1)), dim=-1)

        desired_up = desired_accel / torch.linalg.vector_norm(desired_accel, dim=-1, keepdim=True).clamp_min(1e-6)
        desired_left = torch.linalg.cross(desired_up, self._heading_w, dim=-1)
        desired_left = desired_left / torch.linalg.vector_norm(desired_left, dim=-1, keepdim=True).clamp_min(1e-6)
        desired_fwd = torch.linalg.cross(desired_left, desired_up, dim=-1)
        desired_rot = torch.stack((desired_fwd, desired_left, desired_up), dim=-1)  # (N, 3, 3)

        angle_err_w = 0.5 * torch.linalg.cross(
            rot.transpose(-2, -1), desired_rot.transpose(-2, -1), dim=-1
        ).sum(dim=1)
        rot_t = rot.transpose(-2, -1)
        body_rate_err = 100.0 * torch.bmm(rot_t, angle_err_w.unsqueeze(-1)).squeeze(-1) - 16.0 * torch.bmm(
            rot_t, vel[:, 3:].unsqueeze(-1)
        ).squeeze(-1)
        torque_b = torch.matmul(body_rate_err, self.inertia.T)
        thrust = self.mass * desired_accel[:, 2] / rot[:, 2, 2].clamp_min(0.5)
        wrench = torch.cat((thrust.unsqueeze(-1), torque_b), dim=-1)  # (N, 4)

        rotor_thrust = (torch.matmul(wrench, self.motor_mix.T) * self._thrust_scale).clamp(0.0, self.max_thrust)
        return (rotor_thrust / self.max_thrust).sqrt()

    def _pack_obs(self) -> np.ndarray:
        pose = self.drone.data.root_link_pose_w.torch
        vel = self.drone.data.root_com_vel_w.torch
        pos_local = pose[:, :3] - self.env_origins
        quat = pose[:, 3:]
        quat = quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True).clamp_min(1e-9)
        rot = self._matrix_from_quat(quat)
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        pose_valid = torch.isfinite(pos_local).all(dim=-1) & torch.isfinite(vel).all(dim=-1) & torch.isfinite(quat).all(dim=-1)
        pos_obs = pos_local
        yaw_obs = yaw
        vel_obs = vel[:, :3]
        ang_obs = vel[:, 3:]
        if self._stage in ("robust_arena", "obstacle_course") or (
            self._dr.enabled and (self._dr.vio_pos_drift_xy_m > 0.0 or self._dr.vio_yaw_drift_rad > 0.0)
        ):
            horiz_d = torch.hypot(
                self._safe_waypoint_local[:, 0] - pos_local[:, 0],
                self._safe_waypoint_local[:, 1] - pos_local[:, 1],
            )
            taper = (horiz_d / 2.5).clamp(0.0, 1.0)
            pos_obs = pos_local.clone()
            pos_obs[:, :2] = pos_local[:, :2] + taper.unsqueeze(-1) * self._odom_pos_bias_xy
            yaw_obs = yaw + taper * self._odom_yaw_bias
        if self._dr.enabled and self._dr.vel_noise_std_mps > 0.0:
            vel_obs = vel_obs + torch.randn_like(vel_obs) * float(self._dr.vel_noise_std_mps)
        if self._dr.enabled and self._dr.ang_vel_noise_std_radps > 0.0:
            ang_obs = ang_obs + torch.randn_like(ang_obs) * float(self._dr.ang_vel_noise_std_radps)
        return pack_observation_v1_batch(
            pos_local_m=pos_obs,
            vel_world_mps=vel_obs,
            quat_xyzw=quat,
            ang_vel_world_rad_s=ang_obs,
            body_to_world=rot,
            yaw_rad=yaw_obs,
            safe_waypoint_local_m=self._safe_waypoint_local,
            executed_actions=self._last_actions,
            prev_executed_actions=self._prev_actions,
            pose_valid=pose_valid,
            depth_valid=self._depth_valid,
            depth_age_s=self._depth_age_s,
            sector_dist_m=self._sector_dist,
            sector_valid=self._sector_valid,
            ego_velocity_scale=self._ego_velocity_scale,
        )

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = np.asarray(actions, dtype=np.float32)

    @torch.no_grad()
    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        assert self._pending_actions is not None
        raw = torch.from_numpy(self._pending_actions).to(device=self.device, dtype=torch.float32).clamp(-1.0, 1.0)
        self._pending_actions = None

        # SafetyGate on current observation/sensor frame.
        tof_stop = self._depth_valid & self._front_tof_hit & (self._front_tof_m < FRONT_STOP_M)
        min_sec_pre = torch.where(self._sector_valid, self._sector_dist, 1e6).min(dim=1).values
        sec_stop = self._depth_valid & self._sector_valid.any(dim=1) & (min_sec_pre < SECTOR_STOP_M)
        pose_pre = self.drone.data.root_link_pose_w.torch
        pose_ok_pre = torch.isfinite(pose_pre).all(dim=-1)
        pose_stop = ~pose_ok_pre
        protection_intervened = tof_stop | sec_stop

        if self._enable_clearance_envelope:
            vel_pre = self.drone.data.root_com_vel_w.torch
            quat_pre = pose_pre[:, 3:]
            quat_pre = quat_pre / torch.linalg.vector_norm(quat_pre, dim=-1, keepdim=True).clamp_min(1e-9)
            rot_pre = self._matrix_from_quat(quat_pre)
            yaw_pre = torch.atan2(rot_pre[:, 1, 0], rot_pre[:, 0, 0])
            cp, sp = torch.cos(yaw_pre), torch.sin(yaw_pre)
            vx_bh_pre = cp * vel_pre[:, 0] + sp * vel_pre[:, 1]
            vy_bh_pre = -sp * vel_pre[:, 0] + cp * vel_pre[:, 1]
            raw = apply_clearance_speed_envelope_batch(
                raw,
                vel_bh_xy_mps=torch.stack((vx_bh_pre, vy_bh_pre), dim=-1),
                sector_distance_m=self._sector_dist,
                sector_valid=self._sector_valid,
                depth_valid=self._depth_valid,
                front_tof_distance_m=self._front_tof_m,
                front_tof_valid=self._front_tof_hit,
                v_fwd_max_mps=self._limits.v_fwd_max_mps,
                v_lat_max_mps=self._limits.v_lat_max_mps,
            )

        # Scale normalized commands identically to contracts.action.map_action & SafetyGate:
        # pose loss stops all 3 axes; obstacle stop zeroes translation while allowing in-place yaw escape.
        v_fwd, v_lat, yaw_rate, executed_encoded = map_and_encode_nav_action_batch(
            raw,
            pose_stop,
            v_fwd_max_mps=self._limits.v_fwd_max_mps,
            v_lat_max_mps=self._limits.v_lat_max_mps,
            yaw_max_rad_s=self._limits.yaw_max_rad_s,
            v_combined_max_mps=self._limits.v_combined_max_mps,
            translation_stop_mask=protection_intervened,
        )

        angles = yaw_rate * self.control_dt
        ca = torch.cos(angles)
        sa = torch.sin(angles)
        hx, hy = self._heading_w[:, 0], self._heading_w[:, 1]
        self._heading_w = torch.stack((ca * hx - sa * hy, sa * hx + ca * hy, self._heading_w[:, 2]), dim=-1)

        speed_mag = torch.hypot(v_fwd, v_lat)
        scale = (speed_mag / self._max_speed_mps).clamp_min(1.0)
        target_b = torch.stack((v_fwd / scale, v_lat / scale), dim=-1)

        contact_peak = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        for _ in range(CONTROL_STEPS):
            cmds = self._motor_commands(target_b)
            self.propulsion.queue_wrench(self.drone, cmds)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.physics_dt)
            c_force = self.contact.data.net_normal_forces_w.torch[:, 0]
            c_mag = torch.linalg.vector_norm(c_force, dim=-1)
            contact_peak = torch.maximum(contact_peak, torch.where(torch.isfinite(c_mag), c_mag, 1e6))

        if self.sim.is_rendering:
            self.sim.render()
        self.cam.update(self.control_dt)

        # Read post-step state & depth perception.
        pose = self.drone.data.root_link_pose_w.torch
        vel = self.drone.data.root_com_vel_w.torch
        pos_local = pose[:, :3] - self.env_origins
        quat = pose[:, 3:]
        quat_norm = quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True).clamp_min(1e-9)
        rot = self._matrix_from_quat(quat_norm)
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])

        depth_img = self.cam.data.output["distance_to_image_plane"].torch[..., 0]
        sec_dist, sec_val, _, tof_m, tof_hit = self.projector.compute(depth_img, rot)
        if self._dr.enabled:
            if self._dr.depth_rel_noise_std > 0.0 or self._dr.depth_abs_noise_std_m > 0.0:
                sec_noise = (
                    sec_dist * (torch.randn_like(sec_dist) * float(self._dr.depth_rel_noise_std))
                    + torch.randn_like(sec_dist) * float(self._dr.depth_abs_noise_std_m)
                )
                sec_dist = torch.where(sec_val, (sec_dist + sec_noise).clamp_min(0.05), sec_dist)
                tof_noise = (
                    tof_m * (torch.randn_like(tof_m) * float(self._dr.depth_rel_noise_std))
                    + torch.randn_like(tof_m) * float(self._dr.depth_abs_noise_std_m)
                )
                tof_m = torch.where(tof_hit, (tof_m + tof_noise).clamp_min(0.05), tof_m)
            if self._dr.depth_dropout_prob > 0.0:
                drop = torch.rand((self.num_envs,), device=self.device) < float(self._dr.depth_dropout_prob)
                self._sector_dist = torch.where(drop.unsqueeze(-1), self._sector_dist, sec_dist)
                self._sector_valid = torch.where(drop.unsqueeze(-1), self._sector_valid, sec_val)
                self._front_tof_m = torch.where(drop, self._front_tof_m, tof_m)
                self._front_tof_hit = torch.where(drop, self._front_tof_hit, tof_hit)
                self._depth_age_s = torch.where(drop, self._depth_age_s + self.control_dt, 0.0)
                self._depth_valid = self._depth_age_s <= 0.25
            else:
                self._sector_dist = sec_dist
                self._sector_valid = sec_val
                self._front_tof_m = tof_m
                self._front_tof_hit = tof_hit
                self._depth_valid.fill_(True)
                self._depth_age_s.fill_(0.0)
        else:
            self._sector_dist = sec_dist
            self._sector_valid = sec_val
            self._front_tof_m = tof_m
            self._front_tof_hit = tof_hit
            self._depth_valid.fill_(True)
            self._depth_age_s.fill_(0.0)

        self._ep_time_s += self.control_dt
        self._ep_len += 1
        self._prev_actions = self._last_actions
        self._last_actions = executed_encoded

        # Controller state transitions.
        clearance_z = self._start_pos_local[:, 2] + TAKEOFF_CLEARANCE_M
        just_took_off = (~self._phase_navigate) & (pos_local[:, 2] >= clearance_z)
        self._phase_navigate = self._phase_navigate | just_took_off
        self._safe_waypoint_local = torch.where(
            self._phase_navigate.unsqueeze(-1), self._waypoint_local, self._safe_waypoint_local
        )
        self._target_height_local = self._safe_waypoint_local[:, 2]

        crashed = self._phase_navigate & (contact_peak >= CRASH_FORCE_N)
        oob = ((pos_local < self._bounds_min) | (pos_local > self._bounds_max)).any(dim=-1)
        oob = oob | (~torch.isfinite(pos_local).all(dim=-1))
        wp_dist = torch.linalg.vector_norm(pos_local - self._waypoint_local, dim=-1)
        speed_3d = torch.linalg.vector_norm(vel[:, :3], dim=-1)
        arrived = self._phase_navigate & (~crashed) & (~oob) & (wp_dist <= ARRIVAL_RADIUS_M) & (speed_3d <= ARRIVAL_SPEED_MPS)
        terminated = arrived | crashed | oob
        timed_out = (~terminated) & (self._ep_time_s >= self._episode_s)
        done = terminated | timed_out

        min_sec_post = torch.where(sec_val, sec_dist, 1e6).min(dim=1).values
        has_sec_post = sec_val.any(dim=1)
        sec_dist_grid = sec_dist.view(-1, 2, 12)[:, :, 2:10].reshape(-1, 16)
        sec_val_grid = sec_val.view(-1, 2, 12)[:, :, 2:10].reshape(-1, 16)
        min_fwd_sec_post = torch.where(sec_val_grid, sec_dist_grid, 1e6).min(dim=1).values
        has_fwd_sec_post = sec_val_grid.any(dim=1)
        rewards_t, next_pot = compute_task_a_reward_batch(
            pos_local_m=pos_local,
            vel_world_mps=vel[:, :3],
            yaw_rad=yaw,
            safe_waypoint_local_m=self._safe_waypoint_local,
            prev_potential=self._prev_potential,
            just_took_off=just_took_off,
            arrived=arrived,
            crashed=crashed,
            oob=oob,
            timed_out=timed_out,
            min_sector_m=min_sec_post,
            has_sector_valid=has_sec_post,
            protection_intervened=protection_intervened,
            ep_time_s=self._ep_time_s,
            episode_timeout_s=self._episode_s,
            cfg=self.reward_cfg,
            executed_actions=self._last_actions,
            prev_executed_actions=self._prev_actions,
            min_fwd_sector_m=min_fwd_sec_post,
            has_fwd_sector_valid=has_fwd_sec_post,
        )
        self._prev_potential = next_pot
        self._ep_reward += rewards_t

        obs_np = self._pack_obs()
        rewards_np = rewards_t.detach().cpu().numpy().astype(np.float32)
        done_np = done.detach().cpu().numpy().astype(bool)
        trunc_np = (timed_out & (~terminated)).detach().cpu().numpy().astype(bool)
        ep_ret_np = self._ep_reward.detach().cpu().numpy()
        ep_len_np = self._ep_len.detach().cpu().numpy()
        ep_time_np = self._ep_time_s.detach().cpu().numpy()

        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        if done_np.any():
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            wp_dist_np = wp_dist.detach().cpu().numpy()
            for idx in done_ids.tolist():
                if bool(arrived[idx].item()):
                    term_reason = "TASK_COMPLETE"
                elif bool(crashed[idx].item()):
                    term_reason = "CRASHED"
                elif bool(oob[idx].item()):
                    term_reason = "OUT_OF_BOUNDS"
                else:
                    term_reason = "TIME_LIMIT"
                infos[idx] = {
                    "terminal_observation": obs_np[idx].copy(),
                    "TimeLimit.truncated": bool(trunc_np[idx]),
                    "episode": {
                        "r": float(ep_ret_np[idx]),
                        "l": int(ep_len_np[idx]),
                        "t": round(float(ep_time_np[idx]), 3),
                    },
                    "termination_reason": term_reason,
                    "final_waypoint_distance_m": float(wp_dist_np[idx]),
                    "arrived": bool(arrived[idx].item()),
                    "crashed": bool(crashed[idx].item()),
                    "oob": bool(oob[idx].item()),
                    "archetype": self._env_archetypes[idx],
                }
            self._reset_envs(done_ids)
            self.scene.write_data_to_sim()
            obs_np = self._pack_obs()

        return obs_np, rewards_np, done_np, infos

    def close(self) -> None:
        return None

    def get_attr(self, attr_name: str, indices=None) -> list[Any]:
        target_indices = self._get_indices(indices)
        return [getattr(self, attr_name) for _ in target_indices]

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        del indices
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs) -> list[Any]:
        target_indices = self._get_indices(indices)
        fn = getattr(self, method_name)
        res = fn(*method_args, **method_kwargs)
        return [res for _ in target_indices]

    def env_is_wrapped(self, wrapper_class, indices=None) -> list[bool]:
        del wrapper_class
        return [False for _ in self._get_indices(indices)]
