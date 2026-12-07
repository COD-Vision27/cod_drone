"""Single-process GPU-vectorized Task B (target recognition, strike, recover & return) VecEnv."""

from __future__ import annotations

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
    EGO_VELOCITY_SCALE,
    OBSERVATION_SCHEMA_V2,
    OBSERVATION_V1_SIZE,
    OBSERVATION_V2_SIZE,
    PLATE_POSITION_SCALE,
    REPORT_AGE_SCALE,
    resolve_ego_velocity_scale,
)
from airplan_sim.envs.vec_nav_env import (
    CONTROL_STEPS,
    FRONT_STOP_M,
    SECTOR_STOP_M,
    UNKNOWN_DEPTH_AGE_S,
    _load_free_arena_xy,
    pack_observation_v1_batch,
)
from airplan_sim.mission.controller import (
    ARRIVAL_RADIUS_M,
    ARRIVAL_SPEED_MPS,
    LAND_COMPLETE_S,
    LAND_SEATED_HOLD_S,
    RECOVERY_HOLD_S,
    RECOVERY_MAX_TILT_DEG,
    RECOVERY_SPEED_MPS,
    RETURN_HOLD_S,
    RETURN_OVERHEAD_HOLD_S,
    RETURN_OVERHEAD_RADIUS_M,
    RETURN_OVERHEAD_SPEED_MPS,
    RETURN_RADIUS_M,
    RETURN_SPEED_MPS,
)
from airplan_sim.mission.landing_servo import (
    DOWNWARD_CAMERA_HALF_FOV_RAD,
    DOWNWARD_CAMERA_MAX_RANGE_M,
    LANDING_ALIGN_SPEED_MPS,
    LANDING_ALIGN_XY_M,
    LANDING_ALIGN_YAW_RAD,
    LANDING_DESCENT_SPEED_MPS,
    LANDING_MARKER_MAX_LOST_S,
    LANDING_MARKER_REACQUIRE_HITS,
    LANDING_OVERHEAD_OFFSET_M,
    LANDING_SEATED_MIN_CONTACT_N,
    LANDING_SEATED_SPEED_MPS,
    LANDING_SEATED_XY_M,
    LANDING_SEATED_YAW_RAD,
    LANDING_SEATED_Z_TOL_M,
    LANDING_TOUCHDOWN_TARGET_OFFSET_M,
)
from airplan_sim.mission.strike_servo import (
    STRIKE_ALIGN_LAT_M,
    STRIKE_ALIGN_SPEED_MPS,
    STRIKE_ALIGN_YAW_RAD,
    STRIKE_ALIGN_Z_M,
    STRIKE_CAPTURE_STANDOFF_M,
    STRIKE_DIVE_NORMAL_SPEED_MPS,
    STRIKE_PNP_MAX_LOST_S,
    STRIKE_PNP_REACQUIRE_HITS,
)
from airplan_sim.perception.batch_depth import AZIMUTH_BINS, BatchDepthProjector
from airplan_sim.training.domain_randomization import Sim2RealDRConfig
from airplan_sim.training.rewards import BRewardConfig

TASK_C_RETURN_TRANSIT_OFFSET_M = 1.86
TASK_C_RETURN_CAPTURE_RADIUS_M = 0.95

PHASE_OUTBOUND = 0
PHASE_OBSERVE = 1
PHASE_STRIKE = 2
PHASE_RECOVER = 3
PHASE_RETURN = 4
PHASE_LAND = 5

MODEL_STRIKE_MAX_PLANE_DIST_M = 0.14
MODEL_STRIKE_MIN_CONTACT_N = 2.0


def map_task_b_action_batch(
    raw_actions: torch.Tensor,
    *,
    phase: torch.Tensor,
    strike_permission: torch.Tensor,
    pose_stop_mask: torch.Tensor,
    translation_stop_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map batched normalized actions using exact per-phase ActionMode limits & SafetyGate."""
    n = raw_actions.shape[0]
    dev = raw_actions.device
    clamped = raw_actions.clamp(-1.0, 1.0)
    zeroed = torch.where(pose_stop_mask.unsqueeze(-1), 0.0, clamped)

    # Effective mode per phase:
    # 0=OUTBOUND->NAV_TRAIN, 1=OBSERVE->OBSERVE, 2=STRIKE->(STRIKE if perm else OBSERVE),
    # 3=RECOVER->RECOVER, 4=RETURN->RETURN, 5=LAND->RECOVER.
    nav = MODE_LIMITS[ActionMode.NAV_TRAIN]
    obs_l = MODE_LIMITS[ActionMode.OBSERVE]
    st_l = MODE_LIMITS[ActionMode.STRIKE]
    rec_l = MODE_LIMITS[ActionMode.RECOVER]
    ret_l = MODE_LIMITS[ActionMode.RETURN]

    v_fwd_max = torch.full((n,), rec_l.v_fwd_max_mps, device=dev, dtype=torch.float32)
    v_lat_max = torch.full((n,), rec_l.v_lat_max_mps, device=dev, dtype=torch.float32)
    yaw_max = torch.full((n,), rec_l.yaw_max_rad_s, device=dev, dtype=torch.float32)
    v_comb_max = torch.full((n,), rec_l.v_combined_max_mps, device=dev, dtype=torch.float32)

    is_out = phase == PHASE_OUTBOUND
    is_obs = (phase == PHASE_OBSERVE) | ((phase == PHASE_STRIKE) & (~strike_permission))
    is_st = (phase == PHASE_STRIKE) & strike_permission
    is_ret = phase == PHASE_RETURN

    for mask, lim in ((is_out, nav), (is_obs, obs_l), (is_st, st_l), (is_ret, ret_l)):
        v_fwd_max = torch.where(mask, lim.v_fwd_max_mps, v_fwd_max)
        v_lat_max = torch.where(mask, lim.v_lat_max_mps, v_lat_max)
        yaw_max = torch.where(mask, lim.yaw_max_rad_s, yaw_max)
        v_comb_max = torch.where(mask, lim.v_combined_max_mps, v_comb_max)

    v_fwd = zeroed[:, 0].clamp(0.0, 1.0) * v_fwd_max
    v_lat = zeroed[:, 1] * v_lat_max
    yaw_rate = zeroed[:, 2] * yaw_max
    horiz = torch.hypot(v_fwd, v_lat)
    scale = (horiz / v_comb_max.clamp_min(1e-6)).clamp_min(1.0)
    v_fwd = v_fwd / scale
    v_lat = v_lat / scale
    v_fwd = torch.where(translation_stop_mask, 0.0, v_fwd)
    v_lat = torch.where(translation_stop_mask, 0.0, v_lat)
    encoded = torch.stack(
        (
            (v_fwd / v_fwd_max.clamp_min(1e-6)).clamp(0.0, 1.0),
            (v_lat / v_lat_max.clamp_min(1e-6)).clamp(-1.0, 1.0),
            (yaw_rate / yaw_max.clamp_min(1e-6)).clamp(-1.0, 1.0),
        ),
        dim=-1,
    )
    return v_fwd, v_lat, yaw_rate, encoded


def pack_observation_v2_task_b_batch(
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
    plate_center_local_m: torch.Tensor,
    plate_normal_world: torch.Tensor,
    phase: torch.Tensor,
    ego_velocity_scale: float = EGO_VELOCITY_SCALE,
    plate_valid_mask: torch.Tensor | None = None,
) -> np.ndarray:
    """Pack batched ``(N, 128)`` ObservationV2 tensors matching ``MissionEnv(Task.B)`` exactly."""
    n = pos_local_m.shape[0]
    dev = pos_local_m.device
    v1_np = pack_observation_v1_batch(
        pos_local_m=pos_local_m,
        vel_world_mps=vel_world_mps,
        quat_xyzw=quat_xyzw,
        ang_vel_world_rad_s=ang_vel_world_rad_s,
        body_to_world=body_to_world,
        yaw_rad=yaw_rad,
        safe_waypoint_local_m=safe_waypoint_local_m,
        executed_actions=executed_actions,
        prev_executed_actions=prev_executed_actions,
        pose_valid=pose_valid,
        depth_valid=depth_valid,
        depth_age_s=depth_age_s,
        sector_dist_m=sector_dist_m,
        sector_valid=sector_valid,
        ego_velocity_scale=ego_velocity_scale,
    )
    obs = np.zeros((n, OBSERVATION_V2_SIZE), dtype=np.float32)
    obs[:, :OBSERVATION_V1_SIZE] = v1_np

    c = torch.cos(yaw_rad)
    s = torch.sin(yaw_rad)
    rel_w = plate_center_local_m - pos_local_m
    rel_x = c * rel_w[:, 0] + s * rel_w[:, 1]
    rel_y = -s * rel_w[:, 0] + c * rel_w[:, 1]
    rel_z = rel_w[:, 2]
    plate_dist = torch.linalg.vector_norm(rel_w, dim=-1)

    n_norm = torch.linalg.vector_norm(plate_normal_world, dim=-1, keepdim=True).clamp_min(1e-9)
    pn_u = plate_normal_world / n_norm
    pn_x = c * pn_u[:, 0] + s * pn_u[:, 1]
    pn_y = -s * pn_u[:, 0] + c * pn_u[:, 1]
    pn_z = pn_u[:, 2]

    speed = torch.linalg.vector_norm(vel_world_mps, dim=-1)
    closing = -(vel_world_mps * pn_u).sum(dim=-1)
    facing_cos = torch.where(
        speed < 1e-9,
        torch.zeros_like(speed),
        (closing / speed.clamp_min(1e-9)).clamp(-1.0, 1.0),
    )

    ext = torch.zeros((n, 28), dtype=torch.float32, device=dev)
    ext[:, 0] = (rel_x / PLATE_POSITION_SCALE).clamp(-1.0, 1.0)
    ext[:, 1] = (rel_y / PLATE_POSITION_SCALE).clamp(-1.0, 1.0)
    ext[:, 2] = (rel_z / PLATE_POSITION_SCALE).clamp(-1.0, 1.0)
    ext[:, 3] = pn_x.clamp(-1.0, 1.0)
    ext[:, 4] = pn_y.clamp(-1.0, 1.0)
    ext[:, 5] = pn_z.clamp(-1.0, 1.0)
    ext[:, 6] = 1.0  # IdealObserver plate_valid
    ext[:, 7] = 1.0  # plate_confidence
    ext[:, 8] = min(0.0 / REPORT_AGE_SCALE, 1.0)
    ext[:, 9] = (plate_dist / PLATE_POSITION_SCALE).clamp(0.0, 1.0)
    ext[:, 10] = facing_cos
    if plate_valid_mask is not None:
        valid_f = plate_valid_mask.to(device=dev, dtype=torch.float32).unsqueeze(-1)
        ext[:, :11] = ext[:, :11] * valid_f

    # phase_onehot at obs[121:125] -> ext[21:25]
    ext[:, 21] = ((phase == PHASE_OUTBOUND) | (phase == PHASE_OBSERVE)).float()
    ext[:, 22] = (phase == PHASE_STRIKE).float()
    ext[:, 23] = (phase == PHASE_RECOVER).float()
    ext[:, 24] = ((phase == PHASE_RETURN) | (phase == PHASE_LAND)).float()

    obs[:, OBSERVATION_V1_SIZE:] = ext.detach().cpu().numpy().astype(np.float32, copy=False)
    return obs


def compute_task_b_reward_batch(
    *,
    pos_local_m: torch.Tensor,
    vel_world_mps: torch.Tensor,
    yaw_rad: torch.Tensor,
    safe_waypoint_local_m: torch.Tensor,
    prev_waypoint_local_m: torch.Tensor,
    prev_potential: torch.Tensor,
    phase: torch.Tensor,
    plate_center_local_m: torch.Tensor,
    plate_normal_world: torch.Tensor,
    just_recognized: torch.Tensor,
    just_strike_valid: torch.Tensor,
    just_strike_invalid: torch.Tensor,
    just_recovered: torch.Tensor,
    just_return_reached: torch.Tensor,
    just_landed: torch.Tensor,
    crashed: torch.Tensor,
    pose_lost: torch.Tensor,
    min_sector_m: torch.Tensor,
    has_sector_valid: torch.Tensor,
    protection_intervened: torch.Tensor,
    executed_actions: torch.Tensor,
    prev_executed_actions: torch.Tensor,
    cfg: BRewardConfig,
    timed_out: torch.Tensor | None = None,
    impact_speed_mps: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute batched Task B rewards matching ``BReward.step`` exactly."""
    dist = torch.linalg.vector_norm(pos_local_m - safe_waypoint_local_m, dim=-1)
    ratio = dist / float(cfg.potential_scale_m)
    if cfg.potential_clip is not None:
        ratio = ratio.clamp_max(float(cfg.potential_clip))
    next_pot = -ratio

    wp_jump = torch.linalg.vector_norm(safe_waypoint_local_m - prev_waypoint_local_m, dim=-1) > 0.50
    progress = torch.where(
        wp_jump,
        torch.zeros_like(next_pot),
        cfg.potential_weight * (cfg.gamma * next_pot - prev_potential),
    )
    reward = progress + cfg.step_penalty

    # Heading alignment during OUTBOUND, OBSERVE, STRIKE, RETURN.
    dx = safe_waypoint_local_m[:, 0] - pos_local_m[:, 0]
    dy = safe_waypoint_local_m[:, 1] - pos_local_m[:, 1]
    horiz = torch.hypot(dx, dy)
    align_phase = (
        (phase == PHASE_OUTBOUND)
        | (phase == PHASE_OBSERVE)
        | (phase == PHASE_STRIKE)
        | (phase == PHASE_RETURN)
    ) & (horiz > 0.35)
    hdg_err = torch.atan2(dy, dx) - yaw_rad
    reward = reward + torch.where(align_phase, cfg.heading_align_weight * torch.cos(hdg_err), 0.0)

    # Strike alignment & closing speed shaping during STRIKE.
    pn_u = plate_normal_world / torch.linalg.vector_norm(plate_normal_world, dim=-1, keepdim=True).clamp_min(1e-6)
    v_normal = -(vel_world_mps * pn_u).sum(dim=-1)
    rel_xy = pos_local_m[:, :2] - plate_center_local_m[:, :2]
    pn_xy = pn_u[:, :2] / torch.linalg.vector_norm(pn_u[:, :2], dim=-1, keepdim=True).clamp_min(1e-6)
    dot_n = rel_xy[:, 0] * pn_xy[:, 0] + rel_xy[:, 1] * pn_xy[:, 1]
    lat_err = torch.hypot(rel_xy[:, 0] - dot_n * pn_xy[:, 0], rel_xy[:, 1] - dot_n * pn_xy[:, 1])
    excess_v = (v_normal - cfg.strike_speed_threshold_mps).clamp(0.0, 1.5)
    speed_term = torch.where(
        lat_err <= cfg.strike_lateral_gate_m,
        cfg.strike_speed_weight * excess_v,
        0.0,
    )
    strike_shape = (
        cfg.strike_step_penalty
        + speed_term
        + cfg.strike_lateral_penalty_weight * lat_err.clamp(0.0, 1.5)
    )
    reward = reward + torch.where(phase == PHASE_STRIKE, strike_shape, 0.0)

    # Obstacle clearance & safety gate penalties (exempted near strike/recover/land).
    exempt = (phase == PHASE_STRIKE) | (phase == PHASE_RECOVER) | (phase == PHASE_LAND)
    near_obs = (~exempt) & has_sector_valid & (min_sector_m < cfg.clearance_threshold_m)
    margin = (cfg.clearance_threshold_m - min_sector_m).clamp_min(0.0)
    reward = reward + torch.where(
        near_obs,
        cfg.clearance_penalty_weight * (margin / cfg.clearance_threshold_m),
        0.0,
    )
    reward = reward + torch.where(protection_intervened & (~exempt), cfg.protection_penalty, 0.0)

    da = (executed_actions - prev_executed_actions).abs().sum(dim=-1)
    reward = reward + cfg.action_delta_penalty_weight * da

    reward = reward + torch.where(just_recognized, cfg.recognition_bonus, 0.0)
    reward = reward + torch.where(just_strike_valid, cfg.valid_strike_bonus, 0.0)
    if impact_speed_mps is not None:
        inv_pen = cfg.invalid_strike_penalty + cfg.strike_invalid_speed_credit_weight * impact_speed_mps.clamp(0.0, 2.0)
        reward = reward + torch.where(just_strike_invalid, inv_pen, 0.0)
    else:
        reward = reward + torch.where(just_strike_invalid, cfg.invalid_strike_penalty, 0.0)
    reward = reward + torch.where(just_recovered, cfg.recovery_bonus, 0.0)
    reward = reward + torch.where(just_return_reached, cfg.return_bonus, 0.0)
    reward = reward + torch.where(just_landed, cfg.landed_bonus, 0.0)
    reward = reward + torch.where(crashed, cfg.crash_penalty, 0.0)
    reward = reward + torch.where(pose_lost, cfg.pose_lost_penalty, 0.0)
    if timed_out is not None:
        reward = reward + torch.where(timed_out, cfg.timeout_penalty, 0.0)
    return reward, next_pot


class VectorizedTaskBVecEnv(VecEnv):
    """Single-process IsaacLab ``InteractiveScene`` + ``TiledCamera`` VecEnv for Task B."""

    def __init__(
        self,
        config: MissionConfig,
        sim_cfg: Any,
        *,
        num_envs: int,
        team: str = "auto",
        stage: str | None = "strike_align",
        max_speed_mps: float = 4.0,
        max_horizontal_accel_mps2: float = 4.5,
        seed: int = 0,
        sim_root: Path | None = None,
        reward_config: BRewardConfig | None = None,
        obs_schema: str = OBSERVATION_SCHEMA_V2,
        strike_control_mode: str | None = None,
        pnp_noise_enabled: bool = False,
        pnp_dropout_prob: float = 0.0,
        dr_config: Sim2RealDRConfig | None = None,
    ) -> None:
        if config.task is not Task.B or config.strike is None or config.observation is None:
            raise ValueError("VectorizedTaskBVecEnv supports only Task B configs.")
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")

        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg, TiledCameraCfg
        from isaaclab.sim import SimulationContext
        from isaaclab.utils import configclass
        from isaaclab.utils.math import matrix_from_quat
        from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg
        from pxr import UsdGeom

        from airplan_sim.airframe import read_airframe_config, read_mass_properties, read_rotor_layout
        from airplan_sim.propulsion import PropulsionConfig, QuadrotorPropulsion
        from airplan_sim.rendered_depth import DEFAULT_DEPTH_CONFIG, ForwardDepthConfig

        obs_space = spaces.Box(-1.0, 1.0, shape=(OBSERVATION_V2_SIZE,), dtype=np.float32)
        act_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        super().__init__(num_envs, obs_space, act_space)

        self.config = config
        self.reward_cfg = reward_config or BRewardConfig()
        self._matrix_from_quat = matrix_from_quat
        self._max_speed_mps = float(max_speed_mps)
        self._max_accel_mps2 = float(max_horizontal_accel_mps2)
        self._rng = np.random.default_rng(int(seed))
        self._team_arg = team or "auto"
        self._stage = stage or "strike_align"
        self._obs_schema = str(obs_schema)
        self._ego_velocity_scale = resolve_ego_velocity_scale(self._obs_schema)

        root = sim_root or Path(__file__).resolve().parents[2]
        field_vis = str((root / "assets/map/rmuc2027/rmuc2027_scene.usdc").resolve())
        field_col = str((root / "assets/map/rmuc2027/rmuc2027_collision.usdc").resolve())
        drone_usd = str((root / "assets/micro150/micro150.usdc").resolve())
        depth_cfg = ForwardDepthConfig.from_file(DEFAULT_DEPTH_CONFIG)
        half_fov = math.radians(depth_cfg.horizontal_fov_deg / 2.0)
        aperture = 24.0
        ox, oy, oz, ow = depth_cfg.orientation_offset_xyzw

        @configclass
        class VecStrikeSceneCfg(InteractiveSceneCfg):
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

        scene_cfg = VecStrikeSceneCfg(num_envs=num_envs, env_spacing=36.0, replicate_physics=True)
        self.sim = SimulationContext(sim_cfg)
        self.scene = InteractiveScene(scene_cfg)
        self.sim.reset()

        self.drone = self.scene["drone"]
        self.contact = self.scene["contact"]
        self.cam = self.scene["depth_camera"]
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

        self.env_origins = self.scene.env_origins.to(self.device)
        self._standoff_m = float(config.observation.standoff_m)
        self._obs_height_m = float(config.observation.height_m)
        self._confirm_hits_req = int(config.observation.confirm_hits)
        self._strike_control_mode = (
            str(strike_control_mode)
            if strike_control_mode is not None
            else str(config.strike.control_mode)
        )
        self._dr = dr_config if dr_config is not None else Sim2RealDRConfig()
        self._pnp_noise_enabled = bool(pnp_noise_enabled or (self._dr.enabled and self._dr.pnp_noise_enabled))
        self._pnp_dropout_prob = max(
            float(pnp_dropout_prob),
            float(self._dr.pnp_dropout_prob) if self._dr.enabled else 0.0,
        )
        self._free_arena_xy: np.ndarray = _load_free_arena_xy(
            root / "assets/map/rmuc2027/nav_grid_2d.npz"
        )
        self._v_min_mps = float(config.strike.v_min_mps)
        self._inc_max_deg = float(config.strike.incidence_max_deg)
        self._rect_half_w = float(config.strike.contact_rect_m[0]) / 2.0
        self._rect_half_h = float(config.strike.contact_rect_m[1]) / 2.0
        self._timeouts = torch.tensor(
            [
                float(config.timeouts["outbound_s"]),
                float(config.timeouts["observe_s"]),
                float(config.timeouts["strike_s"]),
                float(config.timeouts["recover_s"]),
                float(config.timeouts["return_s"]),
                float(config.timeouts["land_s"]),
            ],
            device=self.device,
            dtype=torch.float32,
        )

        # Precompute blue/red team specs.
        self._team_specs: dict[str, dict[str, Any]] = {}
        for tname in ("blue", "red"):
            ov = config.teams[tname]
            pc = np.asarray(ov.plate.pose.position_m, dtype=np.float32)
            pn = np.asarray(ov.plate.pose.normal, dtype=np.float32)
            pn = pn / max(float(np.linalg.norm(pn)), 1e-6)
            obs_wp = pc + pn * self._standoff_m
            obs_wp[2] = self._obs_height_m
            self._team_specs[tname] = {
                "takeoff": np.asarray(ov.drone_start.position_m, dtype=np.float32),
                "takeoff_yaw": float(ov.drone_start.yaw_rad),
                "plate_center": pc,
                "plate_normal": pn,
                "obs_wp": obs_wp,
                "face_plate_yaw": float(math.atan2(-float(pn[1]), -float(pn[0]))),
            }

        n = num_envs
        self._takeoff_local = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._takeoff_yaw = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._plate_center_local = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._plate_normal = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._obs_wp_local = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._safe_waypoint_local = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._prev_waypoint_local = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._target_height_m = torch.full((n,), 1.785, device=self.device, dtype=torch.float32)
        self._use_vz = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self._target_vz = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._heading_w = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._heading_w[:, 0] = 1.0

        self._phase = torch.zeros((n,), device=self.device, dtype=torch.long)
        self._phase_started_s = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._confirm_hits = torch.zeros((n,), device=self.device, dtype=torch.long)
        self._strike_permission = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self._strike_reported = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self._return_hold_s = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._require_dock_contact = torch.ones((n,), device=self.device, dtype=torch.bool)
        self._land_descending = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self._land_target_z = torch.full(
            (n,), 1.785 + LANDING_OVERHEAD_OFFSET_M, device=self.device, dtype=torch.float32
        )
        self._land_seated_s = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._land_lost_s = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._land_valid_streak = torch.zeros((n,), device=self.device, dtype=torch.long)
        self._land_needs_reacquire = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self._strike_diving = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self._strike_lost_s = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._strike_valid_streak = torch.zeros((n,), device=self.device, dtype=torch.long)
        self._strike_needs_reacquire = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self._last_contact_peak = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._prev_vel_world = torch.zeros((n, 3), device=self.device, dtype=torch.float32)

        self._ep_time_s = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._ep_len = torch.zeros((n,), device=self.device, dtype=torch.long)
        self._ep_reward = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._prev_potential = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._last_actions = torch.zeros((n, 3), device=self.device, dtype=torch.float32)
        self._prev_actions = torch.zeros((n, 3), device=self.device, dtype=torch.float32)

        self._sector_dist = torch.zeros((n, 24), device=self.device, dtype=torch.float32)
        self._sector_valid = torch.zeros((n, 24), device=self.device, dtype=torch.bool)
        self._front_tof_m = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._front_tof_hit = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self._depth_valid = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self._depth_age_s = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._is_c_return_ep = torch.zeros((n,), device=self.device, dtype=torch.bool)
        self._odom_pos_bias_xy = torch.zeros((n, 2), device=self.device, dtype=torch.float32)
        self._odom_yaw_bias = torch.zeros((n,), device=self.device, dtype=torch.float32)
        self._thrust_scale = torch.ones((n, 1), device=self.device, dtype=torch.float32)
        self._accel_scale = torch.ones((n, 1), device=self.device, dtype=torch.float32)
        self._wind_accel_xy = torch.zeros((n, 2), device=self.device, dtype=torch.float32)
        self._pending_actions: np.ndarray | None = None

    def set_curriculum_stage(self, stage: str | None, *, dart_speed_mps: float | None = None) -> None:
        del dart_speed_mps
        if stage is not None:
            self._stage = stage

    def _compute_safe_waypoints(self, pos_local: torch.Tensor) -> torch.Tensor:
        """Exact vectorized mirror of ``BController._output()`` safe_waypoint_world."""
        wp = self._takeoff_local.clone()
        is_slanted = self._plate_normal[:, 2] > 0.20

        # OUTBOUND
        is_out = self._phase == PHASE_OUTBOUND
        if is_out.any():
            out_wp = self._obs_wp_local.clone()
            obs_h = torch.hypot(
                self._obs_wp_local[:, 0] - self._takeoff_local[:, 0],
                self._obs_wp_local[:, 1] - self._takeoff_local[:, 1],
            )
            near_dock = torch.hypot(
                pos_local[:, 0] - self._takeoff_local[:, 0],
                pos_local[:, 1] - self._takeoff_local[:, 1],
            ) < 0.85
            dock_z = torch.maximum(out_wp[:, 2], self._takeoff_local[:, 2] + 0.22)
            out_wp[:, 2] = torch.where((obs_h > 0.85) & near_dock, dock_z, out_wp[:, 2])
            wp = torch.where(is_out.unsqueeze(-1), out_wp, wp)

        # OBSERVE: hold standoff at obs_wp height (2.70 m) for slanted plates, or plate_z - 0.05 for vertical
        is_obs = self._phase == PHASE_OBSERVE
        if is_obs.any():
            obs_wp = self._obs_wp_local.clone()
            obs_wp[:, 2] = torch.where(is_slanted, obs_wp[:, 2], self._plate_center_local[:, 2] - 0.05)
            wp = torch.where(is_obs.unsqueeze(-1), obs_wp, wp)

        # STRIKE: aim directly at slanted face center, or 5 cm below center on vertical plates
        is_st = self._phase == PHASE_STRIKE
        if is_st.any():
            st_wp = self._plate_center_local.clone()
            st_wp[:, 2] = torch.where(is_slanted, st_wp[:, 2], self._plate_center_local[:, 2] - 0.05)
            wp = torch.where(is_st.unsqueeze(-1), st_wp, wp)

        # RECOVER: pull straight up & back along +normal for slanted plates, else low escape
        is_rec = self._phase == PHASE_RECOVER
        if is_rec.any():
            rec_slanted = self._plate_center_local + 0.90 * self._plate_normal
            rec_vert = torch.stack(
                (
                    self._plate_center_local[:, 0] + 0.80 * self._plate_normal[:, 0],
                    self._plate_center_local[:, 1] + 0.80 * self._plate_normal[:, 1],
                    (self._plate_center_local[:, 2] - 0.25).clamp_min(0.80),
                ),
                dim=-1,
            )
            rec_wp = torch.where(is_slanted.unsqueeze(-1), rec_slanted, rec_vert)
            wp = torch.where(is_rec.unsqueeze(-1), rec_wp, wp)

        # RETURN: fly fast directly overhead dock takeoff slot (+0.34 m for Task B; +1.86 m over
        # Big Rune for Task C return episodes, matching MissionEnv's transit_z = 3.65 m).
        is_ret = self._phase == PHASE_RETURN
        if is_ret.any():
            ret_wp = self._takeoff_local.clone()
            ret_z = torch.where(
                self._is_c_return_ep,
                self._takeoff_local[:, 2] + TASK_C_RETURN_TRANSIT_OFFSET_M,
                self._takeoff_local[:, 2] + LANDING_OVERHEAD_OFFSET_M,
            )
            ret_wp[:, 2] = ret_z
            wp = torch.where(is_ret.unsqueeze(-1), ret_wp, wp)

        return wp

    def _sample_episode_batch(self, env_ids: torch.Tensor) -> None:
        m = int(env_ids.numel())
        ids_list = env_ids.tolist()
        starts = np.zeros((m, 3), dtype=np.float32)
        yaws = np.zeros((m,), dtype=np.float32)
        takeoffs = np.zeros((m, 3), dtype=np.float32)
        takeoff_yaws = np.zeros((m,), dtype=np.float32)
        init_vels = np.zeros((m, 6), dtype=np.float32)
        p_centers = np.zeros((m, 3), dtype=np.float32)
        p_normals = np.zeros((m, 3), dtype=np.float32)
        obs_wps = np.zeros((m, 3), dtype=np.float32)
        req_dock = np.ones((m,), dtype=bool)
        is_c_ret = np.zeros((m,), dtype=bool)
        init_phases = np.full((m,), PHASE_OUTBOUND, dtype=np.int64)

        for k, env_idx in enumerate(ids_list):
            if self._team_arg in ("blue", "red"):
                tname = self._team_arg
            else:
                tname = "blue" if (env_idx % 2 == 0) else "red"
            spec = self._team_specs[tname]
            pc = spec["plate_center"]
            pn = spec["plate_normal"]
            obs_wp = spec["obs_wp"]
            p_centers[k] = pc
            p_normals[k] = pn
            obs_wps[k] = obs_wp
            takeoffs[k] = spec["takeoff"]
            takeoff_yaws[k] = spec["takeoff_yaw"]

            stage = self._stage
            if stage == "mixed_early":
                u = float(self._rng.random())
                if u < 0.50:
                    stage = "strike_align"
                elif u < 0.70:
                    stage = "midfield_strike"
                else:
                    stage = "full_mission"
            elif stage == "mixed_b":
                u = float(self._rng.random())
                if u < 0.20:
                    stage = "strike_align"
                elif u < 0.40:
                    stage = "midfield_strike"
                else:
                    stage = "full_mission"
            elif stage == "mixed_b_sim2real":
                u = float(self._rng.random())
                if u < 0.15:
                    stage = "strike_align"
                elif u < 0.35:
                    stage = "midfield_strike"
                elif u < 0.50:
                    stage = "task_c_return_ep"
                else:
                    stage = "full_mission"
            elif stage == "task_c_return":
                u = float(self._rng.random())
                stage = "task_c_return_ep" if u < 0.75 else "full_mission"

            if stage == "strike_align":
                # Spawn around observation standoff facing the target plate; return to standoff in align stage!
                jx = float(self._rng.uniform(-0.35, 0.35))
                jy = float(self._rng.uniform(-0.45, 0.45))
                jz = float(self._rng.uniform(-0.08, 0.12))
                starts[k] = np.array([obs_wp[0] + jx, obs_wp[1] + jy, obs_wp[2] + jz], dtype=np.float32)
                yaws[k] = spec["face_plate_yaw"] + float(self._rng.uniform(-0.26, 0.26))
                takeoffs[k] = starts[k].copy()
                takeoff_yaws[k] = yaws[k]
                req_dock[k] = False
            elif stage == "midfield_strike":
                extra = float(self._rng.uniform(1.4, 3.0))
                jy = float(self._rng.uniform(-1.3, 1.3))
                if float(pn[2]) > 0.20:
                    n_xy = max(float(np.hypot(float(pn[0]), float(pn[1]))), 1e-6)
                    u_xy = np.array([float(pn[0]) / n_xy, float(pn[1]) / n_xy, 0.0], dtype=np.float32)
                    starts[k] = obs_wp + u_xy * extra
                    starts[k, 1] += jy
                    starts[k, 2] = float(self._rng.uniform(2.15, 2.55))
                else:
                    starts[k] = pc + pn * (self._standoff_m + extra)
                    starts[k, 1] += jy
                    starts[k, 2] = float(self._rng.uniform(1.45, 1.95))
                yaws[k] = spec["face_plate_yaw"] + float(self._rng.uniform(-0.60, 0.60))
                takeoffs[k] = starts[k].copy()
                takeoff_yaws[k] = yaws[k]
                req_dock[k] = False
            elif stage == "task_c_return_ep":
                # Post-dart-impact Task C return episode: start airborne across the arena (high/far
                # post-knockback or cross-Big-Rune), fly at 3.65 m over Big Rune under VIO drift,
                # capture visual landing marker, and seat physically in own dock slot.
                tk = spec["takeoff"]
                sx, sy = float(tk[0]) + (2.5 if tname == "blue" else -2.5), float(tk[1]) + (2.0 if tname == "blue" else -2.0)
                if len(self._free_arena_xy) > 0:
                    for _ in range(32):
                        cand = self._free_arena_xy[int(self._rng.integers(0, len(self._free_arena_xy)))]
                        cx, cy = float(cand[0]), float(cand[1])
                        if math.hypot(cx - float(tk[0]), cy - float(tk[1])) >= 1.8:
                            sx, sy = cx, cy
                            break
                if math.hypot(sx, sy) < 1.8:
                    sz = float(self._rng.uniform(3.58, 3.82))
                else:
                    sz = float(self._rng.uniform(1.85, 3.75))
                starts[k] = np.array([sx, sy, sz], dtype=np.float32)
                yaws[k] = float(self._rng.uniform(-math.pi, math.pi))
                init_vels[k, 0] = float(self._rng.uniform(-0.65, 0.65))
                init_vels[k, 1] = float(self._rng.uniform(-0.65, 0.65))
                takeoffs[k] = tk.copy()
                takeoff_yaws[k] = spec["takeoff_yaw"]
                req_dock[k] = True
                is_c_ret[k] = True
                init_phases[k] = PHASE_RETURN
            else:
                # Full dock-to-dock mission (exact RMUC2027 blue/red dock slot).
                starts[k] = spec["takeoff"].copy()
                yaws[k] = spec["takeoff_yaw"]
                takeoff_yaws[k] = spec["takeoff_yaw"]
                req_dock[k] = True

        starts_t = torch.from_numpy(starts).to(self.device)
        yaws_t = torch.from_numpy(yaws).to(self.device)
        takeoff_yaws_t = torch.from_numpy(takeoff_yaws).to(self.device)
        init_vels_t = torch.from_numpy(init_vels).to(self.device)
        half = 0.5 * yaws_t
        quats = torch.zeros((m, 4), device=self.device, dtype=torch.float32)
        quats[:, 2] = torch.sin(half)
        quats[:, 3] = torch.cos(half)
        poses = torch.cat((starts_t + self.env_origins[env_ids], quats), dim=-1)

        self.drone.reset(env_ids=env_ids)
        self.drone.write_root_link_pose_to_sim(poses, env_ids=env_ids)
        self.drone.write_root_com_velocity_to_sim(init_vels_t, env_ids=env_ids)
        self.propulsion.reset(env_ids)
        self.contact.reset(env_ids=env_ids)
        self.cam.reset(env_ids=env_ids)

        self._takeoff_local[env_ids] = torch.from_numpy(takeoffs).to(self.device)
        self._takeoff_yaw[env_ids] = takeoff_yaws_t
        self._plate_center_local[env_ids] = torch.from_numpy(p_centers).to(self.device)
        self._plate_normal[env_ids] = torch.from_numpy(p_normals).to(self.device)
        self._obs_wp_local[env_ids] = torch.from_numpy(obs_wps).to(self.device)
        self._heading_w[env_ids, 0] = torch.cos(yaws_t)
        self._heading_w[env_ids, 1] = torch.sin(yaws_t)
        self._heading_w[env_ids, 2] = 0.0

        self._is_c_return_ep[env_ids] = torch.from_numpy(is_c_ret).to(self.device)
        self._phase[env_ids] = torch.from_numpy(init_phases).to(self.device)
        self._phase_started_s[env_ids] = 0.0
        self._confirm_hits[env_ids] = 0
        self._strike_permission[env_ids] = False
        self._strike_reported[env_ids] = torch.from_numpy(is_c_ret).to(self.device)
        if self._dr.enabled:
            if self._dr.vio_pos_drift_xy_m > 0.0:
                dr_pos = self._rng.uniform(
                    -self._dr.vio_pos_drift_xy_m,
                    self._dr.vio_pos_drift_xy_m,
                    size=(m, 2),
                ).astype(np.float32)
                self._odom_pos_bias_xy[env_ids] = torch.from_numpy(dr_pos).to(self.device)
            else:
                self._odom_pos_bias_xy[env_ids] = 0.0
            if self._dr.vio_yaw_drift_rad > 0.0:
                dr_yaw = self._rng.uniform(
                    -self._dr.vio_yaw_drift_rad,
                    self._dr.vio_yaw_drift_rad,
                    size=(m,),
                ).astype(np.float32)
                self._odom_yaw_bias[env_ids] = torch.from_numpy(dr_yaw).to(self.device)
            else:
                self._odom_yaw_bias[env_ids] = 0.0
            if self._dr.thrust_scale_jitter > 0.0:
                ts = self._rng.uniform(
                    1.0 - self._dr.thrust_scale_jitter,
                    1.0 + self._dr.thrust_scale_jitter,
                    size=(m, 1),
                ).astype(np.float32)
                self._thrust_scale[env_ids] = torch.from_numpy(ts).to(self.device)
            else:
                self._thrust_scale[env_ids] = 1.0
            if self._dr.accel_scale_jitter > 0.0:
                asc = self._rng.uniform(
                    1.0 - self._dr.accel_scale_jitter,
                    1.0 + self._dr.accel_scale_jitter,
                    size=(m, 1),
                ).astype(np.float32)
                self._accel_scale[env_ids] = torch.from_numpy(asc).to(self.device)
            else:
                self._accel_scale[env_ids] = 1.0
            if self._dr.wind_accel_xy_mps2 > 0.0:
                wxy = self._rng.uniform(
                    -self._dr.wind_accel_xy_mps2,
                    self._dr.wind_accel_xy_mps2,
                    size=(m, 2),
                ).astype(np.float32)
                self._wind_accel_xy[env_ids] = torch.from_numpy(wxy).to(self.device)
            else:
                self._wind_accel_xy[env_ids] = 0.0
        else:
            self._odom_pos_bias_xy[env_ids] = 0.0
            self._odom_yaw_bias[env_ids] = 0.0
            self._thrust_scale[env_ids] = 1.0
            self._accel_scale[env_ids] = 1.0
            self._wind_accel_xy[env_ids] = 0.0
        self._return_hold_s[env_ids] = 0.0
        self._require_dock_contact[env_ids] = torch.from_numpy(req_dock).to(self.device)
        self._use_vz[env_ids] = False
        self._target_vz[env_ids] = 0.0
        self._land_descending[env_ids] = False
        self._land_target_z[env_ids] = self._takeoff_local[env_ids, 2] + LANDING_OVERHEAD_OFFSET_M
        self._land_seated_s[env_ids] = 0.0
        self._land_lost_s[env_ids] = 0.0
        self._land_valid_streak[env_ids] = 0
        self._land_needs_reacquire[env_ids] = False
        self._strike_diving[env_ids] = False
        self._strike_lost_s[env_ids] = 0.0
        self._strike_valid_streak[env_ids] = 0
        self._strike_needs_reacquire[env_ids] = False
        self._last_contact_peak[env_ids] = 0.0
        self._prev_vel_world[env_ids] = 0.0

        self._ep_time_s[env_ids] = 0.0
        self._ep_len[env_ids] = 0
        self._ep_reward[env_ids] = 0.0
        self._last_actions[env_ids] = 0.0
        self._prev_actions[env_ids] = 0.0
        self._depth_valid[env_ids] = False
        self._depth_age_s[env_ids] = UNKNOWN_DEPTH_AGE_S
        self._sector_dist[env_ids] = 0.0
        self._sector_valid[env_ids] = False
        self._front_tof_m[env_ids] = 0.0
        self._front_tof_hit[env_ids] = False

        all_pos = self.drone.data.root_link_pose_w.torch[:, :3] - self.env_origins
        all_pos[env_ids] = starts_t
        new_wps = self._compute_safe_waypoints(all_pos)
        self._safe_waypoint_local[env_ids] = new_wps[env_ids]
        self._prev_waypoint_local[env_ids] = new_wps[env_ids]
        self._target_height_m[env_ids] = new_wps[env_ids, 2]

        dist0 = torch.linalg.vector_norm(starts_t - self._safe_waypoint_local[env_ids], dim=-1)
        ratio0 = dist0 / float(self.reward_cfg.potential_scale_m)
        if self.reward_cfg.potential_clip is not None:
            ratio0 = ratio0.clamp_max(float(self.reward_cfg.potential_clip))
        self._prev_potential[env_ids] = -ratio0

    def _motor_commands_batch(self, target_b: torch.Tensor) -> torch.Tensor:
        pose = self.drone.data.root_link_pose_w.torch
        vel = self.drone.data.root_com_vel_w.torch
        quat = pose[:, 3:] / torch.linalg.vector_norm(pose[:, 3:], dim=-1, keepdim=True).clamp_min(1e-9)
        rot = self._matrix_from_quat(quat)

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

        h_err = self._target_height_m - (pose[:, 2] - self.env_origins[:, 2])
        accel_z_h = (6.0 * h_err - 4.0 * vel[:, 2]).clamp(-2.5, 2.5)
        accel_z_v = (7.5 * (self._target_vz - vel[:, 2])).clamp(-7.0, 5.5)
        accel_z = torch.where(self._use_vz, accel_z_v, accel_z_h)
        desired_accel = torch.cat((accel_xy, (self.gravity + accel_z).unsqueeze(-1)), dim=-1)

        desired_up = desired_accel / torch.linalg.vector_norm(desired_accel, dim=-1, keepdim=True).clamp_min(1e-6)
        desired_left = torch.linalg.cross(desired_up, self._heading_w, dim=-1)
        desired_left = desired_left / torch.linalg.vector_norm(desired_left, dim=-1, keepdim=True).clamp_min(1e-6)
        desired_fwd = torch.linalg.cross(desired_left, desired_up, dim=-1)
        desired_rot = torch.stack((desired_fwd, desired_left, desired_up), dim=2)
        so3_err_w = 0.5 * torch.linalg.cross(rot.transpose(1, 2), desired_rot.transpose(1, 2), dim=-1).sum(dim=1)

        cur_yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        des_yaw = torch.atan2(self._heading_w[:, 1], self._heading_w[:, 0])
        yaw_err = torch.atan2(torch.sin(des_yaw - cur_yaw), torch.cos(des_yaw - cur_yaw))
        large_disturb = (rot[:, 2, 2] < 0.866) | (yaw_err.abs() > 1.22)
        if large_disturb.any():
            tilt_axis_w = torch.linalg.cross(rot[:, :, 2], desired_up, dim=-1)
            tilt_sin = torch.linalg.vector_norm(tilt_axis_w, dim=-1, keepdim=True)
            tilt_cos = (rot[:, :, 2] * desired_up).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
            tilt_angle = torch.atan2(tilt_sin, tilt_cos)
            red_err_w = tilt_axis_w * (tilt_angle / tilt_sin.clamp_min(1e-6))
            red_err_w = red_err_w.clone()
            red_err_w[:, 2] = red_err_w[:, 2] + yaw_err
            angle_err_w = torch.where(large_disturb.unsqueeze(-1), red_err_w, so3_err_w)
        else:
            angle_err_w = so3_err_w
        rot_t = rot.transpose(1, 2)
        err_b = torch.bmm(rot_t, angle_err_w.unsqueeze(-1)).squeeze(-1)
        ang_b = torch.bmm(rot_t, vel[:, 3:].unsqueeze(-1)).squeeze(-1)
        torque_b = torch.matmul(100.0 * err_b - 16.0 * ang_b, self.inertia.T)
        # Roll/pitch priority over yaw matching VelocityEnv: cap yaw torque to <= 30% per-motor thrust.
        max_yaw_torque = 0.30 * self.max_thrust / self.motor_mix[:, 3].abs().max().clamp_min(1e-6)
        torque_b[:, 2] = torque_b[:, 2].clamp(-max_yaw_torque, max_yaw_torque)
        thrust = self.mass * desired_accel[:, 2] / rot[:, 2, 2].clamp_min(0.5)
        wrench = torch.cat((thrust.unsqueeze(-1), torque_b), dim=-1)
        rotor_thrust = torch.matmul(wrench, self.motor_mix.T)
        # Attitude-preserving motor desaturation matching VelocityEnv (never clip recovery torque on impact bounce).
        excess = (rotor_thrust.max(dim=-1, keepdim=True).values - self.max_thrust).clamp_min(0.0)
        rotor_thrust = ((rotor_thrust - excess) * self._thrust_scale).clamp(0.0, self.max_thrust)
        return (rotor_thrust / self.max_thrust).sqrt()

    def _capture_depth(self) -> None:
        self.sim.render()
        self.cam.update(self.control_dt)
        depth_raw = self.cam.data.output["distance_to_image_plane"]
        depth_t = depth_raw.torch if hasattr(depth_raw, "torch") else depth_raw
        depth = depth_t[..., 0] if depth_t.ndim == 4 else depth_t
        quat = self.drone.data.root_link_pose_w.torch[:, 3:]
        quat = quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True).clamp_min(1e-9)
        rot = self._matrix_from_quat(quat)
        sec_dist, sec_val, _, tof_m, tof_hit = self.projector.compute(depth, rot)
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
                return
        self._sector_dist = sec_dist
        self._sector_valid = sec_val
        self._front_tof_m = tof_m
        self._front_tof_hit = tof_hit
        self._depth_valid.fill_(True)
        self._depth_age_s.zero_()

    def _pack_obs(self) -> np.ndarray:
        pose = self.drone.data.root_link_pose_w.torch
        vel = self.drone.data.root_com_vel_w.torch
        pos_local = pose[:, :3] - self.env_origins
        quat = pose[:, 3:] / torch.linalg.vector_norm(pose[:, 3:], dim=-1, keepdim=True).clamp_min(1e-9)
        rot = self._matrix_from_quat(quat)
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        pose_valid = torch.isfinite(pose).all(dim=-1) & torch.isfinite(vel).all(dim=-1)
        pos_obs = pos_local
        yaw_obs = yaw
        vel_obs = vel[:, :3]
        ang_obs = vel[:, 3:]
        if self._dr.enabled:
            if self._dr.vio_pos_drift_xy_m > 0.0 or self._dr.vio_yaw_drift_rad > 0.0:
                is_out = self._phase == PHASE_OUTBOUND
                is_ret = self._phase == PHASE_RETURN
                obs_h = torch.hypot(
                    self._obs_wp_local[:, 0] - pos_local[:, 0],
                    self._obs_wp_local[:, 1] - pos_local[:, 1],
                )
                ret_h = torch.hypot(
                    self._takeoff_local[:, 0] - pos_local[:, 0],
                    self._takeoff_local[:, 1] - pos_local[:, 1],
                )
                taper_out = (obs_h / 2.0).clamp(0.0, 1.0)
                # Full untapered VIO drift on high-altitude Task C return (downward FOV captures up
                # to 0.95 m); gentler taper on low-altitude Task B return to stay inside 0.44 m FOV.
                taper_ret = torch.where(
                    self._is_c_return_ep,
                    torch.ones_like(ret_h),
                    (ret_h / 1.5).clamp(0.45, 1.0),
                )
                drift_scale = torch.where(
                    is_out,
                    taper_out,
                    torch.where(is_ret, taper_ret, torch.zeros_like(ret_h)),
                )
                pos_obs = pos_local.clone()
                pos_obs[:, :2] = pos_local[:, :2] + drift_scale.unsqueeze(-1) * self._odom_pos_bias_xy
                yaw_obs = yaw + drift_scale * self._odom_yaw_bias
            if self._dr.vel_noise_std_mps > 0.0:
                vel_obs = vel_obs + torch.randn_like(vel_obs) * float(self._dr.vel_noise_std_mps)
            if self._dr.ang_vel_noise_std_radps > 0.0:
                ang_obs = ang_obs + torch.randn_like(ang_obs) * float(self._dr.ang_vel_noise_std_radps)
        plate_valid_mask: torch.Tensor | None = None
        if self._is_c_return_ep.any() or self._dr.enabled or self._pnp_noise_enabled:
            plate_valid_mask = ~self._is_c_return_ep
            if self._dr.enabled or self._pnp_noise_enabled:
                plate_valid_mask = plate_valid_mask & (self._phase != PHASE_RETURN) & (self._phase != PHASE_LAND)
        return pack_observation_v2_task_b_batch(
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
            plate_center_local_m=self._plate_center_local,
            plate_normal_world=self._plate_normal,
            phase=self._phase,
            ego_velocity_scale=self._ego_velocity_scale,
            plate_valid_mask=plate_valid_mask,
        )

    @torch.no_grad()
    def reset(self) -> np.ndarray:
        all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self.scene.reset()
        self._sample_episode_batch(all_ids)
        self.scene.write_data_to_sim()
        zero_target = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)
        for _ in range(CONTROL_STEPS):
            cmd = self._motor_commands_batch(zero_target)
            self.propulsion.queue_wrench(self.drone, cmd)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.physics_dt)
        self._capture_depth()
        self._prev_vel_world = self.drone.data.root_com_vel_w.torch[:, :3].clone()
        return self._pack_obs()

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = np.asarray(actions, dtype=np.float32)

    @torch.no_grad()
    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        assert self._pending_actions is not None
        raw = torch.from_numpy(self._pending_actions).to(device=self.device, dtype=torch.float32).clamp(-1.0, 1.0)
        self._pending_actions = None

        pose_pre = self.drone.data.root_link_pose_w.torch
        pos_pre = pose_pre[:, :3] - self.env_origins
        quat_pre = pose_pre[:, 3:] / torch.linalg.vector_norm(pose_pre[:, 3:], dim=-1, keepdim=True).clamp_min(1e-9)
        rot_pre = self._matrix_from_quat(quat_pre)
        yaw_pre = torch.atan2(rot_pre[:, 1, 0], rot_pre[:, 0, 0])
        pose_stop = ~torch.isfinite(pose_pre).all(dim=-1)

        # SafetyGate exemptions matching MissionEnv (target_plate_in_front & in_landing_zone on RETURN/LAND only).
        delta_plate = self._plate_center_local - pos_pre
        dist_plate = torch.linalg.vector_norm(delta_plate, dim=-1)
        fwd_vec = torch.stack((torch.cos(yaw_pre), torch.sin(yaw_pre), torch.zeros_like(yaw_pre)), dim=-1)
        dot_plate = (delta_plate * fwd_vec).sum(dim=-1) / dist_plate.clamp_min(1e-6)
        target_plate_in_front = (dist_plate > 1e-6) & (dist_plate <= 2.0) & (dot_plate >= 0.5)
        in_return_or_land = (self._phase == PHASE_RETURN) | (self._phase == PHASE_LAND)
        in_landing_zone = in_return_or_land & (torch.linalg.vector_norm(pos_pre - self._takeoff_local, dim=-1) <= 2.0)
        clearance_exempt = target_plate_in_front | in_landing_zone

        tof_stop = (~clearance_exempt) & self._depth_valid & self._front_tof_hit & (self._front_tof_m < FRONT_STOP_M)
        min_sec_pre = torch.where(self._sector_valid, self._sector_dist, 1e6).min(dim=1).values
        sec_stop = (~clearance_exempt) & self._depth_valid & self._sector_valid.any(dim=1) & (min_sec_pre < SECTOR_STOP_M)
        protection_intervened = tof_stop | sec_stop

        # Hold horizontal translation during dock launch until drone clears dock rim (+0.16 m),
        # matching MissionEnv._is_dock_takeoff_climbing() and Task A TAKEOFF clearance.
        obs_h_dock = torch.hypot(
            self._obs_wp_local[:, 0] - self._takeoff_local[:, 0],
            self._obs_wp_local[:, 1] - self._takeoff_local[:, 1],
        )
        near_dock_xy = torch.hypot(
            pos_pre[:, 0] - self._takeoff_local[:, 0],
            pos_pre[:, 1] - self._takeoff_local[:, 1],
        ) < 0.85
        dock_takeoff_hold = (
            (self._phase == PHASE_OUTBOUND)
            & (obs_h_dock > 0.85)
            & near_dock_xy
            & (pos_pre[:, 2] < self._takeoff_local[:, 2] + 0.16)
        )

        v_fwd, v_lat, yaw_rate, encoded = map_task_b_action_batch(
            raw,
            phase=self._phase,
            strike_permission=self._strike_permission,
            pose_stop_mask=pose_stop,
            translation_stop_mask=protection_intervened | dock_takeoff_hold,
        )

        # Task B STRIKE control (Plan A pure relative-frame downward PBVS or legacy RL + glide-slope).
        vel_pre = self.drone.data.root_com_vel_w.torch[:, :3]
        pn_norm_pre = torch.linalg.vector_norm(self._plate_normal, dim=-1, keepdim=True).clamp_min(1e-6)
        pn_u_pre = self._plate_normal / pn_norm_pre
        in_strike_pre = self._phase == PHASE_STRIKE
        if self._strike_control_mode == "pbvs_downward" and in_strike_pre.any():
            # Project plate into 3D body frame for dual-camera (front + downward) visibility.
            dp_w = self._plate_center_local - pos_pre
            p_body = torch.bmm(rot_pre.transpose(1, 2), dp_w.unsqueeze(-1)).squeeze(-1)
            n_body = torch.bmm(rot_pre.transpose(1, 2), pn_u_pre.unsqueeze(-1)).squeeze(-1)
            dist_p = torch.linalg.vector_norm(p_body, dim=-1).clamp_min(1e-6)
            los_cos = (-p_body / dist_p.unsqueeze(-1) * n_body).sum(dim=-1)
            min_inc_cos = math.cos(math.radians(80.0))
            # Downward camera (-78 deg pitch, 115 deg FOV, 0.12..3.2 m; keeps >20 deg margin under 30 deg dive pitch).
            dp_rad = math.radians(-78.0)
            cdp, sdp = math.cos(dp_rad), math.sin(dp_rad)
            z_d = cdp * p_body[:, 0] + sdp * p_body[:, 2]
            x_d = -p_body[:, 1]
            y_d = sdp * p_body[:, 0] - cdp * p_body[:, 2]
            down_vis = (
                (~pose_stop)
                & (dist_p >= 0.12)
                & (dist_p <= 3.2)
                & (z_d > 0.06)
                & (torch.atan2(x_d.abs(), z_d) <= math.radians(57.5))
                & (torch.atan2(y_d.abs(), z_d) <= math.radians(57.5))
                & (los_cos >= min_inc_cos)
            )
            # Front camera (0 deg pitch, 80x60 deg FOV, 0.35..6.5 m).
            z_f = p_body[:, 0]
            x_f = -p_body[:, 1]
            y_f = -p_body[:, 2]
            front_vis = (
                (~pose_stop)
                & (dist_p >= 0.35)
                & (dist_p <= 6.5)
                & (z_f > 0.175)
                & (torch.atan2(x_f.abs(), z_f) <= math.radians(40.0))
                & (torch.atan2(y_f.abs(), z_f) <= math.radians(30.0))
                & (los_cos >= math.cos(math.radians(82.0)))
            )
            pnp_vis = down_vis | front_vis
            if self._pnp_dropout_prob > 0.0:
                drop_mask = torch.rand((self.num_envs,), device=self.device) < self._pnp_dropout_prob
                pnp_vis = pnp_vis & (~drop_mask)
                down_vis = down_vis & (~drop_mask)

            # Body-horizontal relative PnP vector (invariant to global VIO drift).
            cy_s, sy_s = torch.cos(yaw_pre), torch.sin(yaw_pre)
            p_bh = torch.stack(
                (cy_s * dp_w[:, 0] + sy_s * dp_w[:, 1], -sy_s * dp_w[:, 0] + cy_s * dp_w[:, 1], dp_w[:, 2]),
                dim=-1,
            )
            n_bh = torch.stack(
                (cy_s * pn_u_pre[:, 0] + sy_s * pn_u_pre[:, 1], -sy_s * pn_u_pre[:, 0] + cy_s * pn_u_pre[:, 1], pn_u_pre[:, 2]),
                dim=-1,
            )
            if self._pnp_noise_enabled:
                pos_std = (0.008 * (dist_p * dist_p).clamp_min(0.35) / los_cos.clamp_min(0.35)).unsqueeze(-1)
                p_bh = p_bh + torch.randn_like(p_bh) * pos_std
                n_bh = n_bh + torch.randn_like(n_bh) * math.radians(2.5)
                n_bh = n_bh / torch.linalg.vector_norm(n_bh, dim=-1, keepdim=True).clamp_min(1e-6)
            vel_bh = torch.stack(
                (cy_s * vel_pre[:, 0] + sy_s * vel_pre[:, 1], -sy_s * vel_pre[:, 0] + cy_s * vel_pre[:, 1], vel_pre[:, 2]),
                dim=-1,
            )

            st_lost_now = in_strike_pre & (~pnp_vis)
            st_vis_now = in_strike_pre & pnp_vis
            self._strike_lost_s = torch.where(
                st_lost_now,
                self._strike_lost_s + self.control_dt,
                torch.where(st_vis_now, 0.0, self._strike_lost_s),
            )
            self._strike_valid_streak = torch.where(
                st_vis_now,
                self._strike_valid_streak + 1,
                torch.where(st_lost_now, 0, self._strike_valid_streak),
            )
            st_sustained_loss = st_lost_now & (self._strike_lost_s >= STRIKE_PNP_MAX_LOST_S - 1e-6)
            self._strike_needs_reacquire = torch.where(st_sustained_loss, True, self._strike_needs_reacquire)
            reacquired = st_vis_now & self._strike_needs_reacquire & (self._strike_valid_streak >= STRIKE_PNP_REACQUIRE_HITS)
            self._strike_needs_reacquire = torch.where(reacquired, False, self._strike_needs_reacquire)

            is_slanted_s = n_bh[:, 2] > 0.20
            n_xy_s = torch.hypot(n_bh[:, 0], n_bh[:, 1]).clamp_min(1e-4)
            fwd_x = -n_bh[:, 0] / n_xy_s
            fwd_y = -n_bh[:, 1] / n_xy_s
            left_x = -fwd_y
            left_y = fwd_x
            d_xy_s = p_bh[:, 0] * fwd_x + p_bh[:, 1] * fwd_y
            e_lat_s = p_bh[:, 0] * left_x + p_bh[:, 1] * left_y
            v_lat_cur_s = vel_bh[:, 0] * left_x + vel_bh[:, 1] * left_y
            yaw_err_s = torch.atan2(fwd_y, fwd_x)
            k_slope_s = n_bh[:, 2] / n_xy_s
            e_z_s = torch.where(is_slanted_s, k_slope_s * d_xy_s.clamp_min(0.0) + p_bh[:, 2], p_bh[:, 2])

            down_ok_s = (~is_slanted_s) | down_vis
            aligned_s = (
                st_vis_now
                & (~self._strike_needs_reacquire)
                & down_ok_s
                & (e_lat_s.abs() <= STRIKE_ALIGN_LAT_M)
                & (yaw_err_s.abs() <= STRIKE_ALIGN_YAW_RAD)
                & (e_z_s.abs() <= STRIKE_ALIGN_Z_M)
                & (d_xy_s >= 0.20)
            )
            self._strike_diving = torch.where(
                st_sustained_loss | pose_stop,
                False,
                torch.where(aligned_s, True, self._strike_diving),
            )

            # Stage 1 (Align) vs Stage 2 (Dive) commands (matching MODE_LIMITS[ActionMode.STRIKE]).
            cap_d = torch.where(is_slanted_s, STRIKE_CAPTURE_STANDOFF_M * n_xy_s, 1.2)
            v_ax_a = (1.6 * (d_xy_s - cap_d)).clamp(-STRIKE_ALIGN_SPEED_MPS, STRIKE_ALIGN_SPEED_MPS)
            v_lt_a = (2.2 * e_lat_s).clamp(-0.80, 0.80)
            vx_a = (v_ax_a * fwd_x + v_lt_a * left_x).clamp(-1.2, 1.5)
            vy_a = (v_ax_a * fwd_y + v_lt_a * left_y).clamp(-0.80, 0.80)
            yr_a = (2.2 * yaw_err_s).clamp(-0.60, 0.60)
            vz_a = (2.2 * e_z_s).clamp(-1.0, 1.0)

            v_h_nom = torch.where(is_slanted_s, STRIKE_DIVE_NORMAL_SPEED_MPS * n_xy_s.clamp_min(0.35), STRIKE_DIVE_NORMAL_SPEED_MPS)
            v_h_d = torch.where(
                is_slanted_s,
                (v_h_nom + 1.5 * (e_z_s + 0.04).clamp_max(0.0)).clamp(0.35, 3.0),
                v_h_nom,
            )
            v_lt_d = (3.0 * e_lat_s - 0.35 * v_lat_cur_s).clamp(-0.80, 0.80)
            vx_d = (v_h_d * fwd_x + v_lt_d * left_x).clamp(0.0, 3.0)
            vy_d = (v_h_d * fwd_y + v_lt_d * left_y).clamp(-0.80, 0.80)
            h_norm = torch.hypot(vx_d, vy_d).clamp_min(1e-6)
            h_scale = torch.where(h_norm > 3.0, 3.0 / h_norm, 1.0)
            vx_d = vx_d * h_scale
            vy_d = vy_d * h_scale
            yr_d = (2.4 * yaw_err_s).clamp(-0.60, 0.60)
            v_close_s = (vel_bh[:, 0] * fwd_x + vel_bh[:, 1] * fwd_y).clamp_min(0.0)
            vz_d = (-v_close_s * k_slope_s + 6.5 * e_z_s).clamp(-4.2, 1.5)

            pnp_frozen = (~pnp_vis) | self._strike_needs_reacquire | (~self._strike_permission)
            vx_st = torch.where(pnp_frozen | pose_stop | protection_intervened, 0.0, torch.where(self._strike_diving, vx_d, vx_a))
            vy_st = torch.where(pnp_frozen | pose_stop | protection_intervened, 0.0, torch.where(self._strike_diving, vy_d, vy_a))
            yr_st = torch.where(pnp_frozen | pose_stop, 0.0, torch.where(self._strike_diving, yr_d, yr_a))
            use_vz_st = in_strike_pre & is_slanted_s & (~pnp_frozen) & (~pose_stop) & (~protection_intervened)
            vz_st = torch.where(self._strike_diving, vz_d, vz_a)

            v_fwd = torch.where(in_strike_pre, vx_st, v_fwd)
            v_lat = torch.where(in_strike_pre, vy_st, v_lat)
            yaw_rate = torch.where(in_strike_pre, yr_st, yaw_rate)
            self._use_vz = use_vz_st
            self._target_vz = torch.where(use_vz_st, vz_st, 0.0)
            self._target_height_m = torch.where(
                in_strike_pre & (~use_vz_st), pos_pre[:, 2], self._target_height_m
            )
        else:
            is_dive = in_strike_pre & (pn_u_pre[:, 2] > 0.20) & (~pose_stop)
            if is_dive.any():
                n_xy_pre = torch.hypot(pn_u_pre[:, 0], pn_u_pre[:, 1]).clamp_min(1e-4)
                ux_pre = pn_u_pre[:, 0] / n_xy_pre
                uy_pre = pn_u_pre[:, 1] / n_xy_pre
                k_slope = pn_u_pre[:, 2] / n_xy_pre
                d_xy_pre = (pos_pre[:, 0] - self._plate_center_local[:, 0]) * ux_pre + (
                    pos_pre[:, 1] - self._plate_center_local[:, 1]
                ) * uy_pre
                z_line = self._plate_center_local[:, 2] + k_slope * d_xy_pre.clamp_min(0.0)
                v_close_xy = (-(vel_pre[:, 0] * ux_pre + vel_pre[:, 1] * uy_pre)).clamp_min(0.0)
                vz_cmd = (-v_close_xy * k_slope + 6.5 * (z_line - pos_pre[:, 2])).clamp(-4.2, 1.5)
                self._use_vz = is_dive
                self._target_vz = torch.where(is_dive, vz_cmd, 0.0)
            else:
                self._use_vz.fill_(False)
                self._target_vz.zero_()

        # Downward visual-marker precision landing servo during LAND (exact mirror of DownwardLandingServo
        # including marker-loss freshness freeze, re-acquisition streak, physical touchdown & final pose_stop).
        in_land_pre = self._phase == PHASE_LAND
        if in_land_pre.any():
            dx_w = self._takeoff_local[:, 0] - pos_pre[:, 0]
            dy_w = self._takeoff_local[:, 1] - pos_pre[:, 1]
            dz_above = pos_pre[:, 2] - self._takeoff_local[:, 2]
            horiz_m = torch.hypot(dx_w, dy_w)
            cy_p, sy_p = torch.cos(yaw_pre), torch.sin(yaw_pre)
            dx_b = cy_p * dx_w + sy_p * dy_w
            dy_b = -sy_p * dx_w + cy_p * dy_w
            vx_b = cy_p * vel_pre[:, 0] + sy_p * vel_pre[:, 1]
            vy_b = -sy_p * vel_pre[:, 0] + cy_p * vel_pre[:, 1]
            spd_xy_pre = torch.hypot(vel_pre[:, 0], vel_pre[:, 1])
            spd_3d_pre = torch.linalg.vector_norm(vel_pre, dim=-1)
            dyaw = torch.atan2(
                torch.sin(self._takeoff_yaw - yaw_pre),
                torch.cos(self._takeoff_yaw - yaw_pre),
            )
            fov_r = (dz_above.clamp_min(0.05) * math.tan(DOWNWARD_CAMERA_HALF_FOV_RAD)).clamp_min(0.18)
            vis = (
                (~pose_stop)
                & (dz_above >= -0.08)
                & (dz_above <= DOWNWARD_CAMERA_MAX_RANGE_M)
                & (horiz_m <= fov_r)
            )
            land_lost_now = in_land_pre & (~vis)
            land_vis_now = in_land_pre & vis
            self._land_lost_s = torch.where(
                land_lost_now,
                self._land_lost_s + self.control_dt,
                torch.where(land_vis_now, 0.0, self._land_lost_s),
            )
            self._land_valid_streak = torch.where(
                land_vis_now,
                self._land_valid_streak + 1,
                torch.where(land_lost_now, 0, self._land_valid_streak),
            )
            sustained_loss = land_lost_now & (self._land_lost_s >= LANDING_MARKER_MAX_LOST_S - 1e-6)
            self._land_needs_reacquire = torch.where(sustained_loss, True, self._land_needs_reacquire)

            aligned = (
                vis
                & (horiz_m <= LANDING_ALIGN_XY_M)
                & (dyaw.abs() <= LANDING_ALIGN_YAW_RAD)
                & (spd_xy_pre <= LANDING_ALIGN_SPEED_MPS)
            )
            can_descend = (~self._land_needs_reacquire) | (
                self._land_valid_streak >= LANDING_MARKER_REACQUIRE_HITS
            )
            disturbed = (horiz_m > 0.11) | (dyaw.abs() > math.radians(10.0))
            self._land_descending = torch.where(
                sustained_loss,
                False,
                torch.where(
                    land_vis_now & aligned & can_descend,
                    True,
                    torch.where(land_vis_now & disturbed & (dz_above > 0.12), False, self._land_descending),
                ),
            )
            self._land_needs_reacquire = torch.where(
                land_vis_now & aligned & can_descend, False, self._land_needs_reacquire
            )

            overhead_z = self._takeoff_local[:, 2] + LANDING_OVERHEAD_OFFSET_M
            floor_target_z = torch.where(
                self._require_dock_contact,
                self._takeoff_local[:, 2] + LANDING_TOUCHDOWN_TARGET_OFFSET_M,
                self._takeoff_local[:, 2],
            )
            desc_z = torch.maximum(
                floor_target_z,
                self._land_target_z - LANDING_DESCENT_SPEED_MPS * self.control_dt,
            )
            # Hold altitude above adjacent Big Rune overhang / inside marker FOV until centered in
            # the obstacle-free dock chimney (r <= 0.22 m), mirroring DownwardLandingServo.
            fov_margin = ((horiz_m / math.tan(DOWNWARD_CAMERA_HALF_FOV_RAD)) * 1.35).clamp(
                LANDING_OVERHEAD_OFFSET_M, 1.90
            )
            hold_z_wide = torch.maximum(self._land_target_z, self._takeoff_local[:, 2] + fov_margin)
            hold_z = torch.where(horiz_m > 0.22, hold_z_wide, overhead_z)
            # Freeze _land_target_z whenever marker is lost or pose_stop is active!
            next_land_z = torch.where(
                self._land_descending,
                desc_z,
                torch.where(self._land_needs_reacquire, self._land_target_z, hold_z),
            )
            self._land_target_z = torch.where(land_vis_now, next_land_z, self._land_target_z)

            pose_aligned_pre = (
                vis
                & (horiz_m <= LANDING_SEATED_XY_M)
                & (dz_above.abs() <= LANDING_SEATED_Z_TOL_M)
                & (dyaw.abs() <= LANDING_SEATED_YAW_RAD)
                & (spd_3d_pre <= LANDING_SEATED_SPEED_MPS)
            )
            grounded_pre = (~self._require_dock_contact) | (
                self._last_contact_peak >= LANDING_SEATED_MIN_CONTACT_N
            )
            seated_pre = pose_aligned_pre & grounded_pre
            vx_s = torch.where((~vis) | seated_pre, 0.0, (2.2 * dx_b - 0.55 * vx_b).clamp(-0.55, 0.55))
            vy_s = torch.where((~vis) | seated_pre, 0.0, (2.2 * dy_b - 0.55 * vy_b).clamp(-0.55, 0.55))
            yaw_s = torch.where((~vis) | seated_pre, 0.0, (2.4 * dyaw).clamp(-1.2, 1.2))
            self._land_target_z = torch.where(
                land_vis_now & seated_pre, floor_target_z, self._land_target_z
            )
            # Final safety arbitration: pose_stop strictly zeroes all LAND commands & freezes height.
            vx_s = torch.where(pose_stop | protection_intervened, 0.0, vx_s)
            vy_s = torch.where(pose_stop | protection_intervened, 0.0, vy_s)
            yaw_s = torch.where(pose_stop, 0.0, yaw_s)
            v_fwd = torch.where(in_land_pre, vx_s, v_fwd)
            v_lat = torch.where(in_land_pre, vy_s, v_lat)
            yaw_rate = torch.where(in_land_pre, yaw_s, yaw_rate)
            self._target_height_m = torch.where(
                in_land_pre,
                torch.where(pose_stop, pos_pre[:, 2], self._land_target_z),
                self._target_height_m,
            )

        # Update heading reference.
        angle = yaw_rate * self.control_dt
        ca, sa = torch.cos(angle), torch.sin(angle)
        hx = ca * self._heading_w[:, 0] - sa * self._heading_w[:, 1]
        hy = sa * self._heading_w[:, 0] + ca * self._heading_w[:, 1]
        self._heading_w[:, 0] = hx
        self._heading_w[:, 1] = hy

        horiz_speed = torch.hypot(v_fwd, v_lat)
        v_scale = (horiz_speed / self._max_speed_mps).clamp_min(1.0)
        target_b = torch.stack((v_fwd / v_scale, v_lat / v_scale), dim=-1)

        contact_peak = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        for _ in range(CONTROL_STEPS):
            cmd = self._motor_commands_batch(target_b)
            self.propulsion.queue_wrench(self.drone, cmd)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.physics_dt)
            forces = self.contact.data.net_normal_forces_w.torch[:, 0, :]
            c_mag = torch.linalg.vector_norm(forces, dim=-1)
            contact_peak = torch.maximum(contact_peak, torch.where(torch.isfinite(c_mag), c_mag, 1e6))

        self._capture_depth()
        self._ep_time_s += self.control_dt
        self._ep_len += 1
        self._prev_actions = self._last_actions.clone()
        self._last_actions = encoded

        pose = self.drone.data.root_link_pose_w.torch
        vel = self.drone.data.root_com_vel_w.torch
        pos_local = pose[:, :3] - self.env_origins
        quat = pose[:, 3:] / torch.linalg.vector_norm(pose[:, 3:], dim=-1, keepdim=True).clamp_min(1e-9)
        rot = self._matrix_from_quat(quat)
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        speed_3d = torch.linalg.vector_norm(vel[:, :3], dim=-1)
        tilt_deg = torch.rad2deg(torch.acos(rot[:, 2, 2].clamp(-1.0, 1.0)))
        pose_lost = (~torch.isfinite(pose).all(dim=-1)) | (~torch.isfinite(vel).all(dim=-1))

        # Vectorized BController state transitions!
        just_recognized = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        just_strike_valid = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        just_strike_invalid = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        just_recovered = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        just_return_reached = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        just_landed = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)

        phase_elapsed = self._ep_time_s - self._phase_started_s
        phase_limit = self._timeouts[self._phase]
        timed_out = phase_elapsed > phase_limit

        # 0) OUTBOUND -> OBSERVE
        obs_dist = torch.linalg.vector_norm(pos_local - self._obs_wp_local, dim=-1)
        to_observe = (self._phase == PHASE_OUTBOUND) & (~timed_out) & (obs_dist <= ARRIVAL_RADIUS_M) & (speed_3d <= ARRIVAL_SPEED_MPS)
        self._phase = torch.where(to_observe, PHASE_OBSERVE, self._phase)
        self._phase_started_s = torch.where(to_observe, self._ep_time_s, self._phase_started_s)
        self._confirm_hits = torch.where(to_observe, 0, self._confirm_hits)

        # 1) OBSERVE -> STRIKE (IdealObserver matches every step)
        in_obs = (self._phase == PHASE_OBSERVE) & (~timed_out) & (~to_observe)
        self._confirm_hits = torch.where(in_obs, self._confirm_hits + 1, self._confirm_hits)
        just_recognized = in_obs & (self._confirm_hits >= self._confirm_hits_req)
        self._phase = torch.where(just_recognized, PHASE_STRIKE, self._phase)
        self._phase_started_s = torch.where(just_recognized, self._ep_time_s, self._phase_started_s)
        self._strike_permission = torch.where(just_recognized, True, self._strike_permission)
        self._strike_diving = torch.where(just_recognized, False, self._strike_diving)
        self._strike_lost_s = torch.where(just_recognized, 0.0, self._strike_lost_s)
        self._strike_valid_streak = torch.where(just_recognized, 0, self._strike_valid_streak)
        self._strike_needs_reacquire = torch.where(just_recognized, False, self._strike_needs_reacquire)

        # 2) STRIKE -> RECOVER (model-surface contact detection matching IsaacBackend)
        in_strike = (self._phase == PHASE_STRIKE) & (~timed_out) & (~just_recognized)
        self._strike_permission = torch.where(in_strike, ~pose_lost, self._strike_permission)
        # Choose pre-impact velocity when PhysX already slowed post-impact velocity.
        cur_spd = speed_3d
        prev_spd = torch.linalg.vector_norm(self._prev_vel_world, dim=-1)
        use_prev = (cur_spd < self._v_min_mps) & (prev_spd > cur_spd)
        eff_vel = torch.where(use_prev.unsqueeze(-1), self._prev_vel_world, vel[:, :3])
        eff_spd = torch.linalg.vector_norm(eff_vel, dim=-1)
        delta_p = pos_local - self._plate_center_local
        p_dist = (delta_p * self._plate_normal).sum(dim=-1)
        # Tangent = normalize(cross(Z, normal)), bitangent = cross(normal, tangent).
        z_axis = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32).expand_as(self._plate_normal)
        tang = torch.linalg.cross(z_axis, self._plate_normal, dim=-1)
        tang = tang / torch.linalg.vector_norm(tang, dim=-1, keepdim=True).clamp_min(1e-6)
        bitang = torch.linalg.cross(self._plate_normal, tang, dim=-1)
        lat_p = (delta_p * tang).sum(dim=-1).abs()
        vert_p = (delta_p * bitang).sum(dim=-1).abs()
        v_norm_imp = -(eff_vel * self._plate_normal).sum(dim=-1)
        inc_deg = torch.rad2deg(torch.acos((v_norm_imp / eff_spd.clamp_min(1e-6)).clamp(-1.0, 1.0)))

        phys_hit = (
            in_strike
            & (~self._strike_reported)
            & (contact_peak >= MODEL_STRIKE_MIN_CONTACT_N)
            & (p_dist.abs() <= MODEL_STRIKE_MAX_PLANE_DIST_M)
            & (lat_p <= self._rect_half_w)
            & (vert_p <= self._rect_half_h)
            & (v_norm_imp > self._v_min_mps)
            & (inc_deg <= self._inc_max_deg)
        )
        just_strike_valid = phys_hit
        # Physical impact during STRIKE that fails valid strike criteria (too slow, wrong angle, or off-rect)
        # immediately ends the attempt (matching retry=0 in BController) so PPO cannot wall-hug for 10s.
        just_strike_invalid = (
            in_strike
            & (~self._strike_reported)
            & (contact_peak >= MODEL_STRIKE_MIN_CONTACT_N)
            & (~phys_hit)
        )
        self._strike_reported = self._strike_reported | just_strike_valid | just_strike_invalid
        self._phase = torch.where(just_strike_valid, PHASE_RECOVER, self._phase)
        self._phase_started_s = torch.where(just_strike_valid, self._ep_time_s, self._phase_started_s)
        self._strike_permission = torch.where(just_strike_valid, False, self._strike_permission)

        # 3) RECOVER -> RETURN
        in_rec = (self._phase == PHASE_RECOVER) & (~timed_out) & (~just_strike_valid)
        just_recovered = (
            in_rec
            & ((self._ep_time_s - self._phase_started_s) >= RECOVERY_HOLD_S)
            & (speed_3d <= RECOVERY_SPEED_MPS)
            & (tilt_deg <= RECOVERY_MAX_TILT_DEG)
        )
        self._phase = torch.where(just_recovered, PHASE_RETURN, self._phase)
        self._phase_started_s = torch.where(just_recovered, self._ep_time_s, self._phase_started_s)
        self._return_hold_s = torch.where(just_recovered, 0.0, self._return_hold_s)

        # 4) RETURN -> LAND (overhead arrival inside downward visual marker FOV)
        in_ret = (self._phase == PHASE_RETURN) & (~timed_out) & (~just_recovered)
        ret_horiz = torch.hypot(
            pos_local[:, 0] - self._takeoff_local[:, 0],
            pos_local[:, 1] - self._takeoff_local[:, 1],
        )
        ret_dz = pos_local[:, 2] - self._takeoff_local[:, 2]
        ret_fov_r = (ret_dz.clamp_min(0.05) * math.tan(DOWNWARD_CAMERA_HALF_FOV_RAD)).clamp_min(0.18)
        ret_marker_vis = (ret_dz >= 0.10) & (ret_dz <= DOWNWARD_CAMERA_MAX_RANGE_M) & (ret_horiz <= ret_fov_r)
        ret_cap_r = torch.where(
            self._is_c_return_ep & ret_marker_vis,
            torch.full_like(ret_horiz, TASK_C_RETURN_CAPTURE_RADIUS_M),
            torch.full_like(ret_horiz, RETURN_OVERHEAD_RADIUS_M),
        )
        holding_ret = (
            in_ret
            & (ret_horiz <= ret_cap_r)
            & (speed_3d <= RETURN_OVERHEAD_SPEED_MPS)
            & ((~self._is_c_return_ep) | ret_marker_vis)
        )
        self._return_hold_s = torch.where(holding_ret, self._return_hold_s + self.control_dt, 0.0)
        just_return_reached = holding_ret & (self._return_hold_s >= RETURN_OVERHEAD_HOLD_S)
        self._phase = torch.where(just_return_reached, PHASE_LAND, self._phase)
        self._phase_started_s = torch.where(just_return_reached, self._ep_time_s, self._phase_started_s)
        self._land_descending = torch.where(just_return_reached, False, self._land_descending)
        entry_land_z = torch.where(
            self._is_c_return_ep,
            torch.maximum(
                self._takeoff_local[:, 2] + LANDING_OVERHEAD_OFFSET_M,
                pos_local[:, 2].clamp_max(self._takeoff_local[:, 2] + 1.90),
            ),
            self._takeoff_local[:, 2] + LANDING_OVERHEAD_OFFSET_M,
        )
        self._land_target_z = torch.where(
            just_return_reached,
            entry_land_z,
            self._land_target_z,
        )
        self._land_seated_s = torch.where(just_return_reached, 0.0, self._land_seated_s)
        self._land_lost_s = torch.where(just_return_reached, 0.0, self._land_lost_s)
        self._land_valid_streak = torch.where(just_return_reached, 0, self._land_valid_streak)
        self._land_needs_reacquire = torch.where(just_return_reached, False, self._land_needs_reacquire)

        # 5) LAND -> COMPLETE: independent pose-aligned AND physically grounded (dock contact/support) checks!
        self._last_contact_peak = contact_peak.clone()
        in_land = (self._phase == PHASE_LAND) & (~timed_out) & (~just_return_reached)
        land_horiz = torch.hypot(
            pos_local[:, 0] - self._takeoff_local[:, 0],
            pos_local[:, 1] - self._takeoff_local[:, 1],
        )
        land_dz = (pos_local[:, 2] - self._takeoff_local[:, 2]).abs()
        land_dyaw = torch.atan2(
            torch.sin(self._takeoff_yaw - yaw),
            torch.cos(self._takeoff_yaw - yaw),
        ).abs()
        land_pose_aligned = (
            in_land
            & (land_horiz <= LANDING_SEATED_XY_M)
            & (land_dz <= LANDING_SEATED_Z_TOL_M)
            & (land_dyaw <= LANDING_SEATED_YAW_RAD)
            & (speed_3d <= LANDING_SEATED_SPEED_MPS)
        )
        land_grounded = (~self._require_dock_contact) | (
            contact_peak >= LANDING_SEATED_MIN_CONTACT_N
        )
        land_seated_now = land_pose_aligned & land_grounded
        self._land_seated_s = torch.where(land_seated_now, self._land_seated_s + self.control_dt, 0.0)
        just_landed = land_seated_now & (self._land_seated_s >= LAND_SEATED_HOLD_S)

        # Non-target crash detection during OUTBOUND/RETURN (outside dock takeoff & plate strike/recover).
        away_from_dock = torch.linalg.vector_norm(pos_local - self._takeoff_local, dim=-1) > 0.60
        away_from_plate = torch.linalg.vector_norm(pos_local - self._plate_center_local, dim=-1) > 0.80
        crashed = (
            ((self._phase == PHASE_OUTBOUND) | (self._phase == PHASE_RETURN))
            & away_from_dock
            & away_from_plate
            & (contact_peak >= 8.0)
        )
        oob = (
            (pos_local[:, 0].abs() > 14.1)
            | (pos_local[:, 1].abs() > 8.0)
            | (pos_local[:, 2] < -0.15)
            | (pos_local[:, 2] > 4.5)
        )
        crashed = crashed | oob

        # Update safe waypoints & target heights for next step.
        self._prev_waypoint_local = self._safe_waypoint_local.clone()
        self._safe_waypoint_local = self._compute_safe_waypoints(pos_local)
        self._target_height_m = torch.where(
            self._phase == PHASE_LAND,
            self._land_target_z,
            self._safe_waypoint_local[:, 2],
        )
        self._prev_vel_world = vel[:, :3].clone()

        min_sec_post = torch.where(self._sector_valid, self._sector_dist, 1e6).min(dim=1).values
        has_sec_post = self._sector_valid.any(dim=1)
        rewards_t, next_pot = compute_task_b_reward_batch(
            pos_local_m=pos_local,
            vel_world_mps=vel[:, :3],
            yaw_rad=yaw,
            safe_waypoint_local_m=self._safe_waypoint_local,
            prev_waypoint_local_m=self._prev_waypoint_local,
            prev_potential=self._prev_potential,
            phase=self._phase,
            plate_center_local_m=self._plate_center_local,
            plate_normal_world=self._plate_normal,
            just_recognized=just_recognized,
            just_strike_valid=just_strike_valid,
            just_strike_invalid=just_strike_invalid,
            just_recovered=just_recovered,
            just_return_reached=just_return_reached,
            just_landed=just_landed,
            crashed=crashed,
            pose_lost=pose_lost,
            min_sector_m=min_sec_post,
            has_sector_valid=has_sec_post,
            protection_intervened=protection_intervened,
            executed_actions=self._last_actions,
            prev_executed_actions=self._prev_actions,
            cfg=self.reward_cfg,
            timed_out=timed_out,
            impact_speed_mps=v_norm_imp,
        )
        self._prev_potential = next_pot
        self._ep_reward += rewards_t

        done = just_landed | just_strike_invalid | crashed | pose_lost | timed_out
        obs_np = self._pack_obs()
        rewards_np = rewards_t.detach().cpu().numpy().astype(np.float32)
        done_np = done.detach().cpu().numpy().astype(bool)

        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        if done_np.any():
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            ep_ret_np = self._ep_reward.detach().cpu().numpy()
            ep_len_np = self._ep_len.detach().cpu().numpy()
            ep_time_np = self._ep_time_s.detach().cpu().numpy()
            for idx in done_ids.tolist():
                infos[idx] = {
                    "terminal_observation": obs_np[idx].copy(),
                    "TimeLimit.truncated": bool(
                        timed_out[idx].item()
                        and not (
                            just_landed[idx]
                            or just_strike_invalid[idx]
                            or crashed[idx]
                            or pose_lost[idx]
                        )
                    ),
                    "completed": bool(just_landed[idx].item()),
                    "strike_valid": bool(self._strike_reported[idx].item() and not just_strike_invalid[idx].item()),
                    "strike_invalid": bool(just_strike_invalid[idx].item()),
                    "crashed": bool(crashed[idx].item()),
                    "timed_out": bool(timed_out[idx].item()),
                    "episode": {
                        "r": float(ep_ret_np[idx]),
                        "l": int(ep_len_np[idx]),
                        "t": round(float(ep_time_np[idx]), 3),
                    },
                }
            self._sample_episode_batch(done_ids)
            self.scene.write_data_to_sim()
            obs_np = self._pack_obs()

        return obs_np, rewards_np, done_np, infos

    def close(self) -> None:
        return None

    def env_is_wrapped(self, wrapper_class: type, indices: Any = None) -> list[bool]:
        return [False for _ in self._get_indices(indices)]

    def env_method(self, method_name: str, *method_args: Any, indices: Any = None, **method_kwargs: Any) -> list[Any]:
        fn = getattr(self, method_name)
        res = fn(*method_args, **method_kwargs)
        return [res for _ in self._get_indices(indices)]

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        val = getattr(self, attr_name)
        return [val for _ in self._get_indices(indices)]

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        setattr(self, attr_name, value)

    def seed(self, seed: int | None = None) -> list[int | None]:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        return [seed for _ in range(self.num_envs)]

    def get_images(self) -> Sequence[np.ndarray | None]:
        return [None for _ in range(self.num_envs)]
