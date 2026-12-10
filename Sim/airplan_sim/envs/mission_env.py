"""Mission environment skeleton: fixed task/schema, reset and one step."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from airplan_sim.config.schema import DetectorMode, MissionConfig, PlateSpec, Task
from airplan_sim.contracts.action import (
    MODE_LIMITS,
    ActionMode,
    encode_executed_action,
    map_action,
)
from airplan_sim.contracts.events import EventType
from airplan_sim.contracts.reports import ReportSource
from airplan_sim.contracts.observation import (
    OBSERVATION_SCHEMA_V1,
    OBSERVATION_SCHEMA_V2,
    ObservationV1Inputs,
    ObservationV2Inputs,
    pack_observation_v1,
    pack_observation_v2,
    resolve_ego_velocity_scale,
)
from airplan_sim.core.errors import ContractError
from airplan_sim.core.frames import world_to_bh, world_to_body, yaw_from_quat_xyzw
from airplan_sim.core.math import normalize
from airplan_sim.envs.backend import Backend, BackendFrame, SmokeBackend
from airplan_sim.envs.scenario import ScenarioGenerator, ScenarioLayout
from airplan_sim.mission.a_controller import AController, AControllerOutput
from airplan_sim.mission.c_controller import CController, CControllerOutput
from airplan_sim.mission.controller import BController, BControllerOutput
from airplan_sim.mission.dart_intercept_guidance import (
    DartInterceptCommand,
    DartInterceptGuidance,
)
from airplan_sim.mission.landing_servo import (
    LANDING_OVERHEAD_OFFSET_M,
    DownwardLandingServo,
    compute_slanted_dive_vz,
    compute_slanted_dive_vz_relative,
    observe_dock_landing_marker,
    wrap_angle_rad,
)
from airplan_sim.mission.phases import APhase, BPhase, CPhase
from airplan_sim.mission.strike_servo import (
    DownwardPBVSStrikeServo,
    StrikeServoCommand,
)
from airplan_sim.perception.dart_vision_ekf import (
    DartRelativeEstimate,
    DartVisionEKFConfig,
    DartVisionEKFObserver,
)
from airplan_sim.perception.dual_cam_pnp import (
    DualCamPnPConfig,
    DualCamPnPObserver,
    PlateRelativeEstimate,
)
from airplan_sim.perception.ideal import IdealObserver
from airplan_sim.perception.local_grid import LayeredLocalRollingGrid
from airplan_sim.perception.observer import NullObserver, TargetObserver
from airplan_sim.perception.vision_proxy import VisionProxyObserver
from airplan_sim.safety.clearance_envelope import apply_clearance_speed_envelope_scalar
from airplan_sim.safety.gate import SafetyGate, SafetyInput, SafetyReason
from airplan_sim.training.rewards import AReward, BReward, CReward

FORBIDDEN_RESET_OPTIONS = {"task", "schema", "schema_id", "observation_size"}


class MissionEnv:
    """Fixed-task environment scaffold.

    It computes the first observation, maps actions and steps a backend. Reward,
    termination and the mission controller land in later steps.
    """

    def __init__(
        self,
        config: MissionConfig,
        backend: Backend | None = None,
        observer: TargetObserver | None = None,
        *,
        mission_loop: bool = False,
        controller: AController | BController | CController | None = None,
        safety_gate: SafetyGate | None = None,
        reward: AReward | BReward | CReward | None = None,
        default_team: str | None = None,
        default_stage: str | None = None,
        dart_speed_mps: float | None = None,
        dart_elevation_deg: float | None = None,
        interactive_replay: bool = False,
        enable_clearance_envelope: bool = True,
        obs_schema: str | None = None,
        pnp_config: DualCamPnPConfig | None = None,
        dart_ekf_config: DartVisionEKFConfig | None = None,
        strike_control_mode: str | None = None,
        vio_drift_world_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        vio_yaw_drift_rad: float = 0.0,
    ) -> None:
        self.config = config
        self.task = config.task
        default_schema = OBSERVATION_SCHEMA_V1 if config.task is Task.A else OBSERVATION_SCHEMA_V2
        self._obs_schema = default_schema if obs_schema is None else str(obs_schema)
        if config.task is Task.A and not self._obs_schema.startswith("observation_v1"):
            raise ContractError(f"Task A requires an observation_v1* schema, got {self._obs_schema!r}")
        if config.task is not Task.A and not self._obs_schema.startswith("observation_v2"):
            raise ContractError(f"Task {config.task.value} requires an observation_v2* schema, got {self._obs_schema!r}")
        self._ego_velocity_scale = resolve_ego_velocity_scale(self._obs_schema)
        self._mission_loop = bool(mission_loop)
        self._interactive_replay = bool(interactive_replay)
        self._enable_clearance_envelope = bool(enable_clearance_envelope)
        self._pnp_config = pnp_config
        self._dart_ekf_config = dart_ekf_config
        self._strike_control_mode = (
            str(strike_control_mode)
            if strike_control_mode is not None
            else (
                config.strike.control_mode
                if config.strike is not None
                else "rl"
            )
        )
        self._vio_drift_world_m = tuple(float(v) for v in vio_drift_world_m)
        self._vio_yaw_drift_rad = float(vio_yaw_drift_rad)
        self._default_team = default_team
        self._default_stage = default_stage
        self._dart_speed_mps = dart_speed_mps
        self._dart_elevation_deg = dart_elevation_deg
        self._ep_events: set[EventType] = set()
        self._ep_protection_intervened = False
        self._backend = backend if backend is not None else SmokeBackend()
        if self._mission_loop:
            if config.task is Task.A:
                if config.waypoint is None:
                    raise ContractError("task A mission loop requires waypoint config")
                self._observer = observer if observer is not None else NullObserver()
                self._controller = (
                    controller
                    if controller is not None
                    else AController(config, continuous_retarget=self._interactive_replay)
                )
                self._reward = reward if reward is not None else AReward()
            elif config.task is Task.B:
                if config.strike is None:
                    raise ContractError("task B mission loop requires strike config")
                if observer is not None:
                    self._observer = observer
                elif config.detector_mode is DetectorMode.SIM_VISION:
                    self._observer = DualCamPnPObserver(self._pnp_config)
                else:
                    self._observer = IdealObserver()
                self._controller = (
                    controller
                    if controller is not None
                    else BController(config, wait_for_start=self._interactive_replay)
                )
                self._reward = reward if reward is not None else BReward()
            elif config.task is Task.C:
                if (
                    config.launch is None
                    or config.intercept is None
                    or config.deflection is None
                    or config.detection is None
                ):
                    raise ContractError("task C mission loop requires launch/intercept/deflection")
                self._observer = (
                    observer
                    if observer is not None
                    else DartVisionEKFObserver(config, self._dart_ekf_config)
                )
                self._controller = (
                    controller
                    if controller is not None
                    else CController(config, hold_search_until_launch=self._interactive_replay)
                )
                self._reward = reward if reward is not None else CReward()
            else:
                raise ContractError(f"unsupported task {config.task!r}")
            self._safety = safety_gate if safety_gate is not None else SafetyGate()
        else:
            self._observer = observer if observer is not None else NullObserver()
            self._controller = None
            self._safety = None
            self._reward = None
        self._controller_output: AControllerOutput | BControllerOutput | CControllerOutput | None = None
        self._last_reward_terms: dict[str, float] = {}
        self._last_termination: str | None = None
        self._last_protection: str | None = None
        self._landing_servo = DownwardLandingServo()
        self._strike_servo = DownwardPBVSStrikeServo()
        self._dart_guidance = DartInterceptGuidance()
        self._last_dart_cmd: DartInterceptCommand | None = None
        self._reported_state = None
        self._generator = ScenarioGenerator(config)
        self._layout: ScenarioLayout | None = None
        self._frame: BackendFrame | None = None
        self._observer_output = None
        self._seed: int | None = None
        self._episode_count = 0
        self._stage: str | None = default_stage
        self._last_actions = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self._done = False
        self.observation_size = 100 if config.task is Task.A else 128
        self.action_size = 3

    def set_curriculum_stage(
        self,
        stage: str | None,
        *,
        dart_speed_mps: float | None = None,
        dart_elevation_deg: float | None = None,
    ) -> None:
        """Update active curriculum stage (and optional Task C dart speed/elevation) for next reset."""
        self._default_stage = stage
        self._dart_speed_mps = dart_speed_mps
        if dart_elevation_deg is not None:
            self._dart_elevation_deg = dart_elevation_deg

    def retarget_waypoint(self, waypoint: tuple[float, float, float]) -> tuple[np.ndarray, dict]:
        """Update the Task A waypoint online without resetting the simulation."""
        if not self._mission_loop or self.task is not Task.A:
            raise ContractError("retarget_waypoint requires a Task A mission loop.")
        if self._layout is None or self._frame is None or self._controller is None:
            raise RuntimeError("reset() must be called before retarget_waypoint().")
        target = tuple(float(v) for v in waypoint)
        output = self._controller.set_waypoint(target)
        self._controller_output = output
        self._layout = replace(self._layout, observation_waypoint_world=target)
        self._done = False
        if hasattr(self._backend, "set_target_height"):
            self._backend.set_target_height(output.safe_waypoint_world[2])
        if self._reward is not None:
            self._reward.reset(self._frame.state, output.safe_waypoint_world)
        return self._build_observation(), self._info()

    def start_mission(self) -> dict:
        """Trigger Task B start from READY in interactive replay mode."""
        if not self._mission_loop or self.task is not Task.B or self._controller is None:
            raise ContractError("start_mission requires a Task B mission loop.")
        if self._frame is None:
            raise RuntimeError("reset() must be called before start_mission().")
        self._controller_output = self._controller.start_mission(self._frame.state.use_time_s)
        if hasattr(self._backend, "set_target_height"):
            self._backend.set_target_height(self._controller_output.safe_waypoint_world[2])
        return self._info()

    def trigger_dart_launch(
        self,
        speed_mps: float | None = None,
        *,
        elevation_deg: float | None = None,
    ) -> bool:
        """Trigger manual dart launch on Task C backends that support it."""
        if self.task is not Task.C:
            raise ContractError("trigger_dart_launch requires Task C.")
        trigger = getattr(self._backend, "trigger_launch", None)
        if not callable(trigger):
            return False
        if elevation_deg is not None:
            try:
                return bool(trigger(speed_mps, elevation_deg=elevation_deg))
            except TypeError:
                return bool(trigger(speed_mps))
        return bool(trigger(speed_mps))

    @property
    def last_state(self):
        if self._frame is None:
            raise RuntimeError("reset() must be called before reading the state")
        return self._frame.state

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        options = dict(options or {})
        forbidden = FORBIDDEN_RESET_OPTIONS.intersection(options)
        if forbidden:
            raise ContractError(
                "task and observation schema are fixed at construction; "
                f"cannot change {sorted(forbidden)} in reset"
            )
        if seed is None:
            lo, hi = self.config.seed_range
            span = max(hi - lo + 1, 1)
            seed = lo + (self._episode_count % span)
        if not isinstance(seed, int) or seed < 0:
            raise ContractError(f"seed must be a nonnegative int, got {seed!r}")
        team = options.get("team", self._default_team)
        stage = options.get("stage", self._default_stage)
        self._seed = seed
        self._stage = stage
        self._episode_count += 1
        self._ep_events.clear()
        self._ep_protection_intervened = False
        self._layout = self._generator.generate(
            seed,
            team=team,
            stage=stage,
            dart_speed_mps=self._dart_speed_mps,
            dart_elevation_deg=self._dart_elevation_deg,
        )
        self._frame = self._backend.reset(self._layout)
        if hasattr(self._observer, "reset"):
            self._observer.reset(seed=seed)
        self._reported_state = self._apply_vio_drift(self._frame.state)
        self._observer_output = self._observe_frame(self._frame, self._reported_state)
        self._last_actions = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self._done = False
        if self._mission_loop:
            if self.task is Task.A:
                self._controller_output = self._controller.reset(
                    self._reported_state.use_time_s,
                    takeoff_position=self._layout.drone_start_position_world,
                    waypoint=self._layout.observation_waypoint_world,
                )
            elif self.task is Task.B:
                plate = self._layout.target_plate()
                target_spec = (
                    PlateSpec(plate.plate_id, plate.team, plate.size_class)
                    if plate is not None
                    else None
                )
                self._require_dock_contact = stage not in ("strike_align", "midfield_strike")
                self._controller_output = self._controller.reset(
                    self._reported_state.use_time_s,
                    takeoff_position=self._layout.drone_start_position_world,
                    takeoff_yaw=self._layout.drone_start_yaw_rad,
                    require_dock_contact=self._require_dock_contact,
                    target=target_spec,
                    plate_center=plate.center_world if plate is not None else None,
                    plate_normal=plate.normal_world if plate is not None else None,
                )
                self._landing_servo.reset()
                self._strike_servo.reset()
                if hasattr(self._backend, "set_target_vertical_velocity"):
                    self._backend.set_target_vertical_velocity(None)
                if hasattr(self._backend, "set_horizontal_accel_limit"):
                    self._backend.set_horizontal_accel_limit(None)
            else:
                plate = self._layout.target_plate()
                self._require_dock_contact = True
                self._controller_output = self._controller.reset(
                    self._reported_state.use_time_s,
                    takeoff_position=self._layout.drone_start_position_world,
                    takeoff_yaw=self._layout.drone_start_yaw_rad,
                    require_dock_contact=self._require_dock_contact,
                    plate_center=plate.center_world if plate is not None else None,
                    plate_normal=plate.normal_world if plate is not None else None,
                    launch_position=self._layout.dart_launch_world,
                )
                self._landing_servo.reset()
                self._dart_guidance.reset()
                self._last_dart_cmd = None
                if hasattr(self._backend, "set_target_vertical_velocity"):
                    self._backend.set_target_vertical_velocity(None)
                if hasattr(self._backend, "set_horizontal_accel_limit"):
                    self._backend.set_horizontal_accel_limit(None)
            if hasattr(self._backend, "set_target_height"):
                self._backend.set_target_height(self._controller_output.safe_waypoint_world[2])
            self._reward.reset(
                self._frame.state, self._controller_output.safe_waypoint_world
            )
            self._last_reward_terms = {}
            self._last_termination = None
            self._last_protection = None
        return self._build_observation(), self._info()

    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self._done:
            raise RuntimeError("episode is done; call reset() before step()")
        if self._layout is None or self._frame is None:
            raise RuntimeError("reset() must be called before step()")
        if self._mission_loop:
            return self._step_mission(action)
        command = map_action(action, ActionMode.NAV_TRAIN)
        self._frame = self._backend.step(
            float(command[0]), float(command[1]), float(command[2])
        )
        self._observer_output = self._observer.observe(
            self._frame.state,
            self._layout,
            self._frame.state.use_time_s,
            self._frame.state.frame_id,
            frame=self._frame,
        )
        executed = encode_executed_action(
            float(command[0]),
            float(command[1]),
            float(command[2]),
            ActionMode.NAV_TRAIN,
        )
        self._last_actions = (self._last_actions[1], executed)
        observation = self._build_observation()
        return observation, 0.0, False, False, self._info()

    def _step_mission(self, action) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self._layout is not None
        assert self._frame is not None
        assert self._observer_output is not None
        assert self._controller is not None
        assert self._controller_output is not None
        assert self._safety is not None
        assert self._reward is not None
        raw = np.asarray(action, dtype=float).reshape(-1)
        if raw.size != 3 or not np.all(np.isfinite(raw)):
            raise ContractError("mission action must be three finite numbers")
        previous_mode = self._controller_output.mode
        raw_cmd = (float(raw[0]), float(raw[1]), float(raw[2]))
        if (
            self.task is Task.A
            and self._enable_clearance_envelope
            and self._frame.depth_valid
            and previous_mode in MODE_LIMITS
        ):
            try:
                pre_yaw = yaw_from_quat_xyzw(self._frame.state.orientation_world_xyzw)
                vel_bh = world_to_bh(self._frame.state.velocity_world_mps, pre_yaw)
                limits = MODE_LIMITS[previous_mode]
                raw_cmd = apply_clearance_speed_envelope_scalar(
                    raw_cmd,
                    vel_bh_xy_mps=(float(vel_bh[0]), float(vel_bh[1])),
                    sector_distance_m=self._frame.sector_distance_m,
                    sector_valid=self._frame.sector_valid,
                    depth_valid=self._frame.depth_valid,
                    front_tof_distance_m=self._frame.front_tof_distance_m,
                    front_tof_valid=self._frame.front_tof_valid,
                    v_fwd_max_mps=limits.v_fwd_max_mps,
                    v_lat_max_mps=limits.v_lat_max_mps,
                )
            except ContractError:
                pass
        # Task B candidate command generation BEFORE final SafetyGate arbitration:
        # - DownwardPBVSStrikeServo produces pure relative-frame candidate (vx, vy, yaw, vz) during
        #   STRIKE when control_mode == "pbvs_downward" (Plan A Sim2Real architecture).
        # - DownwardLandingServo produces candidate (vx, vy, yaw_rate, land_z) during LAND.
        # SafetyGate's final verdict (POSE_LOST, STRIKE_WINDOW_CLOSED, translation stops) strictly
        # overrides ALL candidate commands before they reach the backend.
        cur_phase = self._controller_output.phase.value
        cur_reported_state = (
            self._reported_state if self._reported_state is not None else self._frame.state
        )
        dive_vz: float | None = None
        strike_candidate: StrikeServoCommand | None = None
        dart_candidate: DartInterceptCommand | None = None
        search_station_exec: np.ndarray | None = None
        land_candidate_exec: np.ndarray | None = None
        land_candidate_z: float | None = None
        if self.task is Task.B:
            if cur_phase == "STRIKE":
                try:
                    cur_yaw = yaw_from_quat_xyzw(cur_reported_state.orientation_world_xyzw)
                except ContractError:
                    cur_yaw = float(self._layout.drone_start_yaw_rad)
                vel_bh = world_to_bh(cur_reported_state.velocity_world_mps, cur_yaw)
                est = self._resolve_strike_estimate(cur_reported_state, cur_yaw)
                if self._strike_control_mode == "pbvs_downward":
                    strike_candidate = self._strike_servo.step(est, vel_bh, dt_s=0.05)
                    dive_vz = strike_candidate.dive_vz_mps
                else:
                    if est is not None and est.valid:
                        dive_vz = compute_slanted_dive_vz_relative(
                            est.pos_bh_m, vel_bh, est.normal_bh
                        )
                    else:
                        plate = self._layout.target_plate()
                        dive_vz = (
                            compute_slanted_dive_vz(
                                cur_reported_state.position_world_m,
                                cur_reported_state.velocity_world_mps,
                                plate.center_world,
                                plate.normal_world,
                            )
                            if plate is not None
                            else None
                        )
            elif cur_phase == "LAND":
                try:
                    cur_yaw = yaw_from_quat_xyzw(self._frame.state.orientation_world_xyzw)
                except ContractError:
                    cur_yaw = float(self._layout.drone_start_yaw_rad)
                marker = observe_dock_landing_marker(
                    self._frame.state.position_world_m,
                    cur_yaw,
                    self._layout.drone_start_position_world,
                    self._layout.drone_start_yaw_rad,
                )
                vx_s, vy_s, yaw_s, land_z, _ = self._landing_servo.step(
                    marker,
                    self._frame.state.velocity_world_mps,
                    cur_yaw,
                    float(self._layout.drone_start_position_world[2]),
                    dt_s=0.05,
                    require_dock_contact=getattr(self, "_require_dock_contact", True),
                    contact_peak_n=self._frame.contact_peak_n,
                )
                land_candidate_exec = np.array([vx_s, vy_s, yaw_s], dtype=float)
                land_candidate_z = float(land_z)
        elif self.task is Task.C:
            if cur_phase in ("TRACK", "INTERCEPT", "STRIKE"):
                try:
                    cur_yaw = yaw_from_quat_xyzw(cur_reported_state.orientation_world_xyzw)
                except ContractError:
                    cur_yaw = float(self._layout.drone_start_yaw_rad)
                vel_bh = world_to_bh(cur_reported_state.velocity_world_mps, cur_yaw)
                dart_est = self._resolve_dart_estimate(cur_reported_state, cur_yaw)
                dart_candidate = self._dart_guidance.step(
                    dart_est,
                    vel_bh,
                    dt_s=0.05,
                    drone_z_world_m=float(cur_reported_state.position_world_m[2]),
                )
                self._last_dart_cmd = dart_candidate
                dive_vz = dart_candidate.vz_mps
            elif cur_phase == "LAND":
                try:
                    cur_yaw = yaw_from_quat_xyzw(self._frame.state.orientation_world_xyzw)
                except ContractError:
                    cur_yaw = float(self._layout.drone_start_yaw_rad)
                marker = observe_dock_landing_marker(
                    self._frame.state.position_world_m,
                    cur_yaw,
                    self._layout.drone_start_position_world,
                    self._layout.drone_start_yaw_rad,
                )
                vx_s, vy_s, yaw_s, land_z, _ = self._landing_servo.step(
                    marker,
                    self._frame.state.velocity_world_mps,
                    cur_yaw,
                    float(self._layout.drone_start_position_world[2]),
                    dt_s=0.05,
                    require_dock_contact=getattr(self, "_require_dock_contact", True),
                    contact_peak_n=self._frame.contact_peak_n,
                )
                land_candidate_exec = np.array([vx_s, vy_s, yaw_s], dtype=float)
                land_candidate_z = float(land_z)
            elif cur_phase in ("SEARCH", "DETECT"):
                # At the terminal dive funnel ambush station, turn nose crisply back toward the
                # enemy dart launcher (search_look_yaw_rad) and hold station tightly.
                swp = self._controller_output.safe_waypoint_world
                pos = cur_reported_state.position_world_m
                dx = float(swp[0]) - float(pos[0])
                dy = float(swp[1]) - float(pos[1])
                dist_xy = math.hypot(dx, dy)
                if dist_xy <= 0.85 and float(pos[2]) >= float(swp[2]) - 0.75:
                    try:
                        cur_yaw = yaw_from_quat_xyzw(cur_reported_state.orientation_world_xyzw)
                    except ContractError:
                        cur_yaw = float(self._layout.drone_start_yaw_rad)
                    rel_bh = world_to_bh((dx, dy, 0.0), cur_yaw)
                    vel_bh = world_to_bh(cur_reported_state.velocity_world_mps, cur_yaw)
                    yaw_err = wrap_angle_rad(self._controller.search_look_yaw_rad - cur_yaw)
                    limits = MODE_LIMITS[ActionMode.NAV_TRAIN]
                    vx_h = float(np.clip(1.6 * rel_bh[0] - 0.5 * vel_bh[0], -1.2, 1.8))
                    vy_h = float(np.clip(1.6 * rel_bh[1] - 0.5 * vel_bh[1], -limits.v_lat_max_mps, limits.v_lat_max_mps))
                    yaw_h = float(np.clip(2.6 * yaw_err, -limits.yaw_max_rad_s, limits.yaw_max_rad_s))
                    search_station_exec = np.array([vx_h, vy_h, yaw_h], dtype=float)

        safety_input = SafetyInput(
            raw_action=raw_cmd,
            mode=previous_mode,
            strike_permission=self._controller_output.strike_permission,
            pose_health=self._observer_output.pose_health,
            front_tof_distance_m=self._frame.front_tof_distance_m,
            front_tof_valid=self._frame.front_tof_valid,
            target_plate_in_front=self._target_plate_in_front(),
            sector_distance_m=self._frame.sector_distance_m,
            sector_valid=self._frame.sector_valid,
            sim_target_plate_exemption=self.task is Task.B,
            sim_landing_zone_exemption=(
                self.task is not Task.A and self._in_landing_zone()
            ),
            sim_dart_exemption=self._dart_near_for_intercept(),
        )
        safety_output = self._safety.apply(safety_input)
        self._last_protection = safety_output.reason.value
        executed = safety_output.executed_action

        # Apply Task B strike/landing servo candidates ONLY under final SafetyGate arbitration.
        freeze_height_cur_z = False
        if self.task is Task.B:
            cur_z = float(self._frame.state.position_world_m[2])
            if safety_output.reason is SafetyReason.POSE_LOST or not safety_input.pose_health.valid:
                # Final safety verdict: pose_lost zeroes horizontal, yaw, vertical velocity AND freezes height!
                executed = np.zeros(3, dtype=float)
                dive_vz = None
                freeze_height_cur_z = True
                if cur_phase == "LAND":
                    self._landing_servo.pause_descent(cur_z)
                elif cur_phase == "STRIKE":
                    self._strike_servo.pause_dive()
                if hasattr(self._backend, "set_target_vertical_velocity"):
                    self._backend.set_target_vertical_velocity(None)
                if hasattr(self._backend, "set_horizontal_accel_limit"):
                    self._backend.set_horizontal_accel_limit(None)
                if hasattr(self._backend, "set_target_height"):
                    self._backend.set_target_height(cur_z)
            else:
                if cur_phase == "STRIKE" and strike_candidate is not None:
                    if safety_output.reason in (SafetyReason.FRONT_TOF_STOP, SafetyReason.SECTOR_STOP):
                        executed = np.array([0.0, 0.0, float(strike_candidate.yaw_rate_radps)], dtype=float)
                        dive_vz = None
                        freeze_height_cur_z = True
                    elif (
                        safety_output.reason is SafetyReason.STRIKE_WINDOW_CLOSED
                        or strike_candidate.pnp_frozen
                    ):
                        executed = np.zeros(3, dtype=float)
                        dive_vz = None
                        freeze_height_cur_z = True
                    else:
                        executed = np.array(
                            [
                                strike_candidate.v_fwd_mps,
                                strike_candidate.v_lat_mps,
                                strike_candidate.yaw_rate_radps,
                            ],
                            dtype=float,
                        )
                        dive_vz = strike_candidate.dive_vz_mps
                    if freeze_height_cur_z and hasattr(self._backend, "set_target_height"):
                        self._backend.set_target_height(cur_z)
                elif cur_phase == "LAND" and land_candidate_exec is not None:
                    executed = land_candidate_exec.copy()
                    if safety_output.reason in (SafetyReason.FRONT_TOF_STOP, SafetyReason.SECTOR_STOP):
                        executed = np.array([0.0, 0.0, float(executed[2])], dtype=float)
                    if hasattr(self._backend, "set_target_height") and land_candidate_z is not None:
                        self._backend.set_target_height(land_candidate_z)
                elif cur_phase == "OUTBOUND" and self._is_dock_takeoff_climbing():
                    # Hold horizontal translation during dock launch until drone clears dock rim (+0.16 m).
                    executed = np.array([0.0, 0.0, float(executed[2])], dtype=float)
                if hasattr(self._backend, "set_target_vertical_velocity"):
                    self._backend.set_target_vertical_velocity(dive_vz)
        elif self.task is Task.C:
            cur_z = float(self._frame.state.position_world_m[2])
            if safety_output.reason is SafetyReason.POSE_LOST or not safety_input.pose_health.valid:
                # Final safety verdict: pose_lost zeroes horizontal, yaw, vertical velocity AND freezes height!
                executed = np.zeros(3, dtype=float)
                dive_vz = None
                freeze_height_cur_z = True
                if cur_phase == "LAND":
                    self._landing_servo.pause_descent(cur_z)
                elif cur_phase in ("TRACK", "INTERCEPT", "STRIKE"):
                    self._dart_guidance.pause()
                if hasattr(self._backend, "set_target_vertical_velocity"):
                    self._backend.set_target_vertical_velocity(None)
                if hasattr(self._backend, "set_horizontal_accel_limit"):
                    self._backend.set_horizontal_accel_limit(None)
                if hasattr(self._backend, "set_target_height"):
                    self._backend.set_target_height(cur_z)
            else:
                if cur_phase in ("TRACK", "INTERCEPT", "STRIKE") and dart_candidate is not None:
                    if safety_output.reason in (SafetyReason.FRONT_TOF_STOP, SafetyReason.SECTOR_STOP):
                        executed = np.array([0.0, 0.0, float(dart_candidate.yaw_rate_radps)], dtype=float)
                        dive_vz = None
                        freeze_height_cur_z = True
                    elif safety_output.reason is SafetyReason.STRIKE_WINDOW_CLOSED:
                        executed = np.zeros(3, dtype=float)
                        dive_vz = None
                        freeze_height_cur_z = True
                    elif dart_candidate.track_frozen:
                        executed = np.array([0.0, 0.0, float(dart_candidate.yaw_rate_radps)], dtype=float)
                        dive_vz = None
                        freeze_height_cur_z = True
                    else:
                        executed = np.array(
                            [
                                dart_candidate.v_fwd_mps,
                                dart_candidate.v_lat_mps,
                                dart_candidate.yaw_rate_radps,
                            ],
                            dtype=float,
                        )
                        dive_vz = dart_candidate.vz_mps
                    if freeze_height_cur_z and hasattr(self._backend, "set_target_height"):
                        self._backend.set_target_height(cur_z)
                elif cur_phase == "LAND" and land_candidate_exec is not None:
                    executed = land_candidate_exec.copy()
                    if safety_output.reason in (SafetyReason.FRONT_TOF_STOP, SafetyReason.SECTOR_STOP):
                        executed = np.array([0.0, 0.0, float(executed[2])], dtype=float)
                    if hasattr(self._backend, "set_target_height") and land_candidate_z is not None:
                        self._backend.set_target_height(land_candidate_z)
                elif cur_phase in ("VERIFY", "RECOVER"):
                    # Post-impact attitude & velocity stabilization: command zero velocity & yaw rate
                    # so inner-loop flight controller brakes knockback and levels attitude cleanly.
                    executed = np.zeros(3, dtype=float)
                elif cur_phase in ("SEARCH", "DETECT"):
                    if self._is_dock_takeoff_climbing():
                        executed = np.array([0.0, 0.0, float(executed[2])], dtype=float)
                    elif search_station_exec is not None:
                        if safety_output.reason in (SafetyReason.FRONT_TOF_STOP, SafetyReason.SECTOR_STOP):
                            executed = np.array([0.0, 0.0, float(search_station_exec[2])], dtype=float)
                        else:
                            executed = search_station_exec.copy()
                if hasattr(self._backend, "set_target_vertical_velocity"):
                    self._backend.set_target_vertical_velocity(dive_vz)
                if hasattr(self._backend, "set_horizontal_accel_limit"):
                    # ActionMode.INTERCEPT sprint envelope (8.2 m/s^2 = 40 deg tilt, ~69% thrust on micro150)
                    # enables high-momentum broadside side-cuts across 37-45 deg high-arc dives even under
                    # reverse VIO drift & sensor noise; all other phases restore the nominal navigation cap.
                    intercept_accel = (
                        8.2
                        if (
                            cur_phase in ("INTERCEPT", "STRIKE")
                            and dart_candidate is not None
                            and dart_candidate.cutting
                            and not freeze_height_cur_z
                            and getattr(self._dart_guidance, "_intercept_mode", "side_cut") != "belly_press"
                        )
                        else None
                    )
                    self._backend.set_horizontal_accel_limit(intercept_accel)

        frame = self._backend.step(
            float(executed[0]), float(executed[1]), float(executed[2])
        )
        reported_state = self._apply_vio_drift(frame.state)
        self._reported_state = reported_state
        observer_output = self._observe_frame(frame, reported_state)
        if self.task is Task.A:
            controller_output = self._controller.update(
                reported_state,
                observer_output.pose_health,
                frame.contact_peak_n,
                reported_state.use_time_s,
            )
            complete = APhase.COMPLETE
        elif self.task is Task.B:
            controller_output = self._controller.update(
                reported_state,
                observer_output.plate,
                observer_output.pose_health,
                frame.strike_contact,
                reported_state.use_time_s,
                contact_peak_n=frame.contact_peak_n,
            )
            complete = BPhase.COMPLETE
        else:
            # During visual-marker dock capture (RETURN when downward dock marker is visibly locked)
            # and dock seating (LAND), evaluate dock-relative handoff/seating against the physical
            # dock frame (matching DownwardLandingServo's marker-relative frame) so global VIO drift
            # never prevents visual landing handoff or seating.
            use_dock_frame = self._controller_output.phase is CPhase.LAND
            c_ret_marker_visible: bool | None = None
            if not use_dock_frame and self._controller_output.phase is CPhase.RETURN:
                try:
                    ret_yaw = yaw_from_quat_xyzw(frame.state.orientation_world_xyzw)
                except ContractError:
                    ret_yaw = float(self._layout.drone_start_yaw_rad)
                ret_marker = observe_dock_landing_marker(
                    frame.state.position_world_m,
                    ret_yaw,
                    self._layout.drone_start_position_world,
                    self._layout.drone_start_yaw_rad,
                )
                c_ret_marker_visible = bool(ret_marker.visible)
                use_dock_frame = c_ret_marker_visible
            ctrl_state = frame.state if use_dock_frame else reported_state
            controller_output = self._controller.update(
                ctrl_state,
                observer_output.dart,
                observer_output.pose_health,
                frame.dart_contact,
                frame.dart_plate_hit,
                frame.dart_plate_distance_m,
                frame.dart_direction_change_rad,
                reported_state.use_time_s,
                dart_launched=frame.dart_launched,
                contact_peak_n=frame.contact_peak_n,
                landing_marker_visible=c_ret_marker_visible,
            )
            complete = CPhase.COMPLETE
        if hasattr(self._backend, "set_target_height"):
            if (
                (self.task is Task.B and controller_output.phase is BPhase.LAND)
                or (self.task is Task.C and controller_output.phase is CPhase.LAND)
            ):
                prev_is_land = (
                    self._controller_output.phase is BPhase.LAND
                    if self.task is Task.B
                    else self._controller_output.phase is CPhase.LAND
                )
                if not prev_is_land:
                    # Just entered LAND: hold at least overhead_z (or current altitude if captured
                    # from a wider FOV search height) until DownwardLandingServo aligns XY & yaw.
                    self._landing_servo.reset()
                    entry_z = max(
                        float(self._layout.drone_start_position_world[2]) + LANDING_OVERHEAD_OFFSET_M,
                        float(frame.state.position_world_m[2]),
                    )
                    self._backend.set_target_height(entry_z)
            elif (
                self.task is Task.B
                and controller_output.phase is BPhase.STRIKE
                and self._strike_control_mode == "pbvs_downward"
            ):
                if self._controller_output.phase is not BPhase.STRIKE:
                    self._strike_servo.reset()
                    self._backend.set_target_height(float(frame.state.position_world_m[2]))
                elif freeze_height_cur_z or dive_vz is None:
                    # Keep altitude strictly frozen whenever PnP is lost or SafetyGate paused dive.
                    self._backend.set_target_height(float(frame.state.position_world_m[2]))
            elif self.task is Task.C and controller_output.phase in (
                CPhase.TRACK,
                CPhase.INTERCEPT,
                CPhase.STRIKE,
            ):
                if self._controller_output.phase not in (
                    CPhase.TRACK,
                    CPhase.INTERCEPT,
                    CPhase.STRIKE,
                ):
                    self._dart_guidance.reset()
                    self._backend.set_target_height(float(frame.state.position_world_m[2]))
                elif freeze_height_cur_z or dive_vz is None:
                    self._backend.set_target_height(float(frame.state.position_world_m[2]))
            elif self.task is Task.C and controller_output.phase is CPhase.RETURN:
                # Cruise home above the central Big Rune tower (max z = 3.50 m -> transit_z = 3.65 m)
                # so the drone never snags on Big Rune shelves/overhangs from any return trajectory
                # while arriving with a ~2.38 m downward FOV radius that immediately captures the
                # dock landing marker even under VIO drift.
                tk_pos = self._layout.drone_start_position_world
                rep_horiz = math.hypot(
                    float(reported_state.position_world_m[0]) - float(tk_pos[0]),
                    float(reported_state.position_world_m[1]) - float(tk_pos[1]),
                )
                transit_z = float(tk_pos[2]) + 1.86
                if rep_horiz > 0.85 or c_ret_marker_visible is False:
                    self._backend.set_target_height(transit_z)
                elif c_ret_marker_visible is True:
                    # Preserve current altitude (capped at +1.90 m) during the 0.20 s RETURN->LAND
                    # handoff hold so the drone stays clear of the Big Rune overhang until centered.
                    hold_z = min(
                        float(tk_pos[2]) + 1.90,
                        max(
                            float(controller_output.safe_waypoint_world[2]),
                            float(frame.state.position_world_m[2]),
                        ),
                    )
                    self._backend.set_target_height(hold_z)
                else:
                    self._backend.set_target_height(controller_output.safe_waypoint_world[2])
            else:
                self._backend.set_target_height(controller_output.safe_waypoint_world[2])
        truncated = bool(getattr(controller_output, "truncated", False))
        if controller_output.phase is complete:
            terminated = True
            reason = "TASK_COMPLETE"
        elif controller_output.failure is not None:
            terminated = True
            reason = controller_output.failure.value
        elif truncated:
            terminated = False
            reason = "TIME_LIMIT"
        else:
            terminated = False
            reason = None
        protection_intervened = safety_output.reason in (
            SafetyReason.FRONT_TOF_STOP,
            SafetyReason.SECTOR_STOP,
        )
        if protection_intervened:
            self._ep_protection_intervened = True
        for ev in controller_output.events:
            self._ep_events.add(ev.event)
        executed_encoded = encode_executed_action(
            float(executed[0]),
            float(executed[1]),
            float(executed[2]),
            previous_mode,
        )
        if self.task is Task.A:
            valid_sectors = [
                d
                for d, ok in zip(frame.sector_distance_m, frame.sector_valid)
                if ok
            ]
            min_sector = min(valid_sectors) if valid_sectors else None
            fwd_indices = (*range(2, 10), *range(14, 22))
            valid_fwd = [
                frame.sector_distance_m[i]
                for i in fwd_indices
                if i < len(frame.sector_valid) and frame.sector_valid[i]
            ]
            min_fwd_sector = min(valid_fwd) if valid_fwd else None
            reward, terms = self._reward.step(
                frame.state,
                controller_output.safe_waypoint_world,
                controller_output.events,
                terminated or truncated,
                controller_output.failure,
                min_sector_distance_m=min_sector,
                min_fwd_sector_distance_m=min_fwd_sector,
                protection_intervened=protection_intervened,
                episode_timeout_s=float(self.config.timeouts.get("episode_s", 30.0)),
                executed_action=executed_encoded,
                prev_executed_action=self._last_actions[1],
            )
        elif self.task is Task.B:
            valid_sectors = [
                d
                for d, ok in zip(frame.sector_distance_m, frame.sector_valid)
                if ok
            ]
            min_sector = min(valid_sectors) if valid_sectors else None
            target_plate = self._layout.target_plate() if self._layout is not None else None
            reward, terms = self._reward.step(
                frame.state,
                controller_output.safe_waypoint_world,
                controller_output.events,
                terminated or truncated,
                controller_output.failure,
                phase=controller_output.phase.value,
                plate_center=target_plate.center_world if target_plate is not None else None,
                plate_normal=target_plate.normal_world if target_plate is not None else None,
                min_sector_distance_m=min_sector,
                protection_intervened=protection_intervened,
                executed_action=executed_encoded,
                prev_executed_action=self._last_actions[1],
            )
        else:
            reward, terms = self._reward.step(
                frame.state,
                controller_output.safe_waypoint_world,
                controller_output.events,
                terminated or truncated,
                controller_output.failure,
            )
        self._last_actions = (self._last_actions[1], executed_encoded)
        self._frame = frame
        self._observer_output = observer_output
        self._controller_output = controller_output
        self._last_reward_terms = terms
        self._last_termination = reason
        self._done = terminated or truncated
        return self._build_observation(), reward, terminated, truncated, self._info()

    def _target_plate_in_front(self) -> bool:
        if self._layout is None or self._frame is None:
            return False
        target = self._layout.target_plate()
        if target is None:
            return False
        state = self._frame.state
        delta = np.asarray(target.center_world) - np.asarray(state.position_world_m)
        distance = float(np.linalg.norm(delta))
        if distance < 1e-9 or distance > 2.0:
            return False
        try:
            yaw = yaw_from_quat_xyzw(state.orientation_world_xyzw)
        except ContractError:
            return False
        forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        return float(np.dot(delta / distance, forward)) >= 0.5

    def _in_landing_zone(self) -> bool:
        if self._layout is None or self._frame is None or self._controller_output is None:
            return False
        if self._controller_output.phase.value not in ("RETURN", "LAND"):
            return False
        takeoff = np.asarray(self._layout.drone_start_position_world)
        position = np.asarray(self._frame.state.position_world_m)
        return float(np.linalg.norm(position - takeoff)) <= 2.0

    def _is_dock_takeoff_climbing(self) -> bool:
        if self._layout is None or self._frame is None:
            return False
        takeoff = np.asarray(self._layout.drone_start_position_world)
        target_wp = (
            np.asarray(self._controller_output.safe_waypoint_world)
            if self._controller_output is not None
            else np.asarray(self._layout.observation_waypoint_world)
        )
        if float(math.hypot(target_wp[0] - takeoff[0], target_wp[1] - takeoff[1])) <= 0.85:
            return False
        pos = np.asarray(self._frame.state.position_world_m)
        near_dock = float(math.hypot(pos[0] - takeoff[0], pos[1] - takeoff[1])) < 0.85
        return near_dock and float(pos[2]) < float(takeoff[2]) + 0.16

    def _dart_near_for_intercept(self) -> bool:
        if self.task is not Task.C or self._frame is None:
            return False
        frame = self._frame
        if not frame.dart_active or frame.dart_position_world is None:
            return False
        delta = np.asarray(frame.dart_position_world) - np.asarray(
            frame.state.position_world_m
        )
        distance = float(np.linalg.norm(delta))
        if distance > 4.0 or distance < 1e-9:
            return False
        try:
            yaw = yaw_from_quat_xyzw(frame.state.orientation_world_xyzw)
        except ContractError:
            return False
        forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        return float(np.dot(delta / distance, forward)) >= 0.2

    def _phase_onehot(self, phase: APhase | BPhase | CPhase) -> tuple[float, float, float, float]:
        if self.task is Task.A:
            if phase in (APhase.READY, APhase.TAKEOFF):
                return (1.0, 0.0, 0.0, 0.0)
            if phase is APhase.NAVIGATE:
                return (0.0, 1.0, 0.0, 0.0)
            if phase is APhase.COMPLETE:
                return (0.0, 0.0, 1.0, 0.0)
            return (0.0, 0.0, 0.0, 1.0)
        if self.task is Task.B:
            if phase in (BPhase.READY, BPhase.TAKEOFF, BPhase.OUTBOUND, BPhase.OBSERVE):
                return (1.0, 0.0, 0.0, 0.0)
            if phase is BPhase.STRIKE:
                return (0.0, 1.0, 0.0, 0.0)
            if phase is BPhase.RECOVER:
                return (0.0, 0.0, 1.0, 0.0)
            return (0.0, 0.0, 0.0, 1.0)
        if phase in (CPhase.READY, CPhase.TAKEOFF, CPhase.SEARCH, CPhase.DETECT):
            return (1.0, 0.0, 0.0, 0.0)
        if phase is CPhase.TRACK:
            return (0.0, 1.0, 0.0, 0.0)
        if phase in (CPhase.INTERCEPT, CPhase.STRIKE):
            return (0.0, 0.0, 1.0, 0.0)
        return (0.0, 0.0, 0.0, 1.0)

    def _apply_vio_drift(self, state):
        dx, dy, dz = self._vio_drift_world_m
        dyaw = self._vio_yaw_drift_rad
        if abs(dx) < 1e-12 and abs(dy) < 1e-12 and abs(dz) < 1e-12 and abs(dyaw) < 1e-12:
            return state
        pos = (
            float(state.position_world_m[0]) + dx,
            float(state.position_world_m[1]) + dy,
            float(state.position_world_m[2]) + dz,
        )
        quat = state.orientation_world_xyzw
        if abs(dyaw) >= 1e-12:
            cz = math.cos(0.5 * dyaw)
            sz = math.sin(0.5 * dyaw)
            qx, qy, qz, qw = (float(v) for v in quat)
            quat = (
                cz * qx - sz * qy,
                cz * qy + sz * qx,
                cz * qz + sz * qw,
                cz * qw - sz * qz,
            )
        return replace(state, position_world_m=pos, orientation_world_xyzw=quat)

    def _observe_frame(self, frame: BackendFrame, reported_state):
        if isinstance(self._observer, (DualCamPnPObserver, DartVisionEKFObserver)):
            return self._observer.observe(
                reported_state,
                self._layout,
                reported_state.use_time_s,
                reported_state.frame_id,
                frame=frame,
                true_state=frame.state,
            )
        return self._observer.observe(
            reported_state,
            self._layout,
            reported_state.use_time_s,
            reported_state.frame_id,
            frame=frame,
        )

    def _resolve_dart_estimate(self, reported_state, cur_yaw: float) -> DartRelativeEstimate | None:
        if isinstance(self._observer, DartVisionEKFObserver):
            return self._observer.last_relative_estimate
        if self._observer_output is None:
            return None
        dart = self._observer_output.dart
        if not dart.valid:
            return DartRelativeEstimate(
                valid=False,
                measured_this_frame=False,
                pos_bh_m=(0.0, 0.0, 0.0),
                vel_bh_mps=(0.0, 0.0, 0.0),
                az_mps2=-9.81,
                distance_m=0.0,
                confidence=0.0,
                track_hits=0,
                capture_time_s=float(dart.capture_time_s),
                age_s=99.0,
            )
        dp_w = (
            float(dart.position_world[0]) - float(reported_state.position_world_m[0]),
            float(dart.position_world[1]) - float(reported_state.position_world_m[1]),
            float(dart.position_world[2]) - float(reported_state.position_world_m[2]),
        )
        pos_bh = world_to_bh(dp_w, cur_yaw)
        vel_bh = world_to_bh(dart.velocity_world, cur_yaw)
        try:
            age_s = max(0.0, float(dart.age_s(reported_state.use_time_s)))
        except ContractError:
            age_s = 0.0
        az = -float(self._layout.dart_gravity_mps2) if self._layout is not None else -9.81
        drag_k = float(getattr(self._layout, "dart_drag_k_inv_m", 0.0)) if self._layout is not None else 0.0
        is_ideal = dart.source is ReportSource.SIM_IDEAL
        return DartRelativeEstimate(
            valid=True,
            measured_this_frame=True,
            pos_bh_m=tuple(float(v) for v in pos_bh),
            vel_bh_mps=tuple(float(v) for v in vel_bh),
            az_mps2=az,
            distance_m=float(math.sqrt(pos_bh[0] ** 2 + pos_bh[1] ** 2 + pos_bh[2] ** 2)),
            confidence=float(dart.confidence),
            track_hits=10 if is_ideal else 2,
            capture_time_s=float(dart.capture_time_s),
            age_s=age_s,
            drag_k_inv_m=drag_k,
            pos_std_m=0.0 if is_ideal else 0.05,
            stereo_active=is_ideal,
        )

    def _resolve_strike_estimate(self, reported_state, cur_yaw: float) -> PlateRelativeEstimate | None:
        if isinstance(self._observer, DualCamPnPObserver):
            return self._observer.last_relative_estimate
        if self._observer_output is None:
            return None
        plate = self._observer_output.plate
        if not plate.valid:
            return PlateRelativeEstimate(
                valid=False,
                source="none",
                front_visible=False,
                down_visible=False,
                pos_bh_m=(0.0, 0.0, 0.0),
                normal_bh=(1.0, 0.0, 0.0),
                distance_m=0.0,
                confidence=0.0,
                capture_time_s=plate.capture_time_s,
                age_s=0.0,
                pos_std_m=99.0,
            )
        delta_w = (
            float(plate.position_world[0]) - float(reported_state.position_world_m[0]),
            float(plate.position_world[1]) - float(reported_state.position_world_m[1]),
            float(plate.position_world[2]) - float(reported_state.position_world_m[2]),
        )
        pos_bh = world_to_bh(delta_w, cur_yaw)
        normal_bh = world_to_bh(plate.normal_world, cur_yaw)
        try:
            age_s = max(0.0, float(plate.age_s(reported_state.use_time_s)))
        except ContractError:
            age_s = 0.0
        return PlateRelativeEstimate(
            valid=True,
            source="down",
            front_visible=True,
            down_visible=True,
            pos_bh_m=tuple(float(v) for v in pos_bh),
            normal_bh=tuple(float(v) for v in normal_bh),
            distance_m=float(math.sqrt(pos_bh[0] ** 2 + pos_bh[1] ** 2 + pos_bh[2] ** 2)),
            confidence=float(plate.confidence),
            capture_time_s=float(plate.capture_time_s),
            age_s=age_s,
            pos_std_m=0.01,
        )

    def close(self) -> None:
        self._backend.close()

    def _info(self) -> dict:
        assert self._layout is not None
        assert self._frame is not None
        assert self._observer_output is not None
        info = {
            "task": self.task.value,
            "seed": self._seed,
            "team": self._layout.team,
            "stage": self._stage,
            "scene_id": self._layout.scene_id,
            "time_s": self._frame.state.use_time_s,
            "plate_report": self._observer_output.plate,
            "dart_report": self._observer_output.dart,
            "pose_health": self._observer_output.pose_health,
            "config_hash": self.config.config_hash,
            "schema_id": self._obs_schema,
            "metrics": self._episode_metrics(),
            "contact_peak_n": self._frame.contact_peak_n,
            "dart_launched": self._frame.dart_launched,
            "dart_active": self._frame.dart_active,
            "dart_contact": self._frame.dart_contact,
            "dart_plate_hit": self._frame.dart_plate_hit,
            "dart_plate_distance_m": self._frame.dart_plate_distance_m,
            "dart_direction_change_rad": self._frame.dart_direction_change_rad,
            "front_tof_distance_m": self._frame.front_tof_distance_m,
            "front_tof_valid": self._frame.front_tof_valid,
            "sector_distance_m": self._frame.sector_distance_m,
            "sector_valid": self._frame.sector_valid,
            "depth_points_bh": self._frame.depth_points_bh,
            "depth_clear_dirs_bh": self._frame.depth_clear_dirs_bh,
        }
        if self._mission_loop and self._controller_output is not None:
            info.update(
                {
                    "phase": self._controller_output.phase.value,
                    "mode": self._controller_output.mode.value,
                    "termination_reason": self._last_termination,
                    "events": list(self._controller_output.events),
                    "reward_terms": dict(self._last_reward_terms),
                    "strike_permission": self._controller_output.strike_permission,
                    "safe_waypoint_world": self._controller_output.safe_waypoint_world,
                    "protection_reason": self._last_protection,
                    **(
                        {
                            "search_look_yaw_rad": self._controller.search_look_yaw_rad,
                            "dart_ekf_hits": (
                                self._observer.last_relative_estimate.track_hits
                                if isinstance(self._observer, DartVisionEKFObserver)
                                and self._observer.last_relative_estimate is not None
                                else 0
                            ),
                            "dart_cutting": self._dart_guidance.cutting,
                            "dart_t_go_s": (
                                self._last_dart_cmd.t_go_s
                                if self._last_dart_cmd is not None
                                else None
                            ),
                            "dart_az_mps2": (
                                self._observer.last_relative_estimate.az_mps2
                                if isinstance(self._observer, DartVisionEKFObserver)
                                and self._observer.last_relative_estimate is not None
                                else None
                            ),
                        }
                        if self.task is Task.C
                        else {}
                    ),
                    **(
                        {
                            "strike_control_mode": self._strike_control_mode,
                            "strike_diving": self._strike_servo.diving,
                            "pnp_source": (
                                self._observer.last_relative_estimate.source
                                if isinstance(self._observer, DualCamPnPObserver)
                                and self._observer.last_relative_estimate is not None
                                else "ideal"
                            ),
                            "pnp_front_visible": (
                                self._observer.last_relative_estimate.front_visible
                                if isinstance(self._observer, DualCamPnPObserver)
                                and self._observer.last_relative_estimate is not None
                                else bool(self._observer_output.plate.valid)
                            ),
                            "pnp_down_visible": (
                                self._observer.last_relative_estimate.down_visible
                                if isinstance(self._observer, DualCamPnPObserver)
                                and self._observer.last_relative_estimate is not None
                                else bool(self._observer_output.plate.valid)
                            ),
                        }
                        if self.task is Task.B
                        else {}
                    ),
                }
            )
        else:
            info.update(
                {
                    "phase": "INIT",
                    "mode": ActionMode.NAV_TRAIN.value,
                    "termination_reason": None,
                    "events": [],
                    "reward_terms": {},
                    "strike_permission": False,
                    "safe_waypoint_world": self._layout.observation_waypoint_world,
                    "protection_reason": None,
                }
            )
        return info

    def _episode_metrics(self) -> dict[str, object]:
        if not (self._mission_loop and self._layout is not None and self._frame is not None):
            return {}
        pos = np.asarray(self._frame.state.position_world_m, dtype=float)
        base = {
            "completed": self._last_termination == "TASK_COMPLETE",
            "crashed": self._last_termination == EventType.CRASH.value,
            "timed_out": self._last_termination in ("TIME_LIMIT", EventType.DEADLINE_EXCEEDED.value),
            "protection_intervened": self._ep_protection_intervened,
        }
        if self.task is Task.A:
            wp = np.asarray(self._layout.observation_waypoint_world, dtype=float)
            return {
                **base,
                "waypoint_distance_m": float(np.linalg.norm(pos - wp)),
                "arrived": self._last_termination == "TASK_COMPLETE",
                "protection_intervened": self._last_protection in (
                    SafetyReason.FRONT_TOF_STOP.value,
                    SafetyReason.SECTOR_STOP.value,
                ),
            }
        takeoff = np.asarray(self._layout.drone_start_position_world, dtype=float)
        return_error_m = float(np.linalg.norm(pos - takeoff))
        if self.task is Task.B:
            return {
                **base,
                "recognition_confirmed": EventType.RECOGNITION_CONFIRMED in self._ep_events,
                "strike_valid": EventType.STRIKE_VALID in self._ep_events,
                "strike_invalid": EventType.STRIKE_INVALID in self._ep_events,
                "recovery_ok": EventType.RECOVERY_OK in self._ep_events,
                "return_reached": EventType.RETURN_REACHED in self._ep_events,
                "landed": EventType.LANDED in self._ep_events,
                "return_error_m": return_error_m,
            }
        return {
            **base,
            "dart_detected": EventType.DART_DETECTED in self._ep_events,
            "dart_contact": EventType.DART_CONTACT in self._ep_events,
            "dart_deflected": EventType.DART_DEFLECTED in self._ep_events,
            "plate_hit": bool(self._frame.dart_plate_hit)
            or EventType.DART_HIT_PLATE in self._ep_events
            or EventType.PLATE_HIT in self._ep_events,
            "violation": (
                EventType.VIOLATION_HEADON in self._ep_events
                or EventType.VIOLATION_WAIT in self._ep_events
            ),
            "recovery_ok": EventType.RECOVERY_OK in self._ep_events,
            "return_reached": EventType.RETURN_REACHED in self._ep_events,
            "landed": EventType.LANDED in self._ep_events,
            "min_plate_distance_m": self._frame.dart_plate_distance_m,
            "direction_change_rad": self._frame.dart_direction_change_rad,
            "return_error_m": return_error_m,
        }

    def _build_observation(self) -> np.ndarray:
        assert self._layout is not None
        assert self._frame is not None
        assert self._observer_output is not None
        state = self._reported_state if self._reported_state is not None else self._frame.state
        yaw = yaw_from_quat_xyzw(state.orientation_world_xyzw)
        waypoint = self._layout.observation_waypoint_world
        phase_onehot = (1.0, 0.0, 0.0, 0.0)
        if self._mission_loop and self._controller_output is not None:
            waypoint = self._controller_output.safe_waypoint_world
            phase_onehot = self._phase_onehot(self._controller_output.phase)
        delta = np.asarray(waypoint) - np.asarray(state.position_world_m)
        target_bh = world_to_bh(tuple(float(v) for v in delta), yaw)
        horizontal_distance = float(math.hypot(target_bh[0], target_bh[1]))
        velocity_bh = world_to_bh(state.velocity_world_mps, yaw)
        gravity_body = normalize(
            world_to_body((0.0, 0.0, -1.0), state.orientation_world_xyzw),
            "gravity_body",
        )
        height = state.height_agl_down_tof_m
        if height is None:
            height = 0.0
        v1 = ObservationV1Inputs(
            target_rel_bh_m=tuple(float(v) for v in target_bh),
            target_horizontal_distance_m=horizontal_distance,
            velocity_bh_mps=tuple(float(v) for v in velocity_bh),
            gravity_body_unit=tuple(float(v) for v in gravity_body),
            angular_velocity_body_rad_s=state.angular_velocity_body_rad_s,
            height_agl_m=height,
            vertical_velocity_world_mps=state.velocity_world_mps[2],
            executed_actions=self._last_actions,
            pose_valid=state.validity,
            depth_valid=self._frame.depth_valid,
            height_valid=state.height_valid,
            pose_age_s=state.age_s(),
            depth_age_s=self._frame.depth_age_s,
            fc_position_precision_m=state.position_precision_m,
            fc_velocity_precision_mps=state.velocity_precision_mps,
            sector_distance_m=self._frame.sector_distance_m,
            sector_valid=self._frame.sector_valid,
            closure_speed_mps=self._frame.closure_speed_mps,
            closure_valid=self._frame.closure_valid,
        )
        if self.task is Task.A:
            return pack_observation_v1(v1, ego_velocity_scale=self._ego_velocity_scale)
        plate = self._plate_fields(state, yaw)
        dart = self._dart_fields(state, yaw)
        return pack_observation_v2(
            ObservationV2Inputs(
                v1=v1,
                plate_relative_bh_m=plate["position"],
                plate_normal_bh=plate["normal"],
                plate_valid=plate["valid"],
                plate_confidence=plate["confidence"],
                plate_age_s=plate["age_s"],
                plate_distance_m=plate["distance_m"],
                plate_facing_cos=plate["facing_cos"],
                dart_relative_bh_m=dart["position"],
                dart_relative_velocity_bh_mps=dart["velocity"],
                dart_ttc_s=dart["ttc_s"],
                dart_valid=dart["valid"],
                dart_confidence=dart["confidence"],
                dart_age_s=dart["age_s"],
                phase_onehot=phase_onehot,
                engage_speed_margin=0.0,
                engagement_cosine=0.0,
            ),
            ego_velocity_scale=self._ego_velocity_scale,
        )

    def _plate_fields(self, state, yaw: float) -> dict:
        report = self._observer_output.plate
        if not report.valid:
            return {
                "position": (0.0, 0.0, 0.0),
                "normal": (0.0, 0.0, 0.0),
                "valid": False,
                "confidence": 0.0,
                "age_s": 0.0,
                "distance_m": 0.0,
                "facing_cos": 0.0,
            }
        relative_world = np.asarray(report.position_world) - np.asarray(
            state.position_world_m
        )
        relative_bh = world_to_bh(tuple(float(v) for v in relative_world), yaw)
        normal_bh = world_to_bh(report.normal_world, yaw)
        speed = float(np.linalg.norm(np.asarray(state.velocity_world_mps)))
        velocity = np.asarray(state.velocity_world_mps)
        if speed < 1e-9:
            facing_cos = 0.0
        else:
            facing_cos = float(
                np.clip(
                    -float(np.dot(velocity, np.asarray(report.normal_world))) / speed,
                    -1.0,
                    1.0,
                )
            )
        return {
            "position": tuple(float(v) for v in relative_bh),
            "normal": tuple(float(v) for v in normal_bh),
            "valid": True,
            "confidence": report.confidence,
            "age_s": report.age_s(state.use_time_s),
            "distance_m": float(np.linalg.norm(relative_world)),
            "facing_cos": facing_cos,
        }

    def _dart_fields(self, state, yaw: float) -> dict:
        report = self._observer_output.dart
        if not report.valid:
            return {
                "position": (0.0, 0.0, 0.0),
                "velocity": (0.0, 0.0, 0.0),
                "ttc_s": 0.0,
                "valid": False,
                "confidence": 0.0,
                "age_s": 0.0,
            }
        relative_position = np.asarray(report.position_world) - np.asarray(
            state.position_world_m
        )
        relative_velocity = np.asarray(report.velocity_world) - np.asarray(
            state.velocity_world_mps
        )
        position_bh = world_to_bh(tuple(float(v) for v in relative_position), yaw)
        velocity_bh = world_to_bh(tuple(float(v) for v in relative_velocity), yaw)
        denominator = float(np.dot(relative_velocity, relative_velocity))
        if denominator < 1e-9:
            ttc = 0.0
        else:
            ttc = max(
                -float(np.dot(relative_position, relative_velocity)) / denominator,
                0.0,
            )
        return {
            "position": tuple(float(v) for v in position_bh),
            "velocity": tuple(float(v) for v in velocity_bh),
            "ttc_s": ttc,
            "valid": True,
            "confidence": report.confidence,
            "age_s": report.age_s(state.use_time_s),
        }
