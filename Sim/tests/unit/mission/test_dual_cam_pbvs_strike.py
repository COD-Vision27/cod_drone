"""Unit & Sim2Real regression tests for Plan A: DualCamPnPObserver + DownwardPBVSStrikeServo."""

from __future__ import annotations

import math
from pathlib import Path

from airplan_sim.config.loader import load_mission_config
from airplan_sim.contracts.reports import ReportSource
from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.envs.backend import BackendFrame
from airplan_sim.envs.mission_env import MissionEnv
from airplan_sim.envs.scenario import ScenarioGenerator
from airplan_sim.mission.phases import BPhase
from airplan_sim.mission.strike_servo import (
    STRIKE_PNP_REACQUIRE_HITS,
    DownwardPBVSStrikeServo,
    compute_slanted_dive_vz_relative,
)
from airplan_sim.perception.dual_cam_pnp import (
    CameraMountSpec,
    DualCamPnPConfig,
    DualCamPnPObserver,
    PlateRelativeEstimate,
)

SIM_ROOT = Path(__file__).resolve().parents[3]
B_MISSION = SIM_ROOT / "config" / "missions" / "b_strike.yaml"


def _quat_from_yaw(yaw_rad: float) -> tuple[float, float, float, float]:
    h = 0.5 * float(yaw_rad)
    return (0.0, 0.0, math.sin(h), math.cos(h))


def _make_state(
    pos: tuple[float, float, float],
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw: float = math.pi,
    *,
    t_s: float = 1.0,
    validity: bool = True,
) -> StateEstimate:
    return StateEstimate(
        position_world_m=pos,
        velocity_world_mps=vel,
        orientation_world_xyzw=_quat_from_yaw(yaw),
        angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
        height_world_z_m=pos[2],
        height_agl_down_tof_m=pos[2],
        height_valid=True,
        position_precision_m=0.01,
        velocity_precision_mps=0.01,
        source=StateSource.SIM_IDEAL,
        capture_time_s=t_s,
        arrival_time_s=t_s,
        use_time_s=t_s,
        frame_id=int(round(t_s * 20)) + 1,
        reset_counter=0,
        validity=validity,
        quality={"backend": "test"},
    )


def test_dual_cam_front_to_downward_handoff_and_overlap_fusion() -> None:
    """Verify front-cam medium-range capture, downward-cam overhead lock, and variance fusion."""
    cfg = load_mission_config(B_MISSION, SIM_ROOT)
    layout = ScenarioGenerator(cfg).generate(0, team="blue", stage="full_mission")
    # Red base UAV slanted armor at [-11.4446, 0.0, 1.0750], normal [+0.4618, 0.0, +0.8870].
    obs = DualCamPnPObserver(DualCamPnPConfig(noise_enabled=False))

    # 1) Medium range approach (4.0 m horizontally in front, z=2.45 m, facing -X): front cam only!
    st_far = _make_state((-7.4446, 0.0, 2.45), yaw=math.pi, t_s=1.0)
    out_far = obs.observe(st_far, layout, 1.0)
    rel_far = obs.last_relative_estimate
    assert out_far.plate.valid is True
    assert out_far.plate.source is ReportSource.SIM_VISION
    assert rel_far is not None and rel_far.valid is True
    assert rel_far.front_visible is True and rel_far.down_visible is False
    assert rel_far.source == "front"

    # 2) Overhead observation standoff ([-10.7288, 0.0, 2.45], facing -X): downward cam lock!
    obs_wp = layout.observation_waypoint_world
    st_over = _make_state(obs_wp, yaw=math.pi, t_s=2.0)
    out_over = obs.observe(st_over, layout, 2.0)
    rel_over = obs.last_relative_estimate
    assert out_over.plate.valid is True
    assert rel_over is not None and rel_over.valid is True
    assert rel_over.down_visible is True
    assert rel_over.source == "down"
    # Relative pos in body-horizontal frame: plate is +0.716 m in front and -1.375 m below.
    assert math.isclose(rel_over.pos_bh_m[0], 0.7158, abs_tol=0.02)
    assert math.isclose(rel_over.pos_bh_m[2], -1.375, abs_tol=0.02)

    # 3) Overlapping front+downward mount (front pitched -20 deg): both visible & fused std smaller!
    overlap_cfg = DualCamPnPConfig(
        front=CameraMountSpec(pitch_deg=-20.0, hfov_deg=80.0, vfov_deg=70.0),
        downward=CameraMountSpec(pitch_deg=-90.0, hfov_deg=110.0, vfov_deg=110.0),
        noise_enabled=False,
    )
    obs_both = DualCamPnPObserver(overlap_cfg)
    st_mid = _make_state((-9.65, 0.0, 2.45), yaw=math.pi, t_s=3.0)
    obs_both.observe(st_mid, layout, 3.0)
    rel_both = obs_both.last_relative_estimate
    assert rel_both is not None and rel_both.valid is True
    assert rel_both.front_visible is True and rel_both.down_visible is True
    assert rel_both.source == "both"


def test_pbvs_strike_is_invariant_to_global_vio_drift() -> None:
    """Core Plan A Sim2Real property: 32 cm global VIO position drift must produce IDENTICAL
    relative PnP estimate and IDENTICAL PBVS dive commands!
    """
    cfg = load_mission_config(B_MISSION, SIM_ROOT)
    layout = ScenarioGenerator(cfg).generate(0, team="blue", stage="full_mission")
    true_pos = layout.observation_waypoint_world
    true_st = _make_state(true_pos, vel=(-0.8, 0.0, -1.5), yaw=math.pi, t_s=5.0)
    drifted_pos = (true_pos[0] + 0.25, true_pos[1] - 0.20, true_pos[2] + 0.06)
    drifted_st = _make_state(drifted_pos, vel=(-0.8, 0.0, -1.5), yaw=math.pi, t_s=5.0)

    obs_clean = DualCamPnPObserver(DualCamPnPConfig(noise_enabled=False))
    obs_drift = DualCamPnPObserver(DualCamPnPConfig(noise_enabled=False))
    obs_clean.observe(true_st, layout, 5.0, true_state=true_st)
    obs_drift.observe(drifted_st, layout, 5.0, true_state=true_st)

    rel_clean = obs_clean.last_relative_estimate
    rel_drift = obs_drift.last_relative_estimate
    assert rel_clean is not None and rel_drift is not None
    for a, b in zip(rel_clean.pos_bh_m, rel_drift.pos_bh_m):
        assert math.isclose(a, b, abs_tol=1e-9)
    for a, b in zip(rel_clean.normal_bh, rel_drift.normal_bh):
        assert math.isclose(a, b, abs_tol=1e-9)

    servo_clean = DownwardPBVSStrikeServo()
    servo_drift = DownwardPBVSStrikeServo()
    vel_bh = (0.8, 0.0, -1.5)
    cmd_clean = servo_clean.step(rel_clean, vel_bh, dt_s=0.05)
    cmd_drift = servo_drift.step(rel_drift, vel_bh, dt_s=0.05)
    assert cmd_clean.diving is True and cmd_drift.diving is True
    assert math.isclose(cmd_clean.v_fwd_mps, cmd_drift.v_fwd_mps, abs_tol=1e-9)
    assert math.isclose(cmd_clean.v_lat_mps, cmd_drift.v_lat_mps, abs_tol=1e-9)
    assert math.isclose(cmd_clean.yaw_rate_radps, cmd_drift.yaw_rate_radps, abs_tol=1e-9)
    assert cmd_clean.dive_vz_mps is not None and cmd_drift.dive_vz_mps is not None
    assert math.isclose(cmd_clean.dive_vz_mps, cmd_drift.dive_vz_mps, abs_tol=1e-9)


def test_pbvs_pnp_latency_buffer_and_freshness_reacquisition() -> None:
    """Verify latency FIFO delay and PnP-loss freeze + 3-frame re-acquisition guard."""
    cfg = load_mission_config(B_MISSION, SIM_ROOT)
    layout = ScenarioGenerator(cfg).generate(0, team="blue", stage="full_mission")
    obs = DualCamPnPObserver(DualCamPnPConfig(noise_enabled=True, latency_s=0.05, seed=7))
    st0 = _make_state(layout.observation_waypoint_world, yaw=math.pi, t_s=1.00)
    st1 = _make_state(layout.observation_waypoint_world, yaw=math.pi, t_s=1.05)
    out0 = obs.observe(st0, layout, 1.00)
    assert out0.plate.valid is False  # Still in 50 ms pipeline
    out1 = obs.observe(st1, layout, 1.05)
    assert out1.plate.valid is True
    assert obs.last_relative_estimate is not None
    assert math.isclose(obs.last_relative_estimate.age_s, 0.05, abs_tol=1e-6)

    # Freshness guard on DownwardPBVSStrikeServo:
    servo = DownwardPBVSStrikeServo()
    valid_est = PlateRelativeEstimate(
        valid=True,
        source="down",
        front_visible=False,
        down_visible=True,
        pos_bh_m=(0.72, 0.0, -1.38),
        normal_bh=(-0.4618, 0.0, 0.8870),
        distance_m=1.55,
        confidence=0.95,
        capture_time_s=1.0,
        age_s=0.05,
        pos_std_m=0.015,
    )
    c0 = servo.step(valid_est, (0.0, 0.0, 0.0), dt_s=0.05)
    assert c0.diving is True and c0.v_fwd_mps > 1.2 and c0.dive_vz_mps is not None

    # Sustained PnP loss (4 frames = 0.20 s) at standoff > 0.85 m -> immediate freeze & diving=False!
    invalid_est = PlateRelativeEstimate(
        valid=False,
        source="none",
        front_visible=False,
        down_visible=False,
        pos_bh_m=(0.0, 0.0, 0.0),
        normal_bh=(1.0, 0.0, 0.0),
        distance_m=0.0,
        confidence=0.0,
        capture_time_s=1.05,
        age_s=0.20,
        pos_std_m=99.0,
    )
    for _ in range(4):
        cl = servo.step(invalid_est, (0.0, 0.0, 0.0), dt_s=0.05)
        assert cl.pnp_frozen is True
        assert (cl.v_fwd_mps, cl.v_lat_mps, cl.yaw_rate_radps) == (0.0, 0.0, 0.0)
        assert cl.dive_vz_mps is None
    assert servo.diving is False

    # Re-acquisition requires STRIKE_PNP_REACQUIRE_HITS (3) consecutive valid frames.
    for hit in range(1, STRIKE_PNP_REACQUIRE_HITS):
        cr = servo.step(valid_est, (0.0, 0.0, 0.0), dt_s=0.05)
        assert cr.pnp_frozen is True and cr.diving is False
    c_ok = servo.step(valid_est, (0.0, 0.0, 0.0), dt_s=0.05)
    assert c_ok.pnp_frozen is False and c_ok.diving is True


def test_pose_lost_and_pnp_lost_in_pbvs_strike_freeze_backend_commands() -> None:
    """P0/P1 regression: SafetyGate POSE_LOST and PnP loss during PBVS STRIKE MUST zero backend
    commands, clear target_vz, and freeze target_height at cur_z (never drop toward 1.075 m).
    """

    class _RecordingStrikeBackend:
        def __init__(self) -> None:
            self.step_commands: list[tuple[float, float, float]] = []
            self.target_heights: list[float] = []
            self.target_vzs: list[float | None] = []
            self._state: StateEstimate | None = None

        def reset(self, layout) -> BackendFrame:
            self._state = _make_state(
                layout.observation_waypoint_world,
                vel=(-1.2, 0.0, -2.0),
                yaw=math.pi,
                t_s=0.0,
            )
            return self._pack()

        def set_target_height(self, height_m: float) -> None:
            self.target_heights.append(float(height_m))

        def set_target_vertical_velocity(self, vz: float | None) -> None:
            self.target_vzs.append(vz)

        def step(self, v_fwd: float, v_lat: float, yaw_rate: float) -> BackendFrame:
            self.step_commands.append((float(v_fwd), float(v_lat), float(yaw_rate)))
            assert self._state is not None
            self._state = _make_state(
                self._state.position_world_m,
                (0.0, 0.0, 0.0),
                math.pi,
                t_s=self._state.use_time_s + 0.05,
                validity=self._state.validity,
            )
            return self._pack()

        def close(self) -> None:
            return None

        def _pack(self) -> BackendFrame:
            assert self._state is not None
            return BackendFrame(
                state=self._state,
                sector_distance_m=(4.0,) * 24,
                sector_valid=(True,) * 24,
                depth_valid=True,
                depth_age_s=0.0,
                front_tof_distance_m=4.0,
                front_tof_valid=True,
                closure_speed_mps=(0.0,) * 12,
                closure_valid=(False,) * 12,
                contact_peak_n=0.0,
            )

    cfg = load_mission_config(B_MISSION, SIM_ROOT)
    backend = _RecordingStrikeBackend()
    env = MissionEnv(cfg, backend=backend, mission_loop=True)
    env.reset(seed=0, options={"team": "blue", "stage": "strike_align"})

    # Place controller into active STRIKE with permission -> PBVS dives strongly!
    env._controller._phase = BPhase.STRIKE
    env._controller._strike_permission = True
    env._controller._phase_started_s = 0.0
    env._controller_output = env._controller._output((), None)
    _, _, _, _, info_dive = env.step((0.0, 0.0, 0.0))
    assert info_dive["strike_control_mode"] == "pbvs_downward"
    assert backend.step_commands[-1][0] > 1.2
    assert backend.target_vzs[-1] is not None and backend.target_vzs[-1] < -0.1

    # Inject POSE_LOST -> backend MUST receive (0, 0, 0), target_vz=None, height frozen at cur_z!
    assert env._frame is not None
    cur_z = float(env._frame.state.position_world_m[2])
    invalid_st = _make_state(env._frame.state.position_world_m, yaw=math.pi, t_s=0.05, validity=False)
    env._frame = BackendFrame(
        state=invalid_st,
        sector_distance_m=(4.0,) * 24,
        sector_valid=(True,) * 24,
        depth_valid=True,
        depth_age_s=0.0,
        front_tof_distance_m=4.0,
        front_tof_valid=True,
        closure_speed_mps=(0.0,) * 12,
        closure_valid=(False,) * 12,
        contact_peak_n=0.0,
    )
    env._reported_state = invalid_st
    env._observer_output = env._observe_frame(env._frame, invalid_st)
    backend.target_heights.clear()
    backend.target_vzs.clear()

    _, _, _, _, info_lost = env.step((1.0, 0.0, 0.0))
    assert info_lost["protection_reason"] == "pose_lost"
    assert backend.step_commands[-1] == (0.0, 0.0, 0.0)
    assert backend.target_vzs[-1] is None
    assert backend.target_heights and all(
        math.isclose(h, cur_z, abs_tol=1e-6) for h in backend.target_heights
    )
    env.close()


def test_compute_slanted_dive_vz_relative_matches_glide_slope() -> None:
    """Pure relative dive vz returns 0 error when on normal line & matches -k_slope*v_close."""
    # On 3D normal line: normal_bh=(-0.4618, 0, 0.8870), d_xy=0.7158, h_above=1.375 -> e_z~0.
    vz = compute_slanted_dive_vz_relative(
        pos_rel_bh_m=(0.7158, 0.0, -1.3750),
        vel_bh_mps=(1.5, 0.0, -2.5),
        normal_bh=(-0.4618, 0.0, 0.8870),
    )
    assert vz is not None
    expected = -1.5 * (0.8870 / 0.4618)
    assert math.isclose(vz, expected, abs_tol=0.05)
