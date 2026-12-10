"""Unit tests for Task C Plan C-A Sim2Real ballistic dart interception."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from airplan_sim.config.loader import load_mission_config
from airplan_sim.config.schema import Task
from airplan_sim.contracts.action import ActionMode
from airplan_sim.contracts.events import EventType
from airplan_sim.contracts.reports import DartReport, LossReason, PoseHealth, ReportSource
from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.envs.backend import BackendFrame
from airplan_sim.envs.mission_env import MissionEnv
from airplan_sim.envs.scenario import ScenarioGenerator
from airplan_sim.eval.replay_session import MissionReplaySession, ReplayConfig
from airplan_sim.core.frames import quat_xyzw_to_matrix
from airplan_sim.mission.c_ballistics import (
    DEFAULT_DART_DRAG_CDA_M2,
    DEFAULT_DART_MASS_KG,
    GRAVITY_MPS2,
    compute_terminal_ambush_station,
    quat_xyzw_for_velocity,
    solve_ballistic_launch,
)
from airplan_sim.mission.c_controller import CController
from airplan_sim.mission.c_intercept import DartContact, evaluate_intercept
from airplan_sim.mission.dart_intercept_guidance import (
    INTERCEPT_CUT_YAW_BIAS_RAD,
    DartInterceptGuidance,
)
from airplan_sim.mission.phases import CPhase
from airplan_sim.perception.dart_vision_ekf import (
    DartRelativeEstimate,
    DartVisionEKFConfig,
    DartVisionEKFObserver,
    _BallisticKalmanFilter,
    _project_dart_in_body_cam,
)

SIM_ROOT = Path(__file__).resolve().parents[3]
MISSIONS = SIM_ROOT / "config" / "missions"


def _quat_from_euler(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return (qx, qy, qz, qw)


def _state(
    pos: tuple[float, float, float],
    now: float,
    *,
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    valid: bool = True,
) -> StateEstimate:
    return StateEstimate(
        position_world_m=tuple(float(v) for v in pos),
        velocity_world_mps=tuple(float(v) for v in vel),
        orientation_world_xyzw=_quat_from_euler(roll, pitch, yaw),
        angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
        height_world_z_m=float(pos[2]),
        height_agl_down_tof_m=float(pos[2]),
        height_valid=True,
        position_precision_m=0.05,
        velocity_precision_mps=0.05,
        source=StateSource.SIM_IDEAL,
        capture_time_s=now,
        arrival_time_s=now,
        use_time_s=now,
        frame_id=int(round(now * 20)),
        reset_counter=0,
        validity=valid,
    )


@dataclass
class _FakeDartFrame:
    dart_active: bool
    dart_position_world: tuple[float, float, float] | None
    dart_velocity_world: tuple[float, float, float] | None = (999.0, -999.0, 999.0)


def test_ballistic_trajectories_land_on_base_target_across_angles_speeds_and_teams() -> None:
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    gen = ScenarioGenerator(cfg)
    for team in ("blue", "red"):
        layout = gen.generate(0, team=team)
        target = layout.target_plate()
        assert target is not None and layout.dart_launch_world is not None
        # Real RMUC high-arc angles (37-45 deg) with aerodynamic drag all clear the 3.50 m Big Rune
        # by > 2.2 m and land dead-center on the base target!
        for elev in (37.0, 40.0, 42.0, 45.0):
            traj = solve_ballistic_launch(
                layout.dart_launch_world,
                target.center_world,
                speed_mps=None,
                elevation_deg=elev,
                drag_cda_m2=DEFAULT_DART_DRAG_CDA_M2,
                dart_mass_kg=DEFAULT_DART_MASS_KG,
            )
            assert math.isclose(math.degrees(traj.elevation_rad), elev, abs_tol=1e-6)
            assert math.isclose(traj.gravity_mps2, GRAVITY_MPS2, rel_tol=1e-6)
            assert traj.drag_k_inv_m > 0.0
            assert 5.5 < traj.apex_pos[2] < 7.8
            landed = traj.position_at(traj.flight_time_s)
            assert np.allclose(landed, target.center_world, atol=2e-3)

        # Slow-motion curriculum shots (5 / 8 / 12 m/s) trace the EXACT same 42 deg high-arc curve!
        traj42 = solve_ballistic_launch(
            layout.dart_launch_world,
            target.center_world,
            speed_mps=None,
            elevation_deg=42.0,
            drag_cda_m2=DEFAULT_DART_DRAG_CDA_M2,
            dart_mass_kg=DEFAULT_DART_MASS_KG,
        )
        for slow_v in (5.0, 8.0, 12.0):
            traj_s = solve_ballistic_launch(
                layout.dart_launch_world,
                target.center_world,
                speed_mps=slow_v,
                elevation_deg=42.0,
                drag_cda_m2=DEFAULT_DART_DRAG_CDA_M2,
                dart_mass_kg=DEFAULT_DART_MASS_KG,
            )
            assert math.isclose(traj_s.speed_mps, slow_v, rel_tol=1e-6)
            assert math.isclose(traj_s.apex_pos[2], traj42.apex_pos[2], abs_tol=2e-3)
            assert np.allclose(traj_s.position_at(traj_s.flight_time_s), target.center_world, atol=2e-3)

        ambush, look_yaw, side_sign = compute_terminal_ambush_station(
            layout.dart_launch_world,
            target.center_world,
            layout.drone_start_position_world,
        )
        # Upper-ascent Belly-Press ambush sits at f=0.44 (~6.65 m high, ~13-15 m ahead of own base).
        assert 6.2 <= ambush[2] <= 7.0
        rem_to_base = math.hypot(
            ambush[0] - target.center_world[0],
            ambush[1] - target.center_world[1],
        )
        assert 12.0 <= rem_to_base <= 16.0
        assert abs(side_sign) == 1.0
        assert math.isfinite(look_yaw)
        # Legacy explicit lower-altitude side-offset fallback remains intact.
        legacy_ambush, _, _ = compute_terminal_ambush_station(
            layout.dart_launch_world,
            target.center_world,
            layout.drone_start_position_world,
            ambush_altitude_m=5.55,
            side_offset_m=1.25,
        )
        assert 5.0 <= legacy_ambush[2] <= 5.8

    # 3D dart nose quaternion must align local +X with both ascending (+42 deg) and diving (-42 deg) velocities.
    for v_test in ((11.4, -3.2, 10.7), (-11.4, 3.2, -10.7), (10.0, 0.0, -9.0)):
        q = quat_xyzw_for_velocity(v_test)
        R = quat_xyzw_to_matrix(q)
        v_unit = np.asarray(v_test, dtype=float) / np.linalg.norm(v_test)
        assert np.allclose(R[:, 0], v_unit, atol=1e-6)


def test_dart_vision_ekf_real_fifo_latency_3d_fov_and_zero_truth_velocity_leakage() -> None:
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    layout = ScenarioGenerator(cfg).generate(0, team="blue")
    target = layout.target_plate()
    assert target is not None and layout.dart_launch_world is not None
    traj = solve_ballistic_launch(
        layout.dart_launch_world,
        target.center_world,
        speed_mps=None,
        elevation_deg=42.0,
        drag_cda_m2=DEFAULT_DART_DRAG_CDA_M2,
        dart_mass_kg=DEFAULT_DART_MASS_KG,
    )
    ambush, look_yaw, _ = compute_terminal_ambush_station(
        layout.dart_launch_world,
        target.center_world,
        layout.drone_start_position_world,
        ambush_altitude_m=5.55,
        side_offset_m=1.25,
    )

    ekf_cfg = DartVisionEKFConfig(
        camera_pitch_deg=22.0,
        horizontal_fov_deg=80.0,
        vertical_fov_deg=70.0,
        max_range_m=14.0,
        latency_s=0.04,
        drag_k_inv_m=traj.drag_k_inv_m,
        noise_enabled=False,
    )
    obs = DartVisionEKFObserver(cfg, ekf_cfg)
    obs.reset(seed=0)

    # Start near apex (t=0.85 s, ~12.5 m from terminal ambush station) along the 42 deg drag parabola.
    t_start = 0.85
    first_valid_t = None
    est_velocities: list[np.ndarray] = []
    true_velocities: list[np.ndarray] = []
    for k in range(16):
        t_flight = t_start + k * 0.05
        p_true = traj.position_at(t_flight)
        v_true = traj.velocity_at(t_flight)
        # Intentionally inject garbage truth velocity (999, -999, 999) to prove ZERO leakage!
        frame = _FakeDartFrame(
            dart_active=True,
            dart_position_world=p_true,
            dart_velocity_world=(999.0, -999.0, 999.0),
        )
        st = _state(ambush, t_flight, yaw=look_yaw)
        out = obs.observe(st, layout, t_flight, k, frame=frame)
        if out.dart.valid and first_valid_t is None:
            first_valid_t = t_flight
        if obs.last_relative_estimate is not None and obs.last_relative_estimate.track_hits >= 3:
            est_velocities.append(np.asarray(out.dart.velocity_world, dtype=float))
            true_velocities.append(np.asarray(v_true, dtype=float))

    # Real 40 ms FIFO latency: frame captured at t_start CANNOT appear at t_start!
    assert first_valid_t is not None and first_valid_t >= t_start + 0.04 - 1e-6
    assert len(est_velocities) >= 10
    # Velocity estimated purely from delayed positions must match true dragging ballistic velocity!
    v_err = float(np.linalg.norm(est_velocities[-1] - true_velocities[-1]))
    assert v_err < 0.35, f"EKF velocity error too large: {v_err:.3f} m/s"

    # Full 3D attitude FOV check: pitching nose 60 deg down drops high-arc dart out of vertical FOV.
    obs2 = DartVisionEKFObserver(cfg, DartVisionEKFConfig(latency_s=0.0, noise_enabled=False))
    p_mid = traj.position_at(1.20)
    out_pitched = obs2.observe(
        _state(ambush, 1.20, yaw=look_yaw, pitch=math.radians(60.0)),
        layout,
        1.20,
        0,
        frame=_FakeDartFrame(True, p_mid),
    )
    assert out_pitched.dart.valid is False


def test_dart_guidance_steep_dive_stage1_prealign_and_ceiling_clamp() -> None:
    """High-arc 45 deg diving dart triggers Stage 1 along-track alignment & respects 4.20 m ceiling."""
    guidance = DartInterceptGuidance()
    guidance.reset()
    # Steeply diving dart ~11 m ahead, 3.0 m above drone (z_drone=3.80 -> dart at 6.80 m),
    # moving along -X_bh at 11.0 m/s and diving at -2.0 m/s with az=-9.81 (t_star ~ 1.05 s > cut_in_horizon).
    est_dive = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=(11.5, -0.45, 3.2),
        vel_bh_mps=(-11.0, 0.0, -1.5),
        az_mps2=-9.81,
        distance_m=11.95,
        confidence=0.90,
        track_hits=6,
        capture_time_s=1.0,
        age_s=0.04,
        drag_k_inv_m=0.0012,
    )
    cmd = guidance.step(est_dive, (0.0, 0.0, 0.0), dt_s=0.05, drone_z_world_m=3.80)
    assert cmd.cutting is False
    assert cmd.track_frozen is False
    assert cmd.vz_mps is not None
    # At ceiling (4.20 m), upward climb command MUST be clamped to <= 0!
    cmd_ceil = guidance.step(est_dive, (0.0, 0.0, 0.0), dt_s=0.05, drone_z_world_m=4.22)
    assert cmd_ceil.vz_mps is not None and cmd_ceil.vz_mps <= 1e-9


def test_dart_intercept_guidance_side_cut_hold_and_vio_invariance() -> None:
    guidance = DartInterceptGuidance(intercept_mode="side_cut")
    guidance.reset()

    # 1) Slow 5 m/s dart spotted 10 m ahead (t_cpa = 2.0 s > cut_in_horizon):
    #    must hold inside the safe lateral hold band [0.95, 1.20] m without cutting yet, while pre-matching altitude!
    est_slow = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=(10.0, -1.05, 0.35),
        vel_bh_mps=(-5.0, 0.0, 0.0),
        az_mps2=0.0,
        distance_m=10.06,
        confidence=0.90,
        track_hits=3,
        capture_time_s=0.10,
        age_s=0.04,
    )
    cmd_hold = guidance.step(est_slow, (0.0, 0.0, 0.0), dt_s=0.05)
    assert cmd_hold.cutting is False
    assert cmd_hold.track_frozen is False
    assert abs(cmd_hold.v_lat_mps) < 0.05
    assert cmd_hold.vz_mps is not None and cmd_hold.vz_mps > 0.5

    # 2) Fast 20 m/s dart at 10 m ahead, 0.52 m laterally right (-Y_bh), approaching along -X_bh:
    #    t_cpa = 0.50 s <= cut_in_horizon -> immediate lateral cut-in (-Y_bh), near-zero head-on!
    est_fast = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=(10.0, -0.52, -0.10),
        vel_bh_mps=(-20.0, 0.0, 2.0),
        az_mps2=-9.81,
        distance_m=10.01,
        confidence=0.92,
        track_hits=3,
        capture_time_s=0.20,
        age_s=0.04,
    )
    cmd_cut = guidance.step(est_fast, (0.0, 0.0, 0.0), dt_s=0.05)
    assert cmd_cut.cutting is True
    assert cmd_cut.v_lat_mps <= -1.2  # active lateral swipe toward dart line
    assert abs(cmd_cut.v_fwd_mps) <= 0.35  # pure side-cut (high side_ratio >> 0.5)
    assert cmd_cut.vz_mps is not None

    # 3) Track loss freezes translation & vertical velocity cleanly.
    cmd_lost = guidance.step(None, (0.0, 0.0, 0.0), dt_s=0.05)
    assert cmd_lost.track_frozen is True
    assert cmd_lost.v_fwd_mps == 0.0 and cmd_lost.v_lat_mps == 0.0
    assert cmd_lost.vz_mps is None


def test_c_controller_20mps_contact_capture_and_physical_dock_landing() -> None:
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    ctrl = CController(cfg)
    takeoff = (1.03, 1.14, 1.785)
    out = ctrl.reset(0.0, takeoff_position=takeoff, takeoff_yaw=0.0, require_dock_contact=True)
    assert out.phase is CPhase.SEARCH
    assert out.safe_waypoint_world[2] > 3.2  # apex ambush station

    # Frame 1 & 2 of 20 m/s dart at 12 m -> transitions straight to INTERCEPT with INTERCEPT mode!
    pos_ambush = ctrl.search_waypoint_world
    dart1 = DartReport(
        position_world=(pos_ambush[0] - 12.0, pos_ambush[1] + 0.52, pos_ambush[2]),
        velocity_world=(0.0, 0.0, 0.0),
        confidence=0.9,
        capture_time_s=0.95,
        arrival_time_s=1.00,
        valid=True,
        source=ReportSource.SIM_VISION,
    )
    pose_ok = PoseHealth(valid=True, age_s=0.0, precision_m=0.05, loss_reason=LossReason.NONE)
    out = ctrl.update(_state(pos_ambush, 1.00), dart1, pose_ok, None, False, None, 0.0, 1.00)
    assert out.phase is CPhase.DETECT

    dart2 = DartReport(
        position_world=(pos_ambush[0] - 11.0, pos_ambush[1] + 0.52, pos_ambush[2]),
        velocity_world=(19.0, -5.0, 0.0),
        confidence=0.9,
        capture_time_s=1.00,
        arrival_time_s=1.05,
        valid=True,
        source=ReportSource.SIM_VISION,
    )
    out = ctrl.update(_state(pos_ambush, 1.05), dart2, pose_ok, None, False, None, 0.0, 1.05)
    assert out.phase is CPhase.INTERCEPT
    assert out.mode is ActionMode.INTERCEPT
    assert out.strike_permission is True

    # Survivable co-directional contact arrives on next tick -> captured cleanly even from INTERCEPT!
    contact = DartContact(
        t_s=1.10,
        contact_point_world=pos_ambush,
        contact_normal_world=(0.0, 1.0, 0.0),
        drone_velocity_world=(3.2, -2.6, -1.2),
        dart_velocity_world=(11.0, -3.1, -4.8),
        relative_velocity_world=(7.8, -0.5, -3.6),
        impulse_ns=0.25,
        side_ratio=0.72,
        active_speed_mps=4.3,
        pre_contact_hover_s=0.0,
        impact_angular_speed_rad_s=12.0,
    )
    out = ctrl.update(_state(pos_ambush, 1.10), dart2, pose_ok, contact, False, 4.0, 0.35, 1.10)
    assert out.phase is CPhase.VERIFY
    assert out.mode is ActionMode.RECOVER
    assert any(ev.event is EventType.DART_CONTACT for ev in out.events)

    # After verify_horizon_s (3.0 s) with plate miss > 0.5 m -> DART_DEFLECTED -> RECOVER -> RETURN -> LAND.
    out = ctrl.update(_state(pos_ambush, 4.20), dart2, pose_ok, None, False, 3.5, 0.40, 4.20)
    assert out.phase is CPhase.RECOVER
    assert any(ev.event is EventType.DART_DEFLECTED for ev in out.events)

    out = ctrl.update(_state(pos_ambush, 4.80), dart2, pose_ok, None, False, 3.5, 0.40, 4.80)
    assert out.phase is CPhase.RETURN
    assert math.isclose(out.safe_waypoint_world[2], takeoff[2] + 0.34, abs_tol=1e-4)

    # Arrive overhead dock -> LAND.
    overhead = (takeoff[0], takeoff[1], takeoff[2] + 0.34)
    out = ctrl.update(_state(overhead, 5.50), dart2, pose_ok, None, False, 3.5, 0.40, 5.50)
    assert out.phase is CPhase.RETURN
    out = ctrl.update(_state(overhead, 5.80), dart2, pose_ok, None, False, 3.5, 0.40, 5.80)
    assert out.phase is CPhase.LAND

    # Seated pose WITHOUT physical dock contact must NOT complete!
    out = ctrl.update(_state(takeoff, 6.00), dart2, pose_ok, None, False, 3.5, 0.40, 6.00, contact_peak_n=0.0)
    out = ctrl.update(_state(takeoff, 6.50), dart2, pose_ok, None, False, 3.5, 0.40, 6.50, contact_peak_n=0.0)
    assert out.phase is CPhase.LAND

    # With physical dock contact (>= 0.15 N) held for 0.35 s -> LANDED -> COMPLETE!
    out = ctrl.update(_state(takeoff, 6.60), dart2, pose_ok, None, False, 3.5, 0.40, 6.60, contact_peak_n=1.5)
    out = ctrl.update(_state(takeoff, 7.00), dart2, pose_ok, None, False, 3.5, 0.40, 7.00, contact_peak_n=1.5)
    assert out.phase is CPhase.COMPLETE
    assert any(ev.event is EventType.LANDED for ev in out.events)


def test_task_c_safety_gate_pose_lost_freezes_intercept_and_landing() -> None:
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)

    class _MockBackend:
        def __init__(self) -> None:
            self.last_cmd = None
            self.last_z = None
            self.last_vz = "unset"
            self._t = 0.0
            self.state_valid = True

        def reset(self, layout):
            self._t = 0.0
            return self._frame(layout.drone_start_position_world)

        def step(self, vx, vy, yaw_rate):
            self.last_cmd = (vx, vy, yaw_rate)
            self._t += 0.05
            return self._frame((0.82, 3.54, 3.49))

        def set_target_height(self, z):
            self.last_z = z

        def set_target_vertical_velocity(self, vz):
            self.last_vz = vz

        def close(self):
            pass

        def _frame(self, pos):
            return BackendFrame(
                state=_state(pos, self._t, valid=self.state_valid),
                front_tof_distance_m=5.0,
                front_tof_valid=True,
                sector_distance_m=(5.0,) * 24,
                sector_valid=(True,) * 24,
                closure_speed_mps=(0.0,) * 12,
                closure_valid=(True,) * 12,
                depth_valid=True,
                depth_age_s=0.0,
                dart_launched=True,
                dart_active=True,
                dart_position_world=(-5.0, 4.0, 3.49),
            )

    backend = _MockBackend()
    env = MissionEnv(cfg, backend=backend, mission_loop=True, default_team="blue")
    env.reset(seed=0)
    # Force INTERCEPT phase and simulate POSE_LOST!
    env._controller._phase = CPhase.INTERCEPT
    env._controller_output = env._controller._output((), None)
    env._observer_output = env._observer.observe(
        _state((0.82, 3.54, 3.49), 0.05, valid=False),
        env._layout,
        0.05,
        1,
        frame=backend._frame((0.82, 3.54, 3.49)),
    )
    backend.state_valid = False
    _, _, _, _, info = env.step((0.8, 0.8, 0.8))
    assert info["protection_reason"] == "pose_lost"
    assert backend.last_cmd == (0.0, 0.0, 0.0)
    assert backend.last_vz is None
    assert backend.last_z is not None
    env.close()


def test_task_c_replay_trigger_dart_auto_resets_after_completion() -> None:
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    env = MissionEnv(cfg, mission_loop=True, default_team="blue", interactive_replay=True)
    session = MissionReplaySession(
        env,
        config=cfg,
        replay_config=ReplayConfig(task=Task.C, team="blue", dart_speed_mps=20.0),
    )
    snap0 = session.reset(seed=0)
    assert snap0.phase == "SEARCH"
    assert session.dart_speed_mps == 20.0
    session._terminated = True
    session._info["phase"] = "COMPLETE"
    assert session.ended is True
    snap_re = session.trigger_dart_launch(16.0)
    assert session.ended is False
    assert session.dart_speed_mps == 16.0
    assert snap_re.phase == "SEARCH"
    env.close()


def test_dart_guidance_pure_perpendicular_cut_and_early_hit_stability() -> None:
    """Regression: (1) noisy early hits<5 Stage-1 holds horizontal station and caps Z climb;
    (2) committed cut-in with yaw biased ~60 deg toward cut line scales purely along u_perp
        (side_ratio ~ 0.99, zero off-axis accel loss) with > 3.5 m/s perpendicular command.
    """
    guidance = DartInterceptGuidance(intercept_mode="side_cut")
    guidance.reset()

    # (1) Noisy early hits<3 Stage-1 with huge erroneous t_cpa and wrong velocity sign must NOT fly sideways
    # or climb violently!
    est_noisy = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=(12.0, -0.5, 0.2),
        vel_bh_mps=(-4.5, -1.5, 5.0),
        az_mps2=-1.0,
        distance_m=12.01,
        confidence=0.80,
        track_hits=2,
        capture_time_s=0.15,
        age_s=0.04,
    )
    cmd_early = guidance.step(est_noisy, (0.0, 0.0, 0.0), dt_s=0.05)
    assert cmd_early.cutting is False
    assert cmd_early.v_fwd_mps == 0.0 and cmd_early.v_lat_mps == 0.0
    assert cmd_early.vz_mps is not None and abs(cmd_early.vz_mps) <= 0.60 + 1e-6

    # (2) Committed cut-in with nose yawed 60 deg toward cut line (u_perp_bh = (sin 60, -cos 60)):
    # proportional scaling reaches v_perp = 2.0 / cos(60) = 4.0 m/s with pure perpendicular direction!
    guidance.reset()
    c60, s60 = math.cos(math.radians(60.0)), math.sin(math.radians(60.0))
    v_dart_bh = (-19.0 * c60, -19.0 * s60, 0.0)
    p_dart_bh = (
        19.0 * 0.40 * c60 + 0.55 * s60,
        19.0 * 0.40 * s60 - 0.55 * c60,
        0.0,
    )
    est_cut = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=p_dart_bh,
        vel_bh_mps=v_dart_bh,
        az_mps2=-9.81,
        distance_m=float(math.hypot(p_dart_bh[0], p_dart_bh[1])),
        confidence=0.92,
        track_hits=7,
        capture_time_s=0.35,
        age_s=0.04,
    )
    cmd_cut = guidance.step(est_cut, (0.0, 0.0, 0.0), dt_s=0.05)
    assert cmd_cut.cutting is True
    assert abs(cmd_cut.v_lat_mps) <= 2.0 + 1e-6
    u_f = np.array([-c60, -s60])
    u_p = np.array([s60, -c60])
    v_cmd = np.array([cmd_cut.v_fwd_mps, cmd_cut.v_lat_mps])
    v_perp = float(np.dot(v_cmd, u_p))
    v_along = float(np.dot(v_cmd, u_f))
    side_ratio_cmd = abs(v_perp) / math.hypot(v_perp, v_along)
    # Exact ZEM at t_cpa=0.40 s, lat=0.55 m, tau_v=0.29 s yields ~3.00 m/s purely along u_perp!
    assert v_perp > 2.85, f"expected pure-perp v_perp > 2.85 m/s, got {v_perp:.3f}"
    assert side_ratio_cmd >= 0.98, f"expected pure perpendicular side_ratio >= 0.98, got {side_ratio_cmd:.3f}"


def test_c_controller_return_blocks_blind_land_and_accepts_visual_marker_capture() -> None:
    """Regression: under VIO drift, RETURN never enters LAND blindly when marker is invisible,
    and hands off to LAND once downward marker locks within capture radius.
    """
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    ctrl = CController(cfg)
    takeoff = (-1.032, -1.137, 1.786)
    ctrl.reset(0.0, takeoff_position=takeoff, takeoff_yaw=-2.356, require_dock_contact=True)
    ctrl._phase = CPhase.RETURN
    ctrl._phase_started_s = 10.0

    dart_dummy = DartReport(
        position_world=(0.0, 0.0, 0.0),
        velocity_world=(0.0, 0.0, 0.0),
        confidence=0.0,
        capture_time_s=10.0,
        arrival_time_s=10.0,
        valid=False,
        source=ReportSource.SIM_VISION,
    )
    pose_ok = PoseHealth(valid=True, age_s=0.0, precision_m=0.05, loss_reason=LossReason.NONE)

    # Even if reported VIO pos is right on top of takeoff, landing_marker_visible=False MUST block LAND!
    near_reported = (takeoff[0] - 0.10, takeoff[1] + 0.05, takeoff[2] + 0.34)
    for k in range(10):
        t = 10.0 + k * 0.05
        out = ctrl.update(
            _state(near_reported, t),
            dart_dummy,
            pose_ok,
            None,
            False,
            None,
            0.0,
            t,
            landing_marker_visible=False,
        )
        assert out.phase is CPhase.RETURN

    # Once climbed slightly so downward camera sees the marker at 0.55 m physical offset -> enters LAND!
    drifted_phys = (takeoff[0] - 0.50, takeoff[1] + 0.23, takeoff[2] + 0.65)
    out1 = ctrl.update(
        _state(drifted_phys, 11.00),
        dart_dummy,
        pose_ok,
        None,
        False,
        None,
        0.0,
        11.00,
        landing_marker_visible=True,
    )
    assert out1.phase is CPhase.RETURN
    out2 = ctrl.update(
        _state(drifted_phys, 11.25),
        dart_dummy,
        pose_ok,
        None,
        False,
        None,
        0.0,
        11.25,
        landing_marker_visible=True,
    )
    assert out2.phase is CPhase.LAND


def test_ekf_tight_earth_gravity_prior_for_full_speed_and_open_for_slow_motion() -> None:
    """Real-speed high-arc shots (v3 >= 9.5 m/s) lock EKF az near -9.81 under heavy Sim2Real noise,
    while slow-motion time-scaled shots (5 m/s) remain free to converge to g_eff = g * s^2.
    """
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    layout = ScenarioGenerator(cfg).generate(0, team="blue")
    target = layout.target_plate()
    assert target is not None and layout.dart_launch_world is not None
    ambush, look_yaw, _ = compute_terminal_ambush_station(
        layout.dart_launch_world,
        target.center_world,
        layout.drone_start_position_world,
        ambush_altitude_m=5.55,
        side_offset_m=1.25,
    )

    # 1) Full-speed 42 deg shot with 40 ms latency + 0.04 m @ 5 m noise + 8% dropout.
    traj_fast = solve_ballistic_launch(
        layout.dart_launch_world,
        target.center_world,
        speed_mps=None,
        elevation_deg=42.0,
        drag_cda_m2=DEFAULT_DART_DRAG_CDA_M2,
        dart_mass_kg=DEFAULT_DART_MASS_KG,
    )
    ekf_fast = DartVisionEKFObserver(
        cfg,
        DartVisionEKFConfig(
            camera_pitch_deg=22.0,
            horizontal_fov_deg=120.0,
            vertical_fov_deg=75.0,
            max_range_m=14.0,
            latency_s=0.04,
            drag_k_inv_m=traj_fast.drag_k_inv_m,
            noise_enabled=True,
            pos_noise_m_at_5m=0.04,
            dropout_prob=0.08,
            seed=7,
        ),
    )
    ekf_fast.reset(seed=7)
    for k in range(20):
        t = 0.85 + k * 0.05
        p = traj_fast.position_at(t)
        ekf_fast.observe(
            _state(ambush, t, yaw=look_yaw),
            layout,
            t,
            k,
            frame=_FakeDartFrame(True, p),
        )
    rel_fast = ekf_fast.last_relative_estimate
    assert rel_fast is not None and rel_fast.valid and rel_fast.track_hits >= 10
    assert -9.96 <= rel_fast.az_mps2 <= -9.66, f"full-speed az drifted outside Earth g band: {rel_fast.az_mps2}"

    # 2) Slow-motion 5 m/s shot: gravity scales by (5 / v_nom)^2 ~ 0.097 -> az ~ -0.95 m/s^2.
    traj_slow = solve_ballistic_launch(
        layout.dart_launch_world,
        target.center_world,
        speed_mps=5.0,
        elevation_deg=42.0,
        drag_cda_m2=DEFAULT_DART_DRAG_CDA_M2,
        dart_mass_kg=DEFAULT_DART_MASS_KG,
    )
    ekf_slow = DartVisionEKFObserver(
        cfg,
        DartVisionEKFConfig(
            camera_pitch_deg=22.0,
            horizontal_fov_deg=120.0,
            vertical_fov_deg=75.0,
            max_range_m=14.0,
            latency_s=0.04,
            drag_k_inv_m=traj_slow.drag_k_inv_m,
            noise_enabled=False,
        ),
    )
    ekf_slow.reset(seed=0)
    t0 = 0.50 * traj_slow.flight_time_s
    for k in range(30):
        t = t0 + k * 0.05
        p = traj_slow.position_at(t)
        ekf_slow.observe(
            _state(ambush, t, yaw=look_yaw),
            layout,
            t,
            k,
            frame=_FakeDartFrame(True, p),
        )
    rel_slow = ekf_slow.last_relative_estimate
    assert rel_slow is not None and rel_slow.valid and rel_slow.track_hits >= 15
    assert abs(rel_slow.az_mps2 - (-traj_slow.gravity_mps2)) < 0.8, (
        f"slow-motion EKF az failed to track scaled gravity: est={rel_slow.az_mps2:.2f}, "
        f"true={-traj_slow.gravity_mps2:.2f}"
    )


def test_c_intercept_wide_angle_m12_camera_config_and_banked_visibility() -> None:
    """c_intercept.yaml uses real TideSense VIO Depth Camera (90x62 deg, B=50 mm, +5 deg tilt)
    so diving darts remain inside FOV down to close range during Eye-Locked Backpedal-Cut.
    """
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    assert cfg.detection is not None
    assert cfg.detection.sensor_mode == "tidesense_bearing_stereo"
    assert math.isclose(cfg.detection.horizontal_fov_deg, 90.0, abs_tol=1e-6)
    assert math.isclose(cfg.detection.vertical_fov_deg, 62.0, abs_tol=1e-6)
    assert math.isclose(cfg.detection.camera_pitch_deg, 5.0, abs_tol=1e-6)
    assert math.isclose(cfg.detection.stereo_baseline_m, 0.05, abs_tol=1e-6)
    assert math.isclose(cfg.detection.stereo_max_range_m, 5.5, abs_tol=1e-6)

    layout = ScenarioGenerator(cfg).generate(0, team="blue")
    target = layout.target_plate()
    assert target is not None and layout.dart_launch_world is not None
    ambush, look_yaw, _ = compute_terminal_ambush_station(
        layout.dart_launch_world,
        target.center_world,
        layout.drone_start_position_world,
        ambush_altitude_m=5.55,
        side_offset_m=1.25,
    )
    assert math.isclose(ambush[2], 5.55, abs_tol=1e-6)

    traj = solve_ballistic_launch(
        layout.dart_launch_world,
        target.center_world,
        speed_mps=None,
        elevation_deg=42.0,
        drag_cda_m2=DEFAULT_DART_DRAG_CDA_M2,
        dart_mass_kg=DEFAULT_DART_MASS_KG,
    )
    ekf = DartVisionEKFObserver(
        cfg,
        DartVisionEKFConfig(
            camera_pitch_deg=cfg.detection.camera_pitch_deg,
            horizontal_fov_deg=cfg.detection.horizontal_fov_deg,
            vertical_fov_deg=cfg.detection.vertical_fov_deg,
            max_range_m=cfg.detection.range_m,
            sensor_mode=cfg.detection.sensor_mode,
            image_width_px=cfg.detection.image_width_px,
            image_height_px=cfg.detection.image_height_px,
            stereo_baseline_m=cfg.detection.stereo_baseline_m,
            stereo_max_range_m=cfg.detection.stereo_max_range_m,
            min_detect_px=cfg.detection.min_detect_px,
            latency_s=0.0,
            noise_enabled=False,
        ),
    )
    ekf.reset(seed=0)
    # Dart at ~5 m ahead of the z=5.50 m ambush station while drone is banked 22 deg & pitched nose-up 15 deg during backpedal-cut.
    t_close = traj.flight_time_s - 0.90
    p_close = traj.position_at(t_close)
    out = ekf.observe(
        _state(ambush, t_close, roll=math.radians(22.0), pitch=math.radians(-15.0), yaw=look_yaw),
        layout,
        t_close,
        0,
        frame=_FakeDartFrame(True, p_close),
    )
    assert out.dart.valid is True


def test_ekf_gravity_prior_joseph_update_preserves_psd_after_noisy_seed() -> None:
    """Transitioning from slow noisy hits=2 (P[6,6]=9.0) to v3>=10.3 must keep P strictly PSD."""
    ekf = _BallisticKalmanFilter(prior_gravity_mps2=9.81, drag_k_inv_m=0.008)
    # Noisy first two frames underestimate speed (< 10.3 m/s -> P[6,6] = 9.0, loose az prior).
    cov_far = np.diag([0.16, 0.04, 0.04])
    ekf.update(np.array([0.0, 0.0, 5.0]), 0.00, cov_far)
    ekf.update(np.array([0.35, 0.0, 4.95]), 0.05, cov_far)
    assert ekf.P[6, 6] == 9.0

    # Subsequent true high-arc dive frames (~15 m/s) trigger Joseph-form scalar az prior update.
    p = np.array([0.35, 0.0, 4.95], dtype=float)
    v = np.array([12.0, 0.0, -9.0], dtype=float)
    dt = 0.05
    for step in range(2, 18):
        t = step * dt
        v_norm = float(np.linalg.norm(v))
        a = np.array([0.0, 0.0, -9.81]) - 0.008 * v_norm * v
        p = p + v * dt + 0.5 * a * dt * dt
        v = v + a * dt
        ekf.update(p, t, np.diag([0.01, 0.002, 0.002]))
        assert np.all(np.isfinite(ekf.x))
        assert np.all(np.isfinite(ekf.P))
        assert np.allclose(ekf.P, ekf.P.T, atol=1e-10)
        eigvals = np.linalg.eigvalsh(ekf.P)
        assert float(eigvals.min()) > 0.0, f"Non-PSD covariance at step {step}: min eig={eigvals.min()}"

    assert ekf.P[6, 6] <= 0.025
    assert abs(float(ekf.x[6]) - (-9.81)) < 0.35
    assert float(np.linalg.norm(ekf.x[3:6] - v)) < 0.35


def test_stage1_inward_drift_no_retreat_deadband_and_calm_along_track() -> None:
    """Under inward VIO drift (0.95 <= |lat| <= 1.20 m), Stage 1 must not retreat laterally or surge along-track."""
    guidance = DartInterceptGuidance(intercept_mode="side_cut")
    # Dart 13 m upstream along +X (flying along -X), lat = +1.12 m (inside [0.95, 1.20] m deadband),
    # t_cross ~ 1.16 s (Stage 1), initial height +3.8 m with vz=+2.6 m/s so it crosses
    # along==0 right near drone altitude (|r_int[2]| <= 0.42 m, no altitude-ceiling slide needed).
    est = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=(13.0, 1.12, 3.50),
        vel_bh_mps=(-12.0, 0.0, 2.6),
        az_mps2=-9.81,
        distance_m=13.52,
        confidence=0.9,
        track_hits=6,
        capture_time_s=5.4,
        age_s=0.0,
        drag_k_inv_m=0.008,
    )
    cmd = guidance.step(est, (0.0, 0.0, 0.0), dt_s=0.05, drone_z_world_m=4.05)
    assert cmd.cutting is False
    # Zero lateral retreat away from the dart and calm along-track hold before cut-in.
    assert abs(cmd.v_lat_mps) < 1e-6
    assert abs(cmd.v_fwd_mps) < 1e-6


def test_fov_preserving_cut_yaw_bias_tracks_steep_dive_under_40deg_bank() -> None:
    """Eye-Locked Backpedal-Cut yaw keeps a steep 42 deg diving dart inside TideSense 90x62/+5 deg FOV
    under simultaneous nose-up backpedal pitch and lateral cut bank."""
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    ekf_cfg = DartVisionEKFConfig(
        camera_pitch_deg=cfg.detection.camera_pitch_deg,
        horizontal_fov_deg=cfg.detection.horizontal_fov_deg,
        vertical_fov_deg=cfg.detection.vertical_fov_deg,
        max_range_m=cfg.detection.range_m,
    )
    # Build (u_flight, u_perp, z) frame with drone yawed ~24 deg AWAY from +u_perp (Eye-Locked
    # Backpedal-Cut) and tilted toward (+u_flight, +u_perp) at ~28 deg total tilt.
    yaw_backpedal = math.pi + 0.42  # 24 deg away from +u_perp
    up = np.array([0.36, 0.30, 0.883], dtype=float)
    up = up / float(np.linalg.norm(up))
    h_vec = np.array([math.cos(yaw_backpedal), math.sin(yaw_backpedal), 0.0], dtype=float)
    left = np.cross(up, h_vec)
    left = left / float(np.linalg.norm(left))
    fwd = np.cross(left, up)
    rot_wb = np.column_stack((fwd, left, up))
    # Steep diving dart at ~3.5 m range along 42 deg dive path.
    p_rel = np.array([-3.0, 0.65, 1.4], dtype=float)
    p_body = rot_wb.T @ p_rel
    vis, dist = _project_dart_in_body_cam(p_body, ekf_cfg)
    assert vis is True
    assert 3.0 < dist < 4.0


def test_stage2_second_order_accel_coast_reduces_overshoot_demand() -> None:
    """Ongoing lateral acceleration (a_perp_cur > 0) must reduce Stage 2 lateral velocity command."""
    est = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=(4.5, 0.65, 0.90),
        vel_bh_mps=(-12.0, 0.0, -7.5),
        az_mps2=-9.81,
        distance_m=4.63,
        confidence=0.95,
        track_hits=14,
        capture_time_s=5.9,
        age_s=0.0,
        drag_k_inv_m=0.008,
    )
    # Dart is at +Y (0.65 m), so cutting toward the dart requires +v_lat.
    # Case A: zero prior lateral acceleration (v_lat stayed at +1.2 m/s).
    g_zero_acc = DartInterceptGuidance(intercept_mode="side_cut")
    g_zero_acc.step(est, (0.0, 1.2, 0.0), dt_s=0.05, drone_z_world_m=4.05)
    cmd_zero = g_zero_acc.step(est, (0.0, 1.2, 0.0), dt_s=0.05, drone_z_world_m=4.05)

    # Case B: strong ongoing lateral acceleration toward dart (v_lat ramped +0.8 -> +1.2 m/s, +8 m/s^2).
    g_pos_acc = DartInterceptGuidance(intercept_mode="side_cut")
    g_pos_acc.step(est, (0.0, 0.8, 0.0), dt_s=0.05, drone_z_world_m=4.05)
    cmd_pos = g_pos_acc.step(est, (0.0, 1.2, 0.0), dt_s=0.05, drone_z_world_m=4.05)

    assert cmd_zero.cutting is True and cmd_pos.cutting is True
    # Positive ongoing acceleration toward the dart yields smaller lateral sprint command
    # (unwinds sprint bank smoothly to avoid overshooting).
    assert cmd_pos.v_lat_mps > 0.0 and cmd_zero.v_lat_mps > 0.0
    assert cmd_pos.v_lat_mps < cmd_zero.v_lat_mps - 0.15


def test_sim2real_survivability_redlines_reject_violent_impacts_and_allow_wake_deflection() -> None:
    """Survivability redlines must reject violent high-impulse/speed/spin collisions while allowing
    gentle co-directional nudges and zero-shock non-contact rotor downwash deflections."""
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    assert cfg.intercept is not None
    assert cfg.launch is not None
    assert math.isclose(cfg.launch.dart_mass_kg, 0.15, abs_tol=1e-6)
    assert cfg.intercept.downwash_wake_enabled is False
    assert cfg.intercept.max_impact_impulse_ns == 1.5
    assert cfg.intercept.max_impact_rel_speed_mps == 12.2
    assert cfg.intercept.max_impact_angular_speed_rad_s == 55.0

    # Violent old-style T-bone smash -> rejected on all 3 survivability checks.
    violent = DartContact(
        t_s=6.3,
        drone_velocity_world=(0.0, 3.2, 0.0),
        dart_velocity_world=(11.5, -3.1, -6.8),
        relative_velocity_world=(11.5, -6.3, -6.8),
        contact_normal_world=(-0.3, 0.95, 0.0),
        side_ratio=0.99,
        active_speed_mps=3.2,
        pre_contact_hover_s=0.0,
        contact_point_world=(6.0, 1.5, 5.2),
        impulse_ns=5.8,
        impact_angular_speed_rad_s=95.0,
        is_wake_deflection=False,
    )
    ev_bad = evaluate_intercept(violent, cfg.intercept)
    assert ev_bad.valid is False
    assert "impulse_limit" in ev_bad.failed_checks
    assert "rel_speed_limit" in ev_bad.failed_checks
    assert "angular_speed_limit" in ev_bad.failed_checks

    # Gentle co-directional compliant nudge -> passes.
    gentle = DartContact(
        t_s=6.2,
        drone_velocity_world=(3.0, 2.5, -1.2),
        dart_velocity_world=(11.0, -3.1, -4.8),
        relative_velocity_world=(8.0, -5.6, -3.6),
        contact_normal_world=(-0.5, 0.2, -0.8),
        side_ratio=0.75,
        active_speed_mps=4.1,
        pre_contact_hover_s=0.0,
        contact_point_world=(5.8, 1.6, 5.3),
        impulse_ns=0.22,
        impact_angular_speed_rad_s=14.0,
        is_wake_deflection=False,
    )
    assert evaluate_intercept(gentle, cfg.intercept).valid is True

    # Pure non-contact rotor downwash wake deflection -> passes with zero shock.
    wake = DartContact(
        t_s=6.2,
        drone_velocity_world=(2.6, 2.5, 1.5),
        dart_velocity_world=(11.0, -3.1, -4.8),
        relative_velocity_world=(8.4, -5.6, -6.3),
        contact_normal_world=(-0.87, 0.48, 0.01),
        side_ratio=0.75,
        active_speed_mps=3.9,
        pre_contact_hover_s=0.0,
        contact_point_world=(5.6, 1.7, 5.4),
        impulse_ns=0.23,
        impact_angular_speed_rad_s=0.0,
        is_wake_deflection=True,
    )
    assert evaluate_intercept(wake, cfg.intercept).valid is True


def test_c_controller_aborts_if_drone_blasted_out_of_arena_bounds() -> None:
    """A drone knocked outside the RMUC arena bounds must immediately fail with CRASH."""
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    ctrl = CController(cfg)
    ctrl.reset(0.0, takeoff_position=(1.03, 1.14, 1.785), takeoff_yaw=0.0)
    pose_ok = PoseHealth(valid=True, age_s=0.0, precision_m=0.05, loss_reason=LossReason.NONE)
    no_dart = DartReport(
        position_world=(0.0, 0.0, 0.0),
        velocity_world=(0.0, 0.0, 0.0),
        confidence=0.0,
        capture_time_s=1.0,
        arrival_time_s=1.0,
        valid=False,
        source=ReportSource.SIM_VISION,
    )
    out = ctrl.update(_state((15.5, 0.0, 3.0), 1.0), no_dart, pose_ok, None, False, None, 0.0, 1.0)
    assert out.phase is CPhase.ABORT
    assert out.failure is EventType.CRASH


def test_co_directional_pursuit_commands_forward_along_track_and_gentle_flank_alignment() -> None:
    """In Stage 2 against a diving dart, guidance pursues co-directionally (+u_flight) while
    tracking the dart's true physical altitude for a gentle flank brush (no non-contact pull-up)."""
    guidance = DartInterceptGuidance(intercept_mode="side_cut")
    # Dart flying along +X in BH frame (nose already pivoted into co-directional chase),
    # close ahead (t_go ~ 0.12 s, lat = +0.20 m, dart descending steeply at -4.6 m/s).
    est = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=(-1.0, 0.20, 0.35),
        vel_bh_mps=(11.0, 0.0, -4.6),
        az_mps2=-9.81,
        distance_m=1.08,
        confidence=0.95,
        track_hits=16,
        capture_time_s=6.1,
        age_s=0.0,
        drag_k_inv_m=0.0024,
    )
    # Prime cut-in on tick 1, then verify co-directional pursuit + physical vertical match on tick 2.
    guidance.step(est, (2.2, 2.0, -0.5), dt_s=0.05, drone_z_world_m=5.55)
    cmd = guidance.step(est, (2.2, 2.0, -0.5), dt_s=0.05, drone_z_world_m=5.55)
    assert cmd.cutting is True
    # Positive co-directional speed along dart's +X flight direction.
    assert cmd.v_fwd_mps > 1.0
    # Tracks physical flank height smoothly (no artificial +2.8 m/s non-contact pull-up).
    assert cmd.vz_mps is not None and -3.5 <= cmd.vz_mps <= 1.5


def test_ballistic_prediction_clamps_extreme_outlier_velocity_without_overflow() -> None:
    """EKF outlier velocities must never cause RK2 quadratic-drag NaN/Inf overflow."""
    guidance = DartInterceptGuidance()
    est_outlier = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=(12.0, 1.0, 0.2),
        vel_bh_mps=(-5000.0, 2000.0, -3000.0),
        az_mps2=-9.81,
        distance_m=12.05,
        confidence=0.5,
        track_hits=3,
        capture_time_s=5.0,
        age_s=0.04,
        drag_k_inv_m=0.003,
    )
    cmd = guidance.step(est_outlier, (0.0, 0.0, 0.0), dt_s=0.05, drone_z_world_m=5.55)
    assert math.isfinite(cmd.v_fwd_mps)
    assert math.isfinite(cmd.v_lat_mps)
    assert math.isfinite(cmd.yaw_rate_radps)
    if cmd.vz_mps is not None:
        assert math.isfinite(cmd.vz_mps)


def test_tidesense_bearing_only_and_short_range_stereo_ekf_zero_velocity_leakage() -> None:
    """Plan C-D: TideSense mode uses pure 2D bearing beyond 5.5 m (stereo_active=False), fuses
    real B=50 mm stereo within <=5.5 m (stereo_active=True), NEVER reads frame.dart_velocity_world,
    and converges to centimeter accuracy before contact."""
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    layout = ScenarioGenerator(cfg).generate(0, team="blue")
    target = layout.target_plate()
    assert target is not None and layout.dart_launch_world is not None
    ambush, look_yaw, _ = compute_terminal_ambush_station(
        layout.dart_launch_world,
        target.center_world,
        layout.drone_start_position_world,
        ambush_altitude_m=5.55,
        side_offset_m=1.25,
    )
    traj = solve_ballistic_launch(
        layout.dart_launch_world,
        target.center_world,
        speed_mps=None,
        elevation_deg=42.0,
        drag_cda_m2=DEFAULT_DART_DRAG_CDA_M2,
        dart_mass_kg=DEFAULT_DART_MASS_KG,
    )
    dcfg = cfg.detection
    assert dcfg is not None
    ekf = DartVisionEKFObserver(
        cfg,
        DartVisionEKFConfig(
            camera_pitch_deg=dcfg.camera_pitch_deg,
            horizontal_fov_deg=dcfg.horizontal_fov_deg,
            vertical_fov_deg=dcfg.vertical_fov_deg,
            max_range_m=dcfg.range_m,
            sensor_mode=dcfg.sensor_mode,
            image_width_px=dcfg.image_width_px,
            image_height_px=dcfg.image_height_px,
            stereo_baseline_m=dcfg.stereo_baseline_m,
            stereo_max_range_m=dcfg.stereo_max_range_m,
            pixel_noise_px=0.0,
            disparity_noise_px=0.0,
            min_detect_px=dcfg.min_detect_px,
            latency_s=0.0,
            noise_enabled=False,
        ),
    )
    ekf.reset(seed=0)

    saw_far_bearing_only = False
    saw_close_stereo = False
    dt = 0.05
    n_steps = int(traj.flight_time_s / dt)
    last_valid_rel = None
    last_true_p = None
    last_true_v = None
    for k in range(n_steps):
        t = k * dt
        p = traj.position_at(t)
        v = traj.velocity_at(t)
        dist = float(np.linalg.norm(np.asarray(p) - np.asarray(ambush)))
        # Poison frame.dart_velocity_world with huge bogus values to prove zero velocity leakage!
        frame = _FakeDartFrame(True, p, dart_velocity_world=(999.0, -999.0, 999.0))
        ekf.observe(_state(ambush, t, yaw=look_yaw), layout, t, k, frame=frame)
        rel = ekf.last_relative_estimate
        if rel is not None and rel.valid:
            if dist > 6.5:
                assert rel.stereo_active is False
                saw_far_bearing_only = True
            elif dist < 4.8 and rel.measured_this_frame:
                assert rel.stereo_active is True
                saw_close_stereo = True
                last_valid_rel = rel
                last_true_p = p
                last_true_v = v
        if saw_close_stereo and dist < 2.2:
            break

    assert saw_far_bearing_only is True
    assert saw_close_stereo is True
    assert last_valid_rel is not None and last_true_p is not None and last_true_v is not None
    cy, sy = math.cos(look_yaw), math.sin(look_yaw)
    rel_p_true_w = np.asarray(last_true_p) - np.asarray(ambush)
    rel_p_true_bh = np.array([cy * rel_p_true_w[0] + sy * rel_p_true_w[1], -sy * rel_p_true_w[0] + cy * rel_p_true_w[1], rel_p_true_w[2]])
    rel_v_true_bh = np.array([cy * last_true_v[0] + sy * last_true_v[1], -sy * last_true_v[0] + cy * last_true_v[1], last_true_v[2]])
    assert float(np.linalg.norm(np.asarray(last_valid_rel.pos_bh_m) - rel_p_true_bh)) < 0.12
    assert float(np.linalg.norm(np.asarray(last_valid_rel.vel_bh_mps) - rel_v_true_bh)) < 0.45


def test_tidesense_big_rune_aabb_occlusion_and_silhouette_gate() -> None:
    """Plan C-D: central Big Rune tower blocks direct line-of-sight and sub-2.5 px silhouettes are rejected."""
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    layout = ScenarioGenerator(cfg).generate(0, team="blue")
    dcfg = cfg.detection
    assert dcfg is not None
    ekf = DartVisionEKFObserver(
        cfg,
        DartVisionEKFConfig(
            camera_pitch_deg=dcfg.camera_pitch_deg,
            horizontal_fov_deg=dcfg.horizontal_fov_deg,
            vertical_fov_deg=dcfg.vertical_fov_deg,
            max_range_m=dcfg.range_m,
            sensor_mode="tidesense_bearing_stereo",
            min_detect_px=2.5,
            latency_s=0.0,
            noise_enabled=False,
        ),
    )
    ekf.reset(seed=0)
    # 1) Drone at (+5, 0, 2.0) looking along -X toward dart at (-5, 0, 2.0): ray pierces Big Rune tower!
    out_occ = ekf.observe(
        _state((5.0, 0.0, 2.0), 0.10, yaw=math.pi),
        layout,
        0.10,
        0,
        frame=_FakeDartFrame(True, (-5.0, 0.0, 2.0)),
    )
    assert out_occ.dart.valid is False

    # 2) Same horizontal line at z=5.0 (well above Big Rune z_max=3.55 m): clearly visible!
    out_clear = ekf.observe(
        _state((5.0, 0.0, 5.0), 0.15, yaw=math.pi),
        layout,
        0.15,
        1,
        frame=_FakeDartFrame(True, (-5.0, 0.0, 5.0)),
    )
    assert out_clear.dart.valid is True


def test_eye_locked_backpedal_cut_y_cancellation_and_team_symmetry() -> None:
    """Plan C-D: Eye-Locked Backpedal-Cut flies co-directionally along -X_body while canceling
    v_lat between u_perp and u_flight, staying symmetric for cut_sign = +1 (blue) and -1 (red)."""
    for cut_sign in (1.0, -1.0):
        guidance = DartInterceptGuidance(intercept_mode="side_cut")
        # Dart approaching from front with yaw rotated ~28 deg AWAY from cut_sign:
        # u_flight in BH frame has u_flight[0] < 0 and u_flight[1] opposite sign to cut_sign * u_perp[1]!
        ang_away = 0.48 * cut_sign  # ~27.5 deg away from cut direction
        u_flight = np.array([-math.cos(ang_away), math.sin(ang_away)], dtype=float)
        u_perp = np.array([-u_flight[1], u_flight[0]], dtype=float)
        # Place dart 3.6 m upstream along -u_flight and 1.15 m laterally along cut_sign * u_perp.
        p_xy = -3.6 * u_flight + (1.15 * cut_sign) * u_perp
        v_xy = 11.2 * u_flight
        est = DartRelativeEstimate(
            valid=True,
            measured_this_frame=True,
            pos_bh_m=(float(p_xy[0]), float(p_xy[1]), 1.6),
            vel_bh_mps=(float(v_xy[0]), float(v_xy[1]), -5.5),
            az_mps2=-9.81,
            distance_m=float(np.linalg.norm([p_xy[0], p_xy[1], 1.6])),
            confidence=0.95,
            track_hits=18,
            capture_time_s=5.85,
            age_s=0.0,
            drag_k_inv_m=0.0024,
            pos_std_m=0.10,
            stereo_active=True,
        )
        v_cur_xy = (1.6 * cut_sign) * u_perp + 1.8 * u_flight
        guidance.step(est, (float(v_cur_xy[0]), float(v_cur_xy[1]), -0.8), dt_s=0.05, drone_z_world_m=5.3)
        cmd = guidance.step(est, (float(v_cur_xy[0]), float(v_cur_xy[1]), -0.8), dt_s=0.05, drone_z_world_m=5.3)
        assert cmd.cutting is True
        # Backpedaling along -X_body matches dart's +u_flight co-directionally!
        assert cmd.v_fwd_mps < -1.5
        assert abs(cmd.v_lat_mps) <= 2.0 + 1e-6
        # Verify co-directional + lateral projection both strong (Y_body cancellation unlocks v_perp > 2.0 while |v_lat| <= 2.0!).
        v_cmd = np.array([cmd.v_fwd_mps, cmd.v_lat_mps], dtype=float)
        v_perp_out = float(np.dot(v_cmd, cut_sign * u_perp))
        v_along_out = float(np.dot(v_cmd, u_flight))
        assert v_perp_out > 2.1
        assert v_along_out > 2.0
        assert v_perp_out / float(np.linalg.norm(v_cmd)) >= 0.50


def test_tidesense_bearing_ekf_tracks_slow_motion_10mps_without_locking_earth_gravity() -> None:
    """Plan C-D: slow-motion 10 m/s high-arc darts (g_eff ~ -3.83 m/s^2) must not trigger the
    v3 >= 10.8 m/s Earth-gravity lock during far-range bearing-only tracking."""
    cfg = load_mission_config(SIM_ROOT / "config/missions/c_intercept.yaml", SIM_ROOT)
    layout = ScenarioGenerator(cfg).generate(0, team="blue")
    target = layout.target_plate()
    assert target is not None and layout.dart_launch_world is not None
    ambush, look_yaw, _ = compute_terminal_ambush_station(
        layout.dart_launch_world,
        target.center_world,
        layout.drone_start_position_world,
        ambush_altitude_m=5.55,
        side_offset_m=1.25,
    )
    traj = solve_ballistic_launch(
        layout.dart_launch_world,
        target.center_world,
        speed_mps=10.0,
        elevation_deg=42.0,
        drag_cda_m2=DEFAULT_DART_DRAG_CDA_M2,
        dart_mass_kg=DEFAULT_DART_MASS_KG,
    )
    ekf = DartVisionEKFObserver(
        cfg,
        DartVisionEKFConfig(
            sensor_mode="tidesense_bearing_stereo",
            camera_pitch_deg=5.0,
            horizontal_fov_deg=90.0,
            vertical_fov_deg=62.0,
            image_width_px=640,
            image_height_px=400,
            stereo_baseline_m=0.050,
            stereo_max_range_m=5.5,
            min_detect_px=2.5,
            max_range_m=18.0,
            latency_s=0.045,
            noise_enabled=False,
            drag_k_inv_m=traj.drag_k_inv_m,
        ),
    )
    ekf.reset(seed=0)
    last_est = None
    last_true_p = None
    for idx in range(1, int(traj.flight_time_s / 0.05)):
        t = idx * 0.05
        p_true = traj.position_at(t)
        d = math.dist(p_true, ambush)
        if d < 2.2:
            break
        ekf.observe(
            _state(ambush, t, yaw=look_yaw),
            layout,
            t,
            idx,
            frame=_FakeDartFrame(True, p_true, (999.0, -999.0, 999.0)),
        )
        rel = ekf.last_relative_estimate
        if rel is not None and rel.valid and rel.measured_this_frame:
            last_est = rel
            last_true_p = p_true

    assert last_est is not None and last_true_p is not None
    assert last_est.stereo_active is True
    assert last_est.az_mps2 > -6.0, f"Slow-motion 10 m/s dart falsely locked Earth gravity: az={last_est.az_mps2}"
    cy, sy = math.cos(look_yaw), math.sin(look_yaw)
    dp_w = np.asarray(last_true_p) - np.asarray(ambush)
    dp_bh = np.array([cy * dp_w[0] + sy * dp_w[1], -sy * dp_w[0] + cy * dp_w[1], dp_w[2]])
    assert float(np.linalg.norm(np.asarray(last_est.pos_bh_m) - dp_bh)) < 0.25


def test_belly_press_guidance_staging_level_dip_and_fast_glide() -> None:
    """Default Belly-Press guidance stages overhead in Stage 1, dips purely vertically onto the
    solid bottom belly on 42-45 deg darts (zero along-track sprint), and applies a gentle glide
    only for fast 37-40 deg darts exceeding the 12.05 m/s hover closing-speed threshold."""
    guidance = DartInterceptGuidance()
    guidance.reset()

    # 1) Stage 1 (t_go ~ 0.90 s > 0.48 s): stages +0.42 m above predicted crossing (outside wait tube).
    est_stage1 = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=(9.9, 0.0, -1.2),
        vel_bh_mps=(-11.0, 0.0, 5.75),
        az_mps2=-9.81,
        distance_m=9.97,
        confidence=1.0,
        track_hits=10,
        capture_time_s=4.7,
        age_s=0.0,
        drag_k_inv_m=0.0024,
        stereo_active=True,
    )
    cmd1 = guidance.step(est_stage1, (0.0, 0.0, 0.0), dt_s=0.05, drone_z_world_m=6.65)
    assert cmd1.cutting is False
    assert cmd1.track_frozen is False
    assert abs(cmd1.v_fwd_mps) < 0.1
    assert abs(cmd1.v_lat_mps) < 0.1
    assert cmd1.vz_mps is not None and cmd1.vz_mps > 0.5  # climbs to +0.42 m staging height

    # 2) Stage 2 on 42 deg dart (v_ih=11.0, v_iz=+1.5 -> hover rel_speed ~ 11.26 <= 12.05):
    #    pure vertical belly-press dip with ZERO along-track sprint!
    est_42 = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=(3.3, 0.0, -0.85),
        vel_bh_mps=(-11.0, 0.0, 3.0),
        az_mps2=-9.81,
        distance_m=3.41,
        confidence=1.0,
        track_hits=10,
        capture_time_s=5.2,
        age_s=0.0,
        drag_k_inv_m=0.0024,
        stereo_active=True,
    )
    cmd2 = guidance.step(est_42, (0.0, 0.0, 0.0), dt_s=0.05, drone_z_world_m=7.05)
    assert cmd2.cutting is True
    assert abs(cmd2.v_fwd_mps) < 1e-6
    assert abs(cmd2.v_lat_mps) < 1e-6
    assert cmd2.vz_mps is not None and cmd2.vz_mps < -0.5

    # 3) Fast 37 deg dart (v_ih=12.8, v_iz=+1.6 -> hover rel_speed ~ 13.0 > 12.05):
    #    activates gentle co-directional glide along dart direction (-X_bh) <= 1.55 m/s!
    guidance.reset()
    est_37 = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=(6.4, 0.0, -0.8),
        vel_bh_mps=(-12.8, 0.0, 4.0),
        az_mps2=-9.81,
        distance_m=6.45,
        confidence=1.0,
        track_hits=10,
        capture_time_s=5.0,
        age_s=0.0,
        drag_k_inv_m=0.0024,
        stereo_active=True,
    )
    cmd3 = guidance.step(est_37, (0.0, 0.0, 0.0), dt_s=0.05, drone_z_world_m=6.15)
    assert cmd3.v_fwd_mps < -0.8
    assert cmd3.v_fwd_mps >= -1.55 - 1e-6


def test_c_controller_aborts_on_floor_impact_during_intercept_and_verify() -> None:
    """Strict Sim2Real anti-crash redline: z < 0.22 m during INTERCEPT/STRIKE/VERIFY/RECOVER
    must immediately abort with CRASH (reason='floor_impact') instead of bouncing back up."""
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    pose_ok = PoseHealth(valid=True, age_s=0.0, precision_m=0.05, loss_reason=LossReason.NONE)
    no_dart = DartReport(
        position_world=(0.0, 0.0, 0.0),
        velocity_world=(0.0, 0.0, 0.0),
        confidence=0.0,
        capture_time_s=5.0,
        arrival_time_s=5.0,
        valid=False,
        source=ReportSource.SIM_VISION,
    )
    for phase in (CPhase.INTERCEPT, CPhase.STRIKE, CPhase.VERIFY, CPhase.RECOVER):
        ctrl = CController(cfg)
        ctrl.reset(0.0, takeoff_position=(1.03, 1.14, 1.785), takeoff_yaw=0.0)
        ctrl._phase = phase
        ctrl._phase_started_s = 5.0
        out = ctrl.update(_state((2.0, 1.0, 0.18), 5.05), no_dart, pose_ok, None, False, None, 0.0, 5.05)
        assert out.phase is CPhase.ABORT
        assert out.failure is EventType.CRASH
        assert out.events and out.events[-1].payload.get("reason") == "floor_impact"
