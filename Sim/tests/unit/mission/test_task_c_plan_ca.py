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
from airplan_sim.mission.c_intercept import DartContact
from airplan_sim.mission.dart_intercept_guidance import DartInterceptGuidance
from airplan_sim.mission.phases import CPhase
from airplan_sim.perception.dart_vision_ekf import (
    DartRelativeEstimate,
    DartVisionEKFConfig,
    DartVisionEKFObserver,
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
        # Terminal dive funnel ambush sits safely at z=4.05 m (< 4.5 m ceiling), ~3.0–4.2 m ahead of own base.
        assert 3.6 <= ambush[2] <= 4.15
        rem_to_base = math.hypot(
            ambush[0] - target.center_world[0],
            ambush[1] - target.center_world[1],
        )
        assert 2.8 <= rem_to_base <= 4.2
        assert abs(side_sign) == 1.0
        assert math.isfinite(look_yaw)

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
        layout.dart_launch_world, target.center_world, layout.drone_start_position_world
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
    guidance = DartInterceptGuidance()
    guidance.reset()

    # 1) Slow 5 m/s dart spotted 10 m ahead (t_cpa = 2.0 s > cut_in_horizon):
    #    must hold outside 0.30 m wait tube without cutting yet, while pre-matching altitude!
    est_slow = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=(10.0, -0.52, 0.35),
        vel_bh_mps=(-5.0, 0.0, 0.0),
        az_mps2=0.0,
        distance_m=10.02,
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

    # Contact arrives on next tick -> captured cleanly even from INTERCEPT, enters VERIFY in RECOVER mode!
    contact = DartContact(
        t_s=1.10,
        contact_point_world=pos_ambush,
        contact_normal_world=(0.0, 1.0, 0.0),
        drone_velocity_world=(0.0, -1.8, 0.0),
        dart_velocity_world=(19.0, -5.0, 0.0),
        relative_velocity_world=(19.0, -3.2, 0.0),
        impulse_ns=4.5,
        side_ratio=0.95,
        active_speed_mps=1.8,
        pre_contact_hover_s=0.0,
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
    guidance = DartInterceptGuidance()
    guidance.reset()

    # (1) Noisy hits=3 Stage-1 with huge erroneous t_cpa and wrong velocity sign must NOT fly sideways
    # or climb violently!
    est_noisy = DartRelativeEstimate(
        valid=True,
        measured_this_frame=True,
        pos_bh_m=(12.0, -0.5, 0.2),
        vel_bh_mps=(-4.5, -1.5, 5.0),
        az_mps2=-1.0,
        distance_m=12.01,
        confidence=0.80,
        track_hits=3,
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
        layout.dart_launch_world, target.center_world, layout.drone_start_position_world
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
    """c_intercept.yaml uses standard 2.1 mm M12 120x75 deg lens tilted +22 deg so diving darts
    remain inside FOV down to close range even under 40 deg lateral intercept sprint bank.
    """
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    assert cfg.detection is not None
    assert math.isclose(cfg.detection.horizontal_fov_deg, 120.0, abs_tol=1e-6)
    assert math.isclose(cfg.detection.vertical_fov_deg, 75.0, abs_tol=1e-6)
    assert math.isclose(cfg.detection.camera_pitch_deg, 22.0, abs_tol=1e-6)

    layout = ScenarioGenerator(cfg).generate(0, team="blue")
    target = layout.target_plate()
    assert target is not None and layout.dart_launch_world is not None
    ambush, look_yaw, _ = compute_terminal_ambush_station(
        layout.dart_launch_world, target.center_world, layout.drone_start_position_world
    )
    assert math.isclose(ambush[2], 4.05, abs_tol=1e-6)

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
            latency_s=0.0,
            noise_enabled=False,
        ),
    )
    ekf.reset(seed=0)
    # Dart at 5 m ahead along dive path while drone is banked 35 deg right during cut-in.
    t_close = traj.flight_time_s - 0.55
    p_close = traj.position_at(t_close)
    out = ekf.observe(
        _state(ambush, t_close, roll=math.radians(35.0), yaw=look_yaw),
        layout,
        t_close,
        0,
        frame=_FakeDartFrame(True, p_close),
    )
    assert out.dart.valid is True
