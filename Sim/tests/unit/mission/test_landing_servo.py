"""Unit & regression tests for downward visual-marker landing servo, safety arbitration,
physical dock touchdown confirmation, slanted dive guidance, and replay demo pass gating.
"""

from __future__ import annotations

import math
from pathlib import Path

from airplan_sim.config.loader import load_mission_config
from airplan_sim.contracts.events import EventType
from airplan_sim.contracts.reports import (
    LossReason,
    PlateReport,
    PoseHealth,
    ReportSource,
    SizeClass,
    Team,
)
from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.envs.backend import BackendFrame
from airplan_sim.envs.mission_env import MissionEnv
from airplan_sim.eval.replay_session import ReplaySnapshot, evaluate_task_b_demo_outcome
from airplan_sim.mission.controller import BController
from airplan_sim.mission.landing_servo import (
    LANDING_MARKER_REACQUIRE_HITS,
    LANDING_OVERHEAD_OFFSET_M,
    LANDING_SEATED_MIN_CONTACT_N,
    DownwardLandingServo,
    LandingMarkerReport,
    compute_slanted_dive_vz,
    observe_dock_landing_marker,
    wrap_angle_rad,
)
from airplan_sim.mission.phases import BPhase

SIM_ROOT = Path(__file__).resolve().parents[3]
B_MISSION = SIM_ROOT / "config" / "missions" / "b_strike.yaml"


def _quat_from_yaw(yaw_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * float(yaw_rad)
    return (0.0, 0.0, math.sin(half), math.cos(half))


def _make_state(
    pos: tuple[float, float, float],
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_rad: float = 0.0,
    t_s: float = 1.0,
    validity: bool = True,
) -> StateEstimate:
    return StateEstimate(
        position_world_m=pos,
        velocity_world_mps=vel,
        orientation_world_xyzw=_quat_from_yaw(yaw_rad),
        angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
        height_world_z_m=pos[2],
        height_agl_down_tof_m=None,
        height_valid=True,
        position_precision_m=None,
        velocity_precision_mps=None,
        source=StateSource.SIM_IDEAL,
        capture_time_s=t_s,
        arrival_time_s=t_s,
        use_time_s=t_s,
        frame_id=int(round(t_s * 20)) + 1,
        reset_counter=0,
        validity=validity,
        quality={"backend": "test"},
    )


def test_observe_dock_landing_marker_fov_and_body_frame() -> None:
    marker_pos = (1.03, 1.14, 1.786)
    marker_yaw = math.radians(45.0)
    report = observe_dock_landing_marker(
        (1.03 - 0.05, 1.14, 1.786 + LANDING_OVERHEAD_OFFSET_M),
        yaw_rad=0.0,
        marker_world_m=marker_pos,
        marker_yaw_rad=marker_yaw,
    )
    assert report.visible is True
    assert math.isclose(report.dx_body_m, 0.05, abs_tol=1e-6)
    assert math.isclose(report.dy_body_m, 0.0, abs_tol=1e-6)
    assert math.isclose(report.dz_above_m, LANDING_OVERHEAD_OFFSET_M, abs_tol=1e-6)
    assert math.isclose(report.yaw_error_rad, marker_yaw, abs_tol=1e-6)

    far = observe_dock_landing_marker(
        (4.0, 1.14, 1.786 + LANDING_OVERHEAD_OFFSET_M),
        yaw_rad=0.0,
        marker_world_m=marker_pos,
        marker_yaw_rad=marker_yaw,
    )
    assert far.visible is False


def test_downward_landing_servo_aligns_then_descends_to_seat() -> None:
    servo = DownwardLandingServo()
    takeoff_pos = (1.03, 1.14, 1.786)
    takeoff_yaw = math.radians(45.0)

    pos = [1.33, 1.14, takeoff_pos[2] + LANDING_OVERHEAD_OFFSET_M]
    yaw = math.radians(5.0)
    vel = [0.0, 0.0, 0.0]

    m0 = observe_dock_landing_marker(pos, yaw, takeoff_pos, takeoff_yaw)
    vx, vy, yr, tz, seated = servo.step(
        m0, vel, yaw, takeoff_pos[2], dt_s=0.05, require_dock_contact=True, contact_peak_n=0.0
    )
    assert not seated
    assert not servo.descending
    assert math.isclose(tz, takeoff_pos[2] + LANDING_OVERHEAD_OFFSET_M, abs_tol=1e-6)
    assert yr > 0.5

    dt = 0.05
    seated_reached = False
    for _ in range(220):
        marker = observe_dock_landing_marker(pos, yaw, takeoff_pos, takeoff_yaw)
        # Simulate physical dock floor at takeoff_pos[2]: contact force appears only when resting on pad.
        contact_n = 0.30 if pos[2] <= takeoff_pos[2] + 0.002 else 0.0
        vx_b, vy_b, yaw_rate, target_z, seated = servo.step(
            marker,
            vel,
            yaw,
            takeoff_pos[2],
            dt_s=dt,
            require_dock_contact=True,
            contact_peak_n=contact_n,
        )
        c, s = math.cos(yaw), math.sin(yaw)
        vx_w = c * vx_b - s * vy_b
        vy_w = s * vx_b + c * vy_b
        vz_w = max(-0.6, min(0.6, 3.0 * (target_z - pos[2])))
        vel = [vx_w, vy_w, vz_w]
        pos[0] += vx_w * dt
        pos[1] += vy_w * dt
        pos[2] = max(takeoff_pos[2], pos[2] + vz_w * dt)
        if pos[2] <= takeoff_pos[2] + 1e-6 and vz_w < 0.0:
            vel[2] = 0.0
        yaw = wrap_angle_rad(yaw + yaw_rate * dt)
        if seated:
            seated_reached = True
            break

    assert seated_reached is True
    assert math.hypot(pos[0] - takeoff_pos[0], pos[1] - takeoff_pos[1]) <= 0.055
    assert abs(pos[2] - takeoff_pos[2]) <= 0.045
    assert abs(wrap_angle_rad(takeoff_yaw - yaw)) <= math.radians(5.0)


def test_marker_loss_brief_sustained_and_recovery() -> None:
    """P1 regression: brief occlusion freezes descent; sustained occlusion cancels descending
    and requires consecutive valid observations to resume descent.
    """
    servo = DownwardLandingServo()
    takeoff_z = 1.786
    aligned_visible = LandingMarkerReport(
        visible=True,
        dx_body_m=0.01,
        dy_body_m=0.0,
        dz_above_m=0.28,
        yaw_error_rad=0.01,
        horiz_error_m=0.01,
    )
    stale_lost = LandingMarkerReport(
        visible=False,
        dx_body_m=0.01,
        dy_body_m=0.0,
        dz_above_m=0.28,
        yaw_error_rad=0.01,
        horiz_error_m=0.01,
    )

    # Start descent with valid aligned observation.
    _, _, _, z1, _ = servo.step(aligned_visible, (0.0, 0.0, 0.0), 0.0, takeoff_z, dt_s=0.05)
    assert servo.descending is True
    assert z1 < takeoff_z + LANDING_OVERHEAD_OFFSET_M

    # (a) Brief occlusion (1 frame): immediately freezes target_z and zeroes horizontal/yaw commands.
    vx, vy, yr, z_brief, seated = servo.step(stale_lost, (0.0, 0.0, 0.0), 0.0, takeoff_z, dt_s=0.05)
    assert (vx, vy, yr) == (0.0, 0.0, 0.0)
    assert math.isclose(z_brief, z1, abs_tol=1e-9)
    assert seated is False
    # Recovering immediately after a 1-frame blink resumes descent.
    _, _, _, z_after_brief, _ = servo.step(aligned_visible, (0.0, 0.0, 0.0), 0.0, takeoff_z, dt_s=0.05)
    assert servo.descending is True
    assert z_after_brief < z1

    # (b) Sustained occlusion (5 consecutive frames = 0.25 s) with stale readings:
    # target_z must stay completely frozen (0.0 m drop!) and descending MUST turn False.
    z_frozen = z_after_brief
    for _ in range(5):
        vx, vy, yr, z_now, seated = servo.step(stale_lost, (0.0, 0.0, 0.0), 0.0, takeoff_z, dt_s=0.05)
        assert (vx, vy, yr) == (0.0, 0.0, 0.0)
        assert math.isclose(z_now, z_frozen, abs_tol=1e-9)
        assert seated is False
    assert servo.descending is False

    # (c) Recovery: must observe LANDING_MARKER_REACQUIRE_HITS consecutive valid frames before resuming descent.
    for k in range(1, LANDING_MARKER_REACQUIRE_HITS):
        _, _, _, z_rec, _ = servo.step(aligned_visible, (0.0, 0.0, 0.0), 0.0, takeoff_z, dt_s=0.05)
        assert servo.descending is False, f"resumed too early on reacquire frame {k}"
        assert math.isclose(z_rec, z_frozen, abs_tol=1e-9)
    _, _, _, z_resumed, _ = servo.step(aligned_visible, (0.0, 0.0, 0.0), 0.0, takeoff_z, dt_s=0.05)
    assert servo.descending is True
    assert z_resumed < z_frozen


def test_hover_without_dock_contact_never_lands_and_contact_lands() -> None:
    """P1 regression: stationary hover 3 cm above dock with zero contact MUST NOT trigger LANDED;
    sustained physical dock contact (>= LANDING_SEATED_MIN_CONTACT_N) for 0.35 s transitions to COMPLETE.
    """
    cfg = load_mission_config(B_MISSION, SIM_ROOT)
    ctrl = BController(cfg)
    takeoff = (1.03237595, 1.1366742, 1.78575)
    takeoff_yaw = math.radians(45.0)
    ctrl.reset(0.0, takeoff_position=takeoff, takeoff_yaw=takeoff_yaw)
    # Place controller directly into LAND phase as after RETURN_REACHED.
    ctrl._phase = BPhase.LAND
    ctrl._phase_started_s = 10.0

    plate_dummy = PlateReport(
        valid=False,
        plate_id=3,
        team=Team.RED,
        size_class=SizeClass.LARGE,
        position_world=(0.0, 0.0, 0.0),
        normal_world=(1.0, 0.0, 0.0),
        confidence=0.0,
        capture_time_s=10.0,
        source=ReportSource.SIM_IDEAL,
    )
    healthy = PoseHealth(valid=True, age_s=0.0, precision_m=0.01, loss_reason=LossReason.NONE)
    hover_pos = (takeoff[0], takeoff[1], takeoff[2] + 0.03)  # 3 cm above pad, perfectly aligned

    # Hover stationary for 1.0 s (> 0.35 s) with NO dock contact -> must NEVER land!
    for step_idx in range(1, 21):
        t = 10.0 + step_idx * 0.05
        out = ctrl.update(
            _make_state(hover_pos, (0.0, 0.0, 0.0), takeoff_yaw, t_s=t),
            plate_dummy,
            healthy,
            None,
            t,
            contact_peak_n=None if step_idx % 2 == 0 else 0.0,
        )
        assert out.phase is BPhase.LAND
        assert not any(ev.event is EventType.LANDED for ev in out.events)

    # Now rest on dock pad with sustained contact force >= LANDING_SEATED_MIN_CONTACT_N for 0.35 s.
    landed = False
    for step_idx in range(1, 12):
        t = 11.0 + step_idx * 0.05
        out = ctrl.update(
            _make_state(takeoff, (0.0, 0.0, 0.0), takeoff_yaw, t_s=t),
            plate_dummy,
            healthy,
            None,
            t,
            contact_peak_n=LANDING_SEATED_MIN_CONTACT_N + 0.10,
        )
        if any(ev.event is EventType.LANDED for ev in out.events):
            landed = True
            assert out.phase is BPhase.COMPLETE
            break
    assert landed is True


def test_pose_lost_in_land_zeroes_backend_command_and_freezes_height() -> None:
    """P0 regression: when pose is invalid during LAND, SafetyGate's pose_lost verdict MUST
    override DownwardLandingServo so the backend receives (0.0, 0.0, 0.0) and frozen height.
    """

    class _RecordingLandBackend:
        def __init__(self) -> None:
            self.step_commands: list[tuple[float, float, float]] = []
            self.target_heights: list[float] = []
            self.target_vzs: list[float | None] = []
            self._state: StateEstimate | None = None
            self.next_valid: bool = True

        def reset(self, layout) -> BackendFrame:
            pos = (
                layout.drone_start_position_world[0] + 0.12,
                layout.drone_start_position_world[1] - 0.08,
                layout.drone_start_position_world[2] + LANDING_OVERHEAD_OFFSET_M,
            )
            self._state = _make_state(pos, (0.0, 0.0, 0.0), layout.drone_start_yaw_rad, t_s=0.0, validity=True)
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
                0.0,
                t_s=self._state.use_time_s + 0.05,
                validity=self.next_valid,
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
    backend = _RecordingLandBackend()
    env = MissionEnv(cfg, backend=backend, mission_loop=True)
    env.reset(seed=0, options={"team": "blue", "stage": "full_mission"})

    # Transition into LAND with valid pose first so servo produces non-zero chase command (~0.22 m/s).
    env._controller._phase = BPhase.LAND
    env._controller._phase_started_s = 0.0
    env._controller_output = env._controller._output((), None)
    _, _, _, _, info_ok = env.step((0.0, 0.0, 0.0))
    assert info_ok["protection_reason"] != "pose_lost"
    assert math.hypot(backend.step_commands[-1][0], backend.step_commands[-1][1]) > 0.15

    # Now inject invalid pose (pose_lost) in LAND!
    assert env._frame is not None
    cur_z = float(env._frame.state.position_world_m[2])
    invalid_state = _make_state(
        env._frame.state.position_world_m,
        (0.0, 0.0, 0.0),
        0.0,
        t_s=env._frame.state.use_time_s,
        validity=False,
    )
    env._frame = BackendFrame(
        state=invalid_state,
        sector_distance_m=(4.0,) * 24,
        sector_valid=(True,) * 24,
        depth_valid=True,
        depth_age_s=0.0,
        front_tof_distance_m=4.0,
        front_tof_valid=True,
        closure_speed_mps=0.0,
        closure_valid=False,
        contact_peak_n=0.0,
    )
    env._observer_output = env._observer.observe(
        invalid_state, env._layout, invalid_state.use_time_s, invalid_state.frame_id, frame=env._frame
    )
    backend.target_heights.clear()
    backend.target_vzs.clear()

    _, _, _, _, info_lost = env.step((0.8, 0.5, 0.5))
    assert info_lost["protection_reason"] == "pose_lost"
    # Backend MUST receive exact zero horizontal & yaw velocity commands!
    assert backend.step_commands[-1] == (0.0, 0.0, 0.0)
    # Vertical velocity dive override must be cleared and height must freeze at current z (no descent).
    assert backend.target_vzs[-1] is None
    assert backend.target_heights and math.isclose(backend.target_heights[0], cur_z, abs_tol=1e-6)
    env.close()


def test_task_b_demo_outcome_strict_pass_gate() -> None:
    """P1 regression: Task B replay demo MUST NEVER emit PASS on ABORT/timeout/exhausted steps."""

    def _snap(phase: str, *, truncated: bool = False, peak: float = 1.0) -> ReplaySnapshot:
        return ReplaySnapshot(
            task="B",
            team="blue",
            phase=phase,
            mode="RETURN",
            time_s=10.0,
            paused=False,
            waiting_for_trigger=False,
            terminated=(phase in ("COMPLETE", "ABORT")),
            truncated=truncated,
            position_m=(0.0, 0.0, 1.8),
            yaw_rad=0.0,
            velocity_world_mps=(0.0, 0.0, 0.0),
            speed_3d_mps=0.0,
            speed_xy_mps=0.0,
            speed_fwd_mps=0.0,
            v_normal_to_plate_mps=0.0,
            incidence_deg=0.0,
            peak_speed_mps=peak,
            return_error_m=0.01,
            active_waypoint_world=(1.0, 1.0, 1.8),
            goal_world=(1.0, 1.0, 1.8),
            sub_waypoints=(),
            front_tof_m=4.0,
            front_tof_valid=True,
            min_sector_m=None,
            sector_distances=(),
            sector_valid=(),
            protection_reason="none",
            plate_valid=False,
            plate_distance_m=None,
            dart_launched=False,
            dart_active=False,
            dart_position_world=None,
            dart_plate_distance_m=None,
            dart_ttc_s=None,
            side_ratio=None,
            recent_events=(),
            status_banner="test",
        )

    ok_abort, reason_abort = evaluate_task_b_demo_outcome(
        _snap("ABORT", peak=1.0),
        steps_run=240,
        max_steps=850,
        saw_landed_event=False,
        termination_reason="RECOVERY_FAILED",
    )
    assert ok_abort is False and "aborted" in reason_abort

    ok_to, reason_to = evaluate_task_b_demo_outcome(
        _snap("RETURN", truncated=True, peak=3.5),
        steps_run=500,
        max_steps=850,
        saw_landed_event=False,
        termination_reason="TIME_LIMIT",
    )
    assert ok_to is False and "timed_out" in reason_to

    ok_exh, reason_exh = evaluate_task_b_demo_outcome(
        _snap("LAND", truncated=False, peak=3.5),
        steps_run=850,
        max_steps=850,
        saw_landed_event=False,
        termination_reason=None,
    )
    assert ok_exh is False and "exhausted_steps" in reason_exh

    ok_noland, reason_noland = evaluate_task_b_demo_outcome(
        _snap("COMPLETE", peak=3.5),
        steps_run=330,
        max_steps=850,
        saw_landed_event=False,
        termination_reason="TASK_COMPLETE",
    )
    assert ok_noland is False and "missing_verified_landed_event" in reason_noland

    ok_pass, reason_pass = evaluate_task_b_demo_outcome(
        _snap("COMPLETE", peak=4.0),
        steps_run=330,
        max_steps=850,
        saw_landed_event=True,
        termination_reason="TASK_COMPLETE",
    )
    assert ok_pass is True and reason_pass == "COMPLETE_LANDED"


def test_compute_slanted_dive_vz_tracks_62_5_deg_normal_and_ignores_vertical() -> None:
    assert (
        compute_slanted_dive_vz(
            (-9.0, 0.0, 1.3), (-2.0, 0.0, 0.0), (-11.0, 0.0, 1.3), (1.0, 0.0, 0.0)
        )
        is None
    )

    center = (-11.4446, 0.0, 1.0750)
    normal = (0.4618, 0.0, 0.8870)
    k_slope = normal[2] / normal[0]
    pos_on_line = (
        center[0] + 1.55 * normal[0],
        center[1],
        center[2] + 1.55 * normal[2],
    )
    vz = compute_slanted_dive_vz(pos_on_line, (-1.5, 0.0, 0.0), center, normal)
    assert vz is not None
    assert math.isclose(vz, -1.5 * k_slope, abs_tol=1e-2)


def test_downward_landing_servo_preserves_fov_height_under_large_vio_offset() -> None:
    """Regression: when entering LAND with 0.55 m horizontal offset (VIO drift visual capture),
    servo holds target_z above overhead_z so the marker stays inside the downward camera cone,
    then settles back to overhead_z as horizontal error shrinks inside 0.30 m.
    """
    servo = DownwardLandingServo()
    takeoff_pos = (-1.032, -1.137, 1.786)
    takeoff_yaw = math.radians(-135.0)
    pos_wide = (-1.532, -0.907, takeoff_pos[2] + 0.70)  # horiz_err ~ 0.55 m
    m_wide = observe_dock_landing_marker(pos_wide, takeoff_yaw, takeoff_pos, takeoff_yaw)
    assert m_wide.visible is True
    _, _, _, tz_wide, seated = servo.step(m_wide, (0.0, 0.0, 0.0), takeoff_yaw, takeoff_pos[2])
    assert seated is False
    assert servo.descending is False
    # Held altitude must keep FOV radius > horiz_error_m with margin (higher than +0.34 m)!
    assert tz_wide > takeoff_pos[2] + LANDING_OVERHEAD_OFFSET_M + 0.15
    assert (tz_wide - takeoff_pos[2]) * math.tan(math.radians(52.0)) > m_wide.horiz_error_m * 1.2

    # Once centered inside 0.20 m, target_z relaxes back to standard overhead_z (+0.34 m).
    pos_near = (takeoff_pos[0] + 0.20, takeoff_pos[1], takeoff_pos[2] + 0.55)
    m_near = observe_dock_landing_marker(pos_near, takeoff_yaw, takeoff_pos, takeoff_yaw)
    _, _, _, tz_near, _ = servo.step(m_near, (0.0, 0.0, 0.0), takeoff_yaw, takeoff_pos[2])
    assert math.isclose(tz_near, takeoff_pos[2] + LANDING_OVERHEAD_OFFSET_M, abs_tol=1e-6)


def test_downward_landing_servo_holds_over_rune_altitude_until_inside_dock_chimney() -> None:
    """Regression: entering LAND from high transit altitude (+1.86 m = 3.65 m, above Big Rune)
    must hold clearance height while horiz_error_m > 0.22 m, then lower to overhead_z (+0.34 m)
    once centered strictly inside the obstacle-free dock chimney (r <= 0.22 m).
    """
    servo = DownwardLandingServo()
    takeoff_pos = (-1.032, -1.137, 1.786)
    takeoff_yaw = math.radians(-135.0)
    pos_high_off = (takeoff_pos[0] + 0.45, takeoff_pos[1] + 0.30, takeoff_pos[2] + 1.86)
    m_high = observe_dock_landing_marker(pos_high_off, takeoff_yaw, takeoff_pos, takeoff_yaw)
    assert m_high.visible is True
    _, _, _, tz_high, seated = servo.step(m_high, (0.0, 0.0, 0.0), takeoff_yaw, takeoff_pos[2])
    assert seated is False
    assert servo.descending is False
    assert tz_high >= takeoff_pos[2] + 1.80

    # Inside the obstacle-free r <= 0.22 m dock chimney, target_z relaxes to overhead_z (+0.34 m).
    pos_chimney = (takeoff_pos[0] + 0.15, takeoff_pos[1] + 0.10, takeoff_pos[2] + 1.86)
    m_chim = observe_dock_landing_marker(pos_chimney, takeoff_yaw, takeoff_pos, takeoff_yaw)
    assert m_chim.visible is True
    _, _, _, tz_chim, _ = servo.step(m_chim, (0.0, 0.0, 0.0), takeoff_yaw, takeoff_pos[2])
    assert math.isclose(tz_chim, takeoff_pos[2] + LANDING_OVERHEAD_OFFSET_M, abs_tol=1e-6)
