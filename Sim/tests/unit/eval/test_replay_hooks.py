"""Unit tests for interactive replay hooks (Step R1)."""

from __future__ import annotations

from pathlib import Path

from airplan_sim.config.loader import load_mission_config
from airplan_sim.contracts.events import EventType
from airplan_sim.contracts.reports import DartReport, LossReason, PoseHealth, ReportSource
from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.envs.mission_env import MissionEnv
from airplan_sim.mission.a_controller import AController
from airplan_sim.mission.c_controller import CController
from airplan_sim.mission.controller import BController
from airplan_sim.mission.phases import APhase, BPhase, CPhase

SIM_ROOT = Path(__file__).resolve().parents[3]
MISSIONS = SIM_ROOT / "config" / "missions"


def _state(position, now: float, velocity=(0.0, 0.0, 0.0)) -> StateEstimate:
    return StateEstimate(
        position_world_m=tuple(float(v) for v in position),
        velocity_world_mps=tuple(float(v) for v in velocity),
        orientation_world_xyzw=(0.0, 0.0, 0.0, 1.0),
        angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
        height_world_z_m=float(position[2]),
        height_agl_down_tof_m=float(position[2]),
        height_valid=True,
        position_precision_m=0.1,
        velocity_precision_mps=0.05,
        source=StateSource.SIM_IDEAL,
        capture_time_s=now,
        arrival_time_s=now,
        use_time_s=now,
        frame_id=0,
        reset_counter=0,
        validity=True,
    )


def _pose() -> PoseHealth:
    return PoseHealth(valid=True, age_s=0.0, precision_m=0.1, loss_reason=LossReason.NONE)


def _null_dart(now: float) -> DartReport:
    return DartReport(
        position_world=(0.0, 0.0, 0.0),
        velocity_world=(0.0, 0.0, 0.0),
        confidence=0.0,
        capture_time_s=now,
        valid=False,
        source=ReportSource.SIM_IDEAL,
    )


def test_a_controller_continuous_retarget_holds_and_accepts_new_waypoint() -> None:
    cfg = load_mission_config(MISSIONS / "a_nav.yaml", SIM_ROOT)
    ctrl = AController(cfg, continuous_retarget=True)
    out = ctrl.reset(0.0, takeoff_position=(1.0, 1.0, 1.785), waypoint=(3.5, 1.5, 1.80))
    assert out.phase is APhase.TAKEOFF

    # Climb above takeoff clearance -> NAVIGATE.
    out = ctrl.update(_state((1.0, 1.0, 2.05), 0.2), _pose(), 0.0, 0.2)
    assert out.phase is APhase.NAVIGATE

    # Arrive cleanly at target -> stays in NAVIGATE (non-terminating) with TASK_COMPLETE event.
    out = ctrl.update(_state((3.5, 1.5, 1.80), 0.4, (0.05, 0.0, 0.0)), _pose(), 0.0, 0.2)
    assert out.phase is APhase.NAVIGATE
    assert any(ev.event is EventType.TASK_COMPLETE and ev.payload.get("retarget_ready") for ev in out.events)

    # Set a second waypoint -> switches active target without reset.
    out = ctrl.set_waypoint((6.0, 2.5, 1.85), reset_timer=True)
    assert out.phase is APhase.NAVIGATE
    assert out.safe_waypoint_world[:2] == (6.0, 2.5)


def test_b_controller_wait_for_start_holds_ready_until_started() -> None:
    cfg = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    ctrl = BController(cfg, wait_for_start=True)
    out = ctrl.reset(0.0, takeoff_position=(1.0, 1.0, 1.785))
    assert out.phase is BPhase.READY

    out = ctrl.update(_state((1.0, 1.0, 1.785), 1.0), _pose(), None, 0.0, 0.1)
    assert out.phase is BPhase.READY

    out = ctrl.start_mission(now_s=1.05)
    assert out.phase is BPhase.OUTBOUND


def test_c_controller_holds_search_until_manual_launch() -> None:
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    ctrl = CController(cfg, hold_search_until_launch=True)
    out = ctrl.reset(0.0, takeoff_position=(1.0, 1.0, 1.785))
    assert out.phase is CPhase.SEARCH

    # Even far past normal search_s timeout, stay in SEARCH while dart is unlaunched.
    for step_idx in range(1, 300):
        t = step_idx * 0.2
        out = ctrl.update(
            _state(ctrl.search_waypoint_world, t),
            _null_dart(t),
            _pose(),
            None,
            False,
            None,
            0.0,
            t,
            dart_launched=False,
        )
        assert out.phase is CPhase.SEARCH
        assert out.failure is None
        assert not any(ev.event is EventType.TIME_LIMIT for ev in out.events)


def test_mission_env_interactive_replay_a_and_b() -> None:
    cfg_a = load_mission_config(MISSIONS / "a_nav.yaml", SIM_ROOT)
    env_a = MissionEnv(cfg_a, mission_loop=True, default_team="blue", interactive_replay=True)
    _, info_a = env_a.reset(seed=0)
    assert "front_tof_distance_m" in info_a
    assert "sector_distance_m" in info_a
    obs_a, _ = env_a.retarget_waypoint((5.0, 3.0, 1.8))
    assert obs_a.shape == (100,)
    assert env_a._controller is not None
    assert env_a._controller._waypoint[:2] == (5.0, 3.0)
    _, _, terminated, truncated, _ = env_a.step((0.0, 0.0, 0.0))
    assert terminated is False and truncated is False
    env_a.close()

    cfg_b = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    env_b = MissionEnv(cfg_b, mission_loop=True, default_team="blue", interactive_replay=True)
    _, info_b = env_b.reset(seed=0)
    assert info_b["phase"] == "READY"
    _, _, terminated, truncated, info_b = env_b.step((0.0, 0.0, 0.0))
    assert info_b["phase"] == "READY"
    assert terminated is False and truncated is False
    info_b = env_b.start_mission()
    assert info_b["phase"] == "OUTBOUND"
    env_b.close()
