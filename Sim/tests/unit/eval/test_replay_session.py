"""Unit tests for MissionReplaySession across Tasks A, B, and C."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from airplan_sim.config.loader import load_mission_config
from airplan_sim.config.schema import Task
from airplan_sim.contracts.observation import (
    EGO_VELOCITY_SCALE,
    OBSERVATION_V1_SIZE,
    SECTOR_DISTANCE_SCALE,
    TARGET_SCALES,
    V1_EGO_MOTION,
    V1_SECTOR_DISTANCES,
    V1_SECTOR_VALID,
    V1_TARGET,
)
from airplan_sim.envs.mission_env import MissionEnv
from airplan_sim.eval.replay_session import (
    MissionReplaySession,
    ReplayConfig,
    default_reactive_nav_action,
)
from airplan_sim.eval.static_map import StaticArenaMap

SIM_ROOT = Path(__file__).resolve().parents[3]
MISSIONS = SIM_ROOT / "config" / "missions"


def test_replay_session_task_a_map_click_astar_and_rgba() -> None:
    cfg = load_mission_config(MISSIONS / "a_nav.yaml", SIM_ROOT)
    env = MissionEnv(cfg, mission_loop=True, default_team="blue", interactive_replay=True)
    arena = StaticArenaMap.from_npz()
    session = MissionReplaySession(
        env,
        config=cfg,
        static_map=arena,
        replay_config=ReplayConfig(task=Task.A, team="blue", use_astar=True, target_z_m=1.80),
    )
    snap = session.reset(seed=0)
    assert snap.task == "A"
    assert snap.waiting_for_trigger is False

    # Click opposite side across central obstacles -> A* produces collision-free path.
    snap = session.set_goal(10.0, 4.0)
    assert snap.goal_world == (10.0, 4.0, 1.80)
    assert len(snap.sub_waypoints) >= 1
    assert snap.sub_waypoints[-1] == (10.0, 4.0, 1.80)

    # Height adjustment updates Z cleanly within [0.8, 3.0].
    snap_up = session.adjust_target_z(0.25)
    assert snap_up.goal_world == (10.0, 4.0, 2.05)

    # Pixel <-> world conversion round-trip & RGBA buffer shape.
    px, py = session.world_to_pixel(2.5, -1.5, 420, 240)
    wx, wy = session.pixel_to_world(px, py, 420, 240)
    assert abs(wx - 2.5) < 0.15
    assert abs(wy - (-1.5)) < 0.15
    rgba = session.render_2d_map_rgba(420, 240)
    assert rgba.shape == (240, 420, 4)
    assert rgba.dtype == np.uint8

    # Pause freezes stepping cleanly.
    assert session.toggle_pause() is True
    snap_paused = session.step()
    assert snap_paused.paused is True
    assert snap_paused.time_s == snap_up.time_s
    env.close()


def test_replay_session_task_b_wait_start_and_speed_telemetry() -> None:
    cfg = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    env = MissionEnv(cfg, mission_loop=True, default_team="blue", interactive_replay=True)
    session = MissionReplaySession(
        env,
        config=cfg,
        replay_config=ReplayConfig(task=Task.B, team="blue"),
    )
    snap0 = session.reset(seed=0)
    assert snap0.phase == "READY"
    assert snap0.waiting_for_trigger is True
    assert snap0.v_normal_to_plate_mps is not None

    snap1 = session.step()
    assert snap1.phase == "READY"
    assert snap1.waiting_for_trigger is True

    snap2 = session.trigger_start()
    assert snap2.phase == "OUTBOUND"
    assert snap2.waiting_for_trigger is False
    snap3 = session.step()
    assert snap3.time_s > snap1.time_s

    # Simulate Task B finishing (COMPLETE) -> pressing Start Task B again MUST auto-reset and relaunch!
    session._terminated = True
    session._info["phase"] = "COMPLETE"
    assert session.ended is True
    snap_restart = session.trigger_start()
    assert session.ended is False
    assert snap_restart.phase == "OUTBOUND"
    assert snap_restart.waiting_for_trigger is False
    snap_next = session.step()
    assert snap_next.time_s > snap_restart.time_s

    # Explicit reset after ABORT returns cleanly to READY and allows subsequent Start Task B.
    session._terminated = True
    session._info["phase"] = "ABORT"
    snap_reset = session.reset()
    assert session.ended is False
    assert snap_reset.phase == "READY"
    snap_start2 = session.trigger_start()
    assert snap_start2.phase == "OUTBOUND"
    env.close()


def test_replay_session_task_c_airborne_hold_and_launch_hook() -> None:
    cfg = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    env = MissionEnv(cfg, mission_loop=True, default_team="blue", interactive_replay=True)
    session = MissionReplaySession(
        env,
        config=cfg,
        replay_config=ReplayConfig(task=Task.C, team="blue", dart_speed_mps=5.0),
    )
    snap0 = session.reset(seed=0)
    assert snap0.phase == "SEARCH"
    assert snap0.waiting_for_trigger is True
    assert snap0.dart_launched is False
    assert any("AIRBORNE_READY" in ev for ev in snap0.recent_events)

    # Stepping before trigger keeps waiting at airborne SEARCH.
    snap1 = session.step()
    assert snap1.phase == "SEARCH"
    assert snap1.waiting_for_trigger is True

    # Calling trigger_dart_launch with SmokeBackend returns cleanly (no CBackend attached -> False).
    snap2 = session.trigger_dart_launch(10.0)
    assert session.dart_speed_mps == 10.0
    assert snap2.task == "C"
    env.close()


def test_default_reactive_nav_action_brakes_and_avoids_using_v1_slices() -> None:
    obs = np.zeros(OBSERVATION_V1_SIZE, dtype=np.float32)

    # Inside arrival zone (<0.22 m) -> zero velocity & zero yaw command.
    obs[V1_TARGET] = (0.10 / TARGET_SCALES[0], 0.05 / TARGET_SCALES[1], 0.0, 0.11 / 5.0)
    assert np.allclose(default_reactive_nav_action(obs), np.zeros(3, dtype=np.float32))

    # Blocked directly ahead + left (bins 5..11), while right (bins 0..4) is invalid/clear -> steer right (-Y).
    obs.fill(0.0)
    obs[V1_TARGET] = (3.0 / TARGET_SCALES[0], 0.0, 0.0, 3.0 / 5.0)
    dists = np.zeros(24, dtype=np.float32)
    valid = np.zeros(24, dtype=np.float32)
    for band in (0, 1):
        for col in range(5, 11):
            dists[band * 12 + col] = 0.8 / SECTOR_DISTANCE_SCALE
            valid[band * 12 + col] = 1.0
    obs[V1_SECTOR_DISTANCES] = dists
    obs[V1_SECTOR_VALID] = valid
    act = default_reactive_nav_action(obs)
    assert act[1] < -0.2


def test_task_a_kinematic_envelope_braking_avoidance_and_anti_wobble() -> None:
    cfg = load_mission_config(MISSIONS / "a_nav.yaml", SIM_ROOT)
    env = MissionEnv(cfg, mission_loop=True, default_team="blue", interactive_replay=True)
    session = MissionReplaySession(
        env,
        config=cfg,
        replay_config=ReplayConfig(task=Task.A, team="blue", use_astar=False, use_kinematic_envelope=True),
    )
    session.reset(seed=0)

    # 1) Non-intrusive: obstacle off to the side or >0.58 m ahead passes PPO's command straight through!
    # (Smooth clearance speed limiting is enforced uniformly inside MissionEnv & VectorizedTaskAVecEnv.)
    obs = np.zeros(OBSERVATION_V1_SIZE, dtype=np.float32)
    obs[V1_TARGET] = (4.0 / TARGET_SCALES[0], 0.0, 0.0, 4.0 / 5.0)
    dists = np.full(24, 1.0, dtype=np.float32)
    valid = np.ones(24, dtype=np.float32)
    dists[0] = 0.9 / SECTOR_DISTANCE_SCALE  # far right edge only
    dists[12] = 0.9 / SECTOR_DISTANCE_SCALE
    dists[5] = 1.1 / SECTOR_DISTANCE_SCALE  # >0.58 m ahead
    obs[V1_SECTOR_DISTANCES] = dists
    obs[V1_SECTOR_VALID] = valid
    ppo_cmd = np.array([1.0, 0.35, -0.40], dtype=np.float32)
    passthrough = session._apply_task_a_kinematic_envelope(ppo_cmd, obs, {})
    assert np.allclose(passthrough, ppo_cmd, atol=1e-5)

    # 2) Last-resort anti-deadlock escape (<0.58 m): zeroes translation and rotates in place away from obstacle.
    obs.fill(0.0)
    obs[V1_TARGET] = (4.0 / TARGET_SCALES[0], 0.0, 0.0, 4.0 / 5.0)
    dists = np.full(24, 0.48 / SECTOR_DISTANCE_SCALE, dtype=np.float32)
    obs[V1_SECTOR_DISTANCES] = dists
    obs[V1_SECTOR_VALID] = np.ones(24, dtype=np.float32)
    escape = session._apply_task_a_kinematic_envelope(np.array([0.8, 0.2, 0.0], dtype=np.float32), obs, {})
    assert float(escape[0]) == 0.0 and float(escape[1]) == 0.0
    assert abs(float(escape[2])) >= 0.85

    # 4) Near-goal anti-wobble (<0.8 m, open space) damps spurious lateral & yaw reversals.
    session._prev_filtered_action = np.array([0.1, 0.0, 0.0], dtype=np.float32)
    obs.fill(0.0)
    obs[V1_TARGET] = (0.5 / TARGET_SCALES[0], 0.02 / TARGET_SCALES[1], 0.0, 0.5 / 5.0)
    smooth = session._apply_task_a_kinematic_envelope(np.array([0.2, 0.9, -0.9], dtype=np.float32), obs, {})
    assert abs(float(smooth[1])) < 0.25
    assert abs(float(smooth[2])) < 0.25

    # 5) Slight overshoot behind drone (hdg_err = 180 deg, dist = 0.20 m) must NOT trigger in-place spinning.
    session._prev_filtered_action = None
    obs.fill(0.0)
    obs[V1_TARGET] = (-0.20 / TARGET_SCALES[0], 0.0, 0.0, 0.20 / 5.0)
    overshoot = session._apply_task_a_kinematic_envelope(np.array([0.5, 0.3, 1.0], dtype=np.float32), obs, {})
    assert float(overshoot[0]) == 0.0
    assert abs(float(overshoot[2])) < 1e-6
    env.close()


def test_task_a_arrival_hover_hold_eliminates_post_arrival_spinning() -> None:
    cfg = load_mission_config(MISSIONS / "a_nav.yaml", SIM_ROOT)
    env = MissionEnv(cfg, mission_loop=True, default_team="blue", interactive_replay=True)
    # Adversarial PPO policy that always tries to spin full speed (+1.0 yaw).
    spinning_policy = lambda obs, state, info: np.array([0.4, 0.2, 1.0], dtype=np.float32)
    session = MissionReplaySession(
        env,
        config=cfg,
        policy_fn=spinning_policy,
        replay_config=ReplayConfig(task=Task.A, team="blue", use_astar=False, use_kinematic_envelope=True),
    )
    session.reset(seed=0)
    state = env.last_state
    assert state is not None
    # Retarget right onto the drone's current position (already arrived, speed ~0) in NAVIGATE phase.
    session.set_goal(float(state.position_world_m[0]) + 0.10, float(state.position_world_m[1]), 1.6, use_astar=False)
    act_hold = session._select_action(session._obs, state, {"phase": "NAVIGATE", "events": ()})
    assert session._goal_arrived_hold is True
    assert np.allclose(act_hold, np.zeros(3, dtype=np.float32))

    # Clicking a new distant goal immediately releases hover hold and resumes policy control.
    session.set_goal(float(state.position_world_m[0]) + 4.0, float(state.position_world_m[1]), 1.6, use_astar=False)
    assert session._goal_arrived_hold is False
    far_obs = np.zeros(OBSERVATION_V1_SIZE, dtype=np.float32)
    far_obs[V1_TARGET] = (4.0 / TARGET_SCALES[0], 0.0, 0.0, 4.0 / 5.0)
    act_go = session._select_action(far_obs, state, {"phase": "NAVIGATE", "events": ()})
    assert float(act_go[0]) > 0.2
    env.close()


