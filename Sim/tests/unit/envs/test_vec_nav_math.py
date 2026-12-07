"""Unit tests verifying vectorized Task A observation and reward parity against scalar reference."""

from __future__ import annotations

import math

import numpy as np
import torch

from airplan_sim.contracts.events import ControllerEvent, EventType
from airplan_sim.contracts.observation import ObservationV1Inputs, pack_observation_v1
from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.core.frames import normalize, quat_xyzw_to_matrix, world_to_bh, world_to_body, yaw_from_quat_xyzw
from pathlib import Path
from airplan_sim.contracts.action import MODE_LIMITS, ActionMode, encode_executed_action, map_action
from airplan_sim.envs.vec_nav_env import (
    _load_free_arena_xy,
    _sample_random_free_goal,
    compute_task_a_reward_batch,
    map_and_encode_nav_action_batch,
    pack_observation_v1_batch,
)
from airplan_sim.training.rewards import AReward, ARewardConfig


def _euler_to_quat_xyzw(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def test_pack_observation_v1_batch_matches_scalar_reference() -> None:
    rng = np.random.default_rng(42)
    quats = [_euler_to_quat_xyzw(0.12, -0.08, 0.75), _euler_to_quat_xyzw(-0.05, 0.15, -2.1)]
    pos = np.array([[1.2, -0.5, 2.1], [-3.4, 2.8, 1.75]], dtype=np.float32)
    vel = np.array([[1.4, -0.6, 0.2], [-0.8, 1.1, -0.15]], dtype=np.float32)
    ang = np.array([[0.2, -0.3, 0.8], [-0.1, 0.25, -0.5]], dtype=np.float32)
    wp = np.array([[4.5, 2.0, 1.8], [-8.0, 3.5, 1.6]], dtype=np.float32)
    act_exec = np.array([[0.5, -0.2, 0.3], [-0.4, 0.6, -0.1]], dtype=np.float32)
    act_prev = np.array([[0.2, 0.1, -0.1], [0.0, 0.3, 0.2]], dtype=np.float32)
    sec_dist = rng.uniform(0.6, 3.0, size=(2, 24)).astype(np.float32)
    sec_val = rng.integers(0, 2, size=(2, 24)).astype(bool)
    sec_dist[~sec_val] = 0.0

    rots = np.stack([quat_xyzw_to_matrix(q) for q in quats], axis=0).astype(np.float32)
    yaws = np.array([yaw_from_quat_xyzw(q) for q in quats], dtype=np.float32)

    obs_batch = pack_observation_v1_batch(
        pos_local_m=torch.from_numpy(pos),
        vel_world_mps=torch.from_numpy(vel),
        quat_xyzw=torch.tensor(quats, dtype=torch.float32),
        ang_vel_world_rad_s=torch.from_numpy(ang),
        body_to_world=torch.from_numpy(rots),
        yaw_rad=torch.from_numpy(yaws),
        safe_waypoint_local_m=torch.from_numpy(wp),
        executed_actions=torch.from_numpy(act_exec),
        prev_executed_actions=torch.from_numpy(act_prev),
        pose_valid=torch.tensor([True, True]),
        depth_valid=torch.tensor([True, True]),
        depth_age_s=torch.tensor([0.0, 0.05], dtype=torch.float32),
        sector_dist_m=torch.from_numpy(sec_dist),
        sector_valid=torch.from_numpy(sec_val),
    )

    for i in range(2):
        delta = tuple(float(v) for v in (wp[i] - pos[i]))
        yaw = float(yaws[i])
        v1 = ObservationV1Inputs(
            target_rel_bh_m=world_to_bh(delta, yaw),
            target_horizontal_distance_m=float(math.hypot(delta[0], delta[1])),
            velocity_bh_mps=world_to_bh(tuple(float(v) for v in vel[i]), yaw),
            gravity_body_unit=normalize(world_to_body((0.0, 0.0, -1.0), quats[i])),
            angular_velocity_body_rad_s=world_to_body(tuple(float(v) for v in ang[i]), quats[i]),
            height_agl_m=0.0,
            vertical_velocity_world_mps=float(vel[i, 2]),
            executed_actions=(
                tuple(float(v) for v in act_prev[i]),
                tuple(float(v) for v in act_exec[i]),
            ),
            pose_valid=True,
            depth_valid=True,
            height_valid=False,
            pose_age_s=0.0,
            depth_age_s=float(0.0 if i == 0 else 0.05),
            fc_position_precision_m=None,
            fc_velocity_precision_mps=None,
            sector_distance_m=tuple(float(v) for v in sec_dist[i]),
            sector_valid=tuple(bool(v) for v in sec_val[i]),
            closure_speed_mps=(0.0,) * 12,
            closure_valid=(False,) * 12,
        )
        ref = pack_observation_v1(v1)
        assert np.allclose(obs_batch[i], ref, atol=1e-5)


def test_compute_task_a_reward_batch_matches_scalar_reference() -> None:
    cfg = ARewardConfig()
    wp = (8.0, -2.0, 1.8)
    start_pos = (1.0, 1.0, 1.8)
    next_positions = [
        (2.5, 0.5, 1.8),   # normal flight + takeoff complete
        (8.0, -2.0, 1.8),  # arrival
        (0.5, 1.5, 1.8),   # crash
    ]
    events_list = [
        [ControllerEvent(EventType.TAKEOFF_COMPLETE, {}, 1.0)],
        [ControllerEvent(EventType.TASK_COMPLETE, {}, 5.0)],
        [ControllerEvent(EventType.CRASH, {}, 2.0)],
    ]
    times = [1.0, 5.0, 2.0]
    yaws = [0.2, 0.0, 1.1]
    vels = [(1.5, 0.2, 0.0), (0.1, 0.0, 0.0), (-0.4, 0.5, 0.0)]
    min_secs = [0.6, 2.0, 0.4]
    min_fwd_secs = [1.4, 2.8, 1.1]
    prots = [False, False, True]

    exec_actions = [
        (0.9, 0.25, -0.35),
        (0.1, 0.05, 0.40),
        (0.5, -0.60, 0.20),
    ]
    prev_actions = [
        (0.85, -0.20, 0.30),
        (0.3, 0.15, -0.10),
        (0.5, -0.55, 0.15),
    ]
    ref_rewards = []
    prev_pots = []
    for pos_n, evs, t, yaw, vel, min_s, min_fs, prot, act, pact in zip(
        next_positions, events_list, times, yaws, vels, min_secs, min_fwd_secs, prots, exec_actions, prev_actions
    ):
        fn = AReward(cfg)
        half = 0.5 * yaw
        st0 = StateEstimate(
            position_world_m=start_pos,
            velocity_world_mps=(0.0, 0.0, 0.0),
            orientation_world_xyzw=(0.0, 0.0, math.sin(half), math.cos(half)),
            angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
            height_world_z_m=start_pos[2],
            height_agl_down_tof_m=None,
            height_valid=False,
            position_precision_m=None,
            velocity_precision_mps=None,
            source=StateSource.SIM_IDEAL,
            capture_time_s=0.0,
            arrival_time_s=0.0,
            use_time_s=0.0,
            frame_id=0,
            reset_counter=0,
            validity=True,
        )
        fn.reset(st0, wp)
        prev_pots.append(fn._previous_potential)
        st1 = StateEstimate(
            position_world_m=pos_n,
            velocity_world_mps=vel,
            orientation_world_xyzw=(0.0, 0.0, math.sin(half), math.cos(half)),
            angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
            height_world_z_m=pos_n[2],
            height_agl_down_tof_m=None,
            height_valid=False,
            position_precision_m=None,
            velocity_precision_mps=None,
            source=StateSource.SIM_IDEAL,
            capture_time_s=t,
            arrival_time_s=t,
            use_time_s=t,
            frame_id=1,
            reset_counter=0,
            validity=True,
        )
        r, _ = fn.step(
            st1,
            wp,
            evs,
            terminated=(len(evs) > 0 and evs[0].event is not EventType.TAKEOFF_COMPLETE),
            failure=(EventType.CRASH if evs[0].event is EventType.CRASH else None),
            min_sector_distance_m=min_s,
            min_fwd_sector_distance_m=min_fs,
            protection_intervened=prot,
            episode_timeout_s=30.0,
            executed_action=act,
            prev_executed_action=pact,
        )
        ref_rewards.append(r)

    batch_r, _ = compute_task_a_reward_batch(
        pos_local_m=torch.tensor(next_positions, dtype=torch.float32),
        vel_world_mps=torch.tensor(vels, dtype=torch.float32),
        yaw_rad=torch.tensor(yaws, dtype=torch.float32),
        safe_waypoint_local_m=torch.tensor([wp] * 3, dtype=torch.float32),
        prev_potential=torch.tensor(prev_pots, dtype=torch.float32),
        just_took_off=torch.tensor([True, False, False]),
        arrived=torch.tensor([False, True, False]),
        crashed=torch.tensor([False, False, True]),
        oob=torch.tensor([False, False, False]),
        timed_out=torch.tensor([False, False, False]),
        min_sector_m=torch.tensor(min_secs, dtype=torch.float32),
        has_sector_valid=torch.tensor([True, True, True]),
        protection_intervened=torch.tensor(prots),
        ep_time_s=torch.tensor(times, dtype=torch.float32),
        episode_timeout_s=30.0,
        cfg=cfg,
        executed_actions=torch.tensor(exec_actions, dtype=torch.float32),
        prev_executed_actions=torch.tensor(prev_actions, dtype=torch.float32),
        min_fwd_sector_m=torch.tensor(min_fwd_secs, dtype=torch.float32),
        has_fwd_sector_valid=torch.tensor([True, True, True]),
    )
    assert np.allclose(batch_r.numpy(), ref_rewards, atol=1e-4)


def test_load_and_sample_free_arena_goal() -> None:
    npz = Path(__file__).resolve().parents[3] / "assets/map/rmuc2027/nav_grid_2d.npz"
    free_xy = _load_free_arena_xy(npz)
    assert free_xy.ndim == 2 and free_xy.shape[1] == 2 and len(free_xy) > 1000
    assert float(np.abs(free_xy[:, 0]).max()) <= 12.2 + 1e-4
    assert float(np.abs(free_xy[:, 1]).max()) <= 6.2 + 1e-4
    rng = np.random.default_rng(7)
    for _ in range(25):
        gx, gy, gz = _sample_random_free_goal(free_xy, (1.03, 1.14), rng)
        d = math.hypot(gx - 1.03, gy - 1.14)
        assert 1.5 <= d <= 13.5
        assert 1.45 <= gz <= 1.95


def test_map_and_encode_nav_action_batch_matches_contract() -> None:
    limits = MODE_LIMITS[ActionMode.NAV_TRAIN]
    raw = np.array(
        [
            [-0.8, 0.5, -0.4],   # negative forward must clip to 0.0
            [1.0, 1.0, 0.9],     # combined speed must scale equally
            [0.6, -0.3, 0.2],    # stop_mask=True must zero all commands
        ],
        dtype=np.float32,
    )
    stop = np.array([False, False, True], dtype=bool)
    vf, vl, yaw, enc = map_and_encode_nav_action_batch(
        torch.from_numpy(raw),
        torch.from_numpy(stop),
        v_fwd_max_mps=limits.v_fwd_max_mps,
        v_lat_max_mps=limits.v_lat_max_mps,
        yaw_max_rad_s=limits.yaw_max_rad_s,
        v_combined_max_mps=limits.v_combined_max_mps,
    )
    for i in range(len(raw)):
        expected_cmd = np.zeros(3) if stop[i] else map_action(raw[i], ActionMode.NAV_TRAIN)
        expected_enc = encode_executed_action(
            float(expected_cmd[0]), float(expected_cmd[1]), float(expected_cmd[2]), ActionMode.NAV_TRAIN
        )
        assert np.allclose([vf[i].item(), vl[i].item(), yaw[i].item()], expected_cmd, atol=1e-5)
        assert np.allclose(enc[i].numpy(), expected_enc, atol=1e-5)

    # translation_stop_mask zeroes translation while preserving yaw (matches SafetyGate yaw escape).
    t_stop = np.array([False, True, False], dtype=bool)
    vf2, vl2, yaw2, enc2 = map_and_encode_nav_action_batch(
        torch.from_numpy(raw),
        torch.from_numpy(stop),
        v_fwd_max_mps=limits.v_fwd_max_mps,
        v_lat_max_mps=limits.v_lat_max_mps,
        yaw_max_rad_s=limits.yaw_max_rad_s,
        v_combined_max_mps=limits.v_combined_max_mps,
        translation_stop_mask=torch.from_numpy(t_stop),
    )
    assert vf2[1].item() == 0.0 and vl2[1].item() == 0.0
    assert abs(yaw2[1].item() - 0.9 * limits.yaw_max_rad_s) < 1e-5
    assert np.allclose(enc2[1].numpy(), [0.0, 0.0, 0.9], atol=1e-5)
