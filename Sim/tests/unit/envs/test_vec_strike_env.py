"""Unit tests verifying numerical parity of VectorizedTaskBVecEnv batch helpers."""

from __future__ import annotations

import math

import numpy as np
import torch

from airplan_sim.contracts.action import ActionMode, map_action
from airplan_sim.contracts.events import ControllerEvent, EventType
from airplan_sim.contracts.observation import (
    EGO_VELOCITY_SCALE_VEL5,
    ObservationV1Inputs,
    ObservationV2Inputs,
    pack_observation_v2,
)
from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.core.frames import quat_xyzw_to_matrix, world_to_bh, world_to_body
from airplan_sim.envs.vec_strike_env import (
    PHASE_OUTBOUND,
    PHASE_RECOVER,
    PHASE_RETURN,
    PHASE_STRIKE,
    compute_task_b_reward_batch,
    map_task_b_action_batch,
    pack_observation_v2_task_b_batch,
)
from airplan_sim.training.rewards import BReward, BRewardConfig


def test_pack_observation_v2_task_b_batch_matches_scalar_v2_and_vel5() -> None:
    yaw = 0.65
    quat = (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))
    rot = quat_xyzw_to_matrix(quat)
    pos = (-6.2, 0.8, 1.35)
    vel = (-3.6, 0.4, -0.1)
    ang_w = (0.1, -0.2, 0.3)
    wp = (-11.465, 0.0, 1.25)
    pc = (-11.465, 0.0, 1.30)
    pn = (1.0, 0.0, 0.0)
    sec_d = tuple(np.linspace(0.6, 2.9, 24).tolist())
    sec_v = tuple(bool(i % 2 == 0) for i in range(24))

    for vel_scale in (3.0, EGO_VELOCITY_SCALE_VEL5):
        v1_in = ObservationV1Inputs(
            target_rel_bh_m=world_to_bh(tuple(wp[i] - pos[i] for i in range(3)), yaw),
            target_horizontal_distance_m=math.hypot(wp[0] - pos[0], wp[1] - pos[1]),
            velocity_bh_mps=world_to_bh(vel, yaw),
            gravity_body_unit=world_to_body((0.0, 0.0, -1.0), quat),
            angular_velocity_body_rad_s=world_to_body(ang_w, quat),
            height_agl_m=0.0,
            vertical_velocity_world_mps=vel[2],
            executed_actions=((0.1, 0.0, 0.0), (0.8, -0.2, 0.1)),
            pose_valid=True,
            depth_valid=True,
            height_valid=False,
            pose_age_s=0.0,
            depth_age_s=0.05,
            fc_position_precision_m=None,
            fc_velocity_precision_mps=None,
            sector_distance_m=sec_d,
            sector_valid=sec_v,
            closure_speed_mps=(0.0,) * 12,
            closure_valid=(False,) * 12,
        )
        rel_plate = tuple(pc[i] - pos[i] for i in range(3))
        spd = math.sqrt(sum(v * v for v in vel))
        facing = -sum(vel[i] * pn[i] for i in range(3)) / spd
        v2_in = ObservationV2Inputs(
            v1=v1_in,
            plate_relative_bh_m=world_to_bh(rel_plate, yaw),
            plate_normal_bh=world_to_bh(pn, yaw),
            plate_valid=True,
            plate_confidence=1.0,
            plate_age_s=0.0,
            plate_distance_m=math.sqrt(sum(x * x for x in rel_plate)),
            plate_facing_cos=facing,
            dart_relative_bh_m=(0.0, 0.0, 0.0),
            dart_relative_velocity_bh_mps=(0.0, 0.0, 0.0),
            dart_ttc_s=0.0,
            dart_valid=False,
            dart_confidence=0.0,
            dart_age_s=0.0,
            phase_onehot=(0.0, 1.0, 0.0, 0.0),
            engage_speed_margin=0.0,
            engagement_cosine=0.0,
        )
        expected = pack_observation_v2(v2_in, ego_velocity_scale=vel_scale)
        actual = pack_observation_v2_task_b_batch(
            pos_local_m=torch.tensor([pos], dtype=torch.float32),
            vel_world_mps=torch.tensor([vel], dtype=torch.float32),
            quat_xyzw=torch.tensor([quat], dtype=torch.float32),
            ang_vel_world_rad_s=torch.tensor([ang_w], dtype=torch.float32),
            body_to_world=torch.from_numpy(np.asarray([rot], dtype=np.float32)),
            yaw_rad=torch.tensor([yaw], dtype=torch.float32),
            safe_waypoint_local_m=torch.tensor([wp], dtype=torch.float32),
            executed_actions=torch.tensor([[0.8, -0.2, 0.1]], dtype=torch.float32),
            prev_executed_actions=torch.tensor([[0.1, 0.0, 0.0]], dtype=torch.float32),
            pose_valid=torch.tensor([True]),
            depth_valid=torch.tensor([True]),
            depth_age_s=torch.tensor([0.05], dtype=torch.float32),
            sector_dist_m=torch.tensor([sec_d], dtype=torch.float32),
            sector_valid=torch.tensor([sec_v], dtype=torch.bool),
            plate_center_local_m=torch.tensor([pc], dtype=torch.float32),
            plate_normal_world=torch.tensor([pn], dtype=torch.float32),
            phase=torch.tensor([PHASE_STRIKE], dtype=torch.long),
            ego_velocity_scale=vel_scale,
        )[0]
        assert np.allclose(actual, expected, atol=1e-5)


def test_compute_task_b_reward_batch_matches_scalar_b_reward() -> None:
    cfg = BRewardConfig()
    rew_fn = BReward(cfg)
    pc = (-11.465, 0.0, 1.30)
    pn = (1.0, 0.0, 0.0)
    wp = (-11.465, 0.0, 1.25)
    yaw = math.pi
    quat = (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))
    st0 = StateEstimate(
        position_world_m=(-9.5, 0.2, 1.25),
        velocity_world_mps=(-2.4, 0.0, 0.0),
        orientation_world_xyzw=quat,
        angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
        height_world_z_m=1.25,
        height_agl_down_tof_m=None,
        height_valid=False,
        position_precision_m=0.1,
        velocity_precision_mps=0.05,
        source=StateSource.SIM_IDEAL,
        capture_time_s=1.0,
        arrival_time_s=1.0,
        use_time_s=1.0,
        frame_id=1,
        reset_counter=0,
        validity=True,
    )
    st1 = StateEstimate(
        position_world_m=(-9.38, 0.15, 1.25),
        velocity_world_mps=(-2.4, 0.0, 0.0),
        orientation_world_xyzw=quat,
        angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
        height_world_z_m=1.25,
        height_agl_down_tof_m=None,
        height_valid=False,
        position_precision_m=0.1,
        velocity_precision_mps=0.05,
        source=StateSource.SIM_IDEAL,
        capture_time_s=1.05,
        arrival_time_s=1.05,
        use_time_s=1.05,
        frame_id=2,
        reset_counter=0,
        validity=True,
    )
    rew_fn.reset(st0, wp)
    prev_pot = -math.dist(st0.position_world_m, wp) / cfg.potential_scale_m
    ev = [ControllerEvent(EventType.STRIKE_VALID, {}, 1.05)]
    scalar_r, _ = rew_fn.step(
        st1,
        wp,
        ev,
        terminated=False,
        phase="STRIKE",
        plate_center=pc,
        plate_normal=pn,
        min_sector_distance_m=0.45,
        protection_intervened=False,
        executed_action=(0.8, 0.0, 0.0),
        prev_executed_action=(0.7, 0.1, 0.0),
    )
    batch_r, _ = compute_task_b_reward_batch(
        pos_local_m=torch.tensor([st1.position_world_m], dtype=torch.float32),
        vel_world_mps=torch.tensor([st1.velocity_world_mps], dtype=torch.float32),
        yaw_rad=torch.tensor([yaw], dtype=torch.float32),
        safe_waypoint_local_m=torch.tensor([wp], dtype=torch.float32),
        prev_waypoint_local_m=torch.tensor([wp], dtype=torch.float32),
        prev_potential=torch.tensor([prev_pot], dtype=torch.float32),
        phase=torch.tensor([PHASE_STRIKE], dtype=torch.long),
        plate_center_local_m=torch.tensor([pc], dtype=torch.float32),
        plate_normal_world=torch.tensor([pn], dtype=torch.float32),
        just_recognized=torch.tensor([False]),
        just_strike_valid=torch.tensor([True]),
        just_strike_invalid=torch.tensor([False]),
        just_recovered=torch.tensor([False]),
        just_return_reached=torch.tensor([False]),
        just_landed=torch.tensor([False]),
        crashed=torch.tensor([False]),
        pose_lost=torch.tensor([False]),
        min_sector_m=torch.tensor([0.45], dtype=torch.float32),
        has_sector_valid=torch.tensor([True]),
        protection_intervened=torch.tensor([False]),
        executed_actions=torch.tensor([[0.8, 0.0, 0.0]], dtype=torch.float32),
        prev_executed_actions=torch.tensor([[0.7, 0.1, 0.0]], dtype=torch.float32),
        cfg=cfg,
    )
    assert math.isclose(float(batch_r[0].item()), scalar_r, abs_tol=1e-4)


def test_map_task_b_action_batch_matches_mode_limits_and_gate() -> None:
    raw = torch.tensor(
        [[1.0, 0.5, -0.5], [1.0, 0.0, 0.5], [1.0, 0.5, 0.5], [1.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    phases = torch.tensor([PHASE_OUTBOUND, PHASE_STRIKE, PHASE_RECOVER, PHASE_RETURN], dtype=torch.long)
    vf, vl, yr, _ = map_task_b_action_batch(
        raw,
        phase=phases,
        strike_permission=torch.tensor([False, True, False, False]),
        pose_stop_mask=torch.tensor([False, False, False, False]),
        translation_stop_mask=torch.tensor([False, False, False, True]),
    )
    for idx, mode in enumerate((ActionMode.NAV_TRAIN, ActionMode.STRIKE, ActionMode.RECOVER, ActionMode.RETURN)):
        exp = map_action(raw[idx].tolist(), mode)
        if idx == 3:
            assert float(vf[idx]) == 0.0 and float(vl[idx]) == 0.0
            assert math.isclose(float(yr[idx]), float(exp[2]), abs_tol=1e-5)
        else:
            assert np.allclose([float(vf[idx]), float(vl[idx]), float(yr[idx])], exp, atol=1e-5)
