"""Shared physics-calibrated clearance speed envelope for Task A (training + deployment parity).

Maps confirmed depth clearance along the drone's actual swept motion direction to a continuous
maximum stoppable speed calibrated directly against micro150 PhysX braking measurements:
    d_total(v) = t_eff * v + v^2 / (2 * a_eff)   (a_eff=4.2 m/s^2, t_eff=0.22 s, d_margin=0.62 m)

Properties:
- Never alters PPO's yaw_rate or lateral steering direction; only bounds translational speed
  toward confirmed obstacles or the 3.0 m unverified depth horizon.
- Distinguishes confirmed depth frames (`depth_valid=True`) from missing depth (`depth_valid=False`).
- Identical scalar (MissionEnv / Replay) and batched PyTorch (VectorizedTaskAVecEnv) implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import torch

from airplan_sim.contracts.observation import SECTOR_DISTANCE_SCALE


@dataclass(frozen=True, slots=True)
class ClearanceEnvelopeConfig:
    """Calibrated stopping-distance parameters for the 20 Hz micro150 flight envelope."""

    # Calibrated on PhysX 200 Hz / 20 Hz control (max_accel=4.5 m/s^2):
    # v=2.0->0.90m, v=3.0->1.67m, v=3.5->2.14m, v=4.0->2.67m.
    a_eff_mps2: float = 4.2
    t_eff_s: float = 0.22
    stop_margin_m: float = 0.62
    depth_horizon_m: float = SECTOR_DISTANCE_SCALE  # 3.0 m
    horizontal_fov_deg: float = 60.0
    swept_radius_m: float = 0.45
    overspeed_brake_hysteresis_mps: float = 0.12
    min_momentum_check_mps: float = 0.80


DEFAULT_CLEARANCE_ENVELOPE = ClearanceEnvelopeConfig()


def max_stoppable_speed_mps(
    clearance_m: float, cfg: ClearanceEnvelopeConfig = DEFAULT_CLEARANCE_ENVELOPE
) -> float:
    """Invert ``d_avail = t_eff * v + v^2 / (2 * a_eff)`` for maximum safe speed [m/s]."""
    d_avail = max(0.0, float(clearance_m) - float(cfg.stop_margin_m))
    if d_avail <= 0.0:
        return 0.0
    at = float(cfg.a_eff_mps2) * float(cfg.t_eff_s)
    return max(0.0, math.sqrt(at * at + 2.0 * float(cfg.a_eff_mps2) * d_avail) - at)


def _bin_centers_rad(num_bins: int = 12, fov_deg: float = 60.0) -> np.ndarray:
    half = math.radians(fov_deg * 0.5)
    edges = np.linspace(-half, half, num_bins + 1, dtype=np.float64)
    return 0.5 * (edges[:-1] + edges[1:])


_BIN_CENTERS_NP = _bin_centers_rad(12, 60.0)


def apply_clearance_speed_envelope_scalar(
    raw_action: Sequence[float],
    *,
    vel_bh_xy_mps: tuple[float, float],
    sector_distance_m: Sequence[float],
    sector_valid: Sequence[bool],
    depth_valid: bool,
    front_tof_distance_m: float | None = None,
    front_tof_valid: bool = False,
    v_fwd_max_mps: float = 4.0,
    v_lat_max_mps: float = 1.0,
    cfg: ClearanceEnvelopeConfig = DEFAULT_CLEARANCE_ENVELOPE,
) -> tuple[float, float, float]:
    """Constrain normalized Task A ``(a_fwd, a_lat, a_yaw)`` to confirmed motion-direction clearance.

    Returns normalized ``(a_fwd, a_lat, a_yaw)`` with ``a_yaw`` completely untouched.
    """
    a_fwd = max(0.0, min(1.0, float(raw_action[0])))
    a_lat = max(-1.0, min(1.0, float(raw_action[1])))
    a_yaw = max(-1.0, min(1.0, float(raw_action[2])))
    if not depth_valid:
        return (a_fwd, a_lat, a_yaw)

    # Build 12-column worst-case distance across lower & upper height bands.
    # When depth_valid=True, invalid bins correspond to returns beyond the 3.0 m horizon -> depth_horizon_m.
    dist_arr = np.asarray(sector_distance_m, dtype=np.float64).reshape(2, 12)
    val_arr = np.asarray(sector_valid, dtype=bool).reshape(2, 12)
    col_dist = np.min(np.where(val_arr, dist_arr, float(cfg.depth_horizon_m)), axis=0)

    half_fov = math.radians(cfg.horizontal_fov_deg * 0.5)
    swept_r = float(cfg.swept_radius_m)
    centers = _bin_centers_rad(12, cfg.horizontal_fov_deg) if cfg.horizontal_fov_deg != 60.0 else _BIN_CENTERS_NP

    v_cmd_x = a_fwd * float(v_fwd_max_mps)
    v_cmd_y = a_lat * float(v_lat_max_mps)

    # Check constant-width swept collision tube: a bin at (d, theta) intersects the
    # drone's travel corridor along theta_move iff d * |sin(theta - theta_move)| <= swept_radius_m
    # (narrow angle at 3m so side walls don't false-brake; wide angle at 0.7m so close pillars never slip by!).
    d_clear = float(cfg.depth_horizon_m)
    if v_cmd_x > 1e-4:
        theta_cmd = math.atan2(v_cmd_y, v_cmd_x)
        if abs(theta_cmd) <= half_fov + math.radians(25.0):
            lat_off = col_dist * np.abs(np.sin(centers - theta_cmd))
            mask = (np.cos(centers - theta_cmd) > 0.0) & (lat_off <= swept_r)
            if np.any(mask):
                d_clear = min(d_clear, float(np.min(col_dist[mask])))
            if front_tof_valid and front_tof_distance_m is not None:
                ft = float(front_tof_distance_m)
                if math.isfinite(ft) and ft > 0.0 and ft * abs(math.sin(theta_cmd)) <= swept_r:
                    d_clear = min(d_clear, ft)

    # Also check swept collision tube along actual current horizontal momentum vector (turning inertia!).
    vx_cur, vy_cur = float(vel_bh_xy_mps[0]), float(vel_bh_xy_mps[1])
    v_cur_mag = math.hypot(vx_cur, vy_cur)
    if vx_cur > 0.15 and v_cur_mag >= float(cfg.min_momentum_check_mps):
        theta_vel = math.atan2(vy_cur, vx_cur)
        if abs(theta_vel) <= half_fov + math.radians(25.0):
            lat_off_v = col_dist * np.abs(np.sin(centers - theta_vel))
            mask_v = (np.cos(centers - theta_vel) > 0.0) & (lat_off_v <= swept_r)
            if np.any(mask_v):
                d_clear = min(d_clear, float(np.min(col_dist[mask_v])))
            if front_tof_valid and front_tof_distance_m is not None:
                ft = float(front_tof_distance_m)
                if math.isfinite(ft) and ft > 0.0 and ft * abs(math.sin(theta_vel)) <= swept_r:
                    d_clear = min(d_clear, ft)

    v_safe = max_stoppable_speed_mps(d_clear, cfg)

    # Active brake ONLY on forward component if current forward speed exceeds v_safe;
    # otherwise smoothly cap forward throttle to v_safe without disturbing lateral/yaw carving!
    if vx_cur > v_safe + float(cfg.overspeed_brake_hysteresis_mps):
        a_fwd_out = 0.0
    else:
        a_fwd_out = min(a_fwd, v_safe / max(float(v_fwd_max_mps), 1e-6))

    return (float(a_fwd_out), float(a_lat), float(a_yaw))


def apply_clearance_speed_envelope_batch(
    raw_actions: torch.Tensor,
    *,
    vel_bh_xy_mps: torch.Tensor,
    sector_distance_m: torch.Tensor,
    sector_valid: torch.Tensor,
    depth_valid: torch.Tensor,
    front_tof_distance_m: torch.Tensor | None = None,
    front_tof_valid: torch.Tensor | None = None,
    v_fwd_max_mps: float = 4.0,
    v_lat_max_mps: float = 1.0,
    cfg: ClearanceEnvelopeConfig = DEFAULT_CLEARANCE_ENVELOPE,
) -> torch.Tensor:
    """Batched GPU PyTorch equivalent of ``apply_clearance_speed_envelope_scalar``."""
    dev = raw_actions.device
    dtype = raw_actions.dtype
    n = raw_actions.shape[0]

    a_fwd = raw_actions[:, 0].clamp(0.0, 1.0)
    a_lat = raw_actions[:, 1].clamp(-1.0, 1.0)
    a_yaw = raw_actions[:, 2].clamp(-1.0, 1.0)

    horizon = float(cfg.depth_horizon_m)
    dist_grid = sector_distance_m.reshape(n, 2, 12)
    val_grid = sector_valid.reshape(n, 2, 12)
    col_dist = torch.where(val_grid, dist_grid, horizon).min(dim=1).values  # (N, 12)

    half_fov = math.radians(cfg.horizontal_fov_deg * 0.5)
    max_angle = half_fov + math.radians(25.0)
    swept_r = float(cfg.swept_radius_m)
    centers = torch.as_tensor(
        _bin_centers_rad(12, cfg.horizontal_fov_deg), device=dev, dtype=dtype
    ).unsqueeze(0)  # (1, 12)

    v_cmd_x = a_fwd * float(v_fwd_max_mps)
    v_cmd_y = a_lat * float(v_lat_max_mps)
    theta_cmd = torch.atan2(v_cmd_y, v_cmd_x.clamp_min(1e-6))
    cmd_active = (v_cmd_x > 1e-4) & (torch.abs(theta_cmd) <= max_angle)
    d_ang_cmd = centers - theta_cmd.unsqueeze(1)
    mask_cmd = (
        (torch.cos(d_ang_cmd) > 0.0)
        & ((col_dist * torch.abs(torch.sin(d_ang_cmd))) <= swept_r)
        & cmd_active.unsqueeze(1)
    )
    d_cmd = torch.where(mask_cmd, col_dist, horizon).min(dim=1).values

    vx_cur = vel_bh_xy_mps[:, 0]
    vy_cur = vel_bh_xy_mps[:, 1]
    v_cur_mag = torch.hypot(vx_cur, vy_cur)
    theta_vel = torch.atan2(vy_cur, vx_cur.clamp_min(1e-6))
    vel_active = (
        (vx_cur > 0.15)
        & (v_cur_mag >= float(cfg.min_momentum_check_mps))
        & (torch.abs(theta_vel) <= max_angle)
    )
    d_ang_vel = centers - theta_vel.unsqueeze(1)
    mask_vel = (
        (torch.cos(d_ang_vel) > 0.0)
        & ((col_dist * torch.abs(torch.sin(d_ang_vel))) <= swept_r)
        & vel_active.unsqueeze(1)
    )
    d_vel = torch.where(mask_vel, col_dist, horizon).min(dim=1).values

    d_clear = torch.minimum(d_cmd, d_vel)

    if front_tof_distance_m is not None and front_tof_valid is not None:
        tof_ok = front_tof_valid & torch.isfinite(front_tof_distance_m) & (front_tof_distance_m > 0.0)
        cmd_hit = cmd_active & ((front_tof_distance_m * torch.abs(torch.sin(theta_cmd))) <= swept_r)
        vel_hit = vel_active & ((front_tof_distance_m * torch.abs(torch.sin(theta_vel))) <= swept_r)
        use_tof = tof_ok & (cmd_hit | vel_hit)
        d_clear = torch.where(use_tof, torch.minimum(d_clear, front_tof_distance_m), d_clear)

    d_avail = (d_clear - float(cfg.stop_margin_m)).clamp_min(0.0)
    at = float(cfg.a_eff_mps2) * float(cfg.t_eff_s)
    v_safe = (torch.sqrt(at * at + 2.0 * float(cfg.a_eff_mps2) * d_avail) - at).clamp_min(0.0)

    overspeed = vx_cur > (v_safe + float(cfg.overspeed_brake_hysteresis_mps))
    a_fwd_capped = torch.where(
        overspeed,
        torch.zeros_like(a_fwd),
        torch.minimum(a_fwd, v_safe / max(float(v_fwd_max_mps), 1e-6)),
    )
    a_fwd_out = torch.where(depth_valid, a_fwd_capped, a_fwd)
    return torch.stack((a_fwd_out, a_lat, a_yaw), dim=-1)
