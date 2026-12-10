"""Pure-CPU unit tests for post-impact attitude recovery and lift-preserving motor desaturation."""

from __future__ import annotations

import math
import torch

from airplan_sim.propulsion import compute_attitude_recovery_torque, desaturate_rotor_thrusts


def _x_quad_motor_mix(arm_m: float = 0.026, k_yaw: float = 0.01) -> torch.Tensor:
    """Inverse thrust allocation matrix for a symmetric X-quadrotor."""
    alloc = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [arm_m, -arm_m, arm_m, -arm_m],
            [-arm_m, -arm_m, arm_m, arm_m],
            [k_yaw, -k_yaw, -k_yaw, k_yaw],
        ],
        dtype=torch.float32,
    )
    return torch.linalg.inv(alloc)


def test_desaturate_preserves_uprighting_authority_when_tilted_and_opens_pullup_when_upright() -> None:
    mix = _x_quad_motor_mix()
    max_t = 0.70
    # Huge collective pull-up + large roll torque + strong yaw braking during post-impact spin.
    huge_thrust = torch.tensor(4.0 * 1.5 * max_t)
    torque_b = torch.tensor([0.08, 0.0, -0.005])

    # Moderately tilted (r22 = 0.70 ~ 45 deg) while falling fast: must cap collective at 0.76 * max_t
    # so pure roll/pitch differential retains >= 0.20 * max_t per motor (0.40 * max_t left-vs-right).
    rt_tilted = desaturate_rotor_thrusts(
        mix, huge_thrust, torque_b, max_t, r22=0.70, wz_b=35.0, falling_fast=True
    )
    assert float(rt_tilted.mean().item()) <= 0.76 * max_t + 1e-5
    roll_diff_tilted = float((0.5 * ((rt_tilted[0] + rt_tilted[2]) - (rt_tilted[1] + rt_tilted[3]))).abs().item())
    assert roll_diff_tilted >= 0.39 * max_t

    # High-tilt braking band (r22 = 0.75 >= 0.72) while falling fast: opens collective to 0.85 * max_t
    # for aggressive post-impact horizontal braking while retaining >= 0.14 * max_t per motor roll/pitch.
    rt_brake = desaturate_rotor_thrusts(
        mix, huge_thrust, torque_b, max_t, r22=0.75, wz_b=35.0, falling_fast=True
    )
    assert float(rt_brake.mean().item()) <= 0.85 * max_t + 1e-5
    roll_diff_brake = float((0.5 * ((rt_brake[0] + rt_brake[2]) - (rt_brake[1] + rt_brake[3]))).abs().item())
    assert roll_diff_brake >= 0.27 * max_t

    # Nearly upright (r22 = 0.92 ~ 23 deg) while falling fast: opens collective to 0.90 * max_t
    # for maximum vertical pull-up before touching the floor.
    rt_upright = desaturate_rotor_thrusts(
        mix, huge_thrust, torque_b, max_t, r22=0.92, wz_b=35.0, falling_fast=True
    )
    assert float(rt_upright.mean().item()) >= 0.85 * max_t
    assert float(rt_upright.max().item()) <= max_t + 1e-6
    assert float(rt_upright.min().item()) >= 0.0

    # Even when rp_peak momentarily dips near zero during fast spin (|wz_b| > 12), collective must
    # stay below max_t so yaw braking retains non-zero differential headroom.
    rt_low_rp = desaturate_rotor_thrusts(
        mix, huge_thrust, torch.tensor([0.001, 0.0, -0.005]), max_t, r22=0.70, wz_b=35.0, falling_fast=True
    )
    assert float(rt_low_rp.mean().item()) <= 0.76 * max_t + 1e-5
    yaw_diff = float(((rt_low_rp[0] + rt_low_rp[3]) - (rt_low_rp[1] + rt_low_rp[2])).abs().item())
    assert yaw_diff > 0.10 * max_t

    # Wrong-way thrust throttle-back (min_coll_frac=0.20): when high-altitude post-impact precession
    # points body +Z along knockback velocity, low collective stays near 0.20 * max_t instead of clamping up to 0.45.
    rt_throttle = desaturate_rotor_thrusts(
        mix,
        torch.tensor(4.0 * 0.20 * max_t),
        torque_b,
        max_t,
        r22=0.55,
        wz_b=30.0,
        falling_fast=False,
        min_coll_frac=0.20,
    )
    assert float(rt_throttle.mean().item()) <= 0.22 * max_t
    assert float(rt_throttle.min().item()) >= 0.0
    assert float(rt_throttle.max().item()) <= max_t + 1e-6

    # Low-spin armor-plate bounce (|wz_b| <= 8, e.g. Task B): must keep coll_max = 0.62 * max_t so
    # fast pitch tumble arrest retains full differential torque when passing through upright.
    rt_low_spin = desaturate_rotor_thrusts(
        mix, huge_thrust, torch.tensor([0.0, -0.08, 0.0]), max_t, r22=0.92, wz_b=1.0, falling_fast=True
    )
    assert float(rt_low_spin.mean().item()) <= 0.62 * max_t + 1e-5
    pitch_diff = float((0.5 * ((rt_low_spin[2] + rt_low_spin[3]) - (rt_low_spin[0] + rt_low_spin[1]))).abs().item())
    assert pitch_diff >= 0.70 * max_t


def test_desaturate_urgent_pullup_opens_lift_for_low_spin_plunge_without_affecting_default() -> None:
    mix = _x_quad_motor_mix()
    max_t = 0.70
    huge_thrust = torch.tensor(4.0 * 1.5 * max_t)
    torque_b = torch.tensor([0.04, 0.02, -0.002])

    # Default urgent_pullup=False preserves 0.62 * max_t low-spin cap (Task B protection).
    rt_default = desaturate_rotor_thrusts(
        mix, huge_thrust, torque_b, max_t, r22=0.95, wz_b=-1.4, falling_fast=True, urgent_pullup=False
    )
    assert float(rt_default.mean().item()) <= 0.62 * max_t + 1e-5

    # Explicit urgent_pullup=True (e.g. post-dart upright plunge with low spin or ground-escape)
    # opens collective to 0.90 * max_t while keeping every rotor inside [0, max_t].
    rt_urgent = desaturate_rotor_thrusts(
        mix, huge_thrust, torque_b, max_t, r22=0.95, wz_b=-1.4, falling_fast=True, urgent_pullup=True
    )
    assert float(rt_urgent.mean().item()) >= 0.88 * max_t
    assert float(rt_urgent.max().item()) <= max_t + 1e-6
    assert float(rt_urgent.min().item()) >= 0.0


def test_stage_b_attitude_recovery_gyroscopic_alignment_and_inverted_singularity() -> None:
    inertia = torch.diag(torch.tensor([1.51724e-4, 1.51724e-4, 2.41572e-4], dtype=torch.float32))
    desired_up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
    desired_rot = torch.eye(3, dtype=torch.float32)
    yaw_err = torch.tensor(0.5, dtype=torch.float32)

    # 75 deg roll tilt (r22 ~ 0.259) while spinning rapidly at wz = 45 rad/s (Stage B).
    ang = math.radians(75.0)
    rot_tilted = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(ang), -math.sin(ang)],
            [0.0, math.sin(ang), math.cos(ang)],
        ],
        dtype=torch.float32,
    )
    wz = 45.0
    tau_m = 0.025
    omega_b = torch.tensor([0.0, 0.0, wz], dtype=torch.float32)
    max_yaw_t = torch.tensor(0.004, dtype=torch.float32)
    torque_b, tumble_arrest, reset_heading = compute_attitude_recovery_torque(
        rot_tilted,
        desired_rot,
        desired_up,
        yaw_err,
        omega_b,
        inertia,
        tau_m,
        max_yaw_torque=max_yaw_t,
    )
    assert tumble_arrest is False
    assert reset_heading is True
    # Pure roll tilt error is along -X_b; gyroscopic precession torque must be led by atan(-wz * tau_m).
    ideal_ff = torch.tensor([0.0, 1.0], dtype=torch.float32)  # (omega_des_y, -omega_des_x) for omega_des_x < 0
    phi = math.atan(-wz * tau_m)
    c, s = math.cos(phi), math.sin(phi)
    ideal_led = torch.tensor([c * ideal_ff[0] - s * ideal_ff[1], s * ideal_ff[0] + c * ideal_ff[1]])
    cmd_xy = torque_b[:2]
    cos_align = float((cmd_xy @ ideal_led) / (cmd_xy.norm() * ideal_led.norm() + 1e-9))
    assert cos_align > 0.85, f"Stage B torque misaligned with led gyroscopic precession: cos={cos_align:.3f}"

    # Near-180 deg inverted singularity (r22 = -1.0) must produce finite non-zero flip torque.
    rot_inv = torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32))
    torque_inv, tumble_inv, reset_inv = compute_attitude_recovery_torque(
        rot_inv,
        desired_rot,
        desired_up,
        yaw_err,
        torch.tensor([0.0, 0.0, -30.0], dtype=torch.float32),
        inertia,
        tau_m,
        max_yaw_torque=max_yaw_t,
    )
    assert tumble_inv is False and reset_inv is True
    assert torch.isfinite(torque_inv).all()
    assert float(torque_inv[:2].norm().item()) > 1e-3
