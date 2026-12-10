"""Four-rotor propulsion model for USD airframes in Isaac Lab."""

from dataclasses import dataclass
from math import atan, cos, expm1, isfinite, sin
from pathlib import Path

import torch
import yaml


@dataclass(frozen=True)
class PropulsionConfig:
    max_thrust_n: float
    reaction_torque_per_thrust_m: float
    motor_time_constant_s: float

    def __post_init__(self):
        for name in ("max_thrust_n", "reaction_torque_per_thrust_m", "motor_time_constant_s"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"Set propulsion.{name} to a finite number from the motor calibration.")
        if self.max_thrust_n <= 0 or self.motor_time_constant_s <= 0:
            raise ValueError("Motor maximum thrust and time constant must be positive.")
        if self.reaction_torque_per_thrust_m < 0:
            raise ValueError("The reaction torque to thrust ratio must be non-negative.")

    @classmethod
    def from_file(cls, path: Path) -> "PropulsionConfig":
        with path.open(encoding="utf-8") as stream:
            try:
                settings = yaml.safe_load(stream)
            except yaml.YAMLError as error:
                raise ValueError(f"Invalid YAML in {path}: {error}") from error
        section = settings.get("propulsion") if isinstance(settings, dict) else None
        if not isinstance(section, dict):
            raise ValueError("The airframe YAML needs a propulsion mapping.")
        return cls(
            max_thrust_n=section.get("max_thrust_n"),
            reaction_torque_per_thrust_m=section.get("reaction_torque_per_thrust_m"),
            motor_time_constant_s=section.get("motor_time_constant_s"),
        )


class QuadrotorPropulsion:
    """Convert normalized rotor speed commands to a batched root-body wrench."""

    def __init__(
        self,
        config: PropulsionConfig,
        rotor_layout: dict,
        num_envs: int,
        physics_dt_s: float,
        device: str | torch.device,
    ):
        if len(rotor_layout) != 4 or num_envs <= 0:
            raise ValueError("Propulsion requires four rotors and at least one environment.")
        if not isfinite(physics_dt_s) or physics_dt_s <= 0:
            raise ValueError("The propulsion step duration must be positive and finite.")

        self.rotor_names = tuple(rotor_layout)
        self.speed_fraction = torch.zeros((num_envs, 4), dtype=torch.float32, device=device)
        rotors = list(rotor_layout.values())
        self._positions = self.speed_fraction.new_tensor([rotor["position_body_m"] for rotor in rotors])
        axes = self.speed_fraction.new_tensor([rotor["thrust_axis_body"] for rotor in rotors])
        if self._positions.shape != (4, 3) or axes.shape != (4, 3):
            raise ValueError("Rotor positions and thrust axes must each have three components.")
        axis_lengths = torch.linalg.vector_norm(axes, dim=1, keepdim=True)
        if not (torch.isfinite(self._positions).all() and torch.isfinite(axis_lengths).all()) or (
            axis_lengths <= 0
        ).any():
            raise ValueError("Rotor positions must be finite and thrust axes must be nonzero and finite.")
        self._axes = axes / axis_lengths

        spin = [rotor["spin_from_above"] for rotor in rotors]
        if any(direction not in ("cw", "ccw") for direction in spin):
            raise ValueError("Rotor spin directions must be cw or ccw.")
        # Viewed from above, a clockwise rotor produces a positive reaction about its thrust axis.
        reaction_sign = self.speed_fraction.new_tensor([1.0 if direction == "cw" else -1.0 for direction in spin])
        self._reaction_arm = config.reaction_torque_per_thrust_m * reaction_sign
        self._max_thrust = config.max_thrust_n
        self._speed_response = -expm1(-physics_dt_s / config.motor_time_constant_s)

    def reset(self, env_ids=None) -> None:
        """Stop the motor state for the selected environments."""
        selection = slice(None) if env_ids is None else env_ids
        self.speed_fraction[selection] = 0.0

    def _torque_per_thrust(self, root_com_body_m: torch.Tensor) -> torch.Tensor:
        arms = self._positions - root_com_body_m.to(self.speed_fraction)[:, None, :]
        axes = self._axes.expand_as(arms)
        return torch.linalg.cross(arms, axes, dim=-1) + self._reaction_arm[:, None] * axes

    def thrust_allocation_matrix(self, root_com_body_m: torch.Tensor) -> torch.Tensor:
        """Map rotor thrusts [N] to body +Z thrust [N] and body torque [N m]."""
        torque = self._torque_per_thrust(root_com_body_m).transpose(-2, -1)
        vertical = self._axes[:, 2].expand(torque.shape[0], 1, -1)
        return torch.cat((vertical, torque), dim=1)

    @torch.no_grad()
    def step(self, commands: torch.Tensor, root_com_body_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return force [N] and torque [N m] about the root link's CoM, in its frame.

        Commands have shape (num_envs, 4) and follow rotor_names. A command between
        zero and one is a target fraction of maximum rotor speed. Non-finite
        commands are treated as zero and finite values are clipped to that range.
        """
        if commands.shape != self.speed_fraction.shape:
            raise ValueError(f"Motor commands must have shape {tuple(self.speed_fraction.shape)}.")
        if root_com_body_m.shape != (self.speed_fraction.shape[0], 3):
            raise ValueError("Root-link center of mass must have shape (num_envs, 3).")

        target = torch.nan_to_num(commands.to(self.speed_fraction), nan=0.0, posinf=0.0, neginf=0.0)
        self.speed_fraction.lerp_(target.clamp_(0.0, 1.0), self._speed_response)
        thrust = self._max_thrust * self.speed_fraction.square()
        forces = thrust[..., None] * self._axes
        torques = thrust[..., None] * self._torque_per_thrust(root_com_body_m)
        return forces.sum(dim=1), torques.sum(dim=1)

    def queue_wrench(self, asset, commands: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Queue propulsion once per physics step before the caller writes to PhysX."""
        root_com = asset.data.body_com_pose_b.torch[:, 0, :3]
        force, torque = self.step(commands, root_com)
        asset.instantaneous_wrench_composer.add_forces_and_torques_index(
            forces=force[:, None, :],
            torques=torque[:, None, :],
            body_ids=[0],
            is_global=False,
        )
        return force, torque


def _rot2d_xy(vec2: torch.Tensor, angle_rad: float) -> torch.Tensor:
    c = cos(angle_rad)
    s = sin(angle_rad)
    return torch.stack((c * vec2[0] - s * vec2[1], s * vec2[0] + c * vec2[1]))


def compute_attitude_recovery_torque(
    rotation: torch.Tensor,
    desired_rotation: torch.Tensor,
    desired_up: torch.Tensor,
    yaw_err: torch.Tensor,
    omega_b: torch.Tensor,
    inertia: torch.Tensor,
    motor_time_constant_s: float,
    *,
    max_yaw_torque: torch.Tensor,
) -> tuple[torch.Tensor, bool, bool]:
    """Compute body-frame attitude recovery torque with two-stage tumble arrest + gyroscopic uprighting.

    Returns ``(torque_b, tumble_arrest, reset_heading)``:
    - Normal flight (``|wz_b| <= 6``, ``w_perp <= 18``, ``R22 >= 0.70``): exact SO(3) PD tracking.
    - Stage A (``w_perp > 18 rad/s``): end-over-end tumble arrest — dedicates 100% roll/pitch
      authority to Euler-precession phase-led body rate damping (``~240 rad/s^2``) so motor lag
      never pumps the tumble.
    - Stage B (``w_perp <= 18`` and ``|wz_b| > 6`` or ``R22 < 0.70``): singularity-free reduced
      attitude with exact gyroscopic precession feedforward ``+I_zz * wz * (w_dy, -w_dx)`` and
      motor-lag phase lead (``atan(-wz * tau_m)`` on attitude, ``atan(omega_p * tau_m)`` on rate
      damping), keeping world-Z yaw strictly out of body roll/pitch.
    """
    wz_b = float(omega_b[2].item())
    w_perp = float(torch.linalg.vector_norm(omega_b[:2]).item())
    r22 = float(rotation[2, 2].item())
    reset_heading = abs(wz_b) > 8.0 or r22 < 0.70 or w_perp > 18.0
    eff_yaw_err = yaw_err * 0.0 if reset_heading else yaw_err

    if r22 < 0.866 or abs(float(eff_yaw_err.item())) > 1.22 or reset_heading:
        tilt_axis_w = torch.linalg.cross(rotation[:, 2], desired_up)
        tilt_sin = torch.linalg.vector_norm(tilt_axis_w)
        tilt_cos = (rotation[:, 2] * desired_up).sum().clamp(-1.0, 1.0)
        tilt_angle = torch.atan2(tilt_sin, tilt_cos)
        if float(tilt_sin.item()) < 0.05 and float(tilt_cos.item()) < 0.0:
            # Near 180 deg inverted singularity: pick a fixed WORLD horizontal flip axis
            # projected into body XY so flip torque stays coherent in world frame while spinning.
            world_x_b = rotation.T @ rotation.new_tensor([1.0, 0.0, 0.0])
            ax_xy = world_x_b[:2]
            ax_norm = torch.linalg.vector_norm(ax_xy)
            if float(ax_norm.item()) > 1e-4:
                tilt_err_xy = (ax_xy / ax_norm) * 3.14159265
            else:
                tilt_err_xy = rotation.new_tensor([3.14159265, 0.0])
        else:
            tilt_err_w = tilt_axis_w * (tilt_angle / tilt_sin.clamp_min(1e-6))
            tilt_err_xy = (rotation.T @ tilt_err_w)[:2]
        err_z = eff_yaw_err if not reset_heading else eff_yaw_err * 0.0
        err_b = torch.stack((tilt_err_xy[0], tilt_err_xy[1], err_z))
    else:
        angle_error_w = 0.5 * torch.linalg.cross(rotation.T, desired_rotation.T, dim=-1).sum(dim=0)
        err_b = rotation.T @ angle_error_w

    I_xx = float(inertia[0, 0].item())
    I_zz = float(inertia[2, 2].item())
    tau_m = max(0.0, float(motor_time_constant_s))
    tumble_arrest = w_perp > 18.0

    if tumble_arrest:
        omega_p = ((I_zz - I_xx) / max(I_xx, 1e-9)) * wz_b
        phi_w = max(-1.05, min(1.05, atan(omega_p * tau_m)))
        tau_xy = _rot2d_xy(I_xx * (-28.0 * omega_b[:2]), phi_w)
        tau_z = inertia[2, 2] * (-22.0 * omega_b[2])
        torque_b = torch.stack((tau_xy[0], tau_xy[1], tau_z))
    elif abs(wz_b) > 6.0 or r22 < 0.70:
        kd_rp = 18.0
        omega_des = 8.0 * err_b[:2]
        max_att_rate = 16.0 / (1.0 + 0.02 * abs(wz_b))
        od_norm = float(torch.linalg.vector_norm(omega_des).item())
        if od_norm > max_att_rate:
            omega_des = omega_des * (max_att_rate / od_norm)
        # Exact gyroscopic precession feedforward (led at body-frame rotation -wz) plus unified
        # tracking-error damping (led at Euler precession omega_p) so they never fight each other.
        gain_u = (1.0 + (wz_b * tau_m) ** 2) ** 0.5
        tau_ff = (min(gain_u, 1.45) * I_zz * wz_b) * torch.stack(
            (omega_des[1], -omega_des[0])
        )
        phi_u = max(-1.25, min(1.25, atan(-wz_b * tau_m)))
        tau_ff_led = _rot2d_xy(tau_ff, phi_u)

        tau_err = I_xx * (kd_rp * (omega_des - omega_b[:2]))
        omega_p = ((I_zz - I_xx) / max(I_xx, 1e-9)) * wz_b
        phi_w = max(-1.05, min(1.05, atan(omega_p * tau_m)))
        tau_err_led = _rot2d_xy(tau_err, phi_w)

        tau_xy = tau_ff_led + tau_err_led
        tau_z = inertia[2, 2] * (100.0 * err_b[2] - 22.0 * omega_b[2])
        torque_b = torch.stack((tau_xy[0], tau_xy[1], tau_z))
    else:
        torque_b = inertia @ (100.0 * err_b - 16.0 * omega_b)

    torque_b = torch.stack(
        (torque_b[0], torque_b[1], torque_b[2].clamp(-max_yaw_torque, max_yaw_torque))
    )
    return torque_b, tumble_arrest, reset_heading


def desaturate_rotor_thrusts(
    motor_mix: torch.Tensor,
    thrust: torch.Tensor,
    torque_b: torch.Tensor,
    max_thrust: float,
    *,
    r22: float,
    wz_b: float,
    tumble_arrest: bool = False,
    falling_fast: bool = False,
    urgent_pullup: bool = False,
    min_coll_frac: float = 0.45,
) -> torch.Tensor:
    """Lift-preserving proportional motor desaturation (roll/pitch priority, yaw into headroom).

    Never subtracts a huge roll/pitch peak excess from collective (which collapses 3 rotors
    to zero and causes free-fall). Preserves roll/pitch torque direction strictly inside
    ``[0, max_thrust]`` while reserving yaw headroom during rapid spin.
    """
    t_coll = motor_mix[:, 0] * thrust
    t_rp = motor_mix[:, 1:3] @ torque_b[:2]
    t_yaw = motor_mix[:, 3] * torque_b[2]
    rp_peak = t_rp.abs().max()

    spin_falling = (falling_fast and abs(wz_b) > 8.0) or urgent_pullup
    if tumble_arrest:
        t_coll = t_coll.clamp(0.0, max_thrust)
    elif r22 >= 0.25 and (
        float(rp_peak.item()) > 0.15 * max_thrust or abs(wz_b) > 12.0
    ):
        if spin_falling and r22 >= 0.88:
            coll_max = 0.90 * max_thrust
        elif spin_falling and r22 >= 0.72:
            coll_max = 0.85 * max_thrust
        elif spin_falling and r22 >= 0.68:
            coll_max = 0.76 * max_thrust
        elif spin_falling and r22 >= 0.40:
            coll_max = 0.68 * max_thrust
        else:
            coll_max = 0.62 * max_thrust
        t_coll = t_coll.clamp(min=float(min_coll_frac) * max_thrust, max=coll_max)
    else:
        t_coll = t_coll.clamp(0.0, max_thrust)

    yaw_reserve = (
        0.0
        if (tumble_arrest or r22 < 0.40)
        else (0.08 * max_thrust if abs(wz_b) > 10.0 else 0.0)
    )
    if spin_falling and r22 >= 0.88:
        min_rp_room = 0.10 * max_thrust
    elif spin_falling and r22 >= 0.72:
        min_rp_room = 0.14 * max_thrust
    elif spin_falling and r22 >= 0.68:
        min_rp_room = 0.20 * max_thrust
    elif spin_falling and r22 >= 0.40:
        min_rp_room = 0.24 * max_thrust
    else:
        min_rp_room = 0.20 * max_thrust
    rp_headroom = (torch.minimum(max_thrust - t_coll, t_coll).min() - yaw_reserve).clamp_min(
        min_rp_room
    )
    rp_scale = (rp_headroom / rp_peak.clamp_min(1e-6)).clamp_max(1.0)
    rotor_thrust = t_coll + t_rp * rp_scale

    pos_room = (max_thrust - rotor_thrust).clamp_min(0.0)
    neg_room = rotor_thrust.clamp_min(0.0)
    yaw_limits = torch.where(t_yaw >= 0.0, pos_room, neg_room)
    yaw_ratio = (yaw_limits / t_yaw.abs().clamp_min(1e-6)).min().clamp_max(1.0)
    return (rotor_thrust + t_yaw * yaw_ratio).clamp(0.0, max_thrust)
