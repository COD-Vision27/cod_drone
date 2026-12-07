"""Sim2Real domain randomization configuration for vectorized GPU PPO training.

All randomization terms default to ``0.0`` / ``False`` (``enabled=False``) so existing
training profiles and deterministic unit tests remain completely unchanged unless explicitly
opted in via a training YAML's ``domain_randomization`` section.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


def _nonneg_float(mapping: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    raw = mapping.get(key, default)
    value = float(default if raw is None else raw)
    if value < 0.0:
        raise ValueError(f"domain_randomization.{key} must be nonnegative, got {value}")
    return value


def _prob_float(mapping: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    value = _nonneg_float(mapping, key, default)
    if value > 0.95:
        raise ValueError(f"domain_randomization.{key} must be <= 0.95, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class Sim2RealDRConfig:
    """Domain randomization parameters applied inside vectorized GPU Isaac environments."""

    enabled: bool = False
    # Per-episode VIO position drift range [m] per XY axis: uniform[-x, +x].
    vio_pos_drift_xy_m: float = 0.0
    # Per-episode VIO yaw bias range [rad]: uniform[-y, +y].
    vio_yaw_drift_rad: float = 0.0
    # Per-step ego linear velocity observation Gaussian noise std [m/s].
    vel_noise_std_mps: float = 0.0
    # Per-step ego angular velocity observation Gaussian noise std [rad/s].
    ang_vel_noise_std_radps: float = 0.0
    # Per-step depth sector multiplicative & additive Gaussian noise std.
    depth_rel_noise_std: float = 0.0
    depth_abs_noise_std_m: float = 0.0
    # Per-step depth camera frame dropout probability (freezes previous depth & ages depth_age_s).
    depth_dropout_prob: float = 0.0
    # Per-episode thrust scale jitter: uniform[1 - j, 1 + j] (models mass/battery/prop variance).
    thrust_scale_jitter: float = 0.0
    # Per-episode horizontal accel envelope jitter: uniform[1 - j, 1 + j].
    accel_scale_jitter: float = 0.0
    # Per-episode constant unmodeled horizontal wind/trim acceleration [m/s^2] per XY axis.
    wind_accel_xy_mps2: float = 0.0
    # Task B PnP front/downward observation noise & dropout.
    pnp_noise_enabled: bool = False
    pnp_dropout_prob: float = 0.0

    def __post_init__(self) -> None:
        if self.thrust_scale_jitter > 0.35:
            raise ValueError(
                f"thrust_scale_jitter must be <= 0.35 for flight stability, got {self.thrust_scale_jitter}"
            )
        if self.accel_scale_jitter > 0.35:
            raise ValueError(
                f"accel_scale_jitter must be <= 0.35 for flight stability, got {self.accel_scale_jitter}"
            )
        if self.wind_accel_xy_mps2 > 1.5:
            raise ValueError(
                f"wind_accel_xy_mps2 must be <= 1.5 m/s^2, got {self.wind_accel_xy_mps2}"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "Sim2RealDRConfig":
        """Parse an optional ``domain_randomization`` YAML mapping."""
        if not data:
            return cls()
        if not isinstance(data, Mapping):
            raise ValueError("domain_randomization must be a mapping")
        enabled = bool(data.get("enabled", True))
        if not enabled:
            return cls(enabled=False)
        return cls(
            enabled=True,
            vio_pos_drift_xy_m=_nonneg_float(data, "vio_pos_drift_xy_m", 0.0),
            vio_yaw_drift_rad=_nonneg_float(data, "vio_yaw_drift_rad", 0.0),
            vel_noise_std_mps=_nonneg_float(data, "vel_noise_std_mps", 0.0),
            ang_vel_noise_std_radps=_nonneg_float(data, "ang_vel_noise_std_radps", 0.0),
            depth_rel_noise_std=_nonneg_float(data, "depth_rel_noise_std", 0.0),
            depth_abs_noise_std_m=_nonneg_float(data, "depth_abs_noise_std_m", 0.0),
            depth_dropout_prob=_prob_float(data, "depth_dropout_prob", 0.0),
            thrust_scale_jitter=_nonneg_float(data, "thrust_scale_jitter", 0.0),
            accel_scale_jitter=_nonneg_float(data, "accel_scale_jitter", 0.0),
            wind_accel_xy_mps2=_nonneg_float(data, "wind_accel_xy_mps2", 0.0),
            pnp_noise_enabled=bool(data.get("pnp_noise_enabled", False)),
            pnp_dropout_prob=_prob_float(data, "pnp_dropout_prob", 0.0),
        )
