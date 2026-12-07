"""Curriculum scheduling and cross-task PPO weight transfer helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from airplan_sim.contracts.observation import (
    OBSERVATION_SCHEMA_V1,
    resolve_ego_velocity_scale,
)

OBS_SCHEMA_METADATA_FILE = "obs_schema.json"


def save_obs_schema_metadata(run_dir: Path, obs_schema: str) -> Path:
    """Persist the observation schema sidecar alongside saved PPO checkpoints."""
    scale = resolve_ego_velocity_scale(obs_schema)
    path = Path(run_dir) / OBS_SCHEMA_METADATA_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"obs_schema": obs_schema, "ego_velocity_scale": scale}, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def load_obs_schema_for_model(
    model_path: Path | None,
    *,
    default_schema: str = OBSERVATION_SCHEMA_V1,
) -> str:
    """Auto-detect the observation schema for a saved PPO checkpoint (legacy defaults to v1)."""
    if model_path is None:
        return default_schema
    resolved = Path(model_path).resolve()
    for candidate in (
        resolved.parent / OBS_SCHEMA_METADATA_FILE,
        resolved.parent.parent / OBS_SCHEMA_METADATA_FILE,
    ):
        if candidate.is_file():
            data = json.loads(candidate.read_text(encoding="utf-8"))
            schema = str(data.get("obs_schema", default_schema))
            resolve_ego_velocity_scale(schema)
            return schema
    return default_schema


def resolve_curriculum_schedule(
    training: dict[str, Any],
    total_timesteps: int,
    pinned_stage: str | None = None,
) -> list[dict[str, Any]]:
    """Expand training config curriculum stages into concrete step allocations.

    Each returned item contains ``name`` (stage id or ``None``), ``steps`` (>0),
    and optional ``dart_speed_mps`` (``float | None``).
    """
    curriculum = list(training.get("curriculum") or [])
    by_name = {
        str(stage["name"]): stage
        for stage in curriculum
        if isinstance(stage, dict) and "name" in stage
    }
    if pinned_stage is not None and pinned_stage != "all":
        stage = by_name.get(pinned_stage, {})
        speed = stage.get("dart_speed_mps")
        return [
            {
                "name": pinned_stage,
                "steps": int(total_timesteps),
                "dart_speed_mps": float(speed) if speed is not None else None,
            }
        ]

    stages = [s for s in curriculum if isinstance(s, dict) and "name" in s]
    if not stages:
        return [{"name": None, "steps": int(total_timesteps), "dart_speed_mps": None}]

    fractions = [float(s.get("fraction", 0.0)) for s in stages]
    total_frac = sum(fractions)
    if total_frac <= 0.0:
        fractions = [1.0 for _ in stages]
        total_frac = float(len(stages))

    schedule: list[dict[str, Any]] = []
    allocated = 0
    for idx, (stage, frac) in enumerate(zip(stages, fractions)):
        if idx == len(stages) - 1:
            steps = max(int(total_timesteps) - allocated, 0)
        else:
            steps = max(int(round(int(total_timesteps) * frac / total_frac)), 1)
            allocated += steps
        if steps > 0:
            speed = stage.get("dart_speed_mps")
            schedule.append(
                {
                    "name": str(stage["name"]),
                    "steps": steps,
                    "dart_speed_mps": float(speed) if speed is not None else None,
                }
            )
    return schedule or [{"name": None, "steps": int(total_timesteps), "dart_speed_mps": None}]


def _copy_compatible_tensor(src: torch.Tensor, dst: torch.Tensor) -> bool:
    if src.shape == dst.shape:
        dst.copy_(src.to(dtype=dst.dtype, device=dst.device))
        return True
    if (
        src.ndim == 2
        and dst.ndim == 2
        and src.shape[0] <= dst.shape[0]
        and src.shape[1] <= dst.shape[1]
    ):
        dst.zero_()
        dst[: src.shape[0], : src.shape[1]].copy_(src.to(dtype=dst.dtype, device=dst.device))
        return True
    if src.ndim == 1 and dst.ndim == 1 and src.shape[0] <= dst.shape[0]:
        dst.zero_()
        dst[: src.shape[0]].copy_(src.to(dtype=dst.dtype, device=dst.device))
        return True
    return False


def load_ppo_with_transfer(
    model_path: Path,
    env: Any,
    *,
    device: str = "cpu",
    src_ego_velocity_scale: float | None = None,
    dst_ego_velocity_scale: float | None = None,
    **ppo_kwargs: Any,
):
    """Load a saved PPO checkpoint onto ``env``, transferring across observation dims & velocity scales.

    Supports exact same-task continuation (100->100 or 128->128), function-preserving
    warm starts from Task A (100 dims) to Task B/C (128 dims), and exact column rescaling
    of ego velocity inputs ``obs[4:7]`` when upgrading velocity normalization (e.g. 3 -> 5 m/s).
    """
    from stable_baselines3 import PPO

    source = PPO.load(str(model_path), device="cpu")
    src_obs = tuple(source.observation_space.shape or ())
    dst_obs = tuple(env.observation_space.shape or ())
    src_act = tuple(source.action_space.shape or ())
    dst_act = tuple(env.action_space.shape or ())
    if src_act != dst_act:
        raise ValueError(f"Action space mismatch: source={src_act}, target={dst_act}")
    if len(src_obs) != 1 or len(dst_obs) != 1 or src_obs[0] > dst_obs[0]:
        raise ValueError(
            f"Incompatible observation shapes for transfer: source={src_obs}, target={dst_obs}"
        )

    target = PPO("MlpPolicy", env, device=device, **ppo_kwargs)
    src_state = source.policy.state_dict()
    dst_state = target.policy.state_dict()
    if set(src_state) != set(dst_state):
        raise ValueError(
            "Incompatible policy architecture for weight transfer "
            f"(missing={sorted(set(dst_state) - set(src_state))}, "
            f"unexpected={sorted(set(src_state) - set(dst_state))})"
        )

    vel_ratio = 1.0
    if src_ego_velocity_scale is not None and dst_ego_velocity_scale is not None:
        if src_ego_velocity_scale <= 0.0 or dst_ego_velocity_scale <= 0.0:
            raise ValueError("ego velocity scales must be positive")
        vel_ratio = float(dst_ego_velocity_scale) / float(src_ego_velocity_scale)

    with torch.no_grad():
        for name, dst_tensor in dst_state.items():
            src_tensor = src_state[name]
            if not _copy_compatible_tensor(src_tensor, dst_tensor):
                raise ValueError(
                    f"Incompatible tensor shape for {name}: "
                    f"source={tuple(src_tensor.shape)} target={tuple(dst_tensor.shape)}"
                )
            if (
                abs(vel_ratio - 1.0) > 1e-6
                and dst_tensor.ndim == 2
                and dst_tensor.shape[1] == dst_obs[0]
                and (
                    name.endswith("policy_net.0.weight")
                    or name.endswith("value_net.0.weight")
                )
            ):
                # Rescale obs[4:7] columns so W_new @ (v / dst_scale) == W_old @ (v / src_scale)
                # identically for all |v| <= src_scale while unlocking unsaturation above src_scale.
                dst_tensor[:, 4:7].mul_(vel_ratio)
    target.policy.load_state_dict(dst_state)
    return target
