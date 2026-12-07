"""Gymnasium adapter around the fixed MissionEnv.

The mission env owns task/config/controller contracts. This adapter only maps
the fixed 100/128-dim observation and 3-dim action into Gymnasium spaces so a
PPO trainer can be attached without changing the contract.
"""

from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover - environment guard
    raise ImportError(
        "gymnasium is required for AirplanGymEnv; install the RL extra first."
    ) from exc

from airplan_sim.envs.mission_env import MissionEnv


class AirplanGymEnv(gym.Env):
    """Thin Gymnasium wrapper; no task/schema switching is allowed."""

    metadata = {"render_modes": []}

    def __init__(self, mission: MissionEnv) -> None:
        self.mission = mission
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(mission.observation_size,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(mission.action_size,),
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        observation, info = self.mission.reset(seed=seed, options=options)
        return observation, info

    def step(self, action):
        value = np.asarray(action, dtype=np.float32).reshape(-1)
        if value.shape != (self.mission.action_size,):
            raise ValueError(
                f"action must have shape ({self.mission.action_size},), got {value.shape}"
            )
        if not np.all(np.isfinite(value)):
            raise ValueError("action must be finite")
        if np.any(value < -1.0) or np.any(value > 1.0):
            raise ValueError("action must be in [-1, 1]")
        return self.mission.step(value)

    def set_curriculum_stage(
        self, stage: str | None, *, dart_speed_mps: float | None = None
    ) -> None:
        self.mission.set_curriculum_stage(stage, dart_speed_mps=dart_speed_mps)

    def close(self) -> None:
        self.mission.close()
