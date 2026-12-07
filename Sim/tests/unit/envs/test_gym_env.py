"""Gymnasium adapter smoke tests; no Isaac is required."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from airplan_sim.config.loader import load_mission_config
from airplan_sim.envs.gym_env import AirplanGymEnv
from airplan_sim.envs.mission_env import MissionEnv

SIM_ROOT = Path(__file__).resolve().parents[3]
MISSIONS = SIM_ROOT / "config" / "missions"


def test_gym_spaces_and_step() -> None:
    mission = MissionEnv(load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT))
    env = AirplanGymEnv(mission)
    observation, info = env.reset(seed=3)
    assert env.observation_space.shape == (128,)
    assert env.action_space.shape == (3,)
    assert observation.shape == (128,)
    assert np.all(np.isfinite(observation))
    next_observation, reward, terminated, truncated, step_info = env.step(
        np.zeros(3, dtype=np.float32)
    )
    assert next_observation.shape == (128,)
    assert np.isfinite(reward)
    assert terminated is False and truncated is False
    assert step_info["task"] == "B"
    env.close()


if __name__ == "__main__":
    test_gym_spaces_and_step()
    print("gym env tests: OK")
