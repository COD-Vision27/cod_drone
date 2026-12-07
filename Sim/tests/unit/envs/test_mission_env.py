"""Unit tests for the MissionEnv skeleton with the smoke backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from airplan_sim.config.loader import load_mission_config
from airplan_sim.core.errors import ContractError
from airplan_sim.envs.mission_env import MissionEnv

SIM_ROOT = Path(__file__).resolve().parents[3]
MISSIONS = SIM_ROOT / "config" / "missions"


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def _env(name: str) -> MissionEnv:
    return MissionEnv(load_mission_config(MISSIONS / name, SIM_ROOT))


def test_reset_shapes() -> None:
    cases = (("a_nav.yaml", 100), ("b_strike.yaml", 128), ("c_intercept.yaml", 128))
    for name, size in cases:
        env = _env(name)
        obs, info = env.reset(seed=3)
        assert env.observation_size == size
        assert obs.shape == (size,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
        assert info["task"] == name[0].upper()
        assert info["schema_id"] == ("observation_v1" if size == 100 else "observation_v2")
        env.close()


def test_reset_options_cannot_change_schema() -> None:
    env = _env("b_strike.yaml")
    _raises(ContractError, lambda: env.reset(options={"task": "A"}))
    _raises(ContractError, lambda: env.reset(options={"observation_size": 100}))
    env.close()


def test_step_and_determinism() -> None:
    env = _env("b_strike.yaml")
    first, _ = env.reset(seed=7)
    second, _ = env.reset(seed=7)
    assert np.allclose(first, second)
    obs, reward, terminated, truncated, info = env.step((0.0, 0.0, 0.0))
    assert obs.shape == (128,)
    assert np.all(np.isfinite(obs))
    assert reward == 0.0
    assert terminated is False and truncated is False
    assert info["time_s"] == 0.05
    obs2, _, _, _, info2 = env.step((1.0, 0.0, 0.0))
    assert obs2.shape == (128,)
    assert info2["time_s"] == 0.1
    env.close()


def test_null_reports_and_pose_health() -> None:
    env = _env("c_intercept.yaml")
    _, info = env.reset(seed=2)
    assert info["plate_report"].valid is False
    assert info["dart_report"].valid is False
    assert info["pose_health"].valid is True
    env.close()


def test_task_a_mission_loop_smoke() -> None:
    cfg = load_mission_config(MISSIONS / "a_nav.yaml", SIM_ROOT)
    env = MissionEnv(cfg, mission_loop=True, default_team="auto", default_stage="clear_short")
    obs0, info0 = env.reset(seed=0)
    assert obs0.shape == (100,)
    assert info0["team"] == "blue"
    assert info0["stage"] == "clear_short"
    assert info0["phase"] == "TAKEOFF"

    obs1, reward, terminated, truncated, info1 = env.step((0.5, 0.0, 0.0))
    assert obs1.shape == (100,)
    assert np.isfinite(reward)
    assert terminated is False and truncated is False
    assert "waypoint_distance_m" in info1["metrics"]

    _, info_red = env.reset(seed=1)
    assert info_red["team"] == "red"
    env.close()


def test_task_b_and_c_dual_team_and_curriculum_hooks() -> None:
    cfg_b = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    env_b = MissionEnv(cfg_b, mission_loop=True, default_team="red", default_stage="strike_align")
    obs_b, info_b = env_b.reset(seed=0)
    assert obs_b.shape == (128,)
    assert info_b["team"] == "red"
    assert info_b["plate_report"].team.value == "blue"
    _, _, _, _, step_b = env_b.step((0.2, 0.0, 0.0))
    assert "strike_valid" in step_b["metrics"]
    env_b.close()

    cfg_c = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    env_c = MissionEnv(cfg_c, mission_loop=True, default_team="red", dart_speed_mps=2.0)
    obs_c, info_c = env_c.reset(seed=0)
    assert obs_c.shape == (128,)
    assert info_c["team"] == "red"
    assert info_c["plate_report"].team.value == "red"
    env_c.set_curriculum_stage("baseline_dart", dart_speed_mps=5.0)
    _, _, _, _, step_c = env_c.step((0.0, 0.0, 0.0))
    assert "dart_deflected" in step_c["metrics"]
    env_c.close()


if __name__ == "__main__":
    test_reset_shapes()
    test_reset_options_cannot_change_schema()
    test_step_and_determinism()
    test_null_reports_and_pose_health()
    test_task_a_mission_loop_smoke()
    print("envs.mission_env tests: OK")
