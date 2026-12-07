"""Unit tests for curriculum resolution and cross-task PPO weight transfer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from airplan_sim.config.loader import load_mission_config
from airplan_sim.contracts.observation import (
    OBSERVATION_SCHEMA_V1,
    OBSERVATION_SCHEMA_V1_VEL5,
)
from airplan_sim.envs.gym_env import AirplanGymEnv
from airplan_sim.envs.mission_env import MissionEnv
from airplan_sim.training.transfer import (
    load_obs_schema_for_model,
    load_ppo_with_transfer,
    resolve_curriculum_schedule,
    save_obs_schema_metadata,
)

SIM_ROOT = Path(__file__).resolve().parents[3]
MISSIONS = SIM_ROOT / "config" / "missions"
TRAINING = SIM_ROOT / "config" / "training"


def test_resolve_curriculum_schedules_a_b_c() -> None:
    for name in ("ppo_a.yaml", "ppo_b.yaml", "ppo_c.yaml"):
        cfg = yaml.safe_load((TRAINING / name).read_text(encoding="utf-8"))
        schedule = resolve_curriculum_schedule(cfg, 1000)
        assert sum(item["steps"] for item in schedule) == 1000
        assert len(schedule) == 3
    cfg_c = yaml.safe_load((TRAINING / "ppo_c.yaml").read_text(encoding="utf-8"))
    sched_c = resolve_curriculum_schedule(cfg_c, 100)
    assert [item["dart_speed_mps"] for item in sched_c] == [0.0, 2.0, 5.0]
    pinned = resolve_curriculum_schedule(cfg_c, 50, pinned_stage="slow_dart")
    assert pinned == [{"name": "slow_dart", "steps": 50, "dart_speed_mps": 2.0}]


def test_cross_task_transfer_a_to_b_to_c(tmp_path: Path) -> None:
    env_a = DummyVecEnv(
        [lambda: AirplanGymEnv(MissionEnv(load_mission_config(MISSIONS / "a_nav.yaml", SIM_ROOT), mission_loop=True))]
    )
    model_a = PPO(
        "MlpPolicy",
        env_a,
        n_steps=16,
        batch_size=8,
        n_epochs=1,
        policy_kwargs={"net_arch": [32, 32]},
        device="cpu",
        seed=0,
        verbose=0,
    )
    model_a.learn(total_timesteps=16)
    path_a = tmp_path / "model_a.zip"
    model_a.save(str(path_a))

    rng = np.random.default_rng(0)
    obs_100 = rng.normal(size=(1, 100)).astype(np.float32)
    act_a, _ = model_a.predict(obs_100, deterministic=True)
    env_a.close()

    # Transfer A (100 dims, [32,32]) -> B (128 dims, [32,32])
    env_b = DummyVecEnv(
        [lambda: AirplanGymEnv(MissionEnv(load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT), mission_loop=True))]
    )
    model_b = load_ppo_with_transfer(
        path_a,
        env_b,
        device="cpu",
        n_steps=16,
        batch_size=8,
        n_epochs=1,
        policy_kwargs={"net_arch": [32, 32]},
        seed=0,
        verbose=0,
    )
    obs_128 = np.concatenate([obs_100, np.ones((1, 28), dtype=np.float32)], axis=1)
    act_b, _ = model_b.predict(obs_128, deterministic=True)
    assert np.allclose(act_b, act_a, atol=1e-6)
    model_b.learn(total_timesteps=16)
    path_b = tmp_path / "model_b.zip"
    model_b.save(str(path_b))
    act_b_post, _ = model_b.predict(obs_128, deterministic=True)
    env_b.close()

    # Transfer B (128 dims, [32,32]) -> C (128 dims, wider [64,64])
    env_c = DummyVecEnv(
        [lambda: AirplanGymEnv(MissionEnv(load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT), mission_loop=True))]
    )
    model_c = load_ppo_with_transfer(
        path_b,
        env_c,
        device="cpu",
        n_steps=16,
        batch_size=8,
        n_epochs=1,
        policy_kwargs={"net_arch": [64, 64]},
        seed=0,
        verbose=0,
    )
    act_c, _ = model_c.predict(obs_128, deterministic=True)
    assert np.allclose(act_c, act_b_post, atol=1e-6)
    model_c.learn(total_timesteps=16)
    env_c.close()


def test_velocity_scale_transfer_is_exact_and_metadata_auto_detects(tmp_path: Path) -> None:
    env_v1 = DummyVecEnv(
        [
            lambda: AirplanGymEnv(
                MissionEnv(
                    load_mission_config(MISSIONS / "a_nav.yaml", SIM_ROOT),
                    mission_loop=True,
                    obs_schema=OBSERVATION_SCHEMA_V1,
                )
            )
        ]
    )
    model_v1 = PPO(
        "MlpPolicy",
        env_v1,
        n_steps=16,
        batch_size=8,
        n_epochs=1,
        policy_kwargs={"net_arch": [32, 32]},
        device="cpu",
        seed=7,
        verbose=0,
    )
    model_v1.learn(total_timesteps=16)
    legacy_dir = tmp_path / "legacy_v9"
    legacy_dir.mkdir()
    path_v1 = legacy_dir / "final_model.zip"
    model_v1.save(str(path_v1))
    # Legacy checkpoint without sidecar defaults cleanly to observation_v1.
    assert load_obs_schema_for_model(path_v1) == OBSERVATION_SCHEMA_V1

    env_vel5 = DummyVecEnv(
        [
            lambda: AirplanGymEnv(
                MissionEnv(
                    load_mission_config(MISSIONS / "a_nav.yaml", SIM_ROOT),
                    mission_loop=True,
                    obs_schema=OBSERVATION_SCHEMA_V1_VEL5,
                )
            )
        ]
    )
    model_vel5 = load_ppo_with_transfer(
        path_v1,
        env_vel5,
        device="cpu",
        src_ego_velocity_scale=3.0,
        dst_ego_velocity_scale=5.0,
        n_steps=16,
        batch_size=8,
        n_epochs=1,
        policy_kwargs={"net_arch": [32, 32]},
        seed=7,
        verbose=0,
    )

    # For any physical velocity |v| <= 3.0 m/s, obs_v1[4:7]=v/3 and obs_vel5[4:7]=v/5
    # must yield BIT-FOR-BIT identical actions after 5/3 weight rescaling!
    rng = np.random.default_rng(42)
    base_obs = rng.uniform(-0.8, 0.8, size=(1, 100)).astype(np.float32)
    vel_phys = np.array([2.4, -0.9, 0.3], dtype=np.float32)
    obs_v1 = base_obs.copy()
    obs_v1[0, 4:7] = vel_phys / 3.0
    obs_vel5 = base_obs.copy()
    obs_vel5[0, 4:7] = vel_phys / 5.0
    act_v1, _ = model_v1.predict(obs_v1, deterministic=True)
    act_vel5, _ = model_vel5.predict(obs_vel5, deterministic=True)
    assert np.allclose(act_vel5, act_v1, atol=1e-6)

    # Sidecar metadata saves & auto-detects for both final_model.zip and checkpoints/*.zip!
    run_dir = tmp_path / "run_v10"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    save_obs_schema_metadata(run_dir, OBSERVATION_SCHEMA_V1_VEL5)
    assert load_obs_schema_for_model(run_dir / "final_model.zip") == OBSERVATION_SCHEMA_V1_VEL5
    assert load_obs_schema_for_model(ckpt_dir / "ppo_a_250000_steps.zip") == OBSERVATION_SCHEMA_V1_VEL5

    env_v1.close()
    env_vel5.close()
