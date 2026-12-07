"""Short PPO smoke on the smoke backend; no Isaac or GPU."""

from __future__ import annotations

from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from airplan_sim.config.loader import load_mission_config
from airplan_sim.envs.gym_env import AirplanGymEnv
from airplan_sim.envs.mission_env import MissionEnv

SIM_ROOT = Path(__file__).resolve().parents[3]
MISSIONS = SIM_ROOT / "config" / "missions"


def test_ppo_import_and_short_learn(tmp_path: Path) -> None:
    mission = MissionEnv(load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT))
    _run_short_ppo(mission, tmp_path / "b")


def test_ppo_task_a_dual_team_smoke(tmp_path: Path) -> None:
    mission = MissionEnv(
        load_mission_config(MISSIONS / "a_nav.yaml", SIM_ROOT),
        mission_loop=True,
        default_team="auto",
        default_stage="clear_short",
    )
    _run_short_ppo(mission, tmp_path / "a")


def _run_short_ppo(mission: MissionEnv, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    monitored = Monitor(
        AirplanGymEnv(mission), filename=str(out_dir / "monitor.csv")
    )
    venv = DummyVecEnv([lambda: monitored])
    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=16,
        batch_size=8,
        n_epochs=1,
        learning_rate=1e-3,
        policy_kwargs={"net_arch": [16, 16]},
        device="cpu",
        seed=0,
        verbose=0,
    )
    model.learn(total_timesteps=32)
    observation = venv.reset()
    action, _ = model.predict(observation, deterministic=True)
    assert action.shape == (1, 3)
    path = out_dir / "ppo_smoke.zip"
    model.save(str(path))
    assert path.exists()
    venv.close()


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        test_ppo_import_and_short_learn(Path(directory))
    print("PPO smoke tests: OK")
