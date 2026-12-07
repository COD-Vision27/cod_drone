"""PPO training entrypoint for tasks A, B and C.

Supports dual-team (blue/red/auto) sampling, task curriculum schedules (A/B/C),
cross-task weight transfer (e.g. Task A 100-dim -> Task B/C 128-dim), and
single-process (DummyVecEnv) or multi-process Isaac sampling (SubprocVecEnv).
"""

from __future__ import annotations

import functools
import math
import os
import shutil
import sys
import tempfile
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import yaml

SIM_ROOT = Path(__file__).resolve().parents[2]


def _ensure_sim_path() -> None:
    if str(SIM_ROOT) not in sys.path:
        sys.path.insert(0, str(SIM_ROOT))


def _load_training(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: training config must be a mapping")
    return data


def _build_wrapped_env(
    mission_config_path: Path,
    training: dict[str, Any],
    sim_cfg: Any,
    *,
    seed: int,
    team: str | None,
    stage: str | None,
    dart_speed_mps: float | None,
    monitor_path: Path,
):
    from stable_baselines3.common.monitor import Monitor

    from airplan_sim.config.loader import load_mission_config
    from airplan_sim.envs.gym_env import AirplanGymEnv
    from airplan_sim.envs.isaac_factory import build_isaac_mission_env

    config = load_mission_config(mission_config_path, SIM_ROOT, require_assets=True)
    mission, _, _ = build_isaac_mission_env(
        config,
        mission_config_path,
        sim_cfg,
        seed=seed,
        team=team,
        stage=stage,
        dart_speed_mps=dart_speed_mps,
        max_speed_mps=float(training.get("max_speed_mps", 3.0)),
        max_horizontal_accel_mps2=float(training.get("max_horizontal_accel_mps2", 2.5)),
        sim_root=SIM_ROOT,
        obs_schema=training.get("obs_schema"),
    )
    gym_env = AirplanGymEnv(mission)
    monitored = Monitor(gym_env, filename=str(monitor_path), override_existing=True)
    return monitored, gym_env


def _curriculum_env_class():
    import gymnasium as gym

    class _CurriculumStageWrapper(gym.Wrapper):
        """Expose ``set_curriculum_stage`` cleanly across Monitor and SubprocVecEnv."""

        def __init__(
            self,
            env: gym.Env,
            gym_env: Any,
            sim_ctx: Any = None,
            cache_root: Path | None = None,
        ) -> None:
            super().__init__(env)
            self._gym_env = gym_env
            self._sim_ctx = sim_ctx
            self._cache_root = cache_root

        def set_curriculum_stage(
            self, stage: str | None, *, dart_speed_mps: float | None = None
        ) -> None:
            self._gym_env.set_curriculum_stage(stage, dart_speed_mps=dart_speed_mps)

        def close(self) -> None:
            try:
                super().close()
            finally:
                if self._sim_ctx is not None:
                    self._sim_ctx.__exit__(None, None, None)
                    self._sim_ctx = None
                if self._cache_root is not None:
                    shutil.rmtree(self._cache_root, ignore_errors=True)
                    self._cache_root = None

    return _CurriculumStageWrapper


def _spawn_isaac_worker(
    rank: int,
    *,
    mission_config_path: Path,
    training: dict[str, Any],
    sim_device: str,
    seed: int,
    worker_team: str | None,
    initial_stage: str | None,
    initial_dart_speed: float | None,
    monitor_path: Path,
):
    _ensure_sim_path()
    # Give each Kit worker an isolated shader cache copy so parallel workers
    # do not contend on ~/.cache/ov/_cache.lock while preserving compiled cache.
    cache_root = Path(tempfile.mkdtemp(prefix=f"isaac_cache_w{rank}_"))
    src_ov = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ov"
    if src_ov.exists():
        shutil.copytree(
            src_ov,
            cache_root / "ov",
            ignore=shutil.ignore_patterns("_cache.lock"),
            dirs_exist_ok=True,
        )
    os.environ["XDG_CACHE_HOME"] = str(cache_root)
    if rank > 0:
        time.sleep(rank * 1.5)
    from isaaclab.app import launch_simulation

    from airplan_sim.envs.isaac_factory import build_simulation_cfg

    sim_cfg = build_simulation_cfg(sim_device)
    launcher_args = {
        "headless": True,
        "visualizer": "none",
        "device": sim_device,
        "enable_cameras": True,
    }
    sim_ctx = launch_simulation(sim_cfg, launcher_args)
    sim_ctx.__enter__()
    try:
        monitored, gym_env = _build_wrapped_env(
            mission_config_path,
            training,
            sim_cfg,
            seed=seed + rank,
            team=worker_team,
            stage=initial_stage,
            dart_speed_mps=initial_dart_speed,
            monitor_path=monitor_path,
        )
        wrapper_cls = _curriculum_env_class()
        return wrapper_cls(monitored, gym_env, sim_ctx=sim_ctx, cache_root=cache_root)
    except Exception:
        sim_ctx.__exit__(*sys.exc_info())
        shutil.rmtree(cache_root, ignore_errors=True)
        raise


def _resolve_worker_team(config, team: str | None, rank: int, n_envs: int) -> str | None:
    from airplan_sim.config.schema import Task

    if config.task is Task.A:
        return team
    if team == "auto" and config.teams:
        available = tuple(sorted(config.teams))
        if n_envs > 1:
            return available[rank % len(available)]
        # A single USD stage holds one team's static plates; pin by rank when n_envs==1.
        return available[0]
    return team


def _train(args, training: dict[str, Any], config, mission_config_path: Path, n_envs: int) -> None:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    from airplan_sim.config.schema import Task
    from airplan_sim.contracts.observation import (
        OBSERVATION_SCHEMA_V1,
        OBSERVATION_SCHEMA_V2,
        resolve_ego_velocity_scale,
    )
    from airplan_sim.envs.isaac_factory import build_simulation_cfg
    from airplan_sim.training.domain_randomization import Sim2RealDRConfig
    from airplan_sim.training.transfer import (
        load_obs_schema_for_model,
        load_ppo_with_transfer,
        resolve_curriculum_schedule,
        save_obs_schema_metadata,
    )
    from airplan_sim.training.watchdog import build_training_watchdog_callback

    default_obs_schema = OBSERVATION_SCHEMA_V1 if config.task is Task.A else OBSERVATION_SCHEMA_V2
    obs_schema = str(
        args.obs_schema
        if getattr(args, "obs_schema", None) is not None
        else training.get("obs_schema", default_obs_schema)
    )
    dst_ego_vel_scale = resolve_ego_velocity_scale(obs_schema)
    training = {**training, "obs_schema": obs_schema}

    total_timesteps = int(args.total_timesteps or training.get("total_timesteps", 200_000))
    seed = int(args.seed if args.seed is not None else training.get("seed", 0))
    sim_device = str(args.device or training.get("sim_device", "cpu"))
    args.device = sim_device
    ppo_device = str(args.ppo_device or training.get("ppo_device", "cuda:0"))
    vec_single = bool(
        args.vec_single_process
        if args.vec_single_process is not None
        else training.get("vec_single_process", False)
    )
    team = args.team if args.team is not None else training.get("team")
    if team is None and config.teams:
        team = "auto"

    output = (args.output or (SIM_ROOT / "runs" / f"ppo_{config.task.value.lower()}")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    dr_config = Sim2RealDRConfig.from_dict(training.get("domain_randomization"))
    schedule = resolve_curriculum_schedule(training, total_timesteps, args.stage)
    initial_stage = schedule[0]["name"]
    initial_speed = schedule[0]["dart_speed_mps"]

    if n_envs == 1 and not vec_single and config.task in (Task.B, Task.C) and team == "auto":
        pinned = _resolve_worker_team(config, team, 0, n_envs)
        print(
            f"[info] single-env Task {config.task.value} pins team={pinned!r} per USD stage; "
            "pass --n-envs 2 with --team auto for simultaneous dual-team training.",
            flush=True,
        )

    sim_ctx = None
    if vec_single:
        if config.task not in (Task.A, Task.B):
            raise ValueError("--vec-single-process currently supports Task A and Task B.")
        from isaaclab.app import launch_simulation

        sim_cfg = build_simulation_cfg(sim_device)
        sim_ctx = launch_simulation(sim_cfg, args)
        sim_ctx.__enter__()
        if config.task is Task.A:
            from airplan_sim.envs.vec_nav_env import VectorizedTaskAVecEnv

            venv = VectorizedTaskAVecEnv(
                config,
                sim_cfg,
                num_envs=n_envs,
                team=team or "auto",
                stage=initial_stage,
                max_speed_mps=float(training.get("max_speed_mps", 3.0)),
                max_horizontal_accel_mps2=float(training.get("max_horizontal_accel_mps2", 2.5)),
                seed=seed,
                sim_root=SIM_ROOT,
                enable_procedural_obstacles=any(s["name"] == "obstacle_course" for s in schedule),
                obs_schema=obs_schema,
                dr_config=dr_config,
            )
        else:
            from airplan_sim.envs.vec_strike_env import VectorizedTaskBVecEnv

            venv = VectorizedTaskBVecEnv(
                config,
                sim_cfg,
                num_envs=n_envs,
                team=team or "auto",
                stage=initial_stage,
                max_speed_mps=float(training.get("max_speed_mps", 4.0)),
                max_horizontal_accel_mps2=float(training.get("max_horizontal_accel_mps2", 4.5)),
                seed=seed,
                sim_root=SIM_ROOT,
                obs_schema=obs_schema,
                dr_config=dr_config,
            )
    elif n_envs == 1:
        from isaaclab.app import launch_simulation

        sim_cfg = build_simulation_cfg(sim_device)
        sim_ctx = launch_simulation(sim_cfg, args)
        sim_ctx.__enter__()
        worker_team = _resolve_worker_team(config, team, 0, n_envs)
        monitored, gym_env = _build_wrapped_env(
            mission_config_path,
            training,
            sim_cfg,
            seed=seed,
            team=worker_team,
            stage=initial_stage,
            dart_speed_mps=initial_speed,
            monitor_path=output / "monitor.csv",
        )
        wrapper_cls = _curriculum_env_class()
        venv = DummyVecEnv([lambda: wrapper_cls(monitored, gym_env)])
    else:
        env_fns = [
            functools.partial(
                _spawn_isaac_worker,
                rank,
                mission_config_path=mission_config_path,
                training=training,
                sim_device=sim_device,
                seed=seed,
                worker_team=_resolve_worker_team(config, team, rank, n_envs),
                initial_stage=initial_stage,
                initial_dart_speed=initial_speed,
                monitor_path=output / f"monitor_{rank}.csv",
            )
            for rank in range(n_envs)
        ]
        venv = SubprocVecEnv(env_fns, start_method="spawn")

    try:
        tensorboard = training.get("tensorboard_log")
        if tensorboard is not None:
            tensorboard = str((SIM_ROOT / str(tensorboard)).resolve())
        ckpt_steps = int(
            args.checkpoint_freq
            if getattr(args, "checkpoint_freq", None) is not None
            else training.get("checkpoint_freq", 100_000)
        )
        ckpt_freq = max(ckpt_steps // max(n_envs, 1), 1)
        checkpoint = CheckpointCallback(
            save_freq=ckpt_freq,
            save_path=str(output / "checkpoints"),
            name_prefix=f"ppo_{config.task.value.lower()}",
        )
        rollout_steps = max(
            int(training.get("rollout_steps", 2048)),
            16,
        )
        # Keep rollout buffer reasonably sized during short smoke runs.
        n_steps = min(rollout_steps, max(math.ceil(total_timesteps / max(n_envs, 1)), 16))
        batch_size = min(int(training.get("batch_size", 256)), n_steps * n_envs)
        base_lr = float(
            args.learning_rate
            if getattr(args, "learning_rate", None) is not None
            else training.get("learning_rate", 3e-4)
        )
        lr_schedule = str(training.get("lr_schedule", "constant")).lower()
        if lr_schedule == "linear":
            lr_min_frac = float(training.get("lr_min_fraction", 0.1))
            lr_value: Any = lambda rem, _base=base_lr, _min=lr_min_frac: _base * max(float(rem), _min)
        else:
            lr_value = base_lr
        ppo_kwargs: dict[str, Any] = {
            "learning_rate": lr_value,
            "n_steps": n_steps,
            "batch_size": batch_size,
            "n_epochs": int(training.get("n_epochs", 10)),
            "gamma": float(training.get("gamma", 0.99)),
            "ent_coef": float(training.get("ent_coef", 0.0)),
            "policy_kwargs": {"net_arch": list(training.get("net_arch", [256, 256]))},
            "tensorboard_log": tensorboard,
            "seed": seed,
            "verbose": 1,
        }
        if training.get("target_kl") is not None:
            ppo_kwargs["target_kl"] = float(training["target_kl"])
        if training.get("max_grad_norm") is not None:
            ppo_kwargs["max_grad_norm"] = float(training["max_grad_norm"])
        if training.get("clip_range") is not None:
            ppo_kwargs["clip_range"] = float(training["clip_range"])
        if training.get("gae_lambda") is not None:
            ppo_kwargs["gae_lambda"] = float(training["gae_lambda"])
        if args.init_model is not None:
            src_schema = load_obs_schema_for_model(args.init_model, default_schema=OBSERVATION_SCHEMA_V1)
            src_ego_vel_scale = resolve_ego_velocity_scale(src_schema)
            model = load_ppo_with_transfer(
                args.init_model,
                venv,
                device=ppo_device,
                src_ego_velocity_scale=src_ego_vel_scale,
                dst_ego_velocity_scale=dst_ego_vel_scale,
                **ppo_kwargs,
            )
            print(
                f"loaded init model from {args.init_model} "
                f"(src_schema={src_schema} -> dst_schema={obs_schema}, "
                f"vel_scale={src_ego_vel_scale} -> {dst_ego_vel_scale})",
                flush=True,
            )
        else:
            model = PPO("MlpPolicy", venv, device=ppo_device, **ppo_kwargs)
        save_obs_schema_metadata(output, obs_schema)

        init_action_std = training.get("init_action_std")
        if getattr(args, "preserve_action_std", False):
            init_action_std = None
        if init_action_std is not None and hasattr(model.policy, "log_std"):
            import torch

            with torch.no_grad():
                model.policy.log_std.fill_(math.log(float(init_action_std)))
            print(f"set policy init_action_std={float(init_action_std):.3f}", flush=True)

        min_action_std = (
            float(training["min_action_std"])
            if training.get("min_action_std") is not None
            else None
        )
        max_action_std = (
            float(training["max_action_std"])
            if training.get("max_action_std") is not None
            else None
        )
        max_wall_seconds = (
            float(args.max_wall_seconds)
            if getattr(args, "max_wall_seconds", None) is not None
            else (
                float(training["max_wall_seconds"])
                if training.get("max_wall_seconds") is not None
                else None
            )
        )
        run_t0 = time.monotonic()

        print(
            f"training task={config.task.value} team={team} n_envs={n_envs} schedule={schedule} "
            f"lr={base_lr:.6g} target_kl={ppo_kwargs.get('target_kl')} "
            f"max_grad_norm={ppo_kwargs.get('max_grad_norm')} dr_enabled={dr_config.enabled} "
            f"sim_device={sim_device} ppo_device={ppo_device} output={output}",
            flush=True,
        )
        for idx, item in enumerate(schedule):
            rem_wall: float | None = None
            if max_wall_seconds is not None:
                rem_wall = max_wall_seconds - (time.monotonic() - run_t0)
                if rem_wall <= 1.0:
                    print(
                        f"[watchdog] soft wall-clock deadline ({max_wall_seconds:.1f}s) reached "
                        f"before stage {idx + 1}/{len(schedule)}; saving checkpoint cleanly.",
                        flush=True,
                    )
                    break
            stage_name = item["name"]
            stage_steps = int(item["steps"])
            dart_speed = item["dart_speed_mps"]
            venv.env_method("set_curriculum_stage", stage_name, dart_speed_mps=dart_speed)
            watchdog = build_training_watchdog_callback(
                output_dir=output,
                min_action_std=min_action_std,
                max_action_std=max_action_std,
                max_wall_seconds=rem_wall,
                stage_name=stage_name,
                catch_sigterm=True,
            )
            callbacks = CallbackList([checkpoint, watchdog])
            print(
                f"[stage {idx + 1}/{len(schedule)}] stage={stage_name} "
                f"steps={stage_steps} dart_speed_mps={dart_speed}",
                flush=True,
            )
            model.learn(
                total_timesteps=stage_steps,
                callback=callbacks,
                reset_num_timesteps=(idx == 0),
            )
            if watchdog.stopped_by_deadline or watchdog.stopped_by_signal:
                reason = "SIGTERM" if watchdog.stopped_by_signal else "soft wall-clock deadline"
                print(f"[watchdog] stopped cleanly due to {reason}; saving model.", flush=True)
                break
        final = output / "final_model.zip"
        model.save(str(final))
        save_obs_schema_metadata(output, obs_schema)
        print(f"PPO_TRAINING_SAVED {final}", flush=True)
    finally:
        venv.close()
        if sim_ctx is not None:
            sim_ctx.__exit__(None, None, None)


def main() -> None:
    _ensure_sim_path()
    from isaaclab.app import add_launcher_args

    from airplan_sim.config.loader import load_mission_config

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mission-config", type=Path)
    parser.add_argument("--training-config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--total-timesteps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--n-envs", type=int)
    parser.add_argument("--team", choices=("auto", "blue", "red"))
    parser.add_argument("--stage", type=str)
    parser.add_argument("--init-model", type=Path)
    parser.add_argument("--obs-schema", type=str, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--checkpoint-freq", type=int, default=None)
    parser.add_argument("--max-wall-seconds", type=float, default=None)
    parser.add_argument("--preserve-action-std", action="store_true")
    parser.add_argument("--ppo-device", default=None)
    parser.add_argument("--vec-single-process", action="store_true", default=None)
    add_launcher_args(parser)
    parser.set_defaults(device=None)
    args = parser.parse_args()
    args.enable_cameras = True

    training_config_path = args.training_config or (SIM_ROOT / "config/training/ppo_a.yaml")
    training = _load_training(training_config_path)
    mission_config_path = args.mission_config or (
        SIM_ROOT / str(training.get("env_config", "config/missions/a_nav.yaml"))
    )
    config = load_mission_config(mission_config_path, SIM_ROOT, require_assets=True)
    n_envs = int(args.n_envs if args.n_envs is not None else training.get("n_envs", 1))
    if n_envs < 1:
        raise ValueError(f"--n-envs must be >= 1, got {n_envs}")

    try:
        _train(args, training, config, mission_config_path, n_envs)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"PPO_TRAINING_FAIL: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error


if __name__ == "__main__":
    _ensure_sim_path()
    main()
