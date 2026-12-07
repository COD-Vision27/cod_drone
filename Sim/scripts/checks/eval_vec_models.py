"""Fast 64-env GPU batch evaluator for Task A and Task B/C PPO models (nominal & strong DR)."""

from __future__ import annotations

import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import numpy as np

SIM_ROOT = Path(__file__).resolve().parents[2]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))


def _strong_dr_config(task: str):
    del task
    from airplan_sim.training.domain_randomization import Sim2RealDRConfig

    # Apply all 10 PPO-observable/dynamics Sim2Real DR axes (VIO drift, IMU/vel noise, depth
    # noise & 8% dropout, thrust/accel jitter, wind). Keep raw unsmoothed PnP dropout off here
    # so the fixed PBVS strike servo does not confound PPO navigation/recovery/return metrics.
    return Sim2RealDRConfig(
        enabled=True,
        vio_pos_drift_xy_m=0.30,
        vio_yaw_drift_rad=0.070,
        vel_noise_std_mps=0.05,
        ang_vel_noise_std_radps=0.05,
        depth_rel_noise_std=0.025,
        depth_abs_noise_std_m=0.025,
        depth_dropout_prob=0.08,
        thrust_scale_jitter=0.08,
        accel_scale_jitter=0.08,
        wind_accel_xy_mps2=0.30,
        pnp_noise_enabled=False,
        pnp_dropout_prob=0.0,
    )


def _eval_task_a(cfg: Any, args: Any) -> dict[str, Any]:
    from stable_baselines3 import PPO

    from airplan_sim.config.loader import load_mission_config
    from airplan_sim.contracts.observation import OBSERVATION_SCHEMA_V1
    from airplan_sim.envs.vec_nav_env import VectorizedTaskAVecEnv
    from airplan_sim.training.domain_randomization import Sim2RealDRConfig
    from airplan_sim.training.transfer import load_obs_schema_for_model

    config = load_mission_config(SIM_ROOT / "config/missions/a_nav.yaml", SIM_ROOT)
    obs_schema = load_obs_schema_for_model(args.model, default_schema=OBSERVATION_SCHEMA_V1)
    model = PPO.load(str(args.model), device=args.ppo_device)
    dr_cfg = _strong_dr_config("A") if args.dr_profile == "strong" else Sim2RealDRConfig()
    suites = [s.strip() for s in str(args.suites).split(",") if s.strip()] or [
        "rmuc_native",
        "pillar_slalom",
        "aerial_tunnel",
        "baffle_wall",
    ]
    venv = VectorizedTaskAVecEnv(
        config,
        cfg,
        num_envs=int(args.n_envs),
        team="auto",
        stage="obstacle_course",
        max_speed_mps=4.0,
        max_horizontal_accel_mps2=4.5,
        seed=int(args.seed),
        sim_root=SIM_ROOT,
        enable_procedural_obstacles=True,
        obs_schema=obs_schema,
        dr_config=dr_cfg,
    )
    suite_results: dict[str, Any] = {}
    tot_eps = tot_arr = tot_crash = tot_oob = tot_to = 0
    all_times: list[float] = []
    try:
        for arch in suites:
            venv._forced_archetype = arch
            obs = venv.reset()
            arr = crash = oob = to = 0
            times: list[float] = []
            target = int(args.episodes_per_suite)
            max_steps = max(700, int(target / max(int(args.n_envs), 1) + 2) * 450)
            for _ in range(max_steps):
                actions, _ = model.predict(obs, deterministic=True)
                obs, _, dones, infos = venv.step(actions)
                for idx, done in enumerate(dones):
                    if not done:
                        continue
                    info = infos[idx]
                    if info.get("arrived"):
                        arr += 1
                    elif info.get("crashed"):
                        crash += 1
                    elif info.get("oob"):
                        oob += 1
                    else:
                        to += 1
                    ep = info.get("episode") or {}
                    if "t" in ep:
                        times.append(float(ep["t"]))
                    if (arr + crash + oob + to) >= target:
                        break
                if (arr + crash + oob + to) >= target:
                    break
            n = max(arr + crash + oob + to, 1)
            tot_eps += arr + crash + oob + to
            tot_arr += arr
            tot_crash += crash
            tot_oob += oob
            tot_to += to
            all_times.extend(times)
            suite_results[arch] = {
                "episodes": arr + crash + oob + to,
                "arrived": arr,
                "crashed": crash,
                "oob": oob,
                "timed_out": to,
                "arrived_rate": round(arr / n, 4),
                "crash_rate": round((crash + oob) / n, 4),
                "timeout_rate": round(to / n, 4),
                "mean_time_s": round(float(np.mean(times)), 2) if times else 0.0,
            }
            print(
                f"VEC_A[{arch}] dr={args.dr_profile} eps={n} arrived={arr}/{n} "
                f"({100.0 * arr / n:.1f}%) crash={crash} oob={oob} to={to}",
                flush=True,
            )
    finally:
        venv.close()

    denom = max(tot_eps, 1)
    return {
        "task": "A",
        "model": str(args.model.resolve()),
        "obs_schema": obs_schema,
        "dr_profile": args.dr_profile,
        "suites": suite_results,
        "overall": {
            "episodes": tot_eps,
            "arrived_rate": round(tot_arr / denom, 4),
            "crash_rate": round((tot_crash + tot_oob) / denom, 4),
            "timeout_rate": round(tot_to / denom, 4),
            "mean_time_s": round(float(np.mean(all_times)), 2) if all_times else 0.0,
        },
    }


def _eval_task_b(cfg: Any, args: Any) -> dict[str, Any]:
    from stable_baselines3 import PPO

    from airplan_sim.config.loader import load_mission_config
    from airplan_sim.contracts.observation import OBSERVATION_SCHEMA_V2
    from airplan_sim.envs.vec_strike_env import VectorizedTaskBVecEnv
    from airplan_sim.training.domain_randomization import Sim2RealDRConfig
    from airplan_sim.training.transfer import load_obs_schema_for_model

    config = load_mission_config(SIM_ROOT / "config/missions/b_strike.yaml", SIM_ROOT)
    obs_schema = load_obs_schema_for_model(args.model, default_schema=OBSERVATION_SCHEMA_V2)
    model = PPO.load(str(args.model), device=args.ppo_device)
    dr_cfg = _strong_dr_config("B") if args.dr_profile == "strong" else Sim2RealDRConfig()
    suites = [s.strip() for s in str(args.suites).split(",") if s.strip()] or [
        "full_mission",
        "task_c_return_ep",
    ]
    venv = VectorizedTaskBVecEnv(
        config,
        cfg,
        num_envs=int(args.n_envs),
        team="auto",
        stage=suites[0],
        max_speed_mps=4.0,
        max_horizontal_accel_mps2=4.5,
        seed=int(args.seed),
        sim_root=SIM_ROOT,
        obs_schema=obs_schema,
        dr_config=dr_cfg,
    )
    suite_results: dict[str, Any] = {}
    tot_eps = tot_comp = tot_sv = tot_crash = tot_to = 0
    all_times: list[float] = []
    try:
        for stage in suites:
            venv.set_curriculum_stage(stage)
            obs = venv.reset()
            comp = sv = sinv = crash = to = 0
            blue_eps = blue_comp = red_eps = red_comp = 0
            times: list[float] = []
            target = int(args.episodes_per_suite)
            max_steps = max(900, int(target / max(int(args.n_envs), 1) + 2) * 700)
            for _ in range(max_steps):
                actions, _ = model.predict(obs, deterministic=True)
                obs, _, dones, infos = venv.step(actions)
                for idx, done in enumerate(dones):
                    if not done:
                        continue
                    info = infos[idx]
                    is_comp = bool(info.get("completed"))
                    comp += int(is_comp)
                    sv += int(bool(info.get("strike_valid")))
                    sinv += int(bool(info.get("strike_invalid")))
                    crash += int(bool(info.get("crashed")))
                    to += int(bool(info.get("timed_out")))
                    if idx % 2 == 0:
                        blue_eps += 1
                        blue_comp += int(is_comp)
                    else:
                        red_eps += 1
                        red_comp += int(is_comp)
                    ep = info.get("episode") or {}
                    if "t" in ep:
                        times.append(float(ep["t"]))
                    if (blue_eps + red_eps) >= target:
                        break
                if (blue_eps + red_eps) >= target:
                    break
            done_cnt = blue_eps + red_eps
            n = max(done_cnt, 1)
            tot_eps += done_cnt
            tot_comp += comp
            tot_sv += sv
            tot_crash += crash
            tot_to += to
            all_times.extend(times)
            suite_results[stage] = {
                "episodes": done_cnt,
                "completed": comp,
                "strike_valid": sv,
                "strike_invalid": sinv,
                "crashed": crash,
                "timed_out": to,
                "completed_rate": round(comp / n, 4),
                "strike_valid_rate": round(sv / n, 4),
                "crash_rate": round(crash / n, 4),
                "timeout_rate": round(to / n, 4),
                "blue_completed_rate": round(blue_comp / max(blue_eps, 1), 4),
                "red_completed_rate": round(red_comp / max(red_eps, 1), 4),
                "mean_time_s": round(float(np.mean(times)), 2) if times else 0.0,
            }
            print(
                f"VEC_B[{stage}] dr={args.dr_profile} eps={done_cnt} completed={comp}/{done_cnt} "
                f"({100.0 * comp / n:.1f}%) blue={blue_comp}/{blue_eps} red={red_comp}/{red_eps} "
                f"crash={crash} to={to}",
                flush=True,
            )
    finally:
        venv.close()

    denom = max(tot_eps, 1)
    return {
        "task": "B",
        "model": str(args.model.resolve()),
        "obs_schema": obs_schema,
        "dr_profile": args.dr_profile,
        "suites": suite_results,
        "overall": {
            "episodes": tot_eps,
            "completed_rate": round(tot_comp / denom, 4),
            "strike_valid_rate": round(tot_sv / denom, 4),
            "crash_rate": round(tot_crash / denom, 4),
            "timeout_rate": round(tot_to / denom, 4),
            "mean_time_s": round(float(np.mean(all_times)), 2) if all_times else 0.0,
        },
    }


def main() -> None:
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab_physx.physics import PhysxCfg

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("A", "B"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--n-envs", type=int, default=64)
    parser.add_argument("--episodes-per-suite", type=int, default=64)
    parser.add_argument("--suites", type=str, default="")
    parser.add_argument("--dr-profile", choices=("none", "strong"), default="none")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--ppo-device", default="cuda:0")
    parser.add_argument("--json-out", type=Path, required=True)
    add_launcher_args(parser)
    parser.set_defaults(device="cuda:0", visualizer="none")
    args = parser.parse_args()
    args.enable_cameras = True
    cfg = SimulationCfg(
        device=args.device,
        dt=0.005,
        render_interval=10,
        enable_scene_query_support=True,
        physics=PhysxCfg(),
    )
    with launch_simulation(cfg, args):
        result = _eval_task_a(cfg, args) if args.task == "A" else _eval_task_b(cfg, args)
        # Write JSON BEFORE leaving launch_simulation() because Isaac Sim's app.close()
        # may terminate the process via os._exit(0).
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.json_out.with_suffix(args.json_out.suffix + ".tmp")
        tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, args.json_out)
        print(f"VEC_EVAL_SAVED {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
