"""Run and evaluate the task B mission loop in Isaac (scripted baseline or PPO)."""

from __future__ import annotations

import math
import sys
from argparse import ArgumentParser
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[2]
MAX_LOOP_STEPS = 1400


def _run(cfg, args) -> None:
    from airplan_sim.config.loader import load_mission_config
    from airplan_sim.config.schema import Task
    from airplan_sim.contracts.events import EventType
    from airplan_sim.contracts.observation import OBSERVATION_SCHEMA_V2
    from airplan_sim.core.frames import quat_xyzw_to_matrix, yaw_from_quat_xyzw
    from airplan_sim.envs.isaac_factory import (
        build_isaac_mission_env,
        resolve_scene_team,
    )
    from airplan_sim.training.scripted_b import ScriptedBPolicy
    from airplan_sim.training.transfer import load_obs_schema_for_model

    config_path = args.config or (SIM_ROOT / "config/missions/b_strike.yaml")
    config = load_mission_config(config_path, SIM_ROOT, require_assets=True)
    if config.task is not Task.B or config.strike is None:
        raise ValueError("This loop requires task B and its strike config.")

    scene_team = resolve_scene_team(config, args.team, args.seed)
    obs_schema = (
        load_obs_schema_for_model(args.model, default_schema=OBSERVATION_SCHEMA_V2)
        if args.obs_schema == "auto"
        else args.obs_schema
    )
    env, flight_env, _ = build_isaac_mission_env(
        config,
        config_path,
        cfg,
        seed=args.seed,
        team=scene_team,
        stage=args.stage,
        max_speed_mps=args.max_speed,
        max_horizontal_accel_mps2=args.max_accel,
        sim_root=SIM_ROOT,
        obs_schema=obs_schema,
    )
    model = None
    if args.model is not None:
        from stable_baselines3 import PPO

        model = PPO.load(str(args.model), device="cpu")
    policy = ScriptedBPolicy()

    completed = 0
    strike_valid_count = 0
    recovery_ok_count = 0
    return_reached_count = 0
    crashed = 0
    return_errors: list[float] = []

    try:
        for ep in range(args.episodes):
            ep_seed = args.seed + ep
            obs, info = env.reset(seed=ep_seed, options={"team": scene_team, "stage": args.stage})
            last_phase = info["phase"]
            total_reward = 0.0
            peak_contact = 0.0
            for step in range(MAX_LOOP_STEPS):
                if model is not None:
                    action, _ = model.predict(obs, deterministic=True)
                else:
                    action = policy.act(env.last_state, info)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                peak_contact = max(peak_contact, float(info.get("contact_peak_n") or 0.0))
                if info["phase"] != last_phase:
                    last_phase = info["phase"]
                    state = env.last_state
                    rotation = quat_xyzw_to_matrix(state.orientation_world_xyzw)
                    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(rotation[2, 2])))))
                    speed = math.hypot(
                        state.velocity_world_mps[0], state.velocity_world_mps[1]
                    )
                    print(
                        f"ep={ep} phase={last_phase} t={info['time_s']:.2f}s "
                        f"yaw={yaw_from_quat_xyzw(state.orientation_world_xyzw):.3f} "
                        f"tilt={tilt:.1f} speed={speed:.2f}",
                        flush=True,
                    )
                for event in info["events"]:
                    if event.event is EventType.STRIKE_CONTACT:
                        print(f"ep={ep} strike_contact_payload={event.payload}", flush=True)
                if terminated or truncated:
                    break
            metrics = info["metrics"]
            completed += int(bool(metrics.get("completed")))
            strike_valid_count += int(bool(metrics.get("strike_valid")))
            recovery_ok_count += int(bool(metrics.get("recovery_ok")))
            return_reached_count += int(bool(metrics.get("return_reached")))
            crashed += int(bool(metrics.get("crashed")))
            return_errors.append(float(metrics.get("return_error_m", 0.0)))
            print(
                f"ep={ep} seed={ep_seed} team={info['team']} stage={info['stage']} "
                f"phase={info['phase']} term={info['termination_reason']} t={info['time_s']:.2f}s "
                f"strike_valid={metrics.get('strike_valid')} recovery_ok={metrics.get('recovery_ok')} "
                f"return_err={metrics.get('return_error_m', 0.0):.3f}m "
                f"peak_contact={peak_contact:.2f}N reward={total_reward:.2f}",
                flush=True,
            )
    finally:
        env.close()

    n = max(args.episodes, 1)
    print(
        f"SUMMARY episodes={args.episodes} team={scene_team} completed_rate={completed/n:.3f} "
        f"strike_valid_rate={strike_valid_count/n:.3f} recovery_ok_rate={recovery_ok_count/n:.3f} "
        f"return_reached_rate={return_reached_count/n:.3f} crash_rate={crashed/n:.3f} "
        f"mean_return_err={sum(return_errors)/n:.3f}m",
        flush=True,
    )
    if args.require_pass and completed != args.episodes:
        raise RuntimeError(
            f"B loop expected {args.episodes}/{args.episodes} TASK_COMPLETE, got {completed}."
        )
    print("MISSION_B_LOOP_PASS" if completed == args.episodes else "MISSION_B_LOOP_DONE", flush=True)


def main() -> None:
    from isaaclab.app import add_launcher_args, launch_simulation

    from airplan_sim.core.errors import AirplanError
    from airplan_sim.envs.isaac_factory import build_simulation_cfg

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--team", choices=("auto", "blue", "red"), default="blue")
    parser.add_argument(
        "--stage",
        choices=("strike_align", "midfield_strike", "full_mission", "all"),
        default=None,
    )
    parser.add_argument("--model", type=Path)
    parser.add_argument("--obs-schema", default="auto")
    parser.add_argument("--max-speed", type=float, default=4.0)
    parser.add_argument("--max-accel", type=float, default=4.5)
    parser.add_argument("--require-pass", action="store_true")
    add_launcher_args(parser)
    parser.set_defaults(device="cpu")
    args = parser.parse_args()
    args.enable_cameras = True
    cfg = build_simulation_cfg(args.device)
    with launch_simulation(cfg, args):
        try:
            _run(cfg, args)
        except (AirplanError, OSError, RuntimeError, ValueError) as error:
            print(f"MISSION_B_LOOP_FAIL: {error}", file=sys.stderr, flush=True)
            raise SystemExit(1) from error


if __name__ == "__main__":
    sys.path.insert(0, str(SIM_ROOT))
    main()
