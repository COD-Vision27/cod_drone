"""Run and evaluate Task A static waypoint & obstacle-avoidance episodes in Isaac."""

from __future__ import annotations

import math
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

SIM_ROOT = Path(__file__).resolve().parents[2]


def _reactive_nav_action(obs: np.ndarray, *, max_speed: float = 2.0) -> np.ndarray:
    """Simple baseline policy using ObservationV1 relative target and 24 depth sectors."""
    target_bh = obs[0:3]
    horiz_dist = float(obs[3])
    valid_flags = obs[48:72] > 0.5
    sector_dists = obs[24:48]

    tx, ty = float(target_bh[0]), float(target_bh[1])
    norm = math.hypot(tx, ty)
    if norm < 1e-6:
        return np.zeros(3, dtype=np.float32)

    speed_scale = min(1.0, horiz_dist / 1.0) * min(max_speed / 3.0, 1.0)
    vx = (tx / norm) * speed_scale
    vy = (ty / norm) * speed_scale

    # Gentle lateral repulsion from close valid front/side obstacles
    if valid_flags.any():
        min_d = float(np.min(sector_dists[valid_flags]))
        if min_d < 1.1:
            # Steer slightly toward the wider lateral side (+Y vs -Y in body-horizontal)
            left_clear = float(np.mean(sector_dists[4:10]))
            right_clear = float(np.mean(sector_dists[14:20]))
            sidestep = 0.6 if left_clear >= right_clear else -0.6
            vx *= 0.4
            vy = float(np.clip(vy * 0.5 + sidestep, -1.0, 1.0))

    # Align yaw slowly toward waypoint direction
    yaw_err = math.atan2(ty, tx)
    yaw_cmd = float(np.clip(yaw_err / 1.5, -0.8, 0.8))
    return np.array([np.clip(vx, -1.0, 1.0), np.clip(vy, -1.0, 1.0), yaw_cmd], dtype=np.float32)


def _run(cfg, args) -> None:
    from isaaclab.sim import SimulationContext

    from airplan_sim.airframe import read_airframe_config
    from airplan_sim.config.loader import load_mission_config
    from airplan_sim.config.schema import Task
    from airplan_sim.contracts.observation import OBSERVATION_SCHEMA_V1
    from airplan_sim.envs.isaac_backend import IsaacBackend
    from airplan_sim.envs.mission_env import MissionEnv
    from airplan_sim.envs.scene_builder import build_nav_scene
    from airplan_sim.propulsion import PropulsionConfig
    from airplan_sim.training.transfer import load_obs_schema_for_model
    from airplan_sim.velocity_env import VelocityEnv

    config_path = args.config or (SIM_ROOT / "config/missions/a_nav.yaml")
    config = load_mission_config(config_path, SIM_ROOT)
    if config.task is not Task.A:
        raise ValueError("Task A loop requires a task A mission config.")

    scene_path, _ = build_nav_scene(config_path, args.seed, team=args.team)
    flight_env = VelocityEnv(
        SimulationContext(cfg),
        scene_path,
        read_airframe_config(SIM_ROOT / "config/micro150.yaml"),
        PropulsionConfig.from_file(SIM_ROOT / "config/micro150_sim_propulsion.yaml"),
        enable_depth=True,
        monitor_contacts=True,
        max_speed_mps=args.max_speed,
        max_horizontal_accel_mps2=args.max_accel,
    )
    obs_schema = (
        load_obs_schema_for_model(args.model, default_schema=OBSERVATION_SCHEMA_V1)
        if args.obs_schema == "auto"
        else args.obs_schema
    )
    backend = IsaacBackend(flight_env, allow_dynamic_spawn=True)
    mission = MissionEnv(
        config,
        backend=backend,
        mission_loop=True,
        default_team=args.team,
        default_stage=args.stage,
        obs_schema=obs_schema,
    )
    model = None
    if args.model is not None:
        from stable_baselines3 import PPO

        model = PPO.load(str(args.model), device="cpu")

    arrived = 0
    crashed = 0
    timed_out = 0
    interventions = 0
    total_steps = 0
    final_dists: list[float] = []

    try:
        for ep in range(args.episodes):
            ep_seed = args.seed + ep
            obs, info = mission.reset(seed=ep_seed)
            ep_reward = 0.0
            ep_interventions = 0
            steps = 0
            while True:
                if model is not None:
                    action, _ = model.predict(obs, deterministic=True)
                else:
                    action = _reactive_nav_action(obs, max_speed=args.max_speed)
                obs, reward, terminated, truncated, info = mission.step(action)
                ep_reward += reward
                steps += 1
                if info["metrics"].get("protection_intervened"):
                    ep_interventions += 1
                if terminated or truncated:
                    break
            metrics = info["metrics"]
            arrived += int(bool(metrics.get("arrived")))
            crashed += int(bool(metrics.get("crashed")))
            timed_out += int(bool(metrics.get("timed_out")))
            interventions += ep_interventions
            total_steps += steps
            final_dists.append(float(metrics.get("waypoint_distance_m", 0.0)))
            print(
                f"ep={ep} seed={ep_seed} team={info['team']} stage={info['stage']} "
                f"term={info['termination_reason']} t={info['time_s']:.2f}s "
                f"wp_dist={metrics.get('waypoint_distance_m', 0.0):.3f}m "
                f"reward={ep_reward:.2f} gate_stops={ep_interventions}",
                flush=True,
            )
    finally:
        mission.close()

    n = max(args.episodes, 1)
    print(
        f"SUMMARY episodes={args.episodes} arrived_rate={arrived/n:.3f} "
        f"crash_rate={crashed/n:.3f} timeout_rate={timed_out/n:.3f} "
        f"protection_rate={interventions/max(total_steps, 1):.4f} "
        f"mean_wp_dist={sum(final_dists)/n:.3f}m",
        flush=True,
    )
    if args.require_pass and arrived == 0:
        raise RuntimeError("Task A evaluation finished with 0 arrivals.")
    print("MISSION_A_LOOP_DONE", flush=True)


def main() -> None:
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab_physx.physics import PhysxCfg

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--obs-schema", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--team", choices=("auto", "blue", "red"), default="auto")
    parser.add_argument("--stage", choices=("clear_short", "midfield_gantry", "full_arena", "all"), default="clear_short")
    parser.add_argument("--max-speed", type=float, default=4.0)
    parser.add_argument("--max-accel", type=float, default=4.5)
    parser.add_argument("--require-pass", action="store_true")
    add_launcher_args(parser)
    parser.set_defaults(device="cpu")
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
        _run(cfg, args)


if __name__ == "__main__":
    sys.path.insert(0, str(SIM_ROOT))
    main()
