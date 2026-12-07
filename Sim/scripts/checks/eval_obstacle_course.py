"""Evaluate a Task A PPO policy across all 4 procedural obstacle-course archetypes."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys

SIM_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIM_ROOT))

import numpy as np
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg
from isaaclab_physx.physics import PhysxCfg


def _run(cfg, args) -> None:
    from stable_baselines3 import PPO

    from airplan_sim.config.loader import load_mission_config
    from airplan_sim.envs.vec_nav_env import VectorizedTaskAVecEnv

    config = load_mission_config(SIM_ROOT / "config/missions/a_nav.yaml", SIM_ROOT)
    model = PPO.load(str(args.model), device=args.ppo_device)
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
    )
    try:
        for arch in ("rmuc_native", "pillar_slalom", "aerial_tunnel", "baffle_wall"):
            venv._forced_archetype = arch
            obs = venv.reset()
            arrived = 0
            crashed = 0
            oob = 0
            timed_out = 0
            times: list[float] = []
            target_eps = int(args.episodes_per_archetype)
            max_steps = 800
            for _ in range(max_steps):
                actions, _ = model.predict(obs, deterministic=True)
                obs, _, dones, infos = venv.step(actions)
                for idx, done in enumerate(dones):
                    if not done:
                        continue
                    info = infos[idx]
                    if info.get("arrived"):
                        arrived += 1
                    elif info.get("crashed"):
                        crashed += 1
                    elif info.get("oob"):
                        oob += 1
                    else:
                        timed_out += 1
                    ep = info.get("episode") or {}
                    if "t" in ep:
                        times.append(float(ep["t"]))
                    if (arrived + crashed + oob + timed_out) >= target_eps:
                        break
                if (arrived + crashed + oob + timed_out) >= target_eps:
                    break
            total = max(arrived + crashed + oob + timed_out, 1)
            mean_t = float(np.mean(times)) if times else 0.0
            print(
                f"ARCH[{arch:13s}] eps={total:2d} arrived={arrived:2d}/{total:2d} ({100.0 * arrived / total:5.1f}%) "
                f"crashed={crashed:2d} oob={oob:2d} timeout={timed_out:2d} mean_t={mean_t:.2f}s",
                flush=True,
            )
    finally:
        venv.close()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--episodes-per-archetype", type=int, default=32)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--ppo-device", default="cuda:0")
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
        _run(cfg, args)


if __name__ == "__main__":
    main()
