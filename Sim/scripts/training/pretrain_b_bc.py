"""GPU-accelerated Filtered Behavior Cloning warm-start for Task B PPO.

Collects verified successful (completed=True) 6-phase Task B trajectories inside
``VectorizedTaskBVecEnv`` on GPU by combining:
  - Task A ``v10`` policy for obstacle-avoiding ``OUTBOUND`` / ``RETURN`` flight,
  - Closed-loop observable plate-frame alignment for ``OBSERVE`` / ``STRIKE`` /
    ``RECOVER`` / ``LAND``.

Trains both the PPO actor (MSE on normalized actions) and critic (MSE on discounted
returns) from successful trajectories only, saving a standard SB3 ``PPO`` checkpoint
(``model.zip`` + ``obs_schema.json``) ready for pure-RL PPO fine-tuning.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

SIM_ROOT = Path(__file__).resolve().parents[2]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))


def _expert_actions_batch(
    obs: np.ndarray,
    venv,
    nav_model,
) -> np.ndarray:
    """Compute composite teacher actions using only observable state + v10."""
    from airplan_sim.envs.vec_strike_env import (
        PHASE_LAND,
        PHASE_OBSERVE,
        PHASE_OUTBOUND,
        PHASE_RECOVER,
        PHASE_RETURN,
        PHASE_STRIKE,
    )

    n = obs.shape[0]
    # 1) Query Task A v10 on obs[:, :100] for obstacle-avoiding navigation.
    nav_acts, _ = nav_model.predict(obs[:, :100], deterministic=True)
    acts = np.asarray(nav_acts, dtype=np.float32).copy()

    ph = venv._phase.cpu().numpy()
    pose = venv.drone.data.root_link_pose_w.torch
    vel = venv.drone.data.root_com_vel_w.torch[:, :3].cpu().numpy()
    pos_l = (pose[:, :3] - venv.env_origins).cpu().numpy()
    quat = pose[:, 3:] / torch.linalg.vector_norm(pose[:, 3:], dim=-1, keepdim=True).clamp_min(1e-9)
    rot = venv._matrix_from_quat(quat).cpu().numpy()
    wp = venv._safe_waypoint_local.cpu().numpy()
    pc = venv._plate_center_local.cpu().numpy()
    pn = venv._plate_normal.cpu().numpy()

    for i in range(n):
        yaw = float(np.arctan2(rot[i, 1, 0], rot[i, 0, 0]))
        cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
        d = wp[i] - pos_l[i]
        bx = cy * d[0] + sy * d[1]
        by = -sy * d[0] + cy * d[1]
        horiz = float(np.hypot(d[0], d[1]))
        plate_face_yaw = float(np.arctan2(-pn[i, 1], -pn[i, 0]))
        face_err = float(np.arctan2(np.sin(plate_face_yaw - yaw), np.cos(plate_face_yaw - yaw)))
        wp_yaw = float(np.arctan2(d[1], d[0])) if horiz > 0.15 else yaw
        wp_err = float(np.arctan2(np.sin(wp_yaw - yaw), np.cos(wp_yaw - yaw)))

        if ph[i] == PHASE_OUTBOUND:
            # Close to observation standoff (< 1.8 m): brake smoothly straight onto obs_wp (never overshoot!).
            if horiz < 1.8:
                v_fwd = np.clip(bx * 0.28, 0.0, 0.35) if abs(wp_err) < 0.65 else 0.0
                v_lat = np.clip(by * 0.90, -0.70, 0.70)
                yaw_r = np.clip(face_err * 1.6, -1.0, 1.0) if horiz < 0.25 else np.clip(wp_err * 1.6, -1.0, 1.0)
                acts[i] = [v_fwd, v_lat, yaw_r]
        elif ph[i] == PHASE_OBSERVE:
            # Hold steady at standoff, center laterally on plate normal, face plate head-on.
            dp_p = pc[i] - pos_l[i]
            p_by = -sy * dp_p[0] + cy * dp_p[1]
            acts[i] = [0.0, np.clip(p_by * 1.4, -0.5, 0.5), np.clip(face_err * 2.0, -1.0, 1.0)]
        elif ph[i] == PHASE_STRIKE:
            # Centerline align first, then dive perpendicular into plate!
            dp_p = pc[i] - pos_l[i]
            p_bx = cy * dp_p[0] + sy * dp_p[1]
            p_by = -sy * dp_p[0] + cy * dp_p[1]
            vx_b = cy * vel[i, 0] + sy * vel[i, 1]
            vy_b = -sy * vel[i, 0] + cy * vel[i, 1]
            lat_cmd = np.clip(p_by * 3.8 - vy_b * 0.65, -1.0, 1.0)
            yaw_cmd = np.clip(face_err * 2.5, -1.0, 1.0)
            is_slanted = float(pn[i, 2]) > 0.20
            if is_slanted:
                # 62.5 deg slanted dive: ~1.35 m/s horizontal (fwd_cmd=0.45 of 3.0 m/s) + vz=-2.60 m/s => ~2.95 m/s normal!
                if abs(p_by) > 0.09 and p_bx > 0.55:
                    fwd_cmd = 0.20 if vx_b < 0.5 else 0.0
                else:
                    fwd_cmd = 0.45
            else:
                if abs(p_by) > 0.10 and p_bx > 1.3:
                    fwd_cmd = 0.25 if vx_b < 0.8 else 0.0
                else:
                    fwd_cmd = 1.0
            acts[i] = [fwd_cmd, lat_cmd, yaw_cmd]
        elif ph[i] == PHASE_RECOVER:
            # Zero forward drive so quadrotor levels cleanly & pulls straight up along +normal in 0.50 s.
            acts[i] = [0.0, 0.0, 0.0]
        elif ph[i] == PHASE_RETURN:
            # Near plate (< 1.2 m): turn cleanly away from base before accelerating at full 4.0 m/s!
            n_xy_r = max(float(np.hypot(float(pn[i, 0]), float(pn[i, 1]))), 1e-6)
            p_clear = float(
                (pos_l[i, 0] - pc[i, 0]) * (pn[i, 0] / n_xy_r)
                + (pos_l[i, 1] - pc[i, 1]) * (pn[i, 1] / n_xy_r)
            )
            if p_clear < 1.2 and abs(wp_err) > 0.45:
                acts[i] = [0.0, 0.0, np.clip(wp_err * 2.0, -1.0, 1.0)]
            elif horiz < 2.0:
                # Fast 4.0 m/s RETURN mode: brake smoothly onto overhead dock pad (<= 0.45 m, <= 0.90 m/s)
                # so downward visual landing servo immediately locks on!
                v_fwd = np.clip(bx * 0.30, 0.0, 0.42) if abs(wp_err) < 0.65 else 0.0
                v_lat = np.clip(by * 0.90, -0.75, 0.75)
                yaw_r = np.clip(wp_err * 1.6, -1.0, 1.0) if horiz > 0.35 else 0.0
                acts[i] = [v_fwd, v_lat, yaw_r]
            elif abs(wp_err) > 0.9:
                # Turn toward return corridor before accelerating into v10's 4.0 m/s obstacle-avoidance flight.
                acts[i] = [0.0, 0.0, np.clip(wp_err * 1.8, -1.0, 1.0)]
        elif ph[i] == PHASE_LAND:
            acts[i] = [0.0, 0.0, 0.0]

    return np.clip(acts, -1.0, 1.0)


def main() -> int:
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="Filtered BC warm-start for Task B PPO.")
    parser.add_argument("--init-nav-model", required=True, help="Task A v10 model.zip path.")
    parser.add_argument("--output", required=True, help="Output directory for BC-warmstarted PPO.")
    parser.add_argument("--config", default="config/missions/b_strike.yaml")
    parser.add_argument("--obs-schema", default="observation_v2_vel5")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--target-episodes", type=int, default=260)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=11)
    add_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True

    from airplan_sim.config.loader import load_mission_config
    from airplan_sim.contracts.observation import (
        OBSERVATION_SCHEMA_V1,
        resolve_ego_velocity_scale,
    )
    from airplan_sim.envs.isaac_factory import build_simulation_cfg
    from airplan_sim.training.transfer import (
        load_obs_schema_for_model,
        load_ppo_with_transfer,
        save_obs_schema_metadata,
    )

    sim_cfg = build_simulation_cfg(args.device)
    output_dir = (SIM_ROOT / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    nav_path = (SIM_ROOT / args.init_nav_model).resolve() if not Path(args.init_nav_model).is_absolute() else Path(args.init_nav_model)

    with launch_simulation(sim_cfg, args):
        from stable_baselines3 import PPO

        from airplan_sim.envs.vec_strike_env import VectorizedTaskBVecEnv

        mcfg = load_mission_config(SIM_ROOT / args.config, SIM_ROOT)
        venv = VectorizedTaskBVecEnv(
            mcfg,
            sim_cfg,
            num_envs=args.num_envs,
            team="auto",
            stage="strike_align",
            max_speed_mps=4.0,
            max_horizontal_accel_mps2=4.5,
            seed=args.seed,
            sim_root=SIM_ROOT,
            obs_schema=args.obs_schema,
        )
        nav_model = PPO.load(str(nav_path), device=args.device)

        obs_buf: list[np.ndarray] = []
        act_buf: list[np.ndarray] = []
        ret_buf: list[np.ndarray] = []

        stage_quotas = [
            ("strike_align", int(args.target_episodes * 0.30), 260),
            ("midfield_strike", int(args.target_episodes * 0.25), 320),
            ("full_mission", int(args.target_episodes * 0.45), 620),
        ]

        t0 = time.monotonic()
        for stage_name, quota, max_steps in stage_quotas:
            venv.set_curriculum_stage(stage_name)
            obs = venv.reset()
            ep_obs = [[] for _ in range(args.num_envs)]
            ep_act = [[] for _ in range(args.num_envs)]
            ep_rew = [[] for _ in range(args.num_envs)]
            comp = 0
            total_done = 0
            sv = 0
            comp_blue = 0
            comp_red = 0

            for _ in range(max_steps * 2):
                if comp >= quota:
                    break
                acts = _expert_actions_batch(obs, venv, nav_model)
                for i in range(args.num_envs):
                    ep_obs[i].append(obs[i].copy())
                    ep_act[i].append(acts[i].copy())
                obs, rews, dones, infos = venv.step(acts)
                for i in range(args.num_envs):
                    ep_rew[i].append(float(rews[i]))
                    if dones[i]:
                        total_done += 1
                        if infos[i].get("strike_valid"):
                            sv += 1
                        if infos[i].get("completed"):
                            comp += 1
                            if i % 2 == 0:
                                comp_blue += 1
                            else:
                                comp_red += 1
                            # Compute discounted returns for critic pretraining.
                            r_arr = np.asarray(ep_rew[i], dtype=np.float32)
                            g_arr = np.zeros_like(r_arr)
                            running = 0.0
                            for k in range(len(r_arr) - 1, -1, -1):
                                running = float(r_arr[k]) + args.gamma * running
                                g_arr[k] = running
                            obs_buf.append(np.asarray(ep_obs[i], dtype=np.float32))
                            act_buf.append(np.asarray(ep_act[i], dtype=np.float32))
                            ret_buf.append(g_arr)
                        ep_obs[i].clear()
                        ep_act[i].clear()
                        ep_rew[i].clear()
            print(
                f"BC_COLLECT stage={stage_name:15s} completed={comp}/{total_done} "
                f"(blue={comp_blue}, red={comp_red}) strike_valid={sv}/{total_done}",
                flush=True,
            )

        if not obs_buf:
            raise RuntimeError("No completed expert episodes collected for BC warm-start.")

        all_obs = np.concatenate(obs_buf, axis=0)
        all_act = np.concatenate(act_buf, axis=0)
        all_ret = np.concatenate(ret_buf, axis=0)
        print(
            f"BC_DATASET transitions={len(all_obs)} episodes={len(obs_buf)} "
            f"mean_ep_return={np.mean([r[0] for r in ret_buf]):.2f} elapsed={time.monotonic() - t0:.1f}s",
            flush=True,
        )

        # Build transferred PPO model (100 -> 128) and fit actor + critic.
        src_schema = load_obs_schema_for_model(nav_path, default_schema=OBSERVATION_SCHEMA_V1)
        src_scale = resolve_ego_velocity_scale(src_schema)
        dst_scale = resolve_ego_velocity_scale(args.obs_schema)
        model = load_ppo_with_transfer(
            nav_path,
            venv,
            device=args.device,
            src_ego_velocity_scale=src_scale,
            dst_ego_velocity_scale=dst_scale,
            policy_kwargs={"net_arch": [256, 256]},
            seed=args.seed,
            verbose=0,
        )

        policy = model.policy
        policy.train()
        device = torch.device(args.device)
        obs_t = torch.from_numpy(all_obs).to(device)
        act_t = torch.from_numpy(all_act).to(device)
        ret_t = torch.from_numpy(all_ret).unsqueeze(-1).to(device)

        opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
        n_samples = obs_t.shape[0]
        rng = np.random.default_rng(args.seed)

        for epoch in range(1, args.epochs + 1):
            perm = torch.from_numpy(rng.permutation(n_samples)).to(device)
            a_loss_sum = 0.0
            v_loss_sum = 0.0
            n_batches = 0
            for start in range(0, n_samples, args.batch_size):
                idx = perm[start : start + args.batch_size]
                ob = obs_t[idx]
                ab = act_t[idx]
                rb = ret_t[idx]
                feat = policy.extract_features(ob)
                lat_pi, lat_vf = policy.mlp_extractor(feat)
                mean_act = policy.action_net(lat_pi)
                val_pred = policy.value_net(lat_vf)
                # Phase-balanced sample weights so brief critical phases (RECOVER 10 steps, STRIKE ~30 steps,
                # OBSERVE/standoff) are never drowned out by long OUTBOUND/RETURN transit steps.
                w = torch.ones((ob.shape[0],), device=device, dtype=torch.float32)
                w = w + 7.0 * (ob[:, 123] > 0.5).float()  # RECOVER: 8x
                w = w + 3.0 * (ob[:, 122] > 0.5).float()  # STRIKE: 4x
                w = w + 2.0 * ((ob[:, 121] > 0.5) & (ob[:, 3] < 0.15)).float()  # near-standoff/OBSERVE: 3x
                per_sample_mse = ((mean_act - ab) ** 2).mean(dim=-1)
                a_loss = (per_sample_mse * w).sum() / w.sum().clamp_min(1.0)
                v_loss = F.smooth_l1_loss(val_pred, rb, beta=5.0)
                loss = a_loss + 0.05 * v_loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                a_loss_sum += float(a_loss.item())
                v_loss_sum += float(v_loss.item())
                n_batches += 1
            if epoch in (1, 5, 10, 20, args.epochs):
                print(
                    f"BC_EPOCH {epoch:02d}/{args.epochs} act_mse={a_loss_sum / n_batches:.5f} "
                    f"val_huber={v_loss_sum / n_batches:.3f}",
                    flush=True,
                )

        # Quick GPU verification of the BC-warmstarted policy BEFORE saving!
        policy.eval()
        for stage_name, max_steps in (("strike_align", 260), ("full_mission", 600)):
            venv.set_curriculum_stage(stage_name)
            obs = venv.reset()
            done_seen = [False] * args.num_envs
            comp_b = comp_r = sv = crash = to = 0
            for _ in range(max_steps):
                if all(done_seen):
                    break
                acts, _ = model.predict(obs, deterministic=True)
                obs, _, dones, infos = venv.step(acts)
                for i in range(args.num_envs):
                    if not done_seen[i] and dones[i]:
                        done_seen[i] = True
                        if infos[i].get("strike_valid"):
                            sv += 1
                        if infos[i].get("completed"):
                            if i % 2 == 0:
                                comp_b += 1
                            else:
                                comp_r += 1
                        if infos[i].get("crashed"):
                            crash += 1
                        if infos[i].get("timed_out"):
                            to += 1
            print(
                f"BC_EVAL stage={stage_name:15s} completed={comp_b + comp_r}/{args.num_envs} "
                f"(blue={comp_b}/{args.num_envs // 2}, red={comp_r}/{args.num_envs // 2}) "
                f"strike_valid={sv}/{args.num_envs} crash={crash} to={to}",
                flush=True,
            )

        out_zip = output_dir / "model.zip"
        model.save(str(out_zip))
        save_obs_schema_metadata(output_dir, args.obs_schema)
        print(f"BC_PRETRAIN_SAVED {out_zip}", flush=True)
        venv.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
