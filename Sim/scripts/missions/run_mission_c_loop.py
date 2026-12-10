"""Run and evaluate the task C intercept loop in Isaac (scripted baseline or PPO)."""

from __future__ import annotations

import math
import sys
from argparse import ArgumentParser
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[2]
MAX_LOOP_STEPS = 1000


def _run(cfg, args) -> None:
    from airplan_sim.config.loader import load_mission_config
    from airplan_sim.config.schema import Task
    from airplan_sim.contracts.events import EventType
    from airplan_sim.contracts.observation import OBSERVATION_SCHEMA_V2
    from airplan_sim.envs.isaac_factory import (
        build_isaac_mission_env,
        resolve_scene_team,
    )
    from airplan_sim.perception.dart_vision_ekf import DartVisionEKFConfig
    from airplan_sim.training.scripted_c import ScriptedCPolicy
    from airplan_sim.training.transfer import load_obs_schema_for_model

    config_path = args.config or (SIM_ROOT / "config/missions/c_intercept.yaml")
    config = load_mission_config(config_path, SIM_ROOT, require_assets=True)
    if config.task is not Task.C or config.launch is None or config.deflection is None:
        raise ValueError("This loop requires task C and its launch/deflection config.")

    scene_team = resolve_scene_team(config, args.team, args.seed)
    obs_schema = (
        load_obs_schema_for_model(args.model, default_schema=OBSERVATION_SCHEMA_V2)
        if args.obs_schema == "auto"
        else args.obs_schema
    )
    ekf_cfg = None
    if args.ekf_noise and config.detection is not None:
        det = config.detection
        drag_k = (
            0.5 * 1.2 * float(config.launch.drag_cda_m2) / max(float(config.launch.dart_mass_kg), 1e-4)
            if config.launch is not None
            else 0.0
        )
        ekf_cfg = DartVisionEKFConfig(
            sensor_mode=str(det.sensor_mode),
            camera_pitch_deg=float(det.camera_pitch_deg),
            horizontal_fov_deg=float(det.horizontal_fov_deg),
            vertical_fov_deg=float(det.vertical_fov_deg),
            image_width_px=int(det.image_width_px),
            image_height_px=int(det.image_height_px),
            stereo_baseline_m=float(det.stereo_baseline_m),
            stereo_max_range_m=float(det.stereo_max_range_m),
            pixel_noise_px=float(det.pixel_noise_px),
            disparity_noise_px=float(det.disparity_noise_px),
            min_detect_px=float(det.min_detect_px),
            max_range_m=float(det.range_m),
            latency_s=float(det.latency_s),
            min_confidence=float(det.min_confidence),
            drag_k_inv_m=drag_k,
            noise_enabled=True,
            pos_noise_m_at_5m=float(args.ekf_pos_noise),
            dropout_prob=float(args.ekf_dropout),
            seed=int(args.seed),
        )
    env, flight_env, c_backend = build_isaac_mission_env(
        config,
        config_path,
        cfg,
        seed=args.seed,
        team=scene_team,
        dart_speed_mps=args.dart_speed,
        dart_elevation_deg=args.dart_angle,
        max_speed_mps=args.max_speed,
        max_horizontal_accel_mps2=args.max_accel,
        sim_root=SIM_ROOT,
        obs_schema=obs_schema,
    )
    if args.ideal_dart:
        from airplan_sim.perception.ideal import IdealObserver

        env._observer = IdealObserver()
    elif ekf_cfg is not None:
        from airplan_sim.perception.dart_vision_ekf import DartVisionEKFObserver

        env._observer = DartVisionEKFObserver(config, ekf_cfg)
    if args.vio_drift_x != 0.0 or args.vio_drift_y != 0.0:
        env._vio_drift_world_m = (float(args.vio_drift_x), float(args.vio_drift_y), 0.0)
    model = None
    if args.model is not None:
        from stable_baselines3 import PPO

        model = PPO.load(str(args.model), device="cpu")
    policy = ScriptedCPolicy()

    completed = 0
    contact_count = 0
    deflected_count = 0
    plate_hit_count = 0
    recovery_ok_count = 0
    miss_dists: list[float] = []

    try:
        for ep in range(args.episodes):
            ep_seed = args.seed + ep
            obs, info = env.reset(seed=ep_seed, options={"team": scene_team})
            last_phase = info["phase"]
            total_reward = 0.0
            impact_pos: tuple[float, float, float] | None = None
            post_max_tilt_deg = 0.0
            post_max_w_rp = 0.0
            post_min_z: float | None = None
            post_max_drift_xy = 0.0
            for step in range(MAX_LOOP_STEPS):
                if model is not None:
                    action, _ = model.predict(obs, deterministic=True)
                else:
                    waypoint = info.get("safe_waypoint_world")
                    if waypoint is not None and info["phase"] not in ("TRACK", "INTERCEPT", "STRIKE", "LAND"):
                        flight_env.set_target_height(float(waypoint[2]))
                    action = policy.act(env.last_state, info)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                st = env.last_state
                if info["phase"] != last_phase:
                    last_phase = info["phase"]
                    print(
                        f"ep={ep} phase={last_phase} t={info['time_s']:.2f}s "
                        f"dart_valid={getattr(info.get('dart_report'), 'valid', False)} "
                        f"plate_dist={info.get('dart_plate_distance_m')}",
                        flush=True,
                    )
                for event in info["events"]:
                    if event.event is EventType.DART_CONTACT:
                        print(f"ep={ep} dart_contact={event.payload}", flush=True)
                        if st is not None:
                            impact_pos = tuple(float(v) for v in st.position_world_m)
                            post_min_z = impact_pos[2]
                    if event.event is EventType.DART_DEFLECTED:
                        print(f"ep={ep} dart_deflected={event.payload}", flush=True)
                if impact_pos is not None and st is not None and info["phase"] in ("VERIFY", "RECOVER"):
                    qx, qy, qz, qw = (float(v) for v in st.orientation_world_xyzw)
                    cos_t = max(-1.0, min(1.0, 1.0 - 2.0 * (qx * qx + qy * qy)))
                    tilt_deg = math.degrees(math.acos(cos_t))
                    post_max_tilt_deg = max(post_max_tilt_deg, tilt_deg)
                    wx, wy, _ = st.angular_velocity_body_rad_s
                    post_max_w_rp = max(post_max_w_rp, math.hypot(float(wx), float(wy)))
                    px, py, pz = (float(v) for v in st.position_world_m)
                    post_min_z = pz if post_min_z is None else min(post_min_z, pz)
                    post_max_drift_xy = max(
                        post_max_drift_xy,
                        math.hypot(px - impact_pos[0], py - impact_pos[1]),
                    )
                if terminated or truncated:
                    break
            metrics = info["metrics"]
            completed += int(bool(metrics.get("completed")))
            contact_count += int(bool(metrics.get("dart_contact")))
            deflected_count += int(bool(metrics.get("dart_deflected")))
            plate_hit_count += int(bool(metrics.get("plate_hit")))
            recovery_ok_count += int(bool(metrics.get("recovery_ok")))
            miss = metrics.get("min_plate_distance_m")
            if miss is not None:
                miss_dists.append(float(miss))
            drop_z_m = (
                max(0.0, impact_pos[2] - post_min_z)
                if impact_pos is not None and post_min_z is not None
                else 0.0
            )
            print(
                f"ep={ep} seed={ep_seed} team={info['team']} phase={info['phase']} "
                f"term={info['termination_reason']} t={info['time_s']:.2f}s "
                f"contact={metrics.get('dart_contact')} deflected={metrics.get('dart_deflected')} "
                f"plate_hit={metrics.get('plate_hit')} min_plate_dist={miss} "
                f"max_tilt={post_max_tilt_deg:.1f}deg max_w={post_max_w_rp:.1f}rad/s "
                f"drop_z={drop_z_m:.2f}m drift_xy={post_max_drift_xy:.2f}m "
                f"recovery_ok={metrics.get('recovery_ok')} reward={total_reward:.2f}",
                flush=True,
            )
    finally:
        env.close()

    n = max(args.episodes, 1)
    mean_miss = f"{sum(miss_dists)/len(miss_dists):.3f}m" if miss_dists else "None"
    print(
        f"SUMMARY episodes={args.episodes} team={scene_team} completed_rate={completed/n:.3f} "
        f"contact_rate={contact_count/n:.3f} deflected_rate={deflected_count/n:.3f} "
        f"plate_hit_rate={plate_hit_count/n:.3f} recovery_ok_rate={recovery_ok_count/n:.3f} "
        f"mean_min_plate_dist={mean_miss}",
        flush=True,
    )
    if args.require_pass and (
        completed != args.episodes
        or deflected_count != args.episodes
        or plate_hit_count > 0
    ):
        raise RuntimeError(
            f"C loop expected {args.episodes}/{args.episodes} TASK_COMPLETE without plate hits "
            f"(completed={completed}, deflected={deflected_count}, plate_hit={plate_hit_count})."
        )
    print(
        "MISSION_C_LOOP_PASS"
        if completed == args.episodes and plate_hit_count == 0
        else "MISSION_C_LOOP_DONE",
        flush=True,
    )


def main() -> None:
    from isaaclab.app import add_launcher_args, launch_simulation

    from airplan_sim.core.errors import AirplanError
    from airplan_sim.envs.isaac_factory import build_simulation_cfg

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--team", choices=("auto", "blue", "red"), default="blue")
    parser.add_argument("--dart-speed", type=float, default=None)
    parser.add_argument("--dart-angle", type=float, default=None)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--obs-schema", default="auto")
    parser.add_argument("--ekf-noise", action="store_true")
    parser.add_argument("--ideal-dart", action="store_true")
    parser.add_argument("--ekf-pos-noise", type=float, default=0.04)
    parser.add_argument("--ekf-dropout", type=float, default=0.08)
    parser.add_argument("--vio-drift-x", type=float, default=0.0)
    parser.add_argument("--vio-drift-y", type=float, default=0.0)
    parser.add_argument("--max-speed", type=float, default=6.0)
    parser.add_argument("--max-accel", type=float, default=5.0)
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
            print(f"MISSION_C_LOOP_FAIL: {error}", file=sys.stderr, flush=True)
            raise SystemExit(1) from error


if __name__ == "__main__":
    sys.path.insert(0, str(SIM_ROOT))
    main()
