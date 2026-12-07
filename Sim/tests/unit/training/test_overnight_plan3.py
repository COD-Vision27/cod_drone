"""Pure-CPU unit tests for Plan 3 Sim2Real DR, PPO watchdog, and chunked overnight orchestrator."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from airplan_sim.config.loader import load_mission_config
from airplan_sim.contracts.observation import (
    OBSERVATION_SCHEMA_V1_VEL5,
    OBSERVATION_SCHEMA_V2_VEL5,
)
from airplan_sim.core.frames import quat_xyzw_to_matrix
from airplan_sim.envs.gym_env import AirplanGymEnv
from airplan_sim.envs.mission_env import MissionEnv
from airplan_sim.envs.vec_strike_env import (
    PHASE_RETURN,
    pack_observation_v2_task_b_batch,
)
from airplan_sim.training.domain_randomization import Sim2RealDRConfig
from airplan_sim.training.overnight import (
    build_chunk_train_command,
    build_plan3_chunks,
    find_latest_healthy_checkpoint,
    load_yaml_config,
    parse_eval_summary_line,
    publish_stage_model_atomic,
    render_overnight_summary_markdown,
    resolve_chunk_init_model,
)
from airplan_sim.training.transfer import save_obs_schema_metadata
from airplan_sim.training.watchdog import (
    NonFiniteTrainingError,
    build_training_watchdog_callback,
    check_policy_parameters_finite,
)

SIM_ROOT = Path(__file__).resolve().parents[3]
MISSIONS = SIM_ROOT / "config" / "missions"


def test_sim2real_dr_config_defaults_and_bounds() -> None:
    default_cfg = Sim2RealDRConfig.from_dict(None)
    assert default_cfg.enabled is False
    assert default_cfg.vio_pos_drift_xy_m == 0.0
    assert default_cfg.depth_dropout_prob == 0.0
    assert default_cfg.pnp_noise_enabled is False

    disabled = Sim2RealDRConfig.from_dict({"enabled": False, "vio_pos_drift_xy_m": 0.3})
    assert disabled.enabled is False
    assert disabled.vio_pos_drift_xy_m == 0.0

    with pytest.raises(ValueError):
        Sim2RealDRConfig.from_dict({"enabled": True, "vio_pos_drift_xy_m": -0.1})
    with pytest.raises(ValueError):
        Sim2RealDRConfig.from_dict({"enabled": True, "depth_dropout_prob": 0.99})
    with pytest.raises(ValueError):
        Sim2RealDRConfig.from_dict({"enabled": True, "thrust_scale_jitter": 0.50})
    with pytest.raises(ValueError):
        Sim2RealDRConfig.from_dict({"enabled": True, "wind_accel_xy_mps2": 2.0})


def test_plan3_chunk_schedule_and_all_yaml_configs() -> None:
    chunks = build_plan3_chunks(preflight=False)
    assert len(chunks) == 8
    assert sum(c.default_steps for c in chunks) == 14_000_000

    preflight_chunks = build_plan3_chunks(preflight=True)
    assert [c.chunk_id for c in preflight_chunks] == ["a_v11_c1", "b_v5_c1", "b_v5_c2", "c_v1_c1"]

    total_yaml_steps = 0
    for spec in chunks:
        cfg_path = SIM_ROOT / spec.training_config_rel
        assert cfg_path.is_file(), f"Missing Plan 3 config: {cfg_path}"
        cfg = load_yaml_config(cfg_path)
        assert int(cfg["total_timesteps"]) == spec.default_steps
        total_yaml_steps += int(cfg["total_timesteps"])
        assert float(cfg["target_kl"]) <= 0.03
        assert float(cfg["max_grad_norm"]) == pytest.approx(0.5)
        assert float(cfg["min_action_std"]) == pytest.approx(0.05)
        assert float(cfg["max_action_std"]) == pytest.approx(0.45)
        assert int(cfg["checkpoint_freq"]) == 250_000
        expected_schema = OBSERVATION_SCHEMA_V1_VEL5 if spec.stage_group == "A" else OBSERVATION_SCHEMA_V2_VEL5
        assert cfg["obs_schema"] == expected_schema
        dr = Sim2RealDRConfig.from_dict(cfg.get("domain_randomization"))
        assert dr.enabled is True
        assert dr.vio_pos_drift_xy_m > 0.0
        assert dr.depth_dropout_prob > 0.0
        assert dr.thrust_scale_jitter > 0.0
        assert dr.wind_accel_xy_mps2 > 0.0
        if spec.stage_group in ("B", "C"):
            # Fixed PBVS strike servo raw PnP dropout stays disabled during PPO training so
            # uncontrollable strike freezes do not poison PPO navigation/recovery/return rollouts.
            assert dr.pnp_noise_enabled is False
            assert dr.pnp_dropout_prob == 0.0
    assert total_yaml_steps == 14_000_000


def test_watchdog_clamps_std_writes_heartbeat_and_trips_on_nan(tmp_path: Path) -> None:
    env = DummyVecEnv(
        [lambda: AirplanGymEnv(MissionEnv(load_mission_config(MISSIONS / "a_nav.yaml", SIM_ROOT), mission_loop=True))]
    )
    try:
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=16,
            batch_size=8,
            n_epochs=1,
            policy_kwargs={"net_arch": [32, 32]},
            device="cpu",
            seed=0,
            verbose=0,
        )
        with torch.no_grad():
            model.policy.log_std.fill_(math.log(0.95))

        out_dir = tmp_path / "run_ok"
        cb = build_training_watchdog_callback(
            output_dir=out_dir,
            min_action_std=0.05,
            max_action_std=0.45,
            stage_name="obstacle_course",
        )
        model.learn(total_timesteps=32, callback=cb)
        mean_std = float(torch.exp(model.policy.log_std.detach()).mean().item())
        assert 0.05 - 1e-5 <= mean_std <= 0.45 + 1e-5
        hb = json.loads((out_dir / "heartbeat.json").read_text(encoding="utf-8"))
        assert hb["status"] == "completed"
        assert hb["stage"] == "obstacle_course"
        assert hb["num_timesteps"] >= 32
        assert hb["rollouts"] >= 1

        # Graceful soft wall-clock stop
        out_dl = tmp_path / "run_deadline"
        cb_dl = build_training_watchdog_callback(
            output_dir=out_dl,
            min_action_std=0.05,
            max_action_std=0.45,
            max_wall_seconds=0.0,
            stage_name="deadline_test",
        )
        model.learn(total_timesteps=64, callback=cb_dl, reset_num_timesteps=False)
        assert cb_dl.stopped_by_deadline is True
        hb_dl = json.loads((out_dl / "heartbeat.json").read_text(encoding="utf-8"))
        assert hb_dl["status"] == "deadline_saved"

        # NaN guard must immediately raise NonFiniteTrainingError
        with torch.no_grad():
            next(model.policy.parameters()).view(-1)[0] = float("nan")
        ok, _ = check_policy_parameters_finite(model.policy)
        assert ok is False
        out_nan = tmp_path / "run_nan"
        cb_nan = build_training_watchdog_callback(output_dir=out_nan, stage_name="nan_test")
        with pytest.raises(NonFiniteTrainingError):
            model.learn(total_timesteps=16, callback=cb_nan, reset_num_timesteps=False)
        hb_nan = json.loads((out_nan / "heartbeat.json").read_text(encoding="utf-8"))
        assert hb_nan["status"] == "non_finite_error"
    finally:
        env.close()


def test_orchestrator_checkpoint_selection_retry_lr_and_readonly_protection(tmp_path: Path) -> None:
    chunk_dir = tmp_path / "chunks" / "b_v5_c1"
    ckpt_dir = chunk_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    c250 = ckpt_dir / "ppo_b_250000_steps.zip"
    c500 = ckpt_dir / "ppo_b_500000_steps.zip"
    c750_bad = ckpt_dir / "ppo_b_750000_steps.zip"
    c250.write_bytes(b"ok250")
    c500.write_bytes(b"ok500")
    c750_bad.write_bytes(b"corrupt")

    picked = find_latest_healthy_checkpoint(
        chunk_dir,
        validator=lambda p: (False, "nan") if p.name == c750_bad.name else (True, None),
    )
    assert picked == c500

    # Read-only baseline protection + atomic stage publish
    baseline_a_dir = tmp_path / "runs" / "ppo_a_vec_v10"
    baseline_b_dir = tmp_path / "runs" / "ppo_b_vec_v4"
    baseline_a_dir.mkdir(parents=True)
    baseline_b_dir.mkdir(parents=True)
    base_a = baseline_a_dir / "final_model.zip"
    base_b = baseline_b_dir / "final_model.zip"
    base_a.write_bytes(b"base_a")
    base_b.write_bytes(b"base_b")

    src_model = chunk_dir / "final_model.zip"
    src_model.write_bytes(b"trained_b_v5")
    save_obs_schema_metadata(chunk_dir, OBSERVATION_SCHEMA_V2_VEL5)

    with pytest.raises(RuntimeError):
        publish_stage_model_atomic(
            src_model,
            baseline_b_dir,
            source_chunk="b_v5_c1",
            protected_dirs=(baseline_a_dir, baseline_b_dir),
        )

    pub_dir = tmp_path / "runs" / "ppo_b_vec_v5"
    published = publish_stage_model_atomic(
        src_model,
        pub_dir,
        source_chunk="b_v5_c1",
        protected_dirs=(baseline_a_dir, baseline_b_dir),
    )
    assert published.is_file()
    assert (pub_dir / "obs_schema.json").is_file()
    assert base_b.read_bytes() == b"base_b"

    # Fallback resolution when previous chunk failed/skipped
    chunks = build_plan3_chunks(preflight=False)
    b_c2 = next(c for c in chunks if c.chunk_id == "b_v5_c2")
    c_c1 = next(c for c in chunks if c.chunk_id == "c_v1_c1")
    state = {
        "chunks": {"b_v5_c1": {"status": "failed_skipped"}},
        "published_models": {"ppo_b_vec_v5": str(published)},
    }
    assert resolve_chunk_init_model(b_c2, state=state, baseline_a=base_a, baseline_b=base_b) == published
    assert resolve_chunk_init_model(c_c1, state=state, baseline_a=base_a, baseline_b=base_b) == published

    # Retry command halves LR, bumps seed, and preserves action std
    cmd = build_chunk_train_command(
        python_bin="python",
        sim_root=SIM_ROOT,
        spec=b_c2,
        chunk_dir=chunk_dir,
        init_model=c500,
        base_lr=8e-5,
        base_seed=512,
        attempt=2,
        max_wall_seconds=1800.0,
        preserve_action_std=True,
    )
    assert "--learning-rate" in cmd
    assert float(cmd[cmd.index("--learning-rate") + 1]) == pytest.approx(2e-5)
    assert int(cmd[cmd.index("--seed") + 1]) == 712
    assert "--preserve-action-std" in cmd
    assert "--max-wall-seconds" in cmd


def test_pack_observation_v2_task_c_return_zeros_plate_fields() -> None:
    yaw = 0.3
    quat = (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))
    rot = quat_xyzw_to_matrix(quat)
    obs = pack_observation_v2_task_b_batch(
        pos_local_m=torch.tensor([[4.0, -2.0, 3.65]], dtype=torch.float32),
        vel_world_mps=torch.tensor([[-1.5, 0.8, 0.0]], dtype=torch.float32),
        quat_xyzw=torch.tensor([quat], dtype=torch.float32),
        ang_vel_world_rad_s=torch.zeros((1, 3), dtype=torch.float32),
        body_to_world=torch.from_numpy(np.asarray([rot], dtype=np.float32)),
        yaw_rad=torch.tensor([yaw], dtype=torch.float32),
        safe_waypoint_local_m=torch.tensor([[1.03, 1.14, 3.65]], dtype=torch.float32),
        executed_actions=torch.zeros((1, 3), dtype=torch.float32),
        prev_executed_actions=torch.zeros((1, 3), dtype=torch.float32),
        pose_valid=torch.tensor([True]),
        depth_valid=torch.tensor([True]),
        depth_age_s=torch.tensor([0.0]),
        sector_dist_m=torch.zeros((1, 24), dtype=torch.float32),
        sector_valid=torch.zeros((1, 24), dtype=torch.bool),
        plate_center_local_m=torch.tensor([[-11.44, 0.0, 1.075]], dtype=torch.float32),
        plate_normal_world=torch.tensor([[0.4618, 0.0, 0.8870]], dtype=torch.float32),
        phase=torch.tensor([PHASE_RETURN], dtype=torch.long),
        ego_velocity_scale=5.0,
        plate_valid_mask=torch.tensor([False]),
    )
    assert np.allclose(obs[0, 100:111], 0.0)
    assert np.allclose(obs[0, 121:125], [0.0, 0.0, 0.0, 1.0])


def test_eval_summary_parser_and_markdown_renderer() -> None:
    sample_stdout = (
        "ep=0 ...\n"
        "SUMMARY episodes=6 team=red completed_rate=1.000 contact_rate=1.000 "
        "deflected_rate=1.000 plate_hit_rate=0.000 recovery_ok_rate=1.000 mean_min_plate_dist=0.912m\n"
        "MISSION_C_LOOP_PASS\n"
    )
    parsed = parse_eval_summary_line(sample_stdout)
    assert parsed["episodes"] == 6
    assert parsed["completed_rate"] == pytest.approx(1.0)
    assert parsed["mean_min_plate_dist"] == pytest.approx(0.912)
    assert parsed["loop_verdict"] == "MISSION_C_LOOP_PASS"

    md = render_overnight_summary_markdown(
        {
            "generated_at": "2026-12-06 02:00:00",
            "mode": "full_overnight",
            "eval_wall_s": 120.5,
            "models": {"ppo_c_vec_v1": {"role": "Task C", "path": "/tmp/m.zip"}},
            "physx_task_c_stress": [
                {
                    "model_key": "ppo_c_vec_v1",
                    "team": "red",
                    "vio_label": "pos(+0.25,-0.20)",
                    "status": "PASS",
                    "metrics": parsed,
                }
            ],
            "recommendation": {"Task C": "OK"},
        }
    )
    assert "Plan 3 通宵 Sim2Real" in md
    assert "0.912 m" in md
    assert "MISSION_C_LOOP_PASS" not in md  # table shows PASS status cleanly
    assert "| `PASS` |" in md
