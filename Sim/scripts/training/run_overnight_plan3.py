"""Resilient chunked guardian orchestrator for Plan 3 overnight Sim2Real PPO training.

Implements all 6 safeguards:
1. Reuses mature 64-env GPU VectorizedTaskAVecEnv / VectorizedTaskBVecEnv with optional DR.
2. Runs 8 isolated short chunks (1.5M-2.0M steps each) restarting Isaac Sim between chunks to
   release VRAM and persisting state + models atomically to durable storage.
3. Enforces numerical watchdogs + automatic 0.5x LR retry (up to --max-retries) from latest
   healthy finite checkpoint; skips persistently failing chunks without aborting the night.
4. Supports --preflight mode to validate all 3 stages, cross-chunk resume, and eval in ~3 min.
5. Detached-session friendly + soft wall-clock deadline reserving time for final evaluation.
6. Strictly protects read-only baselines (ppo_a_vec_v10, ppo_b_vec_v4) and generates side-by-side
   overnight_summary.json / overnight_summary.md comparison reports.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

SIM_ROOT = Path(__file__).resolve().parents[2]
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

from airplan_sim.training.overnight import (  # noqa: E402
    assert_not_protected_path,
    build_chunk_train_command,
    build_plan3_chunks,
    find_latest_healthy_checkpoint,
    load_pipeline_state,
    load_yaml_config,
    publish_stage_model_atomic,
    resolve_chunk_init_model,
    save_json_atomic,
    verify_ppo_checkpoint_finite,
)


def _ts() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(msg: str) -> None:
    print(f"[{_ts()}] {msg}", flush=True)


def _terminate_pg(proc: subprocess.Popen[Any]) -> None:
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _run_subprocess_streaming(
    cmd: list[str],
    *,
    cwd: Path,
    log_path: Path,
    timeout_s: float,
) -> tuple[int, float, bool]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{cwd}:{prev_pp}" if prev_pp else str(cwd)
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    env.setdefault("ACCEPT_EULA", "Y")
    env.setdefault("PRIVACY_CONSENT", "Y")
    t0 = time.monotonic()
    timed_out = False
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# CMD: {' '.join(cmd)}\n# STARTED: {_ts()}\n\n")
        handle.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = int(proc.wait(timeout=timeout_s))
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_pg(proc)
            rc = 124
            handle.write(f"\n# ORCHESTRATOR_TIMEOUT after {timeout_s:.1f}s at {_ts()}\n")
            handle.flush()
    return rc, round(time.monotonic() - t0, 2), timed_out


def _read_heartbeat(chunk_dir: Path) -> dict[str, Any] | None:
    hb = chunk_dir / "heartbeat.json"
    if not hb.is_file():
        return None
    try:
        return json.loads(hb.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--models-root", type=Path, default=None)
    parser.add_argument("--baseline-a", type=Path, default=SIM_ROOT / "runs/ppo_a_vec_v10/final_model.zip")
    parser.add_argument("--baseline-b", type=Path, default=SIM_ROOT / "runs/ppo_b_vec_v4/final_model.zip")
    parser.add_argument("--preflight", action="store_true", help="Run 3-min end-to-end validation.")
    parser.add_argument("--preflight-steps", type=int, default=4096)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--max-wall-hours", type=float, default=7.8)
    parser.add_argument("--eval-reserve-minutes", type=float, default=40.0)
    parser.add_argument("--max-chunk-minutes", type=float, default=95.0)
    parser.add_argument("--c-stress-episodes", type=int, default=6)
    parser.add_argument("--sim-device", default="cuda:0")
    parser.add_argument("--ppo-device", default="cuda:0")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_root = (
        args.run_root
        if args.run_root is not None
        else SIM_ROOT / ("runs/overnight_plan3_preflight" if args.preflight else "runs/overnight_plan3")
    ).resolve()
    models_root = (
        args.models_root
        if args.models_root is not None
        else ((run_root / "published_models") if args.preflight else (SIM_ROOT / "runs"))
    ).resolve()

    baseline_a = args.baseline_a.resolve()
    baseline_b = args.baseline_b.resolve()
    protected_dirs = (baseline_a.parent.resolve(), baseline_b.parent.resolve())

    if not args.dry_run:
        if not baseline_a.is_file():
            raise FileNotFoundError(f"Baseline A model missing: {baseline_a}")
        if not baseline_b.is_file():
            raise FileNotFoundError(f"Baseline B model missing: {baseline_b}")

    chunks = build_plan3_chunks(preflight=args.preflight)
    state_path = run_root / "pipeline_state.json"
    if not args.dry_run:
        run_root.mkdir(parents=True, exist_ok=True)
    state = load_pipeline_state(state_path)
    state["mode"] = "preflight" if args.preflight else "overnight_full"
    state["pid"] = os.getpid()
    state["run_root"] = str(run_root)
    state["models_root"] = str(models_root)
    state["baseline_a"] = str(baseline_a)
    state["baseline_b"] = str(baseline_b)
    state["status"] = "running"

    if not args.dry_run:
        save_json_atomic(state_path, state)

    t0_all = time.monotonic()
    deadline_mono = t0_all + float(args.max_wall_hours) * 3600.0
    eval_reserve_s = 0.0 if (args.preflight or args.skip_eval) else float(args.eval_reserve_minutes) * 60.0
    train_cutoff_mono = deadline_mono - eval_reserve_s
    min_chunk_budget_s = 30.0 if args.preflight else 300.0

    _log(
        f"PLAN3_START mode={state['mode']} chunks={len(chunks)} run_root={run_root} "
        f"models_root={models_root} max_wall_h={args.max_wall_hours} eval_reserve_m={args.eval_reserve_minutes}"
    )

    deadline_cutover = False
    for idx, spec in enumerate(chunks, start=1):
        chunk_dir = run_root / "chunks" / spec.chunk_id
        assert_not_protected_path(chunk_dir, protected_dirs)
        pub_dir = models_root / spec.target_model_name
        assert_not_protected_path(pub_dir, protected_dirs)

        prev_rec = state["chunks"].get(spec.chunk_id) or {}
        prev_final = Path(prev_rec["final_model"]) if prev_rec.get("final_model") else (chunk_dir / "final_model.zip")
        if prev_rec.get("status") == "completed" and prev_final.is_file():
            _log(f"[{idx}/{len(chunks)}] SKIP already completed chunk={spec.chunk_id} ({prev_final})")
            continue

        rem_train_s = train_cutoff_mono - time.monotonic()
        if not args.dry_run and rem_train_s < min_chunk_budget_s:
            _log(
                f"[{idx}/{len(chunks)}] DEADLINE_CUTOVER remaining_train_s={rem_train_s:.1f}s "
                f"< {min_chunk_budget_s:.0f}s; jumping to final comparison evaluation."
            )
            deadline_cutover = True
            state["deadline_cutover_at_chunk"] = spec.chunk_id
            save_json_atomic(state_path, state)
            break

        cfg_data = load_yaml_config(SIM_ROOT / spec.training_config_rel)
        base_lr = float(cfg_data.get("learning_rate", 1e-4))
        base_seed = int(cfg_data.get("seed", 0))
        base_init = resolve_chunk_init_model(
            spec,
            state=state,
            baseline_a=baseline_a,
            baseline_b=baseline_b,
        )

        chunk_succeeded = False
        attempts_log: list[dict[str, Any]] = []
        max_attempts = 1 if args.preflight else (int(args.max_retries) + 1)

        for attempt in range(max_attempts):
            rem_now = train_cutoff_mono - time.monotonic()
            if not args.dry_run and rem_now < min_chunk_budget_s:
                deadline_cutover = True
                break

            init_for_attempt = base_init
            preserve_std = False
            if attempt > 0:
                healthy_ckpt = find_latest_healthy_checkpoint(chunk_dir)
                if healthy_ckpt is not None:
                    init_for_attempt = healthy_ckpt
                    preserve_std = True
                    _log(
                        f"[{idx}/{len(chunks)}] chunk={spec.chunk_id} retry={attempt} "
                        f"resuming from healthy checkpoint {healthy_ckpt}"
                    )
                else:
                    _log(
                        f"[{idx}/{len(chunks)}] chunk={spec.chunk_id} retry={attempt} "
                        f"no mid-chunk checkpoint found; retrying from {base_init} with {0.5**attempt:.2f}x LR"
                    )

            soft_wall_s = min(rem_now, float(args.max_chunk_minutes) * 60.0) if not args.preflight else 300.0
            cmd = build_chunk_train_command(
                python_bin=str(args.python_bin),
                sim_root=SIM_ROOT,
                spec=spec,
                chunk_dir=chunk_dir,
                init_model=init_for_attempt,
                base_lr=base_lr,
                base_seed=base_seed,
                attempt=attempt,
                total_timesteps_override=int(args.preflight_steps) if args.preflight else None,
                checkpoint_freq_override=max(int(args.preflight_steps) // 2, 1024) if args.preflight else None,
                max_wall_seconds=soft_wall_s,
                sim_device=args.sim_device,
                ppo_device=args.ppo_device,
                preserve_action_std=preserve_std,
            )
            log_path = run_root / "logs" / f"{spec.chunk_id}_attempt{attempt}.log"
            _log(
                f"[{idx}/{len(chunks)}] START chunk={spec.chunk_id} ({spec.target_model_name}) "
                f"attempt={attempt + 1}/{max_attempts} init={init_for_attempt.name} "
                f"lr={base_lr * (0.5 ** attempt):.6g} soft_wall={soft_wall_s:.0f}s"
            )
            if args.dry_run:
                print("  DRY_RUN:", " ".join(cmd), flush=True)
                chunk_succeeded = True
                break

            state["chunks"][spec.chunk_id] = {
                "status": "running",
                "target_model": spec.target_model_name,
                "attempt": attempt,
                "init_model": str(init_for_attempt),
                "log_path": str(log_path),
                "started_epoch_s": round(time.time(), 2),
                "attempts": attempts_log,
            }
            save_json_atomic(state_path, state)

            rc, wall_s, timed_out = _run_subprocess_streaming(
                cmd,
                cwd=SIM_ROOT,
                log_path=log_path,
                timeout_s=soft_wall_s + 240.0,
            )
            hb = _read_heartbeat(chunk_dir)
            final_zip = chunk_dir / "final_model.zip"
            finite_ok, finite_detail = verify_ppo_checkpoint_finite(final_zip) if rc == 0 else (False, f"rc={rc}")
            attempts_log.append(
                {
                    "attempt": attempt,
                    "rc": rc,
                    "timed_out": timed_out,
                    "wall_s": wall_s,
                    "finite_ok": finite_ok,
                    "detail": finite_detail,
                    "heartbeat": hb,
                    "log_path": str(log_path),
                }
            )

            if rc == 0 and finite_ok:
                published = publish_stage_model_atomic(
                    final_zip,
                    pub_dir,
                    source_chunk=spec.chunk_id,
                    protected_dirs=protected_dirs,
                )
                state["chunks"][spec.chunk_id] = {
                    "status": "completed",
                    "target_model": spec.target_model_name,
                    "final_model": str(final_zip),
                    "published_model": str(published),
                    "wall_s": wall_s,
                    "heartbeat": hb,
                    "attempts": attempts_log,
                    "completed_epoch_s": round(time.time(), 2),
                }
                state["published_models"][spec.target_model_name] = str(published)
                save_json_atomic(state_path, state)
                fps_val = hb.get("fps") if hb else None
                rew_val = hb.get("ep_rew_mean") if hb else None
                _log(
                    f"[{idx}/{len(chunks)}] DONE chunk={spec.chunk_id} wall={wall_s:.1f}s "
                    f"fps={fps_val} ep_rew_mean={rew_val} published={published}"
                )
                chunk_succeeded = True
                if hb and hb.get("status") in ("deadline_saved", "sigterm_saved"):
                    deadline_cutover = True
                break

            _log(
                f"[{idx}/{len(chunks)}] FAIL chunk={spec.chunk_id} attempt={attempt + 1}/{max_attempts} "
                f"rc={rc} timed_out={timed_out} finite_ok={finite_ok} detail={finite_detail} log={log_path}"
            )
            time.sleep(3.0)

        if not chunk_succeeded and not args.dry_run:
            # Check if a healthy mid-chunk checkpoint exists; publish it if better than nothing for this stage.
            fallback_ckpt = find_latest_healthy_checkpoint(chunk_dir)
            if fallback_ckpt is not None:
                published = publish_stage_model_atomic(
                    fallback_ckpt,
                    pub_dir,
                    source_chunk=f"{spec.chunk_id}_partial_ckpt",
                    protected_dirs=protected_dirs,
                )
                state["published_models"][spec.target_model_name] = str(published)
                _log(f"[{idx}/{len(chunks)}] SAVED partial healthy checkpoint for {spec.chunk_id}: {published}")
            state["chunks"][spec.chunk_id] = {
                "status": "failed_skipped",
                "target_model": spec.target_model_name,
                "attempts": attempts_log,
                "fallback_checkpoint": str(fallback_ckpt) if fallback_ckpt else None,
                "failed_epoch_s": round(time.time(), 2),
            }
            save_json_atomic(state_path, state)
            if args.preflight:
                _log("PREFLIGHT_FAIL: chunk failed during preflight validation.")
                state["status"] = "preflight_failed"
                save_json_atomic(state_path, state)
                raise SystemExit(1)

        if deadline_cutover:
            _log("Soft wall-clock deadline reached; transitioning to final comparison evaluation.")
            break

    # Stage 4: Automated comparison evaluation
    eval_rc = 0
    if not args.skip_eval:
        model_a_new = Path(
            state["published_models"].get("ppo_a_vec_v11", str(models_root / "ppo_a_vec_v11/final_model.zip"))
        )
        model_b_new = Path(
            state["published_models"].get("ppo_b_vec_v5", str(models_root / "ppo_b_vec_v5/final_model.zip"))
        )
        model_c_new = Path(
            state["published_models"].get("ppo_c_vec_v1", str(models_root / "ppo_c_vec_v1/final_model.zip"))
        )
        eval_cmd = [
            str(args.python_bin),
            str(SIM_ROOT / "scripts/checks/eval_overnight_plan3.py"),
            "--python-bin",
            str(args.python_bin),
            "--output-dir",
            str(run_root / "eval"),
            "--baseline-a",
            str(baseline_a),
            "--baseline-b",
            str(baseline_b),
            "--model-a-new",
            str(model_a_new),
            "--model-b-new",
            str(model_b_new),
            "--model-c-new",
            str(model_c_new),
            "--c-stress-episodes",
            str(args.c_stress_episodes),
        ]
        if args.preflight:
            eval_cmd.append("--quick")
        _log(f"START Stage 4 comparison evaluation -> {run_root / 'eval'}")
        if args.dry_run:
            print("  DRY_RUN EVAL:", " ".join(eval_cmd), flush=True)
        else:
            eval_log = run_root / "logs" / "stage4_eval.log"
            eval_rc, eval_wall_s, eval_to = _run_subprocess_streaming(
                eval_cmd,
                cwd=SIM_ROOT,
                log_path=eval_log,
                timeout_s=900.0 if args.preflight else 3600.0,
            )
            state["eval"] = {
                "rc": eval_rc,
                "timed_out": eval_to,
                "wall_s": eval_wall_s,
                "log_path": str(eval_log),
                "summary_json": str(run_root / "eval/overnight_summary.json"),
                "summary_md": str(run_root / "eval/overnight_summary.md"),
            }
            _log(f"DONE Stage 4 eval rc={eval_rc} wall={eval_wall_s:.1f}s md={run_root / 'eval/overnight_summary.md'}")

    total_wall = round(time.monotonic() - t0_all, 2)
    if not args.dry_run:
        state["total_wall_s"] = total_wall
        state["finished_epoch_s"] = round(time.time(), 2)
        state["status"] = "completed_with_eval_errors" if eval_rc != 0 else (
            "completed_deadline_cutover" if deadline_cutover else "completed"
        )
        save_json_atomic(state_path, state)
    _log(f"PLAN3_FINISHED status={state['status']} total_wall={total_wall:.1f}s")
    if args.preflight and eval_rc != 0:
        raise SystemExit(eval_rc)


if __name__ == "__main__":
    main()
