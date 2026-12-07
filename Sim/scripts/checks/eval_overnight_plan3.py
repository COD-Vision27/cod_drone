"""Stage 4 automated comparison evaluator for Plan 3 overnight Sim2Real training.

Compares read-only baselines (ppo_a_vec_v10, ppo_b_vec_v4) against newly trained models
(ppo_a_vec_v11, ppo_b_vec_v5, ppo_c_vec_v1) across GPU 64-env DR suites, official single-env
Isaac PhysX Task B/C bidirectional VIO stress suites, Task C speed sweeps, and Replay smokes.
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
    parse_eval_summary_line,
    render_overnight_summary_markdown,
    save_json_atomic,
)


def _run_isolated(
    cmd: list[str],
    *,
    cwd: Path,
    log_path: Path,
    timeout_s: float,
) -> tuple[int, str, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{cwd}:{prev_pp}" if prev_pp else str(cwd)
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    env.setdefault("ACCEPT_EULA", "Y")
    env.setdefault("PRIVACY_CONSENT", "Y")
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        rc = int(proc.returncode or 0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            out, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, _ = proc.communicate()
        rc = 124
        out = (out or "") + f"\n[EVAL_TIMEOUT after {timeout_s:.0f}s]\n"
    elapsed = round(time.monotonic() - t0, 2)
    log_path.write_text(out or "", encoding="utf-8")
    return rc, out or "", elapsed


def _build_recommendations(summary: dict[str, Any]) -> dict[str, str]:
    rec: dict[str, str] = {}

    gpu_a = summary.get("gpu_task_a") or {}
    v10_dr = (gpu_a.get("v10_strong") or {}).get("overall") or {}
    v11_dr = (gpu_a.get("v11_strong") or {}).get("overall") or {}
    v10_nom = (gpu_a.get("v10_none") or {}).get("overall") or {}
    v11_nom = (gpu_a.get("v11_none") or {}).get("overall") or {}
    if v10_dr and v11_dr:
        a_better = (
            float(v11_dr.get("arrived_rate", 0.0)) >= float(v10_dr.get("arrived_rate", 0.0))
            and float(v11_nom.get("arrived_rate", 0.0)) >= float(v10_nom.get("arrived_rate", 0.0)) - 0.01
        )
        rec["Task A (v11 vs v10)"] = (
            f"{'建议升级为 v11' if a_better else '暂保留 v10，建议人工复核'} "
            f"(强 DR 到达率 {100*v10_dr.get('arrived_rate',0):.1f}% -> {100*v11_dr.get('arrived_rate',0):.1f}%, "
            f"无噪声 {100*v10_nom.get('arrived_rate',0):.1f}% -> {100*v11_nom.get('arrived_rate',0):.1f}%)"
        )

    gpu_b = summary.get("gpu_task_b") or {}
    v4_dr = ((gpu_b.get("v4_strong") or {}).get("suites") or {}).get("full_mission") or {}
    v5_dr = ((gpu_b.get("v5_strong") or {}).get("suites") or {}).get("full_mission") or {}
    physx_b = summary.get("physx_task_b") or []
    v5_b_rows = [r for r in physx_b if r.get("model_key") == "ppo_b_vec_v5"]
    v5_b_pass = bool(v5_b_rows) and all(r.get("status") == "PASS" for r in v5_b_rows)
    if v4_dr and v5_dr:
        b_better = v5_b_pass and float(v5_dr.get("completed_rate", 0.0)) >= float(v4_dr.get("completed_rate", 0.0))
        rec["Task B (v5 vs v4)"] = (
            f"{'建议升级为 v5' if b_better else '暂保留 v4，建议人工复核'} "
            f"(强 DR full_mission {100*v4_dr.get('completed_rate',0):.1f}% -> {100*v5_dr.get('completed_rate',0):.1f}%, "
            f"PhysX 闭环={'ALL PASS' if v5_b_pass else 'CHECK'})"
        )

    physx_c = summary.get("physx_task_c_stress") or []
    def _mean_c_comp(mkey: str) -> float | None:
        vals = [
            float((r.get("metrics") or {}).get("completed_rate", 0.0))
            for r in physx_c
            if r.get("model_key") == mkey
        ]
        return sum(vals) / len(vals) if vals else None

    c_v4 = _mean_c_comp("ppo_b_vec_v4")
    c_v5 = _mean_c_comp("ppo_b_vec_v5")
    c_cv1 = _mean_c_comp("ppo_c_vec_v1")
    if c_v4 is not None and (c_cv1 is not None or c_v5 is not None):
        best_key = "ppo_b_vec_v4"
        best_val = c_v4
        for mk, mv in (("ppo_b_vec_v5", c_v5), ("ppo_c_vec_v1", c_cv1)):
            if mv is not None and mv >= best_val:
                best_key, best_val = mk, mv
        rec["Task C (c_v1 / v5 vs v4)"] = (
            f"双向 VIO 压测完成率: v4={100*c_v4:.1f}%, "
            f"v5={f'{100*c_v5:.1f}%' if c_v5 is not None else '—'}, "
            f"c_v1={f'{100*c_cv1:.1f}%' if c_cv1 is not None else '—'} -> 最优候选 `{best_key}`"
        )

    if not rec:
        rec["预检结论"] = "快速预检已跑通评测链路与报表生成（完整对比将在正式通宵训练后产出）。"
    return rec


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-a", type=Path, default=SIM_ROOT / "runs/ppo_a_vec_v10/final_model.zip")
    parser.add_argument("--baseline-b", type=Path, default=SIM_ROOT / "runs/ppo_b_vec_v4/final_model.zip")
    parser.add_argument("--model-a-new", type=Path, default=SIM_ROOT / "runs/ppo_a_vec_v11/final_model.zip")
    parser.add_argument("--model-b-new", type=Path, default=SIM_ROOT / "runs/ppo_b_vec_v5/final_model.zip")
    parser.add_argument("--model-c-new", type=Path, default=SIM_ROOT / "runs/ppo_c_vec_v1/final_model.zip")
    parser.add_argument("--quick", action="store_true", help="Short preflight smoke evaluation (~60-90s).")
    parser.add_argument("--c-stress-episodes", type=int, default=6)
    parser.add_argument("--gpu-n-envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    logs_dir = out_dir / "eval_logs"
    json_dir = out_dir / "eval_json"
    logs_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    py = str(args.python_bin)
    eval_vec = str(SIM_ROOT / "scripts/checks/eval_vec_models.py")
    loop_b = str(SIM_ROOT / "scripts/missions/run_mission_b_loop.py")
    loop_c = str(SIM_ROOT / "scripts/missions/run_mission_c_loop.py")
    replay = str(SIM_ROOT / "scripts/missions/run_mission_replay.py")

    t0_all = time.monotonic()
    models_map = {
        "ppo_a_vec_v10": {"role": "Task A 旧基线（只读）", "path": str(args.baseline_a.resolve())},
        "ppo_a_vec_v11": {"role": "Task A 新模型（Sim2Real DR）", "path": str(args.model_a_new.resolve())},
        "ppo_b_vec_v4": {"role": "Task B/C 旧基线（只读）", "path": str(args.baseline_b.resolve())},
        "ppo_b_vec_v5": {"role": "Task B/C 新底座（Sim2Real DR）", "path": str(args.model_b_new.resolve())},
        "ppo_c_vec_v1": {"role": "Task C 专项新模型（越塔抗漂移返航）", "path": str(args.model_c_new.resolve())},
    }
    summary: dict[str, Any] = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "quick_preflight" if args.quick else "full_overnight",
        "models": models_map,
        "gpu_task_a": {},
        "gpu_task_b": {},
        "physx_task_b": [],
        "physx_task_c_stress": [],
        "physx_task_c_speeds": [],
        "replay_smoke": [],
        "errors": [],
    }

    # 1) GPU 64-env Task A batch comparison
    gpu_a_jobs: list[tuple[str, str, Path, str, int, int]] = []
    if args.quick:
        if args.model_a_new.is_file():
            gpu_a_jobs.append(("v11_strong", "ppo_a_vec_v11", args.model_a_new, "strong", min(16, args.gpu_n_envs), 8))
    else:
        for tag, mk, mp in (("v10", "ppo_a_vec_v10", args.baseline_a), ("v11", "ppo_a_vec_v11", args.model_a_new)):
            if not mp.is_file():
                continue
            for drp in ("none", "strong"):
                gpu_a_jobs.append((f"{tag}_{drp}", mk, mp, drp, args.gpu_n_envs, 32))

    for job_id, mkey, mpath, drp, n_envs, eps in gpu_a_jobs:
        jout = json_dir / f"gpu_a_{job_id}.json"
        cmd = [
            py, eval_vec, "--task", "A", "--model", str(mpath),
            "--n-envs", str(n_envs), "--episodes-per-suite", str(eps),
            "--dr-profile", drp, "--seed", str(args.seed),
            "--device", "cuda:0", "--ppo-device", "cuda:0", "--visualizer", "none",
            "--json-out", str(jout),
        ]
        print(f"[eval] GPU Task A {job_id} ({mkey}, dr={drp}, eps={eps}/arch)", flush=True)
        rc, _, el = _run_isolated(cmd, cwd=SIM_ROOT, log_path=logs_dir / f"gpu_a_{job_id}.log", timeout_s=600)
        if rc == 0 and jout.is_file():
            data = json.loads(jout.read_text(encoding="utf-8"))
            data["model_key"] = mkey
            data["wall_s"] = el
            summary["gpu_task_a"][job_id] = data
        else:
            summary["errors"].append({"job": f"gpu_a_{job_id}", "rc": rc, "wall_s": el})

    # 2) GPU 64-env Task B/C batch comparison
    gpu_b_jobs: list[tuple[str, str, Path, str, int, int]] = []
    if args.quick:
        target_b = args.model_c_new if args.model_c_new.is_file() else args.model_b_new
        target_k = "ppo_c_vec_v1" if args.model_c_new.is_file() else "ppo_b_vec_v5"
        if target_b.is_file():
            gpu_b_jobs.append(("c1_strong", target_k, target_b, "strong", min(16, args.gpu_n_envs), 16))
    else:
        for tag, mk, mp in (
            ("v4", "ppo_b_vec_v4", args.baseline_b),
            ("v5", "ppo_b_vec_v5", args.model_b_new),
            ("c1", "ppo_c_vec_v1", args.model_c_new),
        ):
            if not mp.is_file():
                continue
            for drp in ("none", "strong"):
                gpu_b_jobs.append((f"{tag}_{drp}", mk, mp, drp, args.gpu_n_envs, 64))

    for job_id, mkey, mpath, drp, n_envs, eps in gpu_b_jobs:
        jout = json_dir / f"gpu_b_{job_id}.json"
        cmd = [
            py, eval_vec, "--task", "B", "--model", str(mpath),
            "--n-envs", str(n_envs), "--episodes-per-suite", str(eps),
            "--suites", "full_mission,task_c_return_ep",
            "--dr-profile", drp, "--seed", str(args.seed),
            "--device", "cuda:0", "--ppo-device", "cuda:0", "--visualizer", "none",
            "--json-out", str(jout),
        ]
        print(f"[eval] GPU Task B/C {job_id} ({mkey}, dr={drp}, eps={eps}/suite)", flush=True)
        rc, _, el = _run_isolated(cmd, cwd=SIM_ROOT, log_path=logs_dir / f"gpu_b_{job_id}.log", timeout_s=600)
        if rc == 0 and jout.is_file():
            data = json.loads(jout.read_text(encoding="utf-8"))
            data["model_key"] = mkey
            data["wall_s"] = el
            summary["gpu_task_b"][job_id] = data
        else:
            summary["errors"].append({"job": f"gpu_b_{job_id}", "rc": rc, "wall_s": el})

    # 3) Official single-env Isaac PhysX Task B closed-loop
    b_models = (
        [("ppo_b_vec_v5", args.model_b_new)]
        if args.quick
        else [
            ("ppo_b_vec_v4", args.baseline_b),
            ("ppo_b_vec_v5", args.model_b_new),
            ("ppo_c_vec_v1", args.model_c_new),
        ]
    )
    b_teams = ("blue",) if args.quick else ("blue", "red")
    b_eps = 1 if args.quick else 2
    for mkey, mpath in b_models:
        if not mpath.is_file():
            continue
        for team in b_teams:
            cmd = [
                py, loop_b, "--visualizer", "none", "--device", "cpu",
                "--team", team, "--model", str(mpath),
                "--episodes", str(b_eps), "--seed", "0",
            ]
            print(f"[eval] PhysX Task B {mkey} team={team} eps={b_eps}", flush=True)
            rc, out, el = _run_isolated(
                cmd, cwd=SIM_ROOT, log_path=logs_dir / f"physx_b_{mkey}_{team}.log", timeout_s=300
            )
            metrics = parse_eval_summary_line(out)
            ok = rc == 0 and float(metrics.get("completed_rate", 0.0)) >= 0.999
            summary["physx_task_b"].append(
                {
                    "model_key": mkey,
                    "team": team,
                    "rc": rc,
                    "wall_s": el,
                    "status": "PASS" if ok else "CHECK",
                    "metrics": metrics,
                }
            )

    # 4) Official single-env Isaac PhysX Task C bidirectional VIO drift + 40ms/noise/8% dropout stress
    c_models = (
        [("ppo_c_vec_v1", args.model_c_new)]
        if args.quick
        else [
            ("ppo_b_vec_v4", args.baseline_b),
            ("ppo_b_vec_v5", args.model_b_new),
            ("ppo_c_vec_v1", args.model_c_new),
        ]
    )
    c_teams = ("blue",) if args.quick else ("blue", "red")
    vio_cases = (
        [("pos(+0.25,-0.20)", 0.25, -0.20)]
        if args.quick
        else [("pos(+0.25,-0.20)", 0.25, -0.20), ("neg(-0.25,+0.20)", -0.25, 0.20)]
    )
    c_eps = 1 if args.quick else int(args.c_stress_episodes)
    for mkey, mpath in c_models:
        if not mpath.is_file():
            continue
        for team in c_teams:
            for vio_label, vx, vy in vio_cases:
                cmd = [
                    py, loop_c, "--visualizer", "none", "--device", "cpu",
                    "--team", team, "--dart-speed", "20.0",
                    "--model", str(mpath),
                    "--ekf-noise", "--ekf-pos-noise", "0.04", "--ekf-dropout", "0.08",
                    "--vio-drift-x", f"{vx:.2f}", "--vio-drift-y", f"{vy:.2f}",
                    "--episodes", str(c_eps), "--seed", "0",
                ]
                tag = f"physx_c_{mkey}_{team}_{vio_label.split('(')[0]}"
                print(f"[eval] PhysX Task C stress {mkey} team={team} vio={vio_label} eps={c_eps}", flush=True)
                rc, out, el = _run_isolated(
                    cmd, cwd=SIM_ROOT, log_path=logs_dir / f"{tag}.log", timeout_s=max(300, c_eps * 90)
                )
                metrics = parse_eval_summary_line(out)
                ok = (
                    rc == 0
                    and float(metrics.get("completed_rate", 0.0)) >= 0.999
                    and float(metrics.get("plate_hit_rate", 1.0)) <= 0.001
                )
                summary["physx_task_c_stress"].append(
                    {
                        "model_key": mkey,
                        "team": team,
                        "vio_label": vio_label,
                        "rc": rc,
                        "wall_s": el,
                        "status": "PASS" if ok else "CHECK",
                        "metrics": metrics,
                    }
                )

    # 5) Task C full speed sweep (full overnight only)
    if not args.quick:
        for mkey, mpath in (("ppo_b_vec_v5", args.model_b_new), ("ppo_c_vec_v1", args.model_c_new)):
            if not mpath.is_file():
                continue
            for team in ("blue", "red"):
                for spd in (5.0, 12.0, 18.0, 20.0):
                    cmd = [
                        py, loop_c, "--visualizer", "none", "--device", "cpu",
                        "--team", team, "--dart-speed", f"{spd:.1f}",
                        "--model", str(mpath), "--episodes", "1", "--seed", "0",
                    ]
                    print(f"[eval] PhysX Task C speed {mkey} team={team} v={spd}", flush=True)
                    rc, out, el = _run_isolated(
                        cmd,
                        cwd=SIM_ROOT,
                        log_path=logs_dir / f"physx_c_spd_{mkey}_{team}_{int(spd)}.log",
                        timeout_s=240,
                    )
                    metrics = parse_eval_summary_line(out)
                    ok = rc == 0 and float(metrics.get("completed_rate", 0.0)) >= 0.999
                    summary["physx_task_c_speeds"].append(
                        {
                            "model_key": mkey,
                            "team": team,
                            "dart_speed": spd,
                            "rc": rc,
                            "wall_s": el,
                            "status": "PASS" if ok else "CHECK",
                            "metrics": metrics,
                        }
                    )

    # 6) Replay scripted-demo smoke
    replay_jobs = (
        [("C", "ppo_c_vec_v1", args.model_c_new, "blue", "6.0", "5.0")]
        if args.quick
        else [
            ("A", "ppo_a_vec_v11", args.model_a_new, tm, "4.0", "4.5")
            for tm in ("blue", "red")
        ]
        + [
            ("B", "ppo_b_vec_v5", args.model_b_new, tm, "4.0", "4.5")
            for tm in ("blue", "red")
        ]
        + [
            ("C", "ppo_c_vec_v1", args.model_c_new, tm, "6.0", "5.0")
            for tm in ("blue", "red")
        ]
    )
    for task, mkey, mpath, team, mspd, macc in replay_jobs:
        if not mpath.is_file():
            continue
        cmd = [
            py, replay, "--task", task, "--team", team,
            "--visualizer", "none", "--device", "cpu", "--scripted-demo",
            "--max-speed", mspd, "--max-accel", macc,
            "--model", str(mpath),
        ]
        print(f"[eval] Replay Task {task} {mkey} team={team}", flush=True)
        rc, out, el = _run_isolated(
            cmd, cwd=SIM_ROOT, log_path=logs_dir / f"replay_{task}_{mkey}_{team}.log", timeout_s=240
        )
        metrics = parse_eval_summary_line(out)
        ok = rc == 0 and str(metrics.get("replay_status", "")).endswith("_PASS")
        summary["replay_smoke"].append(
            {
                "task": task,
                "model_key": mkey,
                "team": team,
                "rc": rc,
                "wall_s": el,
                "status": "PASS" if ok else "CHECK",
                "metrics": metrics,
            }
        )

    summary["eval_wall_s"] = round(time.monotonic() - t0_all, 2)
    summary["recommendation"] = _build_recommendations(summary)

    json_path = out_dir / "overnight_summary.json"
    md_path = out_dir / "overnight_summary.md"
    save_json_atomic(json_path, summary)
    md_tmp = md_path.with_suffix(".md.tmp")
    md_tmp.write_text(render_overnight_summary_markdown(summary), encoding="utf-8")
    os.replace(md_tmp, md_path)
    print(f"OVERNIGHT_EVAL_DONE json={json_path} md={md_path} errors={len(summary['errors'])}", flush=True)
    if args.quick and summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
