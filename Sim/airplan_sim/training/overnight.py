"""Pure-Python orchestration helpers for resilient chunked Plan 3 overnight PPO training.

This module intentionally stays free of Isaac Sim / pxr imports so it passes strict
import-boundary checks and can be thoroughly unit-tested on CPU.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

from airplan_sim.training.transfer import OBS_SCHEMA_METADATA_FILE
from airplan_sim.training.watchdog import check_policy_parameters_finite

_CKPT_STEPS_RE = re.compile(r"_(\d+)_steps\.zip$")
_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")


@dataclass(frozen=True, slots=True)
class ChunkSpec:
    """Single isolated training chunk in the Plan 3 overnight pipeline."""

    chunk_id: str
    stage_group: str  # "A", "B", or "C"
    target_model_name: str  # "ppo_a_vec_v11", "ppo_b_vec_v5", "ppo_c_vec_v1"
    training_config_rel: str
    base_init_source: str  # "baseline_a" | "baseline_b" | "prev_chunk:<id>" | "stage_model:<name>"
    default_steps: int
    preflight_include: bool = False


def build_plan3_chunks(*, preflight: bool = False) -> list[ChunkSpec]:
    """Return the ordered 8-chunk (14.0M steps) Plan 3 schedule, or its 4-chunk preflight subset."""
    full = [
        # Stage 1: Task A ppo_a_vec_v11 (4.0M steps across 2 chunks)
        ChunkSpec(
            chunk_id="a_v11_c1",
            stage_group="A",
            target_model_name="ppo_a_vec_v11",
            training_config_rel="config/training/plan3/ppo_a_v11_c1.yaml",
            base_init_source="baseline_a",
            default_steps=2_000_000,
            preflight_include=True,
        ),
        ChunkSpec(
            chunk_id="a_v11_c2",
            stage_group="A",
            target_model_name="ppo_a_vec_v11",
            training_config_rel="config/training/plan3/ppo_a_v11_c2.yaml",
            base_init_source="prev_chunk:a_v11_c1",
            default_steps=2_000_000,
            preflight_include=False,
        ),
        # Stage 2: Task B/C base ppo_b_vec_v5 (6.0M steps across 4 chunks)
        ChunkSpec(
            chunk_id="b_v5_c1",
            stage_group="B",
            target_model_name="ppo_b_vec_v5",
            training_config_rel="config/training/plan3/ppo_b_v5_c1.yaml",
            base_init_source="baseline_b",
            default_steps=1_500_000,
            preflight_include=True,
        ),
        ChunkSpec(
            chunk_id="b_v5_c2",
            stage_group="B",
            target_model_name="ppo_b_vec_v5",
            training_config_rel="config/training/plan3/ppo_b_v5_c2.yaml",
            base_init_source="prev_chunk:b_v5_c1",
            default_steps=1_500_000,
            preflight_include=True,
        ),
        ChunkSpec(
            chunk_id="b_v5_c3",
            stage_group="B",
            target_model_name="ppo_b_vec_v5",
            training_config_rel="config/training/plan3/ppo_b_v5_c3.yaml",
            base_init_source="prev_chunk:b_v5_c2",
            default_steps=1_500_000,
            preflight_include=False,
        ),
        ChunkSpec(
            chunk_id="b_v5_c4",
            stage_group="B",
            target_model_name="ppo_b_vec_v5",
            training_config_rel="config/training/plan3/ppo_b_v5_c4.yaml",
            base_init_source="prev_chunk:b_v5_c3",
            default_steps=1_500_000,
            preflight_include=False,
        ),
        # Stage 3: Task C specialized ppo_c_vec_v1 (4.0M steps across 2 chunks)
        ChunkSpec(
            chunk_id="c_v1_c1",
            stage_group="C",
            target_model_name="ppo_c_vec_v1",
            training_config_rel="config/training/plan3/ppo_c_v1_c1.yaml",
            base_init_source="stage_model:ppo_b_vec_v5",
            default_steps=2_000_000,
            preflight_include=True,
        ),
        ChunkSpec(
            chunk_id="c_v1_c2",
            stage_group="C",
            target_model_name="ppo_c_vec_v1",
            training_config_rel="config/training/plan3/ppo_c_v1_c2.yaml",
            base_init_source="prev_chunk:c_v1_c1",
            default_steps=2_000_000,
            preflight_include=False,
        ),
    ]
    if preflight:
        return [c for c in full if c.preflight_include]
    return full


def load_yaml_config(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected YAML mapping")
    return data


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_pipeline_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "version": 1,
            "started_epoch_s": round(time.time(), 2),
            "chunks": {},
            "published_models": {},
            "status": "initialized",
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: pipeline state must be a JSON object")
    data.setdefault("chunks", {})
    data.setdefault("published_models", {})
    return data


def verify_ppo_checkpoint_finite(model_path: Path) -> tuple[bool, str | None]:
    """Load a saved SB3 PPO zip on CPU and confirm every parameter tensor is finite."""
    if not model_path.is_file() or model_path.stat().st_size == 0:
        return False, f"checkpoint missing or empty: {model_path}"
    try:
        from stable_baselines3 import PPO

        model = PPO.load(str(model_path), device="cpu")
        return check_policy_parameters_finite(model.policy)
    except Exception as exc:  # noqa: BLE001
        return False, f"failed to load {model_path}: {exc}"


def _checkpoint_sort_key(path: Path) -> tuple[int, float]:
    match = _CKPT_STEPS_RE.search(path.name)
    steps = int(match.group(1)) if match else -1
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    return (steps, mtime)


def find_latest_healthy_checkpoint(
    chunk_dir: Path,
    *,
    validator: Callable[[Path], tuple[bool, str | None]] = verify_ppo_checkpoint_finite,
) -> Path | None:
    """Return the newest healthy checkpoint under ``chunk_dir/checkpoints`` (or None)."""
    ckpt_dir = chunk_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        return None
    candidates = sorted(ckpt_dir.glob("*.zip"), key=_checkpoint_sort_key, reverse=True)
    for cand in candidates:
        ok, _ = validator(cand)
        if ok:
            return cand
    return None


def resolve_chunk_init_model(
    spec: ChunkSpec,
    *,
    state: dict[str, Any],
    baseline_a: Path,
    baseline_b: Path,
) -> Path:
    """Resolve the healthy warm-start checkpoint for ``spec`` with safe fallback."""
    src = spec.base_init_source
    if src == "baseline_a":
        return baseline_a
    if src == "baseline_b":
        return baseline_b
    if src.startswith("prev_chunk:"):
        prev_id = src.split(":", 1)[1]
        prev_rec = state.get("chunks", {}).get(prev_id, {})
        prev_model = prev_rec.get("final_model")
        if prev_model and Path(prev_model).is_file():
            return Path(prev_model)
        # Fallback to latest published healthy model for this target, then baseline.
        pub = state.get("published_models", {}).get(spec.target_model_name)
        if pub and Path(pub).is_file():
            return Path(pub)
        return baseline_a if spec.stage_group == "A" else baseline_b
    if src.startswith("stage_model:"):
        stage_name = src.split(":", 1)[1]
        pub = state.get("published_models", {}).get(stage_name)
        if pub and Path(pub).is_file():
            return Path(pub)
        return baseline_b if spec.stage_group in ("B", "C") else baseline_a
    raise ValueError(f"Unsupported base_init_source: {src!r}")


def assert_not_protected_path(target: Path, protected_dirs: Sequence[Path]) -> None:
    """Hard guard preventing writes to read-only baseline model directories."""
    resolved = target.resolve()
    for prot in protected_dirs:
        prot_res = prot.resolve()
        if resolved == prot_res or prot_res in resolved.parents:
            raise RuntimeError(
                f"Refusing to modify read-only baseline directory: {resolved} (protected={prot_res})"
            )


def publish_stage_model_atomic(
    src_model: Path,
    dst_dir: Path,
    *,
    source_chunk: str,
    obs_schema_file: Path | None = None,
    protected_dirs: Sequence[Path] = (),
) -> Path:
    """Atomically publish a validated stage checkpoint to ``dst_dir/final_model.zip``."""
    assert_not_protected_path(dst_dir, protected_dirs)
    if not src_model.is_file():
        raise FileNotFoundError(f"Cannot publish missing model: {src_model}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_model = dst_dir / "final_model.zip"
    tmp_model = dst_dir / "final_model.zip.tmp"
    shutil.copy2(src_model, tmp_model)
    os.replace(tmp_model, dst_model)

    schema_src = obs_schema_file or (src_model.parent / OBS_SCHEMA_METADATA_FILE)
    if not schema_src.is_file():
        schema_src = src_model.parent.parent / OBS_SCHEMA_METADATA_FILE
    if schema_src.is_file():
        dst_schema = dst_dir / OBS_SCHEMA_METADATA_FILE
        tmp_schema = dst_dir / f"{OBS_SCHEMA_METADATA_FILE}.tmp"
        shutil.copy2(schema_src, tmp_schema)
        os.replace(tmp_schema, dst_schema)

    save_json_atomic(
        dst_dir / "published_source.json",
        {
            "source_chunk": source_chunk,
            "source_model": str(src_model.resolve()),
            "published_epoch_s": round(time.time(), 2),
        },
    )
    return dst_model


def build_chunk_train_command(
    *,
    python_bin: str,
    sim_root: Path,
    spec: ChunkSpec,
    chunk_dir: Path,
    init_model: Path,
    base_lr: float,
    base_seed: int,
    attempt: int,
    total_timesteps_override: int | None = None,
    checkpoint_freq_override: int | None = None,
    max_wall_seconds: float | None = None,
    sim_device: str = "cuda:0",
    ppo_device: str = "cuda:0",
    preserve_action_std: bool = False,
) -> list[str]:
    """Build the exact isolated ``train_ppo.py`` CLI command for a chunk attempt."""
    eff_lr = float(base_lr) * (0.5 ** int(attempt))
    eff_seed = int(base_seed) + int(attempt) * 100
    cmd = [
        python_bin,
        str(sim_root / "scripts/training/train_ppo.py"),
        "--training-config",
        str(sim_root / spec.training_config_rel),
        "--init-model",
        str(init_model),
        "--output",
        str(chunk_dir),
        "--learning-rate",
        f"{eff_lr:.8g}",
        "--seed",
        str(eff_seed),
        "--device",
        sim_device,
        "--ppo-device",
        ppo_device,
        "--vec-single-process",
        "--visualizer",
        "none",
    ]
    if total_timesteps_override is not None:
        cmd.extend(["--total-timesteps", str(int(total_timesteps_override))])
    if checkpoint_freq_override is not None:
        cmd.extend(["--checkpoint-freq", str(int(checkpoint_freq_override))])
    if max_wall_seconds is not None:
        cmd.extend(["--max-wall-seconds", f"{float(max_wall_seconds):.1f}"])
    if preserve_action_std:
        cmd.append("--preserve-action-std")
    return cmd


def parse_eval_summary_line(stdout: str) -> dict[str, Any]:
    """Parse ``SUMMARY key=value ...`` and ``REPLAY_DEMO_*`` lines from eval stdout."""
    parsed: dict[str, Any] = {}
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("SUMMARY "):
            for key, raw_val in _KV_RE.findall(stripped[len("SUMMARY ") :]):
                val_clean = raw_val.rstrip("m").rstrip("s")
                try:
                    parsed[key] = float(val_clean) if "." in val_clean else int(val_clean)
                except ValueError:
                    parsed[key] = raw_val
        elif stripped.startswith("REPLAY_DEMO_"):
            parts = stripped.split()
            parsed["replay_status"] = parts[0]
            for key, raw_val in _KV_RE.findall(stripped):
                val_clean = raw_val.rstrip("m").rstrip("s")
                try:
                    parsed[key] = float(val_clean) if "." in val_clean else int(val_clean)
                except ValueError:
                    parsed[key] = raw_val
        elif stripped in (
            "MISSION_A_LOOP_DONE",
            "MISSION_B_LOOP_PASS",
            "MISSION_B_LOOP_DONE",
            "MISSION_C_LOOP_PASS",
            "MISSION_C_LOOP_DONE",
        ):
            parsed["loop_verdict"] = stripped
    return parsed


def _fmt_pct(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"{100.0 * float(val):.1f}%"
    return "—"


def _fmt_num(val: Any, suffix: str = "", digits: int = 3) -> str:
    if isinstance(val, (int, float)):
        return f"{float(val):.{digits}f}{suffix}"
    return "—"


def render_overnight_summary_markdown(summary: dict[str, Any]) -> str:
    """Render a clear side-by-side Markdown evaluation report for Plan 3."""
    lines: list[str] = [
        "# Plan 3 通宵 Sim2Real 强化训练对比评测报告",
        "",
        f"- **生成时间**：`{summary.get('generated_at', 'unknown')}`",
        f"- **模式**：`{summary.get('mode', 'full')}`",
        f"- **评测耗时**：`{summary.get('eval_wall_s', 0.0):.1f} s`",
        "",
        "## 1. 参评模型路径（旧基线全程只读）",
        "",
        "| 标识 | 角色 | 路径 |",
        "| --- | --- | --- |",
    ]
    for key, info in (summary.get("models") or {}).items():
        lines.append(f"| `{key}` | {info.get('role', '')} | `{info.get('path', '')}` |")

    gpu_a = summary.get("gpu_task_a") or {}
    if gpu_a:
        lines.extend(
            [
                "",
                "## 2. Task A 64-env GPU 批量对比（4 类障碍地形）",
                "",
                "| 模型 | 条件 | 总到达率 | `rmuc_native` | `pillar_slalom` | `aerial_tunnel` | `baffle_wall` | 撞机率 | 超时率 |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for label, entry in gpu_a.items():
            ov = entry.get("overall") or {}
            suites = entry.get("suites") or {}
            lines.append(
                f"| `{entry.get('model_key', label)}` | `{entry.get('dr_profile', 'none')}` "
                f"| {_fmt_pct(ov.get('arrived_rate'))} "
                f"| {_fmt_pct((suites.get('rmuc_native') or {}).get('arrived_rate'))} "
                f"| {_fmt_pct((suites.get('pillar_slalom') or {}).get('arrived_rate'))} "
                f"| {_fmt_pct((suites.get('aerial_tunnel') or {}).get('arrived_rate'))} "
                f"| {_fmt_pct((suites.get('baffle_wall') or {}).get('arrived_rate'))} "
                f"| {_fmt_pct(ov.get('crash_rate'))} "
                f"| {_fmt_pct(ov.get('timeout_rate'))} |"
            )

    gpu_b = summary.get("gpu_task_b") or {}
    if gpu_b:
        lines.extend(
            [
                "",
                "## 3. Task B / Task C 返航 64-env GPU 批量对比",
                "",
                "| 模型 | 条件 | `full_mission` 完成率 | `full_mission` 合法打击率 | `task_c_return_ep` 完成率 | 总撞机率 |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for label, entry in gpu_b.items():
            suites = entry.get("suites") or {}
            fm = suites.get("full_mission") or {}
            cr = suites.get("task_c_return_ep") or {}
            ov = entry.get("overall") or {}
            lines.append(
                f"| `{entry.get('model_key', label)}` | `{entry.get('dr_profile', 'none')}` "
                f"| {_fmt_pct(fm.get('completed_rate'))} "
                f"| {_fmt_pct(fm.get('strike_valid_rate'))} "
                f"| {_fmt_pct(cr.get('completed_rate'))} "
                f"| {_fmt_pct(ov.get('crash_rate'))} |"
            )

    physx_b = summary.get("physx_task_b") or []
    if physx_b:
        lines.extend(
            [
                "",
                "## 4. 官方单环境 Isaac PhysX Task B 闭环对比",
                "",
                "| 模型 | 阵营 | 回合 | 完成率 | 合法打击率 | 恢复率 | 归位误差 | 结论 |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in physx_b:
            m = row.get("metrics") or {}
            lines.append(
                f"| `{row.get('model_key')}` | `{row.get('team')}` | {m.get('episodes', '—')} "
                f"| {_fmt_pct(m.get('completed_rate'))} | {_fmt_pct(m.get('strike_valid_rate'))} "
                f"| {_fmt_pct(m.get('recovery_ok_rate'))} | {_fmt_num(m.get('mean_return_err'), ' m')} "
                f"| `{row.get('status')}` |"
            )

    physx_c = summary.get("physx_task_c_stress") or []
    if physx_c:
        lines.extend(
            [
                "",
                "## 5. 官方单环境 Isaac PhysX Task C 双向 VIO 漂移 + 40ms/噪声/8%丢帧压测",
                "",
                "| 模型 | 阵营 | VIO 漂移 | 回合 | 完成率 | 拦截偏转率 | 护靶失误率 | 恢复率 | 平均最小靶距 | 结论 |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in physx_c:
            m = row.get("metrics") or {}
            lines.append(
                f"| `{row.get('model_key')}` | `{row.get('team')}` | `{row.get('vio_label')}` | {m.get('episodes', '—')} "
                f"| {_fmt_pct(m.get('completed_rate'))} | {_fmt_pct(m.get('deflected_rate'))} "
                f"| {_fmt_pct(m.get('plate_hit_rate'))} | {_fmt_pct(m.get('recovery_ok_rate'))} "
                f"| {_fmt_num(m.get('mean_min_plate_dist'), ' m')} | `{row.get('status')}` |"
            )

    physx_c_spd = summary.get("physx_task_c_speeds") or []
    if physx_c_spd:
        lines.extend(
            [
                "",
                "## 6. 官方单环境 Isaac PhysX Task C 全速域回归（5/12/18/20 m/s）",
                "",
                "| 模型 | 阵营 | 飞镖速度 | 完成率 | 拦截偏转率 | 护靶失误率 | 平均最小靶距 | 结论 |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in physx_c_spd:
            m = row.get("metrics") or {}
            lines.append(
                f"| `{row.get('model_key')}` | `{row.get('team')}` | `{row.get('dart_speed')} m/s` "
                f"| {_fmt_pct(m.get('completed_rate'))} | {_fmt_pct(m.get('deflected_rate'))} "
                f"| {_fmt_pct(m.get('plate_hit_rate'))} | {_fmt_num(m.get('mean_min_plate_dist'), ' m')} "
                f"| `{row.get('status')}` |"
            )

    replays = summary.get("replay_smoke") or []
    if replays:
        lines.extend(
            [
                "",
                "## 7. 三任务无头 Replay 冒烟（`--visualizer none --scripted-demo`）",
                "",
                "| 任务 | 模型 | 阵营 | 状态 | 详情 |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for row in replays:
            m = row.get("metrics") or {}
            lines.append(
                f"| Task {row.get('task')} | `{row.get('model_key')}` | `{row.get('team')}` "
                f"| `{row.get('status')}` | `{m.get('replay_status', '—')}` |"
            )

    rec = summary.get("recommendation") or {}
    if rec:
        lines.extend(["", "## 8. 基线升级建议", ""])
        for k, v in rec.items():
            lines.append(f"- **{k}**：{v}")

    lines.append("")
    return "\n".join(lines)
