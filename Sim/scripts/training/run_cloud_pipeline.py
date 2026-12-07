"""End-to-end A -> B -> C chained PPO training and dual-team evaluation pipeline."""

from __future__ import annotations

import subprocess
import sys
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PipelineStage:
    name: str
    train_cmd: list[str]
    eval_cmds: list[list[str]]
    model_path: Path


def build_pipeline(
    *,
    python_bin: str,
    run_dir: Path,
    n_envs: int,
    sim_device: str,
    ppo_device: str,
    steps_a: int | None = None,
    steps_b: int | None = None,
    steps_c: int | None = None,
    init_model: Path | None = None,
    from_stage: str = "a",
) -> list[PipelineStage]:
    """Build ordered commands for Stages A -> B -> C and their evaluations."""
    train_script = str(SIM_ROOT / "scripts/training/train_ppo.py")
    eval_a = str(SIM_ROOT / "scripts/missions/run_mission_a_loop.py")
    eval_b = str(SIM_ROOT / "scripts/missions/run_mission_b_loop.py")
    eval_c = str(SIM_ROOT / "scripts/missions/run_mission_c_loop.py")

    out_a = run_dir / "stage_a"
    out_b = run_dir / "stage_b"
    out_c = run_dir / "stage_c"
    model_a = out_a / "final_model.zip"
    model_b = out_b / "final_model.zip"
    model_c = out_c / "final_model.zip"

    def _train_cmd(
        cfg_rel: str,
        output: Path,
        steps: int | None,
        warm_start: Path | None,
    ) -> list[str]:
        cmd = [
            python_bin,
            train_script,
            "--training-config",
            str(SIM_ROOT / cfg_rel),
            "--n-envs",
            str(n_envs),
            "--device",
            sim_device,
            "--ppo-device",
            ppo_device,
            "--team",
            "auto",
            "--output",
            str(output),
            "--visualizer",
            "none",
        ]
        if steps is not None:
            cmd.extend(["--total-timesteps", str(steps)])
        if warm_start is not None:
            cmd.extend(["--init-model", str(warm_start)])
        return cmd

    warm_b = init_model if (from_stage == "b" and init_model is not None) else model_a
    warm_c = init_model if (from_stage == "c" and init_model is not None) else model_b

    stages = {
        "a": PipelineStage(
            name="a",
            train_cmd=_train_cmd(
                "config/training/ppo_a.yaml",
                out_a,
                steps_a,
                init_model if from_stage == "a" else None,
            ),
            eval_cmds=[
                [
                    python_bin,
                    eval_a,
                    "--visualizer",
                    "none",
                    "--device",
                    sim_device,
                    "--team",
                    "auto",
                    "--stage",
                    "full_arena",
                    "--episodes",
                    "20",
                    "--model",
                    str(model_a),
                ]
            ],
            model_path=model_a,
        ),
        "b": PipelineStage(
            name="b",
            train_cmd=_train_cmd("config/training/ppo_b.yaml", out_b, steps_b, warm_b),
            eval_cmds=[
                [
                    python_bin,
                    eval_b,
                    "--visualizer",
                    "none",
                    "--device",
                    sim_device,
                    "--team",
                    team,
                    "--episodes",
                    "10",
                    "--model",
                    str(model_b),
                ]
                for team in ("blue", "red")
            ],
            model_path=model_b,
        ),
        "c": PipelineStage(
            name="c",
            train_cmd=_train_cmd("config/training/ppo_c.yaml", out_c, steps_c, warm_c),
            eval_cmds=[
                [
                    python_bin,
                    eval_c,
                    "--visualizer",
                    "none",
                    "--device",
                    sim_device,
                    "--team",
                    team,
                    "--episodes",
                    "20",
                    "--model",
                    str(model_c),
                ]
                for team in ("blue", "red")
            ],
            model_path=model_c,
        ),
    }
    order = ("a", "b", "c")
    start_idx = order.index(from_stage)
    return [stages[key] for key in order[start_idx:]]


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--run-dir", type=Path, default=SIM_ROOT / "runs/cloud_pipeline")
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--sim-device", default="cpu")
    parser.add_argument("--ppo-device", default="cuda:0")
    parser.add_argument("--from-stage", choices=("a", "b", "c"), default="a")
    parser.add_argument("--init-model", type=Path, default=None)
    parser.add_argument("--steps-a", type=int, default=None)
    parser.add_argument("--steps-b", type=int, default=None)
    parser.add_argument("--steps-c", type=int, default=None)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    stages = build_pipeline(
        python_bin=args.python_bin,
        run_dir=args.run_dir.resolve(),
        n_envs=args.n_envs,
        sim_device=args.sim_device,
        ppo_device=args.ppo_device,
        steps_a=args.steps_a,
        steps_b=args.steps_b,
        steps_c=args.steps_c,
        init_model=args.init_model.resolve() if args.init_model is not None else None,
        from_stage=args.from_stage,
    )

    for stage in stages:
        print(f"=== PIPELINE STAGE {stage.name.upper()} TRAIN ===", flush=True)
        print(" ".join(stage.train_cmd), flush=True)
        if not args.dry_run:
            subprocess.run(stage.train_cmd, cwd=SIM_ROOT, check=True)
            if not stage.model_path.exists():
                raise RuntimeError(f"Expected checkpoint missing: {stage.model_path}")
        if not args.skip_eval:
            for eval_cmd in stage.eval_cmds:
                print(f"=== PIPELINE STAGE {stage.name.upper()} EVAL ===", flush=True)
                print(" ".join(eval_cmd), flush=True)
                if not args.dry_run:
                    subprocess.run(eval_cmd, cwd=SIM_ROOT, check=True)
    print("CLOUD_PIPELINE_DONE", flush=True)


if __name__ == "__main__":
    main()
