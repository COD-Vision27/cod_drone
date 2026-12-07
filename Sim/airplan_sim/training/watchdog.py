"""Numerical safety watchdog, action-std clamping, heartbeat, and soft wall-clock guard for PPO."""

from __future__ import annotations

import json
import math
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


class NonFiniteTrainingError(RuntimeError):
    """Raised immediately when PPO policy weights or rollout buffers become NaN/Inf."""


def check_policy_parameters_finite(policy: Any) -> tuple[bool, str | None]:
    """Verify every parameter tensor in ``policy`` contains only finite values."""
    for name, param in policy.named_parameters():
        if not torch.isfinite(param).all():
            return False, f"non-finite policy parameter: {name}"
    return True, None


def clamp_policy_action_std(
    policy: Any,
    *,
    min_std: float | None = None,
    max_std: float | None = None,
) -> float | None:
    """Clamp ``policy.log_std`` into ``[log(min_std), log(max_std)]`` and return mean std."""
    log_std = getattr(policy, "log_std", None)
    if log_std is None:
        return None
    low = math.log(float(min_std)) if min_std is not None and min_std > 0.0 else None
    high = math.log(float(max_std)) if max_std is not None and max_std > 0.0 else None
    if low is not None and high is not None and low > high:
        raise ValueError(f"min_action_std ({min_std}) must be <= max_action_std ({max_std})")
    with torch.no_grad():
        if low is not None and high is not None:
            log_std.clamp_(min=low, max=high)
        elif low is not None:
            log_std.clamp_(min=low)
        elif high is not None:
            log_std.clamp_(max=high)
        return float(torch.exp(log_std).mean().item())


def write_heartbeat_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON heartbeat metadata so crash/power-loss never truncates it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_training_watchdog_callback(
    *,
    output_dir: Path,
    min_action_std: float | None = 0.05,
    max_action_std: float | None = 0.45,
    max_wall_seconds: float | None = None,
    stage_name: str | None = None,
    catch_sigterm: bool = False,
):
    """Build an SB3 ``BaseCallback`` enforcing NaN guards, std clamping, heartbeats & deadlines."""
    from stable_baselines3.common.callbacks import BaseCallback

    class TrainingWatchdogCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__(verbose=0)
            self._output_dir = Path(output_dir)
            self._heartbeat_path = self._output_dir / "heartbeat.json"
            self._min_std = min_action_std
            self._max_std = max_action_std
            self._max_wall_s = float(max_wall_seconds) if max_wall_seconds is not None else None
            self._stage_name = stage_name
            self._catch_sigterm = bool(catch_sigterm)
            self._prev_sigterm: Any = None
            self._t0 = time.monotonic()
            self._start_timesteps = 0
            self._rollouts = 0
            self.stopped_by_deadline = False
            self.stopped_by_signal = False

        def _handle_sigterm(self, signum: int, _frame: Any) -> None:
            del signum, _frame
            self.stopped_by_signal = True

        def _check_finite_or_raise(self, where: str) -> None:
            ok, detail = check_policy_parameters_finite(self.model.policy)
            if not ok:
                self._emit_heartbeat(status="non_finite_error", detail=f"{where}: {detail}")
                raise NonFiniteTrainingError(f"{where}: {detail}")
            buf = getattr(self.model, "rollout_buffer", None)
            if buf is not None:
                for field in ("observations", "actions", "rewards", "values", "returns", "advantages"):
                    arr = getattr(buf, field, None)
                    if arr is not None and not np.all(np.isfinite(arr)):
                        msg = f"{where}: non-finite rollout_buffer.{field}"
                        self._emit_heartbeat(status="non_finite_error", detail=msg)
                        raise NonFiniteTrainingError(msg)

        def _emit_heartbeat(self, *, status: str, detail: str | None = None) -> None:
            elapsed = max(time.monotonic() - self._t0, 1e-6)
            ep_buf = list(getattr(self.model, "ep_info_buffer", []) or [])
            ep_rew_mean = (
                float(np.mean([float(item["r"]) for item in ep_buf if "r" in item]))
                if ep_buf
                else None
            )
            ep_len_mean = (
                float(np.mean([float(item["l"]) for item in ep_buf if "l" in item]))
                if ep_buf
                else None
            )
            log_std = getattr(self.model.policy, "log_std", None)
            mean_std = float(torch.exp(log_std.detach()).mean().item()) if log_std is not None else None
            delta_steps = max(int(self.num_timesteps) - int(self._start_timesteps), 0)
            payload: dict[str, Any] = {
                "status": status,
                "stage": self._stage_name,
                "rollouts": int(self._rollouts),
                "num_timesteps": int(self.num_timesteps),
                "stage_timesteps": int(delta_steps),
                "wall_time_s": round(elapsed, 2),
                "fps": round(float(delta_steps) / elapsed, 1),
                "ep_rew_mean": round(ep_rew_mean, 3) if ep_rew_mean is not None else None,
                "ep_len_mean": round(ep_len_mean, 2) if ep_len_mean is not None else None,
                "action_std_mean": round(mean_std, 4) if mean_std is not None else None,
                "updated_epoch_s": round(time.time(), 2),
            }
            if detail is not None:
                payload["detail"] = detail
            write_heartbeat_atomic(self._heartbeat_path, payload)

        def _on_training_start(self) -> None:
            self._t0 = time.monotonic()
            self._start_timesteps = int(self.num_timesteps)
            if self._catch_sigterm:
                try:
                    self._prev_sigterm = signal.getsignal(signal.SIGTERM)
                    signal.signal(signal.SIGTERM, self._handle_sigterm)
                except ValueError:
                    self._prev_sigterm = None
            clamp_policy_action_std(self.model.policy, min_std=self._min_std, max_std=self._max_std)
            self._check_finite_or_raise("training_start")
            self._emit_heartbeat(status="started")

        def _on_rollout_start(self) -> None:
            # Fires right after PPO gradient update -> clamp action std & verify weights remain finite.
            clamp_policy_action_std(self.model.policy, min_std=self._min_std, max_std=self._max_std)
            ok, detail = check_policy_parameters_finite(self.model.policy)
            if not ok:
                self._emit_heartbeat(status="non_finite_error", detail=f"post_update: {detail}")
                raise NonFiniteTrainingError(f"post_update: {detail}")

        def _on_step(self) -> bool:
            if self.stopped_by_signal:
                self._emit_heartbeat(status="sigterm_stop", detail="Graceful SIGTERM stop")
                return False
            if self._max_wall_s is not None and (time.monotonic() - self._t0) >= self._max_wall_s:
                self.stopped_by_deadline = True
                self._emit_heartbeat(status="deadline_stop", detail="Graceful soft wall-clock stop")
                return False
            return True

        def _on_rollout_end(self) -> None:
            self._rollouts += 1
            self._check_finite_or_raise(f"rollout_{self._rollouts}")
            self._emit_heartbeat(status="running")

        def _on_training_end(self) -> None:
            if self._catch_sigterm and self._prev_sigterm is not None:
                try:
                    signal.signal(signal.SIGTERM, self._prev_sigterm)
                except ValueError:
                    pass
                self._prev_sigterm = None
            clamp_policy_action_std(self.model.policy, min_std=self._min_std, max_std=self._max_std)
            ok, detail = check_policy_parameters_finite(self.model.policy)
            if not ok:
                self._emit_heartbeat(status="non_finite_error", detail=f"training_end: {detail}")
                raise NonFiniteTrainingError(f"training_end: {detail}")
            if self.stopped_by_signal:
                status = "sigterm_saved"
            elif self.stopped_by_deadline:
                status = "deadline_saved"
            else:
                status = "completed"
            self._emit_heartbeat(status=status)

    return TrainingWatchdogCallback()
