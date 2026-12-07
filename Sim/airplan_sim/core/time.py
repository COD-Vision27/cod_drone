"""Monotonic clocks and data-age helpers.

``age = use_time - capture_time`` is the staleness used by protection and
observation. ``arrival_time - capture_time`` is transport latency only.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol

from airplan_sim.core.errors import ContractError


class Clock(Protocol):
    """Minimal monotonic clock protocol."""

    def now_s(self) -> float:
        """Return the current time in seconds."""


class MonotonicClock:
    """Wall-clock monotonic source for non-simulation use."""

    def now_s(self) -> float:
        return time.monotonic()


@dataclass
class ManualClock:
    """Deterministic clock for tests and replay."""

    current_s: float = 0.0

    def now_s(self) -> float:
        return float(self.current_s)

    def advance(self, dt_s: float) -> None:
        if not math.isfinite(dt_s) or dt_s < 0.0:
            raise ContractError(f"dt_s must be finite and nonnegative, got {dt_s!r}")
        self.current_s += float(dt_s)


def _finite_time(value: float, name: str) -> float:
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(scalar):
        raise ContractError(f"{name} must be finite, got {scalar!r}")
    return scalar


def validate_time_order(capture_time_s: float, arrival_time_s: float, use_time_s: float) -> None:
    """Require ``capture <= arrival <= use`` on one monotonic clock."""
    capture = _finite_time(capture_time_s, "capture_time_s")
    arrival = _finite_time(arrival_time_s, "arrival_time_s")
    use = _finite_time(use_time_s, "use_time_s")
    if not (capture <= arrival <= use):
        raise ContractError(
            "time order must be capture <= arrival <= use, "
            f"got {capture}, {arrival}, {use}"
        )


def age_s(capture_time_s: float, use_time_s: float) -> float:
    """Return the staleness at use: ``use - capture``."""
    capture = _finite_time(capture_time_s, "capture_time_s")
    use = _finite_time(use_time_s, "use_time_s")
    if use < capture:
        raise ContractError(f"use_time_s {use} is before capture_time_s {capture}")
    return use - capture


def transport_latency_s(capture_time_s: float, arrival_time_s: float) -> float:
    """Return transport latency: ``arrival - capture``."""
    capture = _finite_time(capture_time_s, "capture_time_s")
    arrival = _finite_time(arrival_time_s, "arrival_time_s")
    if arrival < capture:
        raise ContractError(f"arrival_time_s {arrival} is before capture_time_s {capture}")
    return arrival - capture


def is_stale(age: float, max_age_s: float) -> bool:
    """Return True when ``age`` exceeds the allowed age."""
    value = _finite_time(age, "age")
    limit = _finite_time(max_age_s, "max_age_s")
    if value < 0.0 or limit < 0.0:
        raise ContractError("age and max_age_s must be nonnegative")
    return value > limit
