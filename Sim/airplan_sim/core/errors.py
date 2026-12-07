"""Error taxonomy for the simulation framework.

Boundaries fail fast; runtime sensor anomalies are represented by report
validity/masks, not by these exceptions.
"""

from __future__ import annotations


class AirplanError(Exception):
    """Base class for simulation-framework errors."""


class ConfigError(AirplanError):
    """Invalid, incomplete or inconsistent YAML configuration."""


class ContractError(AirplanError):
    """Invalid data shape, unit, frame, time order or non-finite value."""


class SafetyAbort(AirplanError):
    """The safety gate must stop or hand over control."""


class MissionAbort(AirplanError):
    """The mission state machine ends without success."""
