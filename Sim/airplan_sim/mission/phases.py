"""Mission phase enums."""

from __future__ import annotations

from enum import Enum


class APhase(str, Enum):
    READY = "READY"
    TAKEOFF = "TAKEOFF"
    NAVIGATE = "NAVIGATE"
    COMPLETE = "COMPLETE"
    ABORT = "ABORT"


class BPhase(str, Enum):
    READY = "READY"
    TAKEOFF = "TAKEOFF"
    OUTBOUND = "OUTBOUND"
    OBSERVE = "OBSERVE"
    STRIKE = "STRIKE"
    RECOVER = "RECOVER"
    RETURN = "RETURN"
    LAND = "LAND"
    COMPLETE = "COMPLETE"
    ABORT = "ABORT"


class CPhase(str, Enum):
    READY = "READY"
    TAKEOFF = "TAKEOFF"
    SEARCH = "SEARCH"
    DETECT = "DETECT"
    TRACK = "TRACK"
    INTERCEPT = "INTERCEPT"
    STRIKE = "STRIKE"
    VERIFY = "VERIFY"
    RECOVER = "RECOVER"
    RETURN = "RETURN"
    LAND = "LAND"
    COMPLETE = "COMPLETE"
    EVADE = "EVADE"
    ABORT = "ABORT"
