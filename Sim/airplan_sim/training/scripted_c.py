"""Scripted task C baseline: pre-position, side approach and active strike."""

from __future__ import annotations

import math

import numpy as np

from airplan_sim.contracts.action import MODE_LIMITS, ActionMode
from airplan_sim.contracts.state import StateEstimate
from airplan_sim.core.frames import yaw_from_quat_xyzw

TRACK_SPEED_MPS = 1.0
INTERCEPT_SPEED_MPS = 2.5
STRIKE_SPEED_MPS = 3.0


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class ScriptedCPolicy:
    """Follow the controller waypoint; turn in place only for the return leg."""

    def act(self, state: StateEstimate, info: dict) -> np.ndarray:
        phase = str(info.get("phase", ""))
        waypoint = info.get("safe_waypoint_world")
        if waypoint is None:
            return np.zeros(3, dtype=float)
        mode = ActionMode(str(info["mode"]))
        limits = MODE_LIMITS[mode]
        if phase in ("LAND", "COMPLETE", "ABORT"):
            return np.zeros(3, dtype=float)
        yaw = yaw_from_quat_xyzw(state.orientation_world_xyzw)
        dx = float(waypoint[0]) - state.position_world_m[0]
        dy = float(waypoint[1]) - state.position_world_m[1]
        distance = math.hypot(dx, dy)

        if phase == "RETURN":
            desired_yaw = math.atan2(dy, dx) if distance >= 0.3 else yaw
            error = _wrap(desired_yaw - yaw)
            if abs(error) > 0.15:
                return np.array(
                    [0.0, 0.0, float(np.clip(1.2 * error, -1.0, 1.0))], dtype=float
                )
            yaw_command = float(np.clip(0.6 * error, -1.0, 1.0))
        elif phase == "SEARCH":
            look_yaw = info.get("search_look_yaw_rad")
            desired_yaw = float(look_yaw) if look_yaw is not None else yaw
            error = _wrap(desired_yaw - yaw)
            yaw_command = float(np.clip(0.8 * error, -1.0, 1.0))
        elif phase in ("DETECT", "TRACK"):
            report = info.get("dart_report")
            target = getattr(report, "position_world", None)
            if getattr(report, "valid", False) and target is not None:
                desired_yaw = math.atan2(
                    float(target[1]) - state.position_world_m[1],
                    float(target[0]) - state.position_world_m[0],
                )
            else:
                desired_yaw = math.atan2(dy, dx) if distance > 0.1 else yaw
            error = _wrap(desired_yaw - yaw)
            yaw_command = float(np.clip(0.8 * error, -1.0, 1.0))
        elif phase in ("INTERCEPT", "STRIKE"):
            # Keep the nose on the incoming line and translate laterally into
            # the dart; turning toward a predicted point costs more time than
            # the crossing itself at 10 m/s.
            yaw_command = 0.0
        else:
            desired_yaw = math.atan2(dy, dx) if distance > 0.1 else yaw
            error = _wrap(desired_yaw - yaw)
            yaw_command = float(np.clip(0.8 * error, -1.0, 1.0))

        speed = {
            "SEARCH": 3.6,
            "DETECT": TRACK_SPEED_MPS,
            "TRACK": TRACK_SPEED_MPS,
            "INTERCEPT": INTERCEPT_SPEED_MPS,
            "STRIKE": STRIKE_SPEED_MPS,
            "VERIFY": 0.45,
            "RECOVER": 0.45,
            "RETURN": 2.5,
        }.get(phase, TRACK_SPEED_MPS)
        if distance < 0.05:
            world_vx = world_vy = 0.0
        else:
            world_vx = dx / distance * speed
            world_vy = dy / distance * speed
        c, s = math.cos(yaw), math.sin(yaw)
        body_fwd = world_vx * c + world_vy * s
        body_left = -world_vx * s + world_vy * c
        forward = 0.0 if limits.v_fwd_max_mps <= 0.0 else body_fwd / limits.v_fwd_max_mps
        lateral = 0.0 if limits.v_lat_max_mps <= 0.0 else body_left / limits.v_lat_max_mps
        yaw_raw = 0.0 if limits.yaw_max_rad_s <= 0.0 else yaw_command
        return np.array(
            [
                float(np.clip(forward, 0.0, 1.0)),
                float(np.clip(lateral, -1.0, 1.0)),
                float(np.clip(yaw_raw, -1.0, 1.0)),
            ],
            dtype=float,
        )
