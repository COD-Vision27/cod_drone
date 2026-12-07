"""Scripted policy used only by the simulation assembly smoke."""

from __future__ import annotations

import math

import numpy as np

from airplan_sim.contracts.action import MODE_LIMITS, ActionMode
from airplan_sim.contracts.state import StateEstimate
from airplan_sim.core.frames import yaw_from_quat_xyzw


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class ScriptedBPolicy:
    """Hold heading for observe/strike; turn in place before the return leg."""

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

        if phase == "RECOVER":
            # Hold horizontal zero so quadrotor levels cleanly and pulls straight up along +normal.
            return np.zeros(3, dtype=float)

        if phase == "RETURN":
            desired_yaw = math.atan2(dy, dx) if distance >= 0.3 else yaw
            error = _wrap(desired_yaw - yaw)
            if abs(error) > 0.25 and distance >= 0.6:
                yaw_command = float(np.clip(1.4 * error, -1.0, 1.0))
                return np.array([0.0, 0.0, yaw_command], dtype=float)
            yaw_command = float(np.clip(0.8 * error, -1.0, 1.0)) if distance >= 0.3 else 0.0
        else:
            yaw_command = 0.0

        dz = float(waypoint[2]) - float(state.position_world_m[2])
        is_slanted_dive = phase == "STRIKE" and dz < -0.35
        if phase == "STRIKE":
            # Slanted dive tracks 62.5 deg normal (vz = -1.92 * v_xy), so ~1.35 m/s horizontal yields ~2.9 m/s normal impact.
            speed = 1.35 if is_slanted_dive else 2.2
        elif phase == "RETURN":
            speed = min(3.6, max(0.35, 1.8 * distance))
        else:
            speed = 1.2
        if distance < 0.3 and phase == "OBSERVE":
            world_vx = world_vy = 0.0
        elif phase == "STRIKE":
            world_vx = dx / max(distance, 1e-6) * speed
            world_vy = dy / max(distance, 1e-6) * speed
        else:
            scale = min(speed, max(speed * min(distance, 1.5), 0.2)) / max(distance, 1e-6)
            world_vx = dx * scale
            world_vy = dy * scale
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
