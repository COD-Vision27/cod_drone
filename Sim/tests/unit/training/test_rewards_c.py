"""Unit tests for task C contact-quality reward shaping."""

from __future__ import annotations

import math

from airplan_sim.contracts.events import ControllerEvent, EventType
from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.training.rewards import CReward


def _state() -> StateEstimate:
    return StateEstimate(
        position_world_m=(0.0, 0.0, 1.0),
        velocity_world_mps=(0.0, 0.0, 0.0),
        orientation_world_xyzw=(0.0, 0.0, 0.0, 1.0),
        angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
        height_world_z_m=1.0,
        height_agl_down_tof_m=None,
        height_valid=False,
        position_precision_m=0.1,
        velocity_precision_mps=0.05,
        source=StateSource.SIM_IDEAL,
        capture_time_s=1.0,
        arrival_time_s=1.0,
        use_time_s=1.0,
        frame_id=0,
        reset_counter=0,
        validity=True,
    )


def test_contact_side_bonus_and_impact_penalty() -> None:
    reward_fn = CReward()
    state = _state()
    waypoint = (0.0, 0.0, 1.0)
    reward_fn.reset(state, waypoint)
    event = ControllerEvent(
        EventType.DART_CONTACT,
        {
            "relative_velocity": (1.0, 0.0, 0.0),
            "side_ratio": 0.6,
            "contact_normal": (1.0, 0.0, 0.0),
            "pre_contact_hover_s": 0.0,
            "impact_tilt_deg": 10.0,
            "impact_angular_speed_rad_s": 1.0,
        },
        1.0,
    )
    reward, terms = reward_fn.step(state, waypoint, [event], terminated=False)
    assert math.isclose(terms["contact_side_ratio"], 3.0)
    assert math.isclose(terms["contact_impact"], -0.7)
    assert math.isclose(reward, sum(terms.values()))


if __name__ == "__main__":
    test_contact_side_bonus_and_impact_penalty()
    print("training.rewards C tests: OK")
