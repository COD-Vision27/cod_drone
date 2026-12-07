"""Unit tests for task B reward terms."""

from __future__ import annotations

import math

from airplan_sim.contracts.events import ControllerEvent, EventType
from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.training.rewards import BReward, BRewardConfig


def _state(position, now: float = 1.0) -> StateEstimate:
    return StateEstimate(
        position_world_m=tuple(float(v) for v in position),
        velocity_world_mps=(0.0, 0.0, 0.0),
        orientation_world_xyzw=(0.0, 0.0, 0.0, 1.0),
        angular_velocity_body_rad_s=(0.0, 0.0, 0.0),
        height_world_z_m=position[2],
        height_agl_down_tof_m=None,
        height_valid=False,
        position_precision_m=0.1,
        velocity_precision_mps=0.05,
        source=StateSource.SIM_IDEAL,
        capture_time_s=now,
        arrival_time_s=now,
        use_time_s=now,
        frame_id=0,
        reset_counter=0,
        validity=True,
    )


def _event(event: EventType, now: float = 1.0) -> ControllerEvent:
    return ControllerEvent(event=event, payload={}, t_s=now)


def test_event_terms_and_sum() -> None:
    reward_fn = BReward()
    state = _state((0.0, 0.0, 1.0))
    waypoint = (0.0, 0.0, 1.0)
    reward_fn.reset(state, waypoint)
    events = [
        _event(EventType.RECOGNITION_CONFIRMED),
        _event(EventType.STRIKE_VALID),
        _event(EventType.RECOVERY_OK),
        _event(EventType.RETURN_REACHED),
        _event(EventType.LANDED),
    ]
    reward, terms = reward_fn.step(state, waypoint, events, terminated=True)
    assert math.isclose(terms["recognition_confirmed"], 5.0)
    assert math.isclose(terms["strike_valid"], 30.0)
    assert math.isclose(terms["recovery_ok"], 10.0)
    assert math.isclose(terms["return_reached"], 15.0)
    assert math.isclose(terms["landed"], 40.0)
    assert math.isclose(terms["step"], -0.04)
    assert math.isclose(reward, sum(terms.values()))


def test_progress_and_step_penalty() -> None:
    reward_fn = BReward(BRewardConfig(potential_weight=1.0, gamma=1.0))
    start = _state((5.0, 0.0, 1.0))
    waypoint = (0.0, 0.0, 1.0)
    reward_fn.reset(start, waypoint)
    closer = _state((0.0, 0.0, 1.0))
    reward, terms = reward_fn.step(closer, waypoint, [], terminated=False)
    assert terms["progress"] > 0.0
    assert math.isclose(terms["step"], -0.04)
    assert math.isclose(reward, sum(terms.values()))


def test_b_reward_has_no_hover_hack_or_waypoint_jump_cliff() -> None:
    reward_fn = BReward()
    far_state = _state((12.5, 0.0, 1.3))
    waypoint_a = (0.0, 0.0, 1.3)
    reward_fn.reset(far_state, waypoint_a)
    # Hovering 12.5 m away must NEVER produce positive net reward (fixes old gamma=0.99 bug).
    rew_hover, terms_hover = reward_fn.step(far_state, waypoint_a, [], terminated=False, phase="RECOVER")
    assert terms_hover["progress"] == 0.0
    assert rew_hover < 0.0

    # Switching waypoint across a phase transition (e.g. STRIKE -> RETURN) must not inject an artificial cliff.
    waypoint_b = (-11.0, 0.0, 2.04)
    _, terms_jump = reward_fn.step(far_state, waypoint_b, [], terminated=False, phase="RETURN")
    assert terms_jump["progress"] == 0.0


if __name__ == "__main__":
    test_event_terms_and_sum()
    test_progress_and_step_penalty()
    print("training.rewards tests: OK")
