"""Unit tests for Task A reward shaping and safety penalties."""

from __future__ import annotations

import math

from airplan_sim.contracts.events import ControllerEvent, EventType
from airplan_sim.contracts.state import StateEstimate, StateSource
from airplan_sim.training.rewards import AReward, ARewardConfig


def _state(position, now: float = 1.0, *, yaw_rad: float = 0.0, velocity=(0.0, 0.0, 0.0)) -> StateEstimate:
    half = 0.5 * yaw_rad
    return StateEstimate(
        position_world_m=tuple(float(v) for v in position),
        velocity_world_mps=tuple(float(v) for v in velocity),
        orientation_world_xyzw=(0.0, 0.0, math.sin(half), math.cos(half)),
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


def test_task_a_events_and_clearance() -> None:
    reward_fn = AReward(ARewardConfig(potential_weight=1.0, gamma=1.0, potential_scale_m=5.0))
    waypoint = (5.0, 0.0, 1.5)
    reward_fn.reset(_state((0.0, 0.0, 1.5)), waypoint)

    reward, terms = reward_fn.step(
        _state((2.5, 0.0, 1.5)),
        waypoint,
        [_event(EventType.TAKEOFF_COMPLETE)],
        terminated=False,
        min_sector_distance_m=0.4,
        protection_intervened=True,
    )
    assert math.isclose(terms["progress"], 0.5)
    assert math.isclose(terms["takeoff_complete"], 1.0)
    assert terms["clearance"] < 0.0
    assert math.isclose(terms["protection"], -0.15)
    assert math.isclose(reward, sum(terms.values()))

    done_r, done_terms = reward_fn.step(
        _state(waypoint, now=6.0),
        waypoint,
        [_event(EventType.TASK_COMPLETE)],
        terminated=True,
        episode_timeout_s=30.0,
    )
    assert math.isclose(done_terms["task_complete"], 40.0)
    assert done_terms["time_efficiency"] > 0.0
    assert math.isclose(done_r, sum(done_terms.values()))


def test_task_a_hover_gives_negative_reward_and_crash_has_no_progress_exploit() -> None:
    reward_fn = AReward()
    waypoint = (15.0, 0.0, 1.5)
    reward_fn.reset(_state((0.0, 0.0, 1.5)), waypoint)

    # Hovering still (even facing goal) yields net negative per-step return (no hovering exploit).
    step_r, step_terms = reward_fn.step(_state((0.0, 0.0, 1.5), now=0.5), waypoint, [], terminated=False)
    assert math.isclose(step_terms["progress"], 0.0)
    assert step_r < 0.0

    # Crashing far from goal gets zero fake terminal potential bonus.
    crash_r, crash_terms = reward_fn.step(
        _state((0.0, 0.0, 1.5), now=1.0),
        waypoint,
        [_event(EventType.CRASH, now=1.0)],
        terminated=True,
        failure=EventType.CRASH,
    )
    assert math.isclose(crash_terms["progress"], 0.0)
    assert crash_r < -25.0


def test_task_a_shorter_faster_forward_flight_beats_slow_sideways_flight() -> None:
    waypoint = (10.0, 0.0, 1.5)

    def _run_trajectory(yaw_rad: float, steps: int, *, speed_scale: float) -> float:
        fn = AReward()
        fn.reset(_state((0.0, 0.0, 1.5), now=0.0, yaw_rad=yaw_rad), waypoint)
        total = 0.0
        for idx in range(1, steps + 1):
            t = idx * 0.05
            frac = idx / steps
            pos = (10.0 * frac, 0.0, 1.5)
            vel = (2.0 * speed_scale, 0.0, 0.0)
            events = [_event(EventType.TASK_COMPLETE, t)] if idx == steps else []
            r, _ = fn.step(
                _state(pos, now=t, yaw_rad=yaw_rad, velocity=vel),
                waypoint,
                events,
                terminated=(idx == steps),
                episode_timeout_s=30.0,
            )
            total += r
        return total

    fast_forward = _run_trajectory(yaw_rad=0.0, steps=100, speed_scale=1.0)
    slow_sideways = _run_trajectory(yaw_rad=math.pi / 2.0, steps=300, speed_scale=0.33)
    assert fast_forward > slow_sideways + 15.0


def test_task_a_smooth_straight_beats_swaying_and_exempts_near_obstacle() -> None:
    waypoint = (2.0, 0.0, 1.5)
    fn_smooth = AReward()
    fn_sway = AReward()
    st0 = _state((1.1, 0.0, 1.5), now=0.0)
    st1 = _state((1.15, 0.0, 1.5), now=0.05, velocity=(1.0, 0.0, 0.0))
    fn_smooth.reset(st0, waypoint)
    fn_sway.reset(st0, waypoint)

    r_smooth, t_smooth = fn_smooth.step(
        st1,
        waypoint,
        [],
        terminated=False,
        min_sector_distance_m=2.5,
        executed_action=(0.8, 0.0, 0.0),
        prev_executed_action=(0.8, 0.0, 0.0),
    )
    r_sway, t_sway = fn_sway.step(
        st1,
        waypoint,
        [],
        terminated=False,
        min_sector_distance_m=2.5,
        executed_action=(0.8, 0.4, 0.5),
        prev_executed_action=(0.8, -0.4, -0.5),
    )
    assert math.isclose(t_smooth["action_smoothness"], 0.0)
    assert math.isclose(t_smooth["action_effort"], 0.0)
    assert t_sway["action_smoothness"] < -0.05
    assert t_sway["action_effort"] < -0.01
    assert r_smooth > r_sway + 0.08

    # Near an obstacle (< 1.1m), action_effort is exempted so avoidance is not suppressed.
    fn_obs = AReward()
    fn_obs.reset(st0, waypoint)
    _, t_obs = fn_obs.step(
        st1,
        waypoint,
        [],
        terminated=False,
        min_sector_distance_m=0.9,
        executed_action=(0.3, 0.6, 0.4),
        prev_executed_action=(0.3, 0.6, 0.4),
    )
    assert "action_effort" not in t_obs

    # Stationary zero action still yields negative reward (no hover exploit).
    fn_hover = AReward()
    fn_hover.reset(st0, waypoint)
    r_hover, _ = fn_hover.step(
        st0,
        waypoint,
        [],
        terminated=False,
        executed_action=(0.0, 0.0, 0.0),
        prev_executed_action=(0.0, 0.0, 0.0),
    )
    assert r_hover < 0.0


def test_task_a_penalizes_high_speed_surge_when_facing_away() -> None:
    waypoint = (-5.0, 0.0, 1.5)
    fn_pivot = AReward()
    fn_surge = AReward()
    st0 = _state((0.0, 0.0, 1.5), now=0.0, yaw_rad=0.0)
    fn_pivot.reset(st0, waypoint)
    fn_surge.reset(st0, waypoint)

    # Facing +x while goal is at -x (cos_err = -1.0): surging forward is penalized vs pivoting in place.
    _, t_pivot = fn_pivot.step(
        _state((0.0, 0.0, 1.5), now=0.05, yaw_rad=0.0, velocity=(0.0, 0.0, 0.0)),
        waypoint,
        [],
        terminated=False,
        min_sector_distance_m=2.5,
    )
    _, t_surge = fn_surge.step(
        _state((0.1, 0.0, 1.5), now=0.05, yaw_rad=0.0, velocity=(2.0, 0.0, 0.0)),
        waypoint,
        [],
        terminated=False,
        min_sector_distance_m=2.5,
    )
    assert "wrong_way_speed" not in t_pivot
    assert t_surge["wrong_way_speed"] < -0.20


def test_task_a_forward_cone_overspeed_penalty_and_turn_exemption() -> None:
    waypoint = (8.0, 0.0, 1.5)
    st0 = _state((0.0, 0.0, 1.5), now=0.0, yaw_rad=0.0)
    st_fast = _state((0.15, 0.0, 1.5), now=0.05, yaw_rad=0.0, velocity=(3.6, 0.0, 0.0))
    st_slow = _state((0.05, 0.0, 1.5), now=0.05, yaw_rad=0.0, velocity=(1.2, 0.0, 0.0))

    # Obstacle dead ahead at 1.8 m: charging at 3.6 m/s incurs fwd_overspeed; curving/turning is exempted.
    fn_fast = AReward()
    fn_fast.reset(st0, waypoint)
    _, t_fast = fn_fast.step(
        st_fast,
        waypoint,
        [],
        terminated=False,
        min_sector_distance_m=1.8,
        min_fwd_sector_distance_m=1.8,
        executed_action=(1.0, 0.6, 0.7),
        prev_executed_action=(1.0, 0.6, 0.7),
    )
    assert t_fast["fwd_overspeed"] < -0.45
    assert "action_effort" not in t_fast
    assert "heading_sin_penalty" not in t_fast

    # Slowing down below v_safe (~1.85 m/s at 1.8 m) incurs zero fwd_overspeed.
    fn_slow = AReward()
    fn_slow.reset(st0, waypoint)
    _, t_slow = fn_slow.step(
        st_slow,
        waypoint,
        [],
        terminated=False,
        min_sector_distance_m=1.8,
        min_fwd_sector_distance_m=1.8,
    )
    assert "fwd_overspeed" not in t_slow
