"""Unit tests for event envelopes and schema alignment."""

from __future__ import annotations

from pathlib import Path

import yaml

from airplan_sim.contracts.events import (
    EVENT_PAYLOAD_KEYS,
    TERMINATED_EVENTS,
    TRUNCATED_EVENTS,
    Event,
    EventType,
)
from airplan_sim.core.errors import ContractError

SIM_ROOT = Path(__file__).resolve().parents[3]


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def _event(event: EventType, payload: dict, **overrides) -> Event:
    values = dict(
        episode_id="ep-1",
        t_s=1.25,
        frame_id=4,
        task="B",
        phase="STRIKE",
        mode="STRIKE",
        event=event,
        payload=payload,
        config_hash="cfg",
        schema_id="obs_v2",
        policy_hash="policy",
    )
    values.update(overrides)
    return Event(**values)


def test_event_serialization() -> None:
    event = _event(
        EventType.STRIKE_CONTACT,
        {
            "relative_velocity": (0.0, 0.0, -2.5),
            "normal_speed": 2.5,
            "incidence_angle": 0.1,
            "contact_point": (0.0, 0.0, 1.0),
            "impulse": 0.2,
        },
        protection_reason=None,
    )
    data = event.to_dict()
    assert data["event"] == "STRIKE_CONTACT"
    assert data["payload"]["normal_speed"] == 2.5
    assert "protection_reason" not in data
    assert not event.is_terminated()
    assert not event.is_truncated()


def test_missing_payload_key() -> None:
    _raises(
        ContractError,
        lambda: _event(
            EventType.STRIKE_CONTACT,
            {
                "relative_velocity": (0.0, 0.0, 0.0),
                "normal_speed": 2.0,
                "incidence_angle": 0.0,
                "contact_point": (0.0, 0.0, 0.0),
            },
        ),
    )


def test_termination_classification() -> None:
    invalid = _event(
        EventType.STRIKE_INVALID,
        {"failed_checks": ["angle"], "measured_speed": 1.0, "measured_incidence": 30.0},
    )
    assert invalid.is_terminated()
    timeout = _event(EventType.TIME_LIMIT, {"limit_s": 10.0, "phase": "RETURN"})
    assert timeout.is_truncated()


def test_types_and_payloads_match_yaml() -> None:
    with (SIM_ROOT / "schemas" / "events.yaml").open(encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    assert set(doc["types"]) == {event.value for event in EventType}
    assert set(EVENT_PAYLOAD_KEYS) == set(EventType)
    for event_type, keys in EVENT_PAYLOAD_KEYS.items():
        assert list(keys) == doc["types"][event_type.value]["payload"]
    assert TERMINATED_EVENTS == {
        EventType(name) for name in doc["termination"]["terminated"]
    }
    assert TRUNCATED_EVENTS == {EventType(name) for name in doc["termination"]["truncated"]}


if __name__ == "__main__":
    test_event_serialization()
    test_missing_payload_key()
    test_termination_classification()
    test_types_and_payloads_match_yaml()
    print("contracts.events tests: OK")
