"""Validate Sim/schemas/*.yaml (Step 0).

Run directly:
    cd Sim && python tests/unit/test_schemas.py
Or with pytest:
    cd Sim && pytest tests/unit/test_schemas.py
"""

from __future__ import annotations

from pathlib import Path

import yaml

SIM_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS = SIM_ROOT / "schemas"


def _load(name: str) -> dict:
    with (SCHEMAS / name).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _check_segments(doc: dict, start: int, end: int) -> None:
    covered: list[int] = []
    for seg in doc["segments"]:
        lo, hi = seg["range"]
        assert lo <= hi, f"{seg['name']}: invalid range"
        count = int(seg.get("count", hi - lo + 1))
        assert count == hi - lo + 1, f"{seg['name']}: count {count} != {hi - lo + 1}"
        fields = seg.get("fields", [])
        field_total = sum(int(field.get("count", 1)) for field in fields)
        assert field_total == count, f"{seg['name']}: fields cover {field_total} != {count}"
        covered.extend(range(lo, hi + 1))
    assert covered == list(range(start, end + 1)), "segments must cover exactly the stated range"


def test_v1_layout() -> None:
    doc = _load("observation_v1.yaml")
    assert doc["schema"] == "observation_v1"
    assert doc["version"] == 1
    assert doc["size"] == 100
    assert doc["status"] == "frozen"
    _check_segments(doc, 0, 99)
    names = {seg["name"] for seg in doc["segments"]}
    expected = {
        "target",
        "ego_motion",
        "height",
        "executed_actions",
        "health",
        "precision",
        "sector_distances",
        "sector_valid",
        "closure_speeds",
        "closure_valid",
    }
    assert names == expected, f"unexpected v1 segments: {names ^ expected}"


def test_v2_layout() -> None:
    doc = _load("observation_v2.yaml")
    assert doc["schema"] == "observation_v2"
    assert doc["version"] == 2
    assert doc["size"] == 128
    assert doc["base"]["schema"] == "observation_v1"
    assert doc["base"]["size"] == 100
    _check_segments(doc, 100, 127)
    names = {seg["name"] for seg in doc["segments"]}
    expected = {
        "plate_relative_position",
        "plate_normal",
        "plate_tracking",
        "dart_relative_position",
        "dart_relative_velocity",
        "dart_tracking",
        "mission_phase_onehot",
        "engagement",
    }
    assert names == expected, f"unexpected v2 segments: {names ^ expected}"
    phase = next(seg for seg in doc["segments"] if seg["name"] == "mission_phase_onehot")
    assert set(phase["mapping"]) == {"B", "C"}
    assert len(phase["mapping"]["B"]) == 4
    assert len(phase["mapping"]["C"]) == 4
    ranges = doc["normalization_ranges"]
    for key in ("R_plate_m", "R_dart_m", "V_dart_mps", "T_ttc_s", "age_scale_s"):
        assert key in ranges, f"missing normalization range {key}"


def test_action_contract() -> None:
    doc = _load("action.yaml")
    assert doc["schema"] == "action"
    assert doc["size"] == 3
    assert len(doc["fields"]) == 3
    modes = doc["modes"]
    assert set(modes) == {
        "NAV_TRAIN",
        "NAV_FLIGHT",
        "OBSERVE",
        "STRIKE",
        "INTERCEPT",
        "RECOVER",
        "RETURN",
    }
    assert modes["NAV_FLIGHT"]["v_fwd_max_mps"] == 0.5
    assert modes["NAV_FLIGHT"]["v_lat_max_mps"] == 0.25
    assert modes["NAV_FLIGHT"]["v_combined_max_mps"] == 0.5
    assert doc["flight_first"]["vertical_speed_max_mps"] == 0.25


def test_state_reports_events() -> None:
    state = _load("state.yaml")
    for key in (
        "position_world_m",
        "velocity_world_mps",
        "orientation_world_xyzw",
        "angular_velocity_body_rad_s",
        "height_world_z_m",
        "height_agl_down_tof_m",
        "height_valid",
        "position_precision_m",
        "velocity_precision_mps",
        "source",
        "capture_time_s",
        "arrival_time_s",
        "use_time_s",
        "frame_id",
        "reset_counter",
        "validity",
    ):
        assert key in state["fields"], f"state missing {key}"

    reports = _load("reports.yaml")
    for key in ("plate_report", "dart_report", "pose_health", "observer_output"):
        assert key in reports
    for key in (
        "plate_id",
        "team",
        "size_class",
        "position_world",
        "normal_world",
        "confidence",
        "capture_time_s",
        "valid",
        "source",
    ):
        assert key in reports["plate_report"]["fields"], f"plate_report missing {key}"

    events = _load("events.yaml")
    for key in (
        "episode_id",
        "t_s",
        "frame_id",
        "task",
        "phase",
        "mode",
        "event",
        "payload",
        "config_hash",
        "schema_id",
        "policy_hash",
    ):
        assert key in events["envelope"]["required"], f"event envelope missing {key}"
    for key in (
        "STRIKE_CONTACT",
        "DART_CONTACT",
        "DART_DEFLECTED",
        "PLATE_HIT",
        "DEADLINE_EXCEEDED",
        "TRAIN_STEP_LIMIT",
    ):
        assert key in events["types"], f"events missing {key}"
    assert set(events["termination"]["truncated"]) == {"TIME_LIMIT", "TRAIN_STEP_LIMIT"}
    for group in ("terminated", "truncated"):
        for name in events["termination"][group]:
            assert name in events["types"], f"termination {name} missing an event type"


if __name__ == "__main__":
    test_v1_layout()
    test_v2_layout()
    test_action_contract()
    test_state_reports_events()
    print("schema tests: OK")
