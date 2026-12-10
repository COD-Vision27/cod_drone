"""Unit tests for mission config loading and validation."""

from __future__ import annotations

import copy
import math
import tempfile
from pathlib import Path

import yaml

from airplan_sim.config.loader import load_mission_config
from airplan_sim.config.schema import DetectorMode, Task
from airplan_sim.core.errors import ConfigError

SIM_ROOT = Path(__file__).resolve().parents[3]
MISSIONS = SIM_ROOT / "config" / "missions"


def _raises(exc, fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def _base_a() -> dict:
    return {
        "task": "A",
        "scene": "a_nav",
        "detector_mode": "sim_ideal",
        "seed_range": [0, 9],
        "assets": {},
        "drone_start": {
            "position_m": [0.0, 0.0, 1.0],
            "yaw_rad": 0.0,
            "mode": "airborne",
        },
        "waypoint": {"position_m": [1.0, 0.0, 1.0]},
        "timeouts": {"episode_s": 10.0},
        "reward": {"profile": "a_v1"},
    }


def _write(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_example_configs() -> None:
    a = load_mission_config(MISSIONS / "a_nav.yaml", SIM_ROOT)
    b = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    c = load_mission_config(MISSIONS / "c_intercept.yaml", SIM_ROOT)
    assert a.task is Task.A and a.waypoint is not None
    assert b.task is Task.B and b.observation is not None
    assert b.observation.standoff_m == 1.55
    assert b.plate is not None and len(b.plate.distractors) == 0
    assert b.plate.pose.tilt_deg == 62.5
    assert c.task is Task.C and c.deflection is not None
    assert c.launch is not None
    assert c.launch.elevation_deg == 42.0
    assert c.launch.drag_cda_m2 == 0.0006
    assert abs(c.launch.position_m[2] - 0.95) < 1e-6
    assert c.detection is not None and c.detection.camera_pitch_deg == 5.0
    assert c.detection.sensor_mode == "tidesense_bearing_stereo"
    assert c.detection.horizontal_fov_deg == 90.0
    assert c.detection.vertical_fov_deg == 62.0
    assert math.isclose(c.detection.stereo_baseline_m, 0.05, abs_tol=1e-9)
    assert math.isclose(c.detection.stereo_max_range_m, 5.5, abs_tol=1e-9)
    assert c.plate is not None and c.plate.pose.tilt_deg == 62.5
    assert b.detector_mode is DetectorMode.SIM_VISION
    assert b.strike is not None and b.strike.contact_surface == "model"
    assert b.strike.control_mode == "pbvs_downward"
    assert c.deflection is not None and c.deflection.contact_surface == "model"


def test_hash_and_asset_resolution() -> None:
    first = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    second = load_mission_config(MISSIONS / "b_strike.yaml", SIM_ROOT)
    assert first.config_hash == second.config_hash
    expected = (SIM_ROOT / "assets" / "armor_am01" / "armor_am01.usdc").resolve()
    assert first.assets["plate_small"] == expected
    required = load_mission_config(
        MISSIONS / "b_strike.yaml", SIM_ROOT, require_assets=True
    )
    assert required.assets["plate_small"].exists()
    assert required.assets["plate_large"].exists()


def test_require_assets() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "assets").mkdir()
        asset = root / "assets" / "dummy.usdc"
        asset.write_text("x", encoding="utf-8")
        data = _base_a()
        data["assets"] = {"dummy": "assets/dummy.usdc"}
        _write(root / "m.yaml", data)
        config = load_mission_config(root / "m.yaml", root, require_assets=True)
        assert config.assets["dummy"] == asset.resolve()
        asset.unlink()
        _raises(
            ConfigError,
            lambda: load_mission_config(root / "m.yaml", root, require_assets=True),
        )


def test_invalid_configs() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "m.yaml"

        data = _base_a()
        del data["timeouts"]
        _write(path, data)
        _raises(ConfigError, lambda: load_mission_config(path, root))

        data = _base_a()
        data["task"] = "D"
        _write(path, data)
        _raises(ConfigError, lambda: load_mission_config(path, root))

        data = _base_a()
        data["detector_mode"] = "vision"
        _write(path, data)
        _raises(ConfigError, lambda: load_mission_config(path, root))

        data = _base_a()
        data["seed_range"] = [9, 0]
        _write(path, data)
        _raises(ConfigError, lambda: load_mission_config(path, root))

        data = _base_a()
        del data["waypoint"]
        _write(path, data)
        _raises(ConfigError, lambda: load_mission_config(path, root))

        data = copy.deepcopy(_base_a())
        data["assets"] = {"bad": "/absolute/path.step"}
        _write(path, data)
        _raises(ConfigError, lambda: load_mission_config(path, root))

        data = copy.deepcopy(_base_a())
        data["assets"] = {"bad": "../outside.step"}
        _write(path, data)
        _raises(ConfigError, lambda: load_mission_config(path, root))


if __name__ == "__main__":
    test_example_configs()
    test_hash_and_asset_resolution()
    test_require_assets()
    test_invalid_configs()
    print("envs.config tests: OK")
