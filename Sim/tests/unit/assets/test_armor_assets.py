"""Validate armor asset USD structure and metadata."""

from __future__ import annotations

from pathlib import Path

import yaml
from pxr import Usd, UsdGeom, UsdPhysics

SIM_ROOT = Path(__file__).resolve().parents[3]
ASSETS = SIM_ROOT / "assets"
CONFIG = SIM_ROOT / "config" / "assets"


def _check(model: str, width: float, height: float) -> None:
    config_path = CONFIG / f"armor_{model}.yaml"
    with config_path.open(encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    assert config["asset"] == f"armor_{model}"
    assert tuple(config["dimensions_m"]["hit_rect"]) == (
        0.135 if model == "am01" else 0.230,
        0.125 if model == "am01" else 0.127,
    )
    usd_path = SIM_ROOT / config["usd_path"]
    assert usd_path.exists(), usd_path
    mesh_path = SIM_ROOT / config["mesh"]
    assert mesh_path.exists(), mesh_path
    for digit in (1, 2, 3, 4, 5):
        assert (ASSETS / f"armor_{model}" / "textures" / f"digit_{digit}.png").exists()

    stage = Usd.Stage.Open(str(usd_path))
    root_prim = stage.GetDefaultPrim()
    assert root_prim.GetName() == f"armor_{model}"
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert set(root_prim.GetVariantSets().GetNames()) == {"team", "digit"}
    assert root_prim.GetVariantSets().GetVariantSet("digit").GetVariantSelection() == "1"
    assert root_prim.GetVariantSets().GetVariantSet("team").GetVariantSelection() == "red"

    for name in ("Geometry", "FrontPanel", "LightBarLeft", "LightBarRight", "DigitDecal"):
        assert stage.GetPrimAtPath(f"/armor_{model}/{name}").IsValid(), name
    geometry = UsdGeom.Mesh(stage.GetPrimAtPath(f"/armor_{model}/Geometry"))
    assert len(geometry.GetPointsAttr().Get()) > 0
    extent = geometry.GetExtentAttr().Get()
    assert float(extent[1][0]) <= 1e-6
    assert abs(float(extent[1][1]) - float(extent[0][1]) - width) <= 1e-4
    assert abs(float(extent[1][2]) - float(extent[0][2])) >= height - 1e-4

    decal = stage.GetPrimAtPath(f"/armor_{model}/DigitDecal")
    assert decal.GetAttribute("primvars:st").IsValid()

    collision = stage.GetPrimAtPath(f"/armor_{model}/Collision")
    assert collision.HasAPI("PhysicsCollisionAPI")
    assert UsdGeom.Imageable(collision).GetPurposeAttr().Get() == "proxy"


def test_armor_am01() -> None:
    _check("am01", 0.141, 0.125)


def test_armor_am11() -> None:
    _check("am11", 0.236, 0.127)


if __name__ == "__main__":
    test_armor_am01()
    test_armor_am11()
    print("assets.armor tests: OK")
