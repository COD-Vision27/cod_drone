"""Check the composed marker scene with OpenUSD only."""

from pathlib import Path
from tempfile import TemporaryDirectory

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

from airplan_sim.envs.scene_builder import (
    BASE_SCENE,
    DEFAULT_MISSION,
    MARKER_SCOPE,
    build_nav_scene,
    build_observation_scene,
    build_strike_scene,
)


def test_observation_scene() -> None:
    with TemporaryDirectory() as directory:
        output = Path(directory) / "observation.usda"
        _, layout = build_observation_scene(DEFAULT_MISSION, 17, output)
        stage = Usd.Stage.Open(str(output))
        assert not stage.GetCompositionErrors()
        assert str(stage.GetDefaultPrim().GetPath()) == "/World"
        assert stage.GetPrimAtPath("/World/Field")

        base = Usd.Stage.Open(str(BASE_SCENE))
        transforms = UsdGeom.XformCache()
        drone = stage.GetPrimAtPath("/World/Micro150")
        base_drone = base.GetPrimAtPath("/World/Micro150")
        assert transforms.GetLocalToWorldTransform(drone) == (
            transforms.GetLocalToWorldTransform(base_drone)
        )
        bodies = [
            prim
            for prim in stage.Traverse()
            if prim.HasAPI(UsdPhysics.RigidBodyAPI)
            and prim.GetPath().HasPrefix(drone.GetPath())
        ]
        assert len(bodies) == 1

        markers = tuple(stage.GetPrimAtPath(MARKER_SCOPE).GetChildren())
        actual_variants = []
        for marker, spec in zip(markers, layout.plates, strict=True):
            variants = marker.GetVariantSets()
            team = variants.GetVariantSelection("team")
            digit = variants.GetVariantSelection("digit")
            actual_variants.append((team, digit))
            pose = transforms.GetLocalToWorldTransform(marker)
            assert Gf.IsClose(pose.ExtractTranslation(), Gf.Vec3d(*spec.center_world), 1e-9)
            assert Gf.IsClose(pose.TransformDir(Gf.Vec3d(1, 0, 0)), Gf.Vec3d(*spec.normal_world), 1e-6)
            collision = marker.GetChild("Collision")
            assert collision.HasAPI(UsdPhysics.CollisionAPI)
            assert UsdPhysics.CollisionAPI(collision).GetCollisionEnabledAttr().Get()
            _check_materials(marker, team, digit)
        assert actual_variants == [("red", "3")]


def _check_materials(marker: Usd.Prim, team: str, digit: str) -> None:
    for part in ("LightBarLeft", "LightBarRight"):
        material, _ = UsdShade.MaterialBindingAPI(marker.GetChild(part)).ComputeBoundMaterial()
        shader = material.GetPrim().GetChild("PreviewSurface")
        rgb = shader.GetAttribute("inputs:emissiveColor").Get()
        assert rgb[0 if team == "red" else 2] == 1.0
    material, _ = UsdShade.MaterialBindingAPI(marker.GetChild("DigitDecal")).ComputeBoundMaterial()
    texture = material.GetPrim().GetChild("Texture").GetAttribute("inputs:file").Get()
    assert texture.resolvedPath
    assert Path(texture.resolvedPath).name == f"digit_{digit}.png"


def test_strike_scene() -> None:
    with TemporaryDirectory() as directory:
        output = Path(directory) / "strike.usda"
        path, layout = build_strike_scene(DEFAULT_MISSION, 5, output)
        assert path == output.resolve()
        assert not Usd.Stage.Open(str(path)).GetCompositionErrors()
        stage = Usd.Stage.Open(str(path))
        # Native RMUC2027 base slanted armor is used directly: zero extra armor plates spawned.
        assert not stage.GetPrimAtPath(MARKER_SCOPE).IsValid()
        # Visible non-colliding downward-camera landing marker & heading bar are authored on the dock slot.
        landing_marker = stage.GetPrimAtPath("/World/DockLandingMarker")
        assert landing_marker.IsValid()
        assert landing_marker.GetChild("InnerPad").IsValid()
        assert landing_marker.GetChild("HeadingBar").IsValid()
        assert len(layout.plates) == 1


def test_red_team_and_nav_scene() -> None:
    nav_mission = DEFAULT_MISSION.parent / "a_nav.yaml"
    with TemporaryDirectory() as directory:
        b_red = Path(directory) / "b_red.usda"
        _, layout_b = build_observation_scene(DEFAULT_MISSION, 3, b_red, team="red")
        stage = Usd.Stage.Open(str(b_red))
        assert not stage.GetCompositionErrors()
        pos = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Micro150")).ExtractTranslation()
        assert Gf.IsClose(pos, Gf.Vec3d(*layout_b.drone_start_position_world), 1e-6)
        assert pos[0] < 0.0
        target = stage.GetPrimAtPath(f"{MARKER_SCOPE}/Plate1")
        assert target.GetVariantSets().GetVariantSelection("team") == "blue"

        a_red = Path(directory) / "a_red.usda"
        _, layout_a = build_nav_scene(nav_mission, 2, a_red, team="red")
        stage_a = Usd.Stage.Open(str(a_red))
        assert not stage_a.GetCompositionErrors()
        pos_a = UsdGeom.XformCache().GetLocalToWorldTransform(stage_a.GetPrimAtPath("/World/Micro150")).ExtractTranslation()
        assert Gf.IsClose(pos_a, Gf.Vec3d(*layout_a.drone_start_position_world), 1e-6)


if __name__ == "__main__":
    test_observation_scene()
    test_strike_scene()
    test_red_team_and_nav_scene()
    print("scene_builder tests: OK")
