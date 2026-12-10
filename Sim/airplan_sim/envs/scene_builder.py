"""Compose RMUC mission scenes (A/B/C, red/blue) using OpenUSD."""

from __future__ import annotations

from math import asin, atan2, degrees, isclose
from os.path import relpath
from pathlib import Path
from tempfile import NamedTemporaryFile

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

from airplan_sim.config.loader import load_mission_config
from airplan_sim.config.schema import MissionConfig, Task
from airplan_sim.envs.scenario import PlatePlacement, ScenarioGenerator, ScenarioLayout

SIM_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MISSION = SIM_ROOT / "config/missions/b_strike.yaml"
SCENE_DIR = SIM_ROOT / "assets/scenes"
BASE_SCENE = SCENE_DIR / "micro150_rmuc2027_field.usda"
MARKER_SCOPE = "/World/ObservationMarkers"


def build_nav_scene(
    config_path: Path,
    seed: int,
    output: Path | None = None,
    *,
    team: str | None = None,
) -> tuple[Path, ScenarioLayout]:
    """Build a Task A navigation scene for the requested seed and team."""
    config = load_mission_config(config_path, SIM_ROOT, require_assets=False)
    if config.task is not Task.A:
        raise ValueError("The nav scene requires a task A configuration.")
    layout = ScenarioGenerator(config).generate(seed, team=team)
    suffix = f"_{layout.team}" if team is not None else ""
    output = (output or SCENE_DIR / f"a_nav_seed{seed}{suffix}.usda").resolve()
    return _compose_scene(config, layout, output), layout


def build_observation_scene(
    config_path: Path,
    seed: int,
    output: Path | None = None,
    *,
    team: str | None = None,
) -> tuple[Path, ScenarioLayout]:
    """Write a relocatable USD scene and return its path and source layout."""
    config = load_mission_config(config_path, SIM_ROOT, require_assets=True)
    if config.task is not Task.B:
        raise ValueError("The marker scene requires a task B configuration.")
    layout = ScenarioGenerator(config).generate(seed, team=team)
    suffix = f"_{layout.team}" if team is not None else ""
    output = (output or SCENE_DIR / f"b_observation_seed{seed}{suffix}.usda").resolve()
    return _compose_scene(config, layout, output), layout


def build_strike_scene(
    config_path: Path,
    seed: int,
    output: Path | None = None,
    *,
    team: str | None = None,
) -> tuple[Path, ScenarioLayout]:
    """Build a Task B strike scene using the native RMUC2027 slanted base armor (no extra plates)
    plus a non-colliding visual landing marker on the dock takeoff slot."""
    config = load_mission_config(config_path, SIM_ROOT, require_assets=False)
    if config.task is not Task.B:
        raise ValueError("The strike scene requires a task B configuration.")
    layout = ScenarioGenerator(config).generate(seed, team=team)
    suffix = f"_{layout.team}" if team is not None else ""
    output = (output or SCENE_DIR / f"b_strike_seed{seed}{suffix}.usda").resolve()
    return _compose_scene(
        config,
        layout,
        output,
        spawn_plate_markers=False,
        add_landing_marker=True,
    ), layout


def build_c_scene(
    config_path: Path,
    seed: int,
    output: Path | None = None,
    *,
    team: str | None = None,
) -> tuple[Path, ScenarioLayout]:
    """Compose the protected plate, the displaced drone and the dart launcher."""
    config = load_mission_config(config_path, SIM_ROOT, require_assets=True)
    if config.task is not Task.C:
        raise ValueError("The C scene requires a task C configuration.")
    if config.launch is None or config.plate is None:
        raise ValueError("The C scene requires launch and plate configuration.")
    layout = ScenarioGenerator(config).generate(seed, team=team)
    suffix = f"_{layout.team}" if team is not None else ""
    output = (output or SCENE_DIR / f"c_intercept_seed{seed}{suffix}.usda").resolve()
    return _compose_scene(
        config,
        layout,
        output,
        spawn_plate_markers=False,
        add_landing_marker=True,
    ), layout


def _compose_scene(
    config: MissionConfig,
    layout: ScenarioLayout,
    output: Path,
    *,
    spawn_plate_markers: bool = True,
    add_landing_marker: bool = False,
) -> Path:
    if output.suffix != ".usda" or output == BASE_SCENE:
        raise ValueError("Choose a separate .usda output for the composed scene.")

    base = Usd.Stage.Open(str(BASE_SCENE))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(suffix=".usda", dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        stage = Usd.Stage.CreateNew(str(temporary))
        layer = stage.GetRootLayer()
        layer.subLayerPaths = [relpath(BASE_SCENE, output.parent)]
        stage.SetDefaultPrim(stage.GetPrimAtPath(base.GetDefaultPrim().GetPath()))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(base))
        UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(base))
        UsdPhysics.SetStageKilogramsPerUnit(stage, UsdPhysics.GetStageKilogramsPerUnit(base))

        if spawn_plate_markers and layout.plates:
            UsdGeom.Scope.Define(stage, MARKER_SCOPE)
            for index, plate in enumerate(layout.plates, start=1):
                asset = config.assets[f"plate_{plate.size_class}"]
                _add_marker(stage, f"{MARKER_SCOPE}/Plate{index}", plate, output.parent, asset)

        if add_landing_marker:
            _add_dock_landing_marker(
                stage,
                "/World/DockLandingMarker",
                layout.drone_start_position_world,
                layout.drone_start_yaw_rad,
            )

        _apply_drone_start(stage, layout)

        if layout.task is Task.C:
            # PhysxSchema is provided by the Kit USD runtime, not bare conda pxr.
            from pxr import PhysxSchema

            if layout.dart_launch_world is None or layout.dart_velocity_world is None:
                raise ValueError("The C layout has no dart launch.")
            dart_asset = config.assets["dart"]
            dart = UsdGeom.Xform.Define(stage, "/World/Dart")
            if not dart.GetPrim().GetReferences().AddReference(
                relpath(dart_asset, output.parent)
            ):
                raise ValueError(f"Unable to reference dart asset {dart_asset}.")
            dart_xform = UsdGeom.Xformable(dart.GetPrim())
            _set_translate(dart_xform, Gf.Vec3d(*layout.dart_launch_world))
            velocity = Gf.Vec3d(*layout.dart_velocity_world)
            unit = velocity.GetNormalized()
            orient = Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), unit)
            _set_orient(dart_xform, orient.GetQuaternion())
            # The dart flies ballistically straight until its first contact.
            dart_body_api = PhysxSchema.PhysxRigidBodyAPI.Apply(dart.GetPrim())
            dart_body_api.GetDisableGravityAttr().Set(True)
            # Author realistic RMUC dart mass from config (overrides USD asset default) and bind
            # a compliant low-restitution physics material (TPU/foam guard + nylon fins).
            dart_mass_kg = (
                float(config.launch.dart_mass_kg) if config.launch is not None else 0.15
            )
            dart_mass_api = UsdPhysics.MassAPI.Apply(dart.GetPrim())
            dart_mass_api.CreateMassAttr(dart_mass_kg)
            from pxr import UsdShade

            dart_mat_prim = stage.DefinePrim("/World/PhysicsMaterials/DartCompliantMat", "Material")
            mat_api = UsdPhysics.MaterialAPI.Apply(dart_mat_prim)
            mat_api.CreateRestitutionAttr(0.15)
            mat_api.CreateStaticFrictionAttr(0.20)
            mat_api.CreateDynamicFrictionAttr(0.18)
            UsdShade.MaterialBindingAPI.Apply(dart.GetPrim()).Bind(
                UsdShade.Material(dart_mat_prim),
                UsdShade.Tokens.strongerThanDescendants,
                "physics",
            )

        if stage.GetCompositionErrors():
            raise RuntimeError(f"USD composition failed for {output}.")
        layer.Save()
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def _apply_drone_start(stage: Usd.Stage, layout: ScenarioLayout) -> None:
    drone_prim = stage.GetPrimAtPath("/World/Micro150")
    if not drone_prim:
        raise ValueError("The base scene has no /World/Micro150 prim.")
    cache = UsdGeom.XformCache()
    current = cache.GetLocalToWorldTransform(drone_prim)
    cur_pos = current.ExtractTranslation()
    cur_fwd = current.TransformDir(Gf.Vec3d(1.0, 0.0, 0.0))
    cur_yaw = atan2(float(cur_fwd[1]), float(cur_fwd[0]))
    target_pos = Gf.Vec3d(*layout.drone_start_position_world)
    target_yaw = float(layout.drone_start_yaw_rad)
    # Preserve exact BASE_SCENE xform matrix when already at the authored dock slot.
    if (
        Gf.IsClose(cur_pos, target_pos, 1e-6)
        and isclose(cur_yaw, target_yaw, abs_tol=1e-6)
    ):
        return
    drone_xform = UsdGeom.Xformable(drone_prim)
    _set_translate(drone_xform, target_pos)
    _set_orient(
        drone_xform,
        Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), degrees(target_yaw)).GetQuaternion(),
    )


def _set_translate(xform: UsdGeom.Xformable, value: Gf.Vec3d) -> None:
    """Set a translate op already authored by a reference/sublayer."""
    op = next(
        (
            op
            for op in xform.GetOrderedXformOps()
            if op.GetOpType() is UsdGeom.XformOp.TypeTranslate
        ),
        None,
    )
    if op is not None:
        op.Set(value)
        return
    attribute = xform.GetPrim().GetAttribute("xformOp:translate")
    if attribute:
        attribute.Set(value)
        return
    xform.AddTranslateOp().Set(value)


def _set_orient(xform: UsdGeom.Xformable, quaternion: Gf.Quatd) -> None:
    imaginary = quaternion.GetImaginary()
    value = Gf.Quatf(
        float(quaternion.GetReal()),
        Gf.Vec3f(
            float(imaginary[0]),
            float(imaginary[1]),
            float(imaginary[2]),
        ),
    )
    op = next(
        (
            op
            for op in xform.GetOrderedXformOps()
            if op.GetOpType() is UsdGeom.XformOp.TypeOrient
        ),
        None,
    )
    if op is not None:
        op.Set(value)
        return
    attribute = xform.GetPrim().GetAttribute("xformOp:orient")
    if attribute:
        attribute.Set(value)
        return
    xform.AddOrientOp().Set(value)


def _add_marker(
    stage: Usd.Stage, path: str, plate: PlatePlacement, directory: Path, asset: Path,
) -> None:
    xform = UsdGeom.Xform.Define(stage, path)
    prim = xform.GetPrim()
    if not prim.GetReferences().AddReference(relpath(asset, directory)):
        raise ValueError(f"Unable to reference marker asset {asset}.")

    normal_x, normal_y, normal_z = plate.normal_world
    xform.AddTranslateOp().Set(Gf.Vec3d(*plate.center_world))
    xform.AddRotateZOp().Set(degrees(atan2(normal_y, normal_x)))
    if not isclose(normal_z, 0.0, abs_tol=1e-6):
        clamped_z = max(-1.0, min(1.0, float(normal_z)))
        xform.AddRotateYOp().Set(-degrees(asin(clamped_z)))

    for name, value in (("team", plate.team), ("digit", str(plate.plate_id))):
        variant = prim.GetVariantSets().GetVariantSet(name)
        if value not in variant.GetVariantNames() or not variant.SetVariantSelection(value):
            raise ValueError(f"Marker {path} does not support {name}={value}.")

    # Direct bindings in the source USDC are stronger than its variant opinions.
    team_material = f"Team{plate.team.title()}"
    digit_material = f"Digit{plate.plate_id}"
    for part, look in (
        ("LightBarLeft", team_material),
        ("LightBarRight", team_material),
        ("DigitDecal", digit_material),
    ):
        geometry = prim.GetChild(part)
        material = UsdShade.Material.Get(stage, f"{path}/Looks/{look}")
        if not geometry or not material:
            raise ValueError(f"Marker {path} is missing {part} or material {look}.")
        UsdShade.MaterialBindingAPI.Apply(geometry).Bind(material)


def _add_dock_landing_marker(
    stage: Usd.Stage,
    path: str,
    takeoff_pos: tuple[float, float, float],
    takeoff_yaw_rad: float,
) -> None:
    """Place a non-colliding high-contrast visual landing fiducial + heading arrow on the dock slot."""
    xform = UsdGeom.Xform.Define(stage, path)
    # Rest 2 mm above the dock slot surface (drone COM is ~25.75 mm above dock surface 1.76 m).
    pad_z = float(takeoff_pos[2]) - 0.024
    xform.AddTranslateOp().Set(Gf.Vec3d(float(takeoff_pos[0]), float(takeoff_pos[1]), pad_z))
    xform.AddRotateZOp().Set(degrees(float(takeoff_yaw_rad)))

    # Outer dark border square (0.18 m x 0.18 m x 2 mm)
    outer = UsdGeom.Cube.Define(stage, f"{path}/OuterBorder")
    outer.CreateSizeAttr(1.0)
    outer.AddScaleOp().Set(Gf.Vec3f(0.18, 0.18, 0.002))
    outer.CreateDisplayColorAttr([Gf.Vec3f(0.08, 0.08, 0.08)])

    # Inner bright white fiducial square (0.14 m x 0.14 m x 2.5 mm)
    inner = UsdGeom.Cube.Define(stage, f"{path}/InnerPad")
    inner.CreateSizeAttr(1.0)
    inner.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0005))
    inner.AddScaleOp().Set(Gf.Vec3f(0.14, 0.14, 0.002))
    inner.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.97, 1.0)])

    # Bright green forward heading bar (+X in marker frame == takeoff_yaw_rad)
    arrow = UsdGeom.Cube.Define(stage, f"{path}/HeadingBar")
    arrow.CreateSizeAttr(1.0)
    arrow.AddTranslateOp().Set(Gf.Vec3d(0.035, 0.0, 0.0012))
    arrow.AddScaleOp().Set(Gf.Vec3f(0.06, 0.028, 0.002))
    arrow.CreateDisplayColorAttr([Gf.Vec3f(0.05, 0.92, 0.35)])

    # Center crosshair dot
    dot = UsdGeom.Cube.Define(stage, f"{path}/CenterDot")
    dot.CreateSizeAttr(1.0)
    dot.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0014))
    dot.AddScaleOp().Set(Gf.Vec3f(0.028, 0.028, 0.002))
    dot.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.15, 0.25)])
