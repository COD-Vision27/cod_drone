"""Load a USD quadrotor and inspect its PhysX mass properties."""

from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RotorConfig:
    prim: str
    spin: str


@dataclass(frozen=True)
class AirframeConfig:
    usd_path: Path
    rotors: dict[str, RotorConfig]
    variants: dict[str, str]
    expected_mass_kg: float | None


def read_airframe_config(path: Path) -> AirframeConfig:

    with path.open(encoding="utf-8") as stream:
        try:
            settings = yaml.safe_load(stream)
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(settings, dict):
        raise ValueError("The airframe configuration must be a YAML mapping.")


    entry = settings.get("usd_path")
    if not isinstance(entry, str) or not entry.strip():
        raise ValueError("Set usd_path to the entry file of the imported USD asset.")
    usd_path = (path.parent / entry).resolve()
    if not usd_path.is_file():
        raise ValueError(f"USD asset file not found: {usd_path}")


    rotor_settings = settings.get("rotors")
    if not isinstance(rotor_settings, dict) or len(rotor_settings) != 4:
        raise ValueError("Configure exactly four named rotors.")
    rotors = {}
    for name, rotor in rotor_settings.items():
        if not isinstance(name, str) or not name or not isinstance(rotor, dict):
            raise ValueError("Each rotor must have a name and a configuration mapping.")
        prim = rotor.get("prim")
        spin = rotor.get("spin")
        if not isinstance(prim, str) or not prim or prim.startswith("/"):
            raise ValueError(f"Set rotors.{name}.prim to a path relative to the USD asset root.")
        if spin not in ("cw", "ccw"):
            raise ValueError(f"Set rotors.{name}.spin to cw or ccw, viewed from above.")
        rotors[name] = RotorConfig(prim, spin)
    if len({rotor.prim for rotor in rotors.values()}) != 4:
        raise ValueError("The four rotors must refer to distinct USD prims.")

    variants = settings.get("variants", {})
    if not isinstance(variants, dict) or any(
        not isinstance(key, str) or not isinstance(value, str) for key, value in variants.items()
    ):
        raise ValueError("variants must map USD variant-set names to selections.")

    
    mass = settings.get("expected_mass_kg")
    if mass is not None and (
        type(mass) not in (int, float) or not isfinite(mass) or mass <= 0
    ):
        raise ValueError("expected_mass_kg must be a positive number or null.")

    return AirframeConfig(usd_path, rotors, variants, mass)



#将一个已经制作好的无人机 USD 模型导入 Isaac Lab 当前仿真场景，并根据模型的物理结构，将其封装成 RigidObject 或 Articulation 对象
def spawn_airframe(config: AirframeConfig, prim_path: str, position: tuple[float, float, float]):
    """Spawn the airframe on the active Lab stage and bind its rigid-body view."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from pxr import Usd, UsdGeom, UsdPhysics

    source = Usd.Stage.Open(str(config.usd_path))
    if source is None or not source.GetDefaultPrim():
        raise ValueError("The USD asset needs a valid default prim.")
    if source.GetCompositionErrors():
        raise ValueError(f"The USD asset contains unresolved layer references: {source.GetCompositionErrors()[0]}")
    if not (
        UsdGeom.GetStageUpAxis(source) == UsdGeom.Tokens.z
        and isclose(UsdGeom.GetStageMetersPerUnit(source), 1.0)
        and isclose(UsdPhysics.GetStageKilogramsPerUnit(source), 1.0)
    ):
        raise ValueError("Export the USD with Z up, meters, and kilograms before referencing it.")

    spawn = sim_utils.UsdFileCfg(
        usd_path=str(config.usd_path),
        variants=config.variants or None,
        make_uninstanceable=True,
        activate_contact_sensors=True,
    )

    prim = spawn.func(prim_path, spawn, translation=position)
    if not prim:
        raise ValueError(f"Failed to spawn the airframe at {prim_path}.")

    prims = list(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
    if not any(
        item.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(item).GetCollisionEnabledAttr().Get()
        for item in prims
    ):
        raise ValueError("The imported airframe has no enabled collision geometry.")

    
    articulation_roots = [item for item in prims if item.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(articulation_roots) == 1:
        # Fixed-link imports can have an articulation root and zero movable joints.
        initial_state = ArticulationCfg.InitialStateCfg(joint_pos={}, joint_vel={})
        articulation_cfg = ArticulationCfg(prim_path=prim_path, init_state=initial_state, actuators={})
        return Articulation(articulation_cfg), "articulation"
    rigid_bodies = [item for item in prims if item.HasAPI(UsdPhysics.RigidBodyAPI)]
    if not articulation_roots and len(rigid_bodies) == 1:
        return RigidObject(RigidObjectCfg(prim_path=prim_path)), "rigid_body"
    raise ValueError("The airframe must contain one rigid body or one articulation.")


#从无人机 USD 模型中读取每个旋翼（Rotor）的安装位置和推力方向，并将它们统一转换到无人机机身（Root Body）的局部坐标系下
def read_rotor_layout(stage, asset_path: str, body_path: str, rotors: dict[str, RotorConfig]) -> dict:
    """Read rotor origins and local +Z axes in the root-body frame at the authored pose."""
    from pxr import Gf, Sdf, UsdGeom

    asset_prim_path = Sdf.Path(asset_path)
    cache = UsdGeom.XformCache()
    world_to_body = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(body_path)).GetInverse()
    layout = {}
    for name, rotor in rotors.items():
        relative_path = Sdf.Path(rotor.prim)
        full_path = asset_prim_path.AppendPath(relative_path)
        if not full_path.IsPrimPath() or not full_path.HasPrefix(asset_prim_path):
            raise ValueError(f"Invalid rotor prim path for {name}: {rotor.prim}")
        prim = stage.GetPrimAtPath(full_path)
        if not prim or not prim.IsA(UsdGeom.Xformable):
            raise ValueError(f"Rotor {name} has no transform at {full_path}.")
        rotor_to_world = cache.GetLocalToWorldTransform(prim)
        position = world_to_body.Transform(rotor_to_world.ExtractTranslation())
        axis = world_to_body.TransformDir(rotor_to_world.TransformDir(Gf.Vec3d(0, 0, 1)))
        if not all(isfinite(v) for v in (*position, *axis)) or axis.GetLength() < 1e-9:
            raise ValueError(f"Rotor {name} has an invalid position or thrust axis.")
        layout[name] = {
            "prim": str(full_path),
            "spin_from_above": rotor.spin,
            "position_body_m": list(position),
            "thrust_axis_body": list(axis.GetNormalized()),
        }
    return layout


#从 Isaac Lab / PhysX 中读取无人机所有刚体连杆（Link）的质量、质心位置和转动惯量，然后将它们合并，计算整架无人机的总质量、整体质心以及关于整体质心的转动惯量张量。
def read_mass_properties(asset) -> dict:
    """Combine runtime link masses and inertias about the whole vehicle's center of mass."""
    import torch
    from isaaclab.utils.math import matrix_from_quat

    masses = asset.data.body_mass.torch[0].double()
    com_positions_w = asset.data.body_com_pose_w.torch[0, :, :3].double()
    link_quaternions_w = asset.data.body_link_pose_w.torch[0, :, 3:].double()
    link_inertias = asset.data.body_inertia.torch[0].double().reshape(-1, 3, 3)
    root_pose = asset.data.root_link_pose_w.torch[0].double()
    if (masses <= 0).any() or not all(
        torch.isfinite(values).all()
        for values in (masses, com_positions_w, link_quaternions_w, link_inertias, root_pose)
    ):
        raise ValueError("PhysX returned invalid airframe mass properties.")

    total_mass = masses.sum()
    com_world = (masses[:, None] * com_positions_w).sum(dim=0) / total_mass
    world_to_body = matrix_from_quat(root_pose[3:]).T
    com_body = world_to_body @ (com_world - root_pose[:3])
    offsets = (com_positions_w - com_world) @ world_to_body.T
    link_to_body = world_to_body @ matrix_from_quat(link_quaternions_w)
    rotated_inertias = link_to_body @ link_inertias @ link_to_body.transpose(-2, -1)
    # Shift each tensor from its link center of mass to the vehicle's center of mass.
    identity = torch.eye(3, dtype=masses.dtype, device=masses.device)
    offset_squared = offsets.square().sum(dim=1)[:, None, None]
    shift = offset_squared * identity - offsets[:, :, None] * offsets[:, None, :]
    inertia = (rotated_inertias + masses[:, None, None] * shift).sum(dim=0)
    if (torch.linalg.eigvalsh(inertia.cpu()) <= 0).any():
        raise ValueError("The combined inertia tensor is not positive definite.")

    return {
        "mass_kg": total_mass.item(),
        "center_of_mass_body_m": com_body.tolist(),
        "inertia_about_com_body_kg_m2": inertia.tolist(),
    }
