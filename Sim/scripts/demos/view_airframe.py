"""Inspect the visible meshes of an airframe or a composed USD scene."""

from argparse import ArgumentParser
from math import atan2, cos, exp, hypot, radians, sin, tan
from pathlib import Path

import numpy as np
import open3d as o3d
from pxr import Usd, UsdGeom, UsdShade


DEFAULT_ASSET = Path(__file__).resolve().parents[2] / "assets/scenes/micro150_rmuc2027_field.usda"
WIDTH = 1024
HEIGHT = 768
LEFT_BUTTON = 0
RIGHT_BUTTON = 1
PRESS = 1
RELEASE = 0


def load_visual_meshes(stage: Usd.Stage) -> list[o3d.geometry.TriangleMesh]:
    transforms = UsdGeom.XformCache()
    meshes = []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        shape = UsdGeom.Mesh(prim)
        if shape.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if shape.ComputePurpose() == UsdGeom.Tokens.guide or prim.GetAttribute("physics:collisionEnabled").Get():
            continue
        counts = np.asarray(shape.GetFaceVertexCountsAttr().Get())
        if not np.all(counts == 3):
            raise ValueError(f"Expected triangulated visual geometry at {prim.GetPath()}.")
        vertices = np.asarray(shape.GetPointsAttr().Get(), dtype=np.float64)
        matrix = np.asarray(transforms.GetLocalToWorldTransform(prim))
        vertices = vertices @ matrix[:3, :3] + matrix[3, :3]
        faces = np.array(shape.GetFaceVertexIndicesAttr().Get(), dtype=np.int32, copy=True).reshape(-1, 3)
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))
        mesh.compute_vertex_normals()
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        color = material.GetInput("diffuseColor").Get() if material else None
        if color is None:
            colors = shape.GetDisplayColorAttr().Get()
            if colors is not None and len(colors) == 1:
                color = colors[0]
        rgb = np.clip(np.asarray(color), 0.0, 1.0) ** (1.0 / 2.2) if color is not None else (0.65, 0.68, 0.73)
        mesh.paint_uniform_color(rgb)
        meshes.append(mesh)
    if not meshes:
        raise ValueError(f"No visible meshes found in {stage.GetRootLayer().identifier}.")
    return meshes


def configure_projection(control, camera: UsdGeom.Camera) -> np.ndarray:
    usd_camera = camera.GetCamera()
    window = control.convert_to_pinhole_camera_parameters().intrinsic
    width, height = window.width, window.height
    params = o3d.camera.PinholeCameraParameters()
    params.intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width,
        height,
        width * usd_camera.focalLength / usd_camera.horizontalAperture,
        height * usd_camera.focalLength / usd_camera.verticalAperture,
        (width - 1) / 2,
        (height - 1) / 2,
    )
    world_from_camera = UsdGeom.XformCache().GetLocalToWorldTransform(camera.GetPrim())
    # USD sees forward along -Z with +Y up. Open3D uses +Z forward and +Y down.
    params.extrinsic = np.diag([1.0, -1.0, -1.0, 1.0]) @ np.asarray(world_from_camera.GetInverse()).T
    control.convert_from_pinhole_camera_parameters(params, allow_arbitrary=True)
    control.set_constant_z_near(usd_camera.clippingRange.min)
    control.set_constant_z_far(usd_camera.clippingRange.max)
    return np.asarray(world_from_camera.ExtractTranslation())


class OrbitControls:
    """Orbit and zoom around an explicit point, with planar panning on the map."""

    def __init__(self, viewer, scene_bounds: np.ndarray) -> None:
        self.control = viewer.get_view_control()
        self.scene_bounds = scene_bounds
        self.scene_extent = max(float(np.max(scene_bounds[1] - scene_bounds[0])), 1e-6)
        self.button = None
        self.last_cursor = None

    def select(self, camera, bounds: np.ndarray, *, pan: bool, on_map: bool) -> bool:
        self.preset = (camera, bounds, pan, on_map)
        return self.reset()

    def reset(self, _viewer=None) -> bool:
        camera, bounds, self.can_pan, on_map = self.preset
        self.focus = bounds.mean(axis=0)
        extent = max(float(np.max(bounds[1] - bounds[0])), 1e-6)
        if camera is not None:
            eye = configure_projection(self.control, camera)
            offset = eye - self.focus
        else:
            self.control.set_constant_z_near(max(extent * 0.002, 1e-5))
            self.control.set_constant_z_far(self.scene_extent * 5.0)
            offset = np.array([0.59, -0.67, 0.45]) * extent * 1.7

        self.min_elevation = radians(25 if self.can_pan else 8 if on_map else -85)
        self.max_elevation = radians(85)
        self.yaw = atan2(offset[1], offset[0])
        self.elevation = float(np.clip(
            atan2(offset[2], hypot(offset[0], offset[1])), self.min_elevation, self.max_elevation
        ))
        self.min_distance = extent * (0.06 if self.can_pan else 1.3)
        self.distance = max(float(np.linalg.norm(offset)), self.min_distance)
        self.max_distance = self.distance * 1.5
        self.button = None
        self.last_cursor = None
        self._apply()
        return False

    def _apply(self) -> None:
        cos_yaw, sin_yaw = cos(self.yaw), sin(self.yaw)
        cos_elevation, sin_elevation = cos(self.elevation), sin(self.elevation)
        front = (cos_elevation * cos_yaw, cos_elevation * sin_yaw, sin_elevation)
        up = (-sin_elevation * cos_yaw, -sin_elevation * sin_yaw, cos_elevation)
        self.control.set_lookat(self.focus)
        self.control.set_up(up)
        self.control.set_front(front)
        half_fov = radians(self.control.get_field_of_view() / 2)
        # ViewControl expresses the orbit radius as a ratio of the full scene bounds.
        self.control.set_zoom(self.distance * tan(half_fov) / self.scene_extent)

    def mouse_button(self, _viewer, button, action, _mods) -> bool:
        if action == PRESS and button in (LEFT_BUTTON, RIGHT_BUTTON):
            self.button = button
            self.last_cursor = None
        elif action == RELEASE and button == self.button:
            self.button = None
            self.last_cursor = None
        return False

    def mouse_move(self, _viewer, x, y) -> bool:
        if self.button is None:
            return False
        previous, self.last_cursor = self.last_cursor, (x, y)
        if previous is None:
            return False
        dx, dy = x - previous[0], y - previous[1]
        if self.button == LEFT_BUTTON:
            self.yaw -= 0.004 * dx
            self.elevation = float(np.clip(self.elevation + 0.004 * dy, self.min_elevation, self.max_elevation))
        elif self.can_pan:
            window = self.control.convert_to_pinhole_camera_parameters().intrinsic
            meters_per_pixel = self.distance / window.get_focal_length()[1]
            right = np.array([-sin(self.yaw), cos(self.yaw)])
            toward_eye = np.array([cos(self.yaw), sin(self.yaw)])
            self.focus[:2] -= meters_per_pixel * (dx * right + dy * toward_eye)
            self.focus[:2] = np.clip(self.focus[:2], self.scene_bounds[0, :2], self.scene_bounds[1, :2])
        self._apply()
        return False

    def mouse_scroll(self, _viewer, _dx, dy) -> bool:
        scale = exp(-0.13 * float(np.clip(dy, -8.0, 8.0)))
        self.distance = float(np.clip(self.distance * scale, self.min_distance, self.max_distance))
        self._apply()
        return False


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--usd", type=Path, default=DEFAULT_ASSET, help="Path to the airframe or scene USD.")
    parser.add_argument("--camera", help="Name of the initial USD camera.")
    args = parser.parse_args()
    stage = Usd.Stage.Open(str(args.usd.resolve()))
    cameras = {prim.GetName(): UsdGeom.Camera(prim) for prim in stage.Traverse() if prim.IsA(UsdGeom.Camera)}
    if args.camera is not None and args.camera not in cameras:
        parser.error(f"Unknown camera {args.camera!r}. Available cameras: {', '.join(sorted(cameras)) or 'none'}.")
    meshes = load_visual_meshes(stage)
    viewer = o3d.visualization.VisualizerWithKeyCallback()
    if not viewer.create_window(window_name=f"{args.usd.stem} - Airframe Viewer", width=WIDTH, height=HEIGHT):
        raise RuntimeError("Unable to open the desktop viewer. Run it in a graphical desktop session.")
    try:
        for mesh in meshes:
            viewer.add_geometry(mesh)
        viewer.reset_view_point(reset_bounding_box=True)
        scene_bounds = np.stack((
            np.min([mesh.get_min_bound() for mesh in meshes], axis=0),
            np.max([mesh.get_max_bound() for mesh in meshes], axis=0),
        ))
        root = stage.GetDefaultPrim()
        drone = root.GetChild("Micro150") if root else None
        on_map = bool(root and (root.GetChild("Field") or root.GetName() == "RmucField"))
        drone_bounds = scene_bounds
        if drone:
            bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            drone_range = bounds.ComputeWorldBound(drone).ComputeAlignedRange()
            drone_bounds = np.array([drone_range.GetMin(), drone_range.GetMax()])
        orbit = OrbitControls(viewer, scene_bounds)

        def select_view(name: str | None) -> bool:
            near_drone = name == "Drone"
            return orbit.select(
                cameras.get(name), drone_bounds if near_drone else scene_bounds,
                pan=on_map and not near_drone, on_map=on_map,
            )

        viewer.register_key_callback(ord("1"), lambda _: select_view("Overview"))
        if "Drone" in cameras:
            viewer.register_key_callback(ord("2"), lambda _: select_view("Drone"))
        viewer.register_key_callback(ord("R"), orbit.reset)
        viewer.register_mouse_button_callback(orbit.mouse_button)
        viewer.register_mouse_move_callback(orbit.mouse_move)
        viewer.register_mouse_scroll_callback(orbit.mouse_scroll)
        select_view(args.camera or ("Overview" if "Overview" in cameras else next(iter(cameras), None)))
        viewer.run()
    finally:
        viewer.destroy_window()


if __name__ == "__main__":
    main()
