"""Isaac RTX adapter for the micro150's forward depth observation."""

from dataclasses import dataclass
from math import hypot, isfinite
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray

from airplan_sim.depth_sectors import (
    AZIMUTH_BINS,
    CameraIntrinsics,
    SectorObservation,
    project_depth,
    summarize_sectors,
)


DEFAULT_DEPTH_CONFIG = Path(__file__).resolve().parents[1] / "config/micro150_front_depth.yaml"
DEPTH_TYPE = "distance_to_image_plane"


class DepthFrameUnavailable(RuntimeError):
    """The renderer has not produced a new frame for this sample."""


def _finite_values(values, length: int, name: str) -> tuple[float, ...]:
    if (
        not isinstance(values, (tuple, list))
        or len(values) != length
        or any(type(value) not in (int, float) or not isfinite(value) for value in values)
    ):
        raise ValueError(f"{name} must contain {length} finite numbers.")
    return tuple(float(value) for value in values)


@dataclass(frozen=True)
class ForwardDepthConfig:
    width: int
    height: int
    horizontal_fov_deg: float
    clipping_range_m: tuple[float, float]
    mount_prim: str
    position_offset_m: tuple[float, float, float]
    orientation_offset_xyzw: tuple[float, float, float, float]
    sector_height_edges_m: tuple[float, float, float]

    def __post_init__(self) -> None:
        if any(type(size) is not int or size <= 0 for size in (self.width, self.height)):
            raise ValueError("width and height must be positive integers.")
        fov = self.horizontal_fov_deg
        if type(fov) not in (int, float) or not 0.0 < fov < 180.0:
            raise ValueError("horizontal_fov_deg must be between 0 and 180 degrees.")
        if not isinstance(self.mount_prim, str) or not self.mount_prim.isidentifier():
            raise ValueError("mount_prim must name a direct child of the rigid body.")

        near, far = _finite_values(self.clipping_range_m, 2, "clipping_range_m")
        if not 0.0 < near < far:
            raise ValueError("clipping_range_m must satisfy 0 < near < far.")
        position = _finite_values(self.position_offset_m, 3, "position_offset_m")
        quaternion = _finite_values(self.orientation_offset_xyzw, 4, "orientation_offset_xyzw")
        norm = hypot(*quaternion)
        if not isfinite(norm) or norm == 0.0:
            raise ValueError("orientation_offset_xyzw must be a nonzero quaternion.")
        low, mid, high = _finite_values(self.sector_height_edges_m, 3, "sector_height_edges_m")
        if not low < mid < high:
            raise ValueError("sector_height_edges_m must be strictly increasing.")
        object.__setattr__(self, "clipping_range_m", (near, far))
        object.__setattr__(self, "position_offset_m", position)
        object.__setattr__(self, "orientation_offset_xyzw", tuple(value / norm for value in quaternion))
        object.__setattr__(self, "sector_height_edges_m", (low, mid, high))

    @classmethod
    def from_file(cls, path: Path) -> "ForwardDepthConfig":
        with path.open(encoding="utf-8") as stream:
            try:
                settings = yaml.safe_load(stream)
            except yaml.YAMLError as error:
                raise ValueError(f"Invalid YAML in {path}: {error}") from error
        if not isinstance(settings, dict):
            raise ValueError(f"Expected a depth camera mapping in {path}.")
        try:
            return cls(**settings)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid depth camera configuration in {path}: {error}") from error


@dataclass(frozen=True)
class DepthFrame:
    frame_id: int
    capture_time_s: float
    depth_m: NDArray[np.float32]
    intrinsics: CameraIntrinsics
    camera_position_w_m: NDArray[np.float64]
    optical_to_world_rotation: NDArray[np.float64]
    sectors: SectorObservation


class ForwardDepthCamera:
    def __init__(self, body, sample_period_s: float, config: ForwardDepthConfig) -> None:
        from isaaclab.sensors.camera import Camera, CameraCfg
        from isaaclab.sim import PinholeCameraCfg
        from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg
        from pxr import UsdGeom

        mount = body.GetChild(config.mount_prim)
        if not mount:
            raise ValueError(f"Forward depth requires the {config.mount_prim!r} prim under the rigid body.")
        path = str(mount.GetPath().AppendChild("DepthCamera"))
        aperture = 24.0
        half_fov_rad = np.deg2rad(config.horizontal_fov_deg / 2.0)
        self.config = config
        self.azimuth_edges = np.linspace(-half_fov_rad, half_fov_rad, AZIMUTH_BINS + 1)
        self.camera = Camera(
            CameraCfg(
                prim_path=path,
                width=config.width,
                height=config.height,
                update_period=sample_period_s,
                data_types=[DEPTH_TYPE],
                spawn=PinholeCameraCfg(
                    focal_length=aperture / (2.0 * np.tan(half_fov_rad)),
                    horizontal_aperture=aperture,
                    clipping_range=config.clipping_range_m,
                ),
                offset=CameraCfg.OffsetCfg(
                    pos=config.position_offset_m, rot=config.orientation_offset_xyzw, convention="world"
                ),
                renderer_cfg=IsaacRtxRendererCfg(),
            )
        )
        prim = body.GetStage().GetPrimAtPath(path)
        relative, _ = UsdGeom.XformCache().ComputeRelativeTransform(prim, body)
        # USD camera is right/up/back. The depth projection expects right/down/forward.
        self.camera_to_body = np.asarray(relative).T @ np.diag([1.0, -1.0, -1.0, 1.0])
        self.sample_period_s = sample_period_s
        self.previous_frame_id = 0

    def reset(self) -> None:
        self.camera.reset()
        self.previous_frame_id = int(self.camera.frame.torch[0].item())

    def capture(
        self,
        time_s: float,
        position_w: tuple[float, float, float],
        orientation_xyzw: tuple[float, float, float, float],
    ) -> DepthFrame:
        from pxr import Gf

        self.camera.update(self.sample_period_s)
        data = self.camera.data
        frame_id = int(self.camera.frame.torch[0].item())
        if frame_id <= self.previous_frame_id:
            raise DepthFrameUnavailable("Forward depth camera did not update at this step.")
        self.previous_frame_id = frame_id

        image = data.output[DEPTH_TYPE].torch[0, ..., 0].detach().cpu().numpy().copy()
        calibration = data.intrinsic_matrices.torch[0].detach().cpu().numpy()
        intrinsics = CameraIntrinsics(
            self.config.width,
            self.config.height,
            calibration[0, 0],
            calibration[1, 1],
            calibration[0, 2],
            calibration[1, 2],
        )
        quat = np.asarray(orientation_xyzw, dtype=np.float64)
        quat_norm = float(np.linalg.norm(quat))
        if quat.shape != (4,) or not np.isfinite(quat_norm) or quat_norm < 1e-8:
            raise DepthFrameUnavailable("Non-finite or degenerate orientation during depth capture.")
        x, y, z, w = (quat / quat_norm).tolist()
        body_to_world = np.asarray(Gf.Matrix3d().SetRotate(Gf.Quatd(w, Gf.Vec3d(x, y, z)))).T
        try:
            points = project_depth(image, intrinsics, self.camera_to_body, body_to_world)
        except ValueError as exc:
            raise DepthFrameUnavailable(f"Depth projection skipped due to transient pose geometry: {exc}") from exc
        sectors = summarize_sectors(points, self.azimuth_edges, self.config.sector_height_edges_m)
        return DepthFrame(
            frame_id=frame_id,
            capture_time_s=time_s,
            depth_m=image,
            intrinsics=intrinsics,
            camera_position_w_m=np.asarray(position_w) + body_to_world @ self.camera_to_body[:3, 3],
            optical_to_world_rotation=body_to_world @ self.camera_to_body[:3, :3],
            sectors=sectors,
        )
