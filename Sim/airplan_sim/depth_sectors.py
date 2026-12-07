"""Convert calibrated forward depth into navigation distances in the level heading frame."""

from dataclasses import dataclass
from math import hypot

import numpy as np
from numpy.typing import ArrayLike, NDArray


AZIMUTH_BINS = 12
HEIGHT_BANDS = 2
MAX_SECTOR_DISTANCE_M = 3.0
NEAR_QUANTILE = 0.10
NEIGHBOR_GAP_M = 0.05


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class SectorObservation:
    """Flat arrays ordered bottom-to-top, then right-to-left within each band."""

    distance_m: NDArray[np.float32]
    valid: NDArray[np.bool_]
    nearest_m: NDArray[np.float32]


def _rotation(matrix: ArrayLike, name: str) -> NDArray[np.float64]:
    rotation = np.asarray(matrix, dtype=np.float64)
    if (
        rotation.shape != (3, 3)
        or not np.isfinite(rotation).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0.0)
        or np.linalg.det(rotation) <= 0.0
    ):
        raise ValueError(f"{name} must be a proper 3x3 rotation.")
    return rotation


def project_depth(
    depth_m: ArrayLike,
    intrinsics: CameraIntrinsics,
    camera_to_body: ArrayLike,
    body_to_world_rotation: ArrayLike,
) -> NDArray[np.float64]:
    """Project rectified optical-axis depth [m] to (forward, left, up) in B_h.

    The 4x4 extrinsic maps optical coordinates (right, down, forward) to
    body FLU. The body rotation is taken at frame capture. The output retains
    pixel layout as (H, W, 3); missing depths have NaN coordinates.
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.shape != (intrinsics.height, intrinsics.width) or depth.size == 0:
        raise ValueError("Depth shape must match the calibrated (height, width).")
    fx, fy, cx, cy = intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy
    if not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0.0 or fy <= 0.0:
        raise ValueError("Intrinsics must be finite, with positive focal lengths.")
    extrinsic = np.asarray(camera_to_body, dtype=np.float64)
    if extrinsic.shape != (4, 4) or not np.isfinite(extrinsic).all() or not np.allclose(
        extrinsic[3], (0.0, 0.0, 0.0, 1.0)
    ):
        raise ValueError("camera_to_body must be a finite 4x4 rigid transform.")
    camera_rotation = _rotation(extrinsic[:3, :3], "camera_to_body rotation")
    body_rotation = _rotation(body_to_world_rotation, "body_to_world_rotation")

    forward_x, forward_y = body_rotation[:2, 0]
    length = hypot(forward_x, forward_y)
    if length < 1e-6:
        raise ValueError("Body forward axis has no usable horizontal heading.")
    cos_yaw, sin_yaw = forward_x / length, forward_y / length
    world_to_heading = np.array([[cos_yaw, sin_yaw, 0.0], [-sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]])
    body_to_heading = world_to_heading @ body_rotation
    camera_to_heading = body_to_heading @ camera_rotation
    origin_in_heading = body_to_heading @ extrinsic[:3, 3]

    rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0.0))
    z = depth[rows, cols]
    optical_points = np.column_stack(((cols - cx) * z / fx, (rows - cy) * z / fy, z))
    points = np.full((*depth.shape, 3), np.nan, dtype=np.float64)
    points[rows, cols] = optical_points @ camera_to_heading.T + origin_in_heading
    return points


def _bin_edges(values: ArrayLike, count: int, name: str) -> NDArray[np.float64]:
    edges = np.asarray(values, dtype=np.float64)
    if edges.shape != (count + 1,) or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError(f"{name} must contain {count + 1} finite increasing edges.")
    return edges


def _supported_pixels(points: NDArray[np.float64]) -> NDArray[np.bool_]:
    # Require a nearby 4-connected neighbor. A one-pixel-wide line can still qualify.
    horizontal = np.linalg.norm(points[:, 1:] - points[:, :-1], axis=-1) <= NEIGHBOR_GAP_M
    vertical = np.linalg.norm(points[1:, :] - points[:-1, :], axis=-1) <= NEIGHBOR_GAP_M
    supported = np.zeros(points.shape[:2], dtype=bool)
    supported[:, 1:] |= horizontal
    supported[:, :-1] |= horizontal
    supported[1:, :] |= vertical
    supported[:-1, :] |= vertical
    return supported


def summarize_sectors(
    points_bh_m: ArrayLike,
    azimuth_edges_rad: ArrayLike,
    height_edges_m: ArrayLike,
) -> SectorObservation:
    """Group projected points by azimuth and height. Missing bins have zero and valid=False."""
    points = np.asarray(points_bh_m, dtype=np.float64)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError("Expected organized points with shape (height, width, 3).")
    azimuth_edges = _bin_edges(azimuth_edges_rad, AZIMUTH_BINS, "Azimuth edges")
    if azimuth_edges[0] < -np.pi / 2 or azimuth_edges[-1] > np.pi / 2:
        raise ValueError("Azimuth edges must lie in the forward hemisphere.")
    height_edges = _bin_edges(height_edges_m, HEIGHT_BANDS, "Height edges")

    # Preserve adjacency before applying bin boundaries so thin targets can straddle bins.
    forward, left, up = points[_supported_pixels(points)].T
    angles = np.arctan2(left, forward)
    inside = (
        (forward > 0.0)
        & (angles >= azimuth_edges[0])
        & (angles <= azimuth_edges[-1])
        & (up >= height_edges[0])
        & (up <= height_edges[-1])
    )
    azimuth = np.searchsorted(azimuth_edges, angles[inside], side="right") - 1
    band = np.searchsorted(height_edges, up[inside], side="right") - 1
    flat_bin = np.minimum(band, HEIGHT_BANDS - 1) * AZIMUTH_BINS + np.minimum(azimuth, AZIMUTH_BINS - 1)
    distance = np.minimum(np.hypot(forward[inside], left[inside]), MAX_SECTOR_DISTANCE_M)

    distances = np.zeros(AZIMUTH_BINS * HEIGHT_BANDS, dtype=np.float32)
    nearest = np.zeros_like(distances)
    valid = np.zeros(distances.size, dtype=bool)
    for index in np.unique(flat_bin):
        samples = distance[flat_bin == index]
        valid[index] = True
        distances[index] = np.quantile(samples, NEAR_QUANTILE, method="lower")
        nearest[index] = samples.min()
    return SectorObservation(distances, valid, nearest)
