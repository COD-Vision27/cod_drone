"""Ideal forward range measurement using a single horizontal PhysX ray."""

from dataclasses import dataclass
from math import hypot, isfinite

from pxr import Gf, Sdf


MAX_RANGE_M = 3.0


@dataclass(frozen=True)
class ForwardRange:
    """A valid sample with no distance means no return within the sensor range."""

    distance_m: float | None
    valid: bool


class ForwardRangeSensor:
    def __init__(self, airframe_prim_path: str, origin_b: Gf.Vec3d) -> None:
        from carb import Float3
        from omni.physx import get_physx_scene_query_interface

        self.airframe_path = Sdf.Path(airframe_prim_path)
        self.origin_b = origin_b
        self.query = get_physx_scene_query_interface()
        self.float3 = Float3

    def read(
        self,
        position_w: tuple[float, float, float],
        orientation_xyzw: tuple[float, float, float, float],
    ) -> ForwardRange:
        if not all(map(isfinite, (*position_w, *orientation_xyzw))):
            return ForwardRange(None, False)

        x, y, z, w = orientation_xyzw
        rotation = Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
        forward = rotation.TransformDir(Gf.Vec3d(1.0, 0.0, 0.0))
        horizontal_length = hypot(forward[0], forward[1])
        if horizontal_length < 1e-6:
            return ForwardRange(None, False)

        origin_w = Gf.Vec3d(*position_w) + rotation.TransformDir(self.origin_b)
        direction = self.float3(forward[0] / horizontal_length, forward[1] / horizontal_length, 0.0)
        closest = None

        def record(hit) -> bool:
            nonlocal closest
            if not Sdf.Path(hit.collision).HasPrefix(self.airframe_path):
                distance = float(hit.distance)
                closest = distance if closest is None else min(closest, distance)
            return True

        self.query.raycast_all(self.float3(*origin_w), direction, MAX_RANGE_M, record, bothSides=True)
        return ForwardRange(closest, True)
