"""Slow reactive navigation baseline using usable forward sensor coverage."""

from math import atan2, isfinite, radians

import numpy as np

from airplan_sim.depth_sectors import AZIMUTH_BINS, HEIGHT_BANDS, SectorObservation
from airplan_sim.forward_range import ForwardRange


BRAKE_RANGE_M = 0.40
LOOKAHEAD_M = 1.10
FORWARD_SPEED_MPS = 0.25
LATERAL_SPEED_MPS = 0.10


class SectorAvoidance:
    def __init__(self, azimuth_edges_rad: np.ndarray) -> None:
        edges = np.asarray(azimuth_edges_rad, dtype=float)
        if edges.shape != (AZIMUTH_BINS + 1,) or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
            raise ValueError("Expected increasing azimuth edges for the forward depth sectors.")
        side_angle = atan2(LATERAL_SPEED_MPS, FORWARD_SPEED_MPS)

        def corridor(angle: float, half_width: float) -> np.ndarray:
            lower, upper = angle - half_width, angle + half_width
            if lower < edges[0] or upper > edges[-1]:
                return np.zeros(AZIMUTH_BINS, dtype=bool)
            return (edges[:-1] < upper) & (edges[1:] > lower)

        self.straight = corridor(0.0, radians(25.0))
        self.right = corridor(-side_angle, radians(5.0))
        self.left = corridor(side_angle, radians(5.0))

    def command(self, sectors: SectorObservation, front_range: ForwardRange) -> tuple[float, float]:
        """Return (forward, left) speed, in m/s, from this step's sensor observations."""
        distance = front_range.distance_m
        if not front_range.valid or (distance is not None and (not isfinite(distance) or distance <= BRAKE_RANGE_M)):
            return 0.0, 0.0

        nearest = sectors.nearest_m.reshape(HEIGHT_BANDS, AZIMUTH_BINS)
        known = sectors.valid.reshape(HEIGHT_BANDS, AZIMUTH_BINS) & np.isfinite(nearest)

        def clearance(mask: np.ndarray) -> float:
            if not mask.any() or not known[:, mask].all():
                return 0.0
            return float(nearest[:, mask].min())

        if clearance(self.straight) > LOOKAHEAD_M:
            return FORWARD_SPEED_MPS, 0.0
        right, left = clearance(self.right), clearance(self.left)
        if max(right, left) <= LOOKAHEAD_M:
            return 0.0, 0.0
        vy = LATERAL_SPEED_MPS if left > right else -LATERAL_SPEED_MPS
        return FORWARD_SPEED_MPS, vy
