"""Geometric C vision proxy: forward-FOV/range-gated dart reports.

This is deliberately not an image detector. It consumes simulation dart truth
and emits a report only when the dart is inside the forward camera envelope,
with a capture timestamp and transport latency. The policy sees only the report;
truth never enters the controller. Final acceptance still requires M11 vision.
"""

from __future__ import annotations

import math

import numpy as np

from airplan_sim.config.schema import MissionConfig, Task
from airplan_sim.contracts.reports import (
    DartReport,
    LossReason,
    ObserverOutput,
    PlateReport,
    PoseHealth,
    ReportSource,
    SizeClass,
    Team,
)
from airplan_sim.contracts.state import StateEstimate
from airplan_sim.core.errors import ContractError
from airplan_sim.core.frames import world_to_bh, yaw_from_quat_xyzw


class VisionProxyObserver:
    """Report the protected plate and a FOV/range-gated dart detection."""

    def __init__(self, config: MissionConfig) -> None:
        if config.task is not Task.C or config.detection is None:
            raise ContractError("VisionProxyObserver requires a task C config")
        self.config = config
        self.detection = config.detection

    def observe(
        self,
        state: StateEstimate,
        layout: object,
        time_s: float,
        frame_id: int = 0,
        frame: object | None = None,
    ) -> ObserverOutput:
        if not isinstance(state, StateEstimate):
            raise ContractError("state must be a StateEstimate")
        target = getattr(layout, "target_plate", lambda: None)()
        if target is None:
            plate = _invalid_plate(time_s, ReportSource.SIM_VISION)
        else:
            plate = PlateReport(
                plate_id=int(target.plate_id),
                team=Team(target.team),
                size_class=SizeClass(target.size_class),
                position_world=tuple(float(v) for v in target.center_world),
                normal_world=tuple(float(v) for v in target.normal_world),
                confidence=1.0,
                capture_time_s=time_s,
                arrival_time_s=time_s,
                valid=True,
                source=ReportSource.SIM_VISION,
            )
        dart = self._dart_report(state, time_s, frame)
        health = PoseHealth(
            valid=state.validity,
            age_s=state.age_s(),
            precision_m=state.position_precision_m,
            loss_reason=LossReason.NONE if state.validity else LossReason.TIMEOUT,
        )
        return ObserverOutput(
            plate=plate,
            dart=dart,
            pose_health=health,
            frame_id=frame_id,
            capture_time_s=time_s,
        )

    def _dart_report(
        self, state: StateEstimate, time_s: float, frame: object | None
    ) -> DartReport:
        invalid = DartReport(
            position_world=(0.0, 0.0, 0.0),
            velocity_world=(0.0, 0.0, 0.0),
            confidence=0.0,
            capture_time_s=max(0.0, time_s - self.detection.latency_s),
            arrival_time_s=time_s,
            valid=False,
            source=ReportSource.SIM_VISION,
        )
        if frame is None or not frame.dart_active:
            return invalid
        if frame.dart_position_world is None or frame.dart_velocity_world is None:
            return invalid
        yaw = yaw_from_quat_xyzw(state.orientation_world_xyzw)
        relative = np.asarray(frame.dart_position_world, dtype=float) - np.asarray(
            state.position_world_m, dtype=float
        )
        relative_bh = np.asarray(world_to_bh(tuple(float(v) for v in relative), yaw))
        forward, left, up = (
            float(relative_bh[0]),
            float(relative_bh[1]),
            float(relative_bh[2]),
        )
        horizontal_distance = math.hypot(forward, left)
        range_m = float(np.linalg.norm(relative))
        if forward <= 0.0 or range_m > self.detection.range_m:
            return invalid
        horizontal_angle = abs(math.degrees(math.atan2(left, forward)))
        vertical_angle = abs(math.degrees(math.atan2(up, horizontal_distance)))
        if horizontal_angle > self.detection.horizontal_fov_deg / 2.0:
            return invalid
        if vertical_angle > self.detection.vertical_fov_deg / 2.0:
            return invalid
        confidence = float(
            np.clip(0.98 - 0.03 * range_m / self.detection.range_m, 0.0, 1.0)
        )
        if confidence < self.detection.min_confidence:
            return invalid
        return DartReport(
            position_world=tuple(float(v) for v in frame.dart_position_world),
            velocity_world=tuple(float(v) for v in frame.dart_velocity_world),
            confidence=confidence,
            capture_time_s=max(0.0, time_s - self.detection.latency_s),
            arrival_time_s=time_s,
            valid=True,
            source=ReportSource.SIM_VISION,
        )


def _invalid_plate(time_s: float, source: ReportSource) -> PlateReport:
    return PlateReport(
        plate_id=0,
        team=Team.UNKNOWN,
        size_class=SizeClass.UNKNOWN,
        position_world=(0.0, 0.0, 0.0),
        normal_world=(0.0, 0.0, 0.0),
        confidence=0.0,
        capture_time_s=time_s,
        arrival_time_s=time_s,
        valid=False,
        source=source,
    )
