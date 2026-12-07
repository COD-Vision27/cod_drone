"""Observer protocol and a null observer for Step 2 smoke environments."""

from __future__ import annotations

from typing import Protocol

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


class TargetObserver(Protocol):
    def observe(
        self,
        state: StateEstimate,
        layout: object,
        time_s: float,
        frame_id: int = 0,
        frame: object | None = None,
    ) -> ObserverOutput:
        ...


class NullObserver:
    """Return explicitly invalid plate/dart reports; pose health follows state."""

    def observe(
        self,
        state: StateEstimate,
        layout: object,
        time_s: float,
        frame_id: int = 0,
        frame: object | None = None,
    ) -> ObserverOutput:
        plate = PlateReport(
            plate_id=0,
            team=Team.UNKNOWN,
            size_class=SizeClass.UNKNOWN,
            position_world=(0.0, 0.0, 0.0),
            normal_world=(0.0, 0.0, 0.0),
            confidence=0.0,
            capture_time_s=time_s,
            arrival_time_s=time_s,
            valid=False,
            source=ReportSource.SIM_IDEAL,
        )
        dart = DartReport(
            position_world=(0.0, 0.0, 0.0),
            velocity_world=(0.0, 0.0, 0.0),
            confidence=0.0,
            capture_time_s=time_s,
            arrival_time_s=time_s,
            valid=False,
            source=ReportSource.SIM_IDEAL,
        )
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
