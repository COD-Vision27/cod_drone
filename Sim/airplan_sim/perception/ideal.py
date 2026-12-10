"""sim_ideal observer that reads the scenario target plate truth."""

from __future__ import annotations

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


class IdealObserver:
    """Return the configured target plate with source=sim_ideal."""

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
        target = None
        getter = getattr(layout, "target_plate", None)
        if callable(getter):
            target = getter()

        if target is None:
            plate = _invalid_plate(time_s)
        else:
            try:
                team = Team(target.team)
                size_class = SizeClass(target.size_class)
            except (AttributeError, ValueError) as exc:
                raise ContractError(f"invalid target plate truth: {exc}") from exc
            plate = PlateReport(
                plate_id=int(target.plate_id),
                team=team,
                size_class=size_class,
                position_world=tuple(float(v) for v in target.center_world),
                normal_world=tuple(float(v) for v in target.normal_world),
                confidence=1.0,
                capture_time_s=time_s,
                arrival_time_s=time_s,
                valid=True,
                source=ReportSource.SIM_IDEAL,
            )

        dart_active = bool(getattr(frame, "dart_active", False)) if frame is not None else False
        dart_pos = getattr(frame, "dart_position_world", None) if frame is not None else None
        dart_vel = getattr(frame, "dart_velocity_world", None) if frame is not None else None
        if dart_active and dart_pos is not None and dart_vel is not None:
            dart = DartReport(
                position_world=tuple(float(v) for v in dart_pos),
                velocity_world=tuple(float(v) for v in dart_vel),
                confidence=1.0,
                capture_time_s=time_s,
                arrival_time_s=time_s,
                valid=True,
                source=ReportSource.SIM_IDEAL,
            )
        else:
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


def _invalid_plate(time_s: float) -> PlateReport:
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
        source=ReportSource.SIM_IDEAL,
    )
