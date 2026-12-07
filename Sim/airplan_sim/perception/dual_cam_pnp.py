"""Dual-camera (front + downward) PnP fusion observer for Task B Sim2Real.

Models two configurable onboard cameras (front-facing for medium-range approach capture and
downward-facing for close-range overhead lock onto the 62.5-deg slanted base UAV armor plate),
fuses their body-frame PnP relative pose estimates by inverse variance, and optionally injects
realistic Sim2Real artifacts:
  - Distance-squared PnP position noise and incidence-dependent normal-angle noise,
  - Fixed vision pipeline latency (FIFO delay buffer),
  - Random motion-blur / exposure frame dropouts with consecutive-drop capping,
  - Seamless transition between ``front``, ``both``, and ``down`` camera locks.

The fused output exposes BOTH:
  - ``PlateRelativeEstimate`` (pure body-horizontal relative pose for drift-free PBVS strike), and
  - standard ``ObserverOutput`` / ``PlateReport(source=ReportSource.SIM_VISION)`` so existing
    ``BController``, ``SafetyGate``, and observation packing work unchanged.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np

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
from airplan_sim.core.frames import quat_xyzw_to_matrix, yaw_from_quat_xyzw


@dataclass(frozen=True, slots=True)
class CameraMountSpec:
    """Configurable camera extrinsics (pitch), intrinsics (FOV), range, and PnP noise model."""

    pitch_deg: float
    hfov_deg: float
    vfov_deg: float
    min_range_m: float = 0.15
    max_range_m: float = 6.5
    max_incidence_deg: float = 80.0
    pos_noise_m_at_1m: float = 0.012
    normal_noise_deg: float = 3.5


@dataclass(frozen=True, slots=True)
class DualCamPnPConfig:
    """Configuration for front + downward camera PnP fusion observer."""

    front: CameraMountSpec = field(
        default_factory=lambda: CameraMountSpec(
            pitch_deg=0.0,
            hfov_deg=80.0,
            vfov_deg=60.0,
            min_range_m=0.35,
            max_range_m=6.5,
            max_incidence_deg=82.0,
            pos_noise_m_at_1m=0.015,
            normal_noise_deg=4.5,
        )
    )
    downward: CameraMountSpec = field(
        default_factory=lambda: CameraMountSpec(
            pitch_deg=-78.0,
            hfov_deg=115.0,
            vfov_deg=115.0,
            min_range_m=0.12,
            max_range_m=3.2,
            max_incidence_deg=80.0,
            pos_noise_m_at_1m=0.008,
            normal_noise_deg=2.5,
        )
    )
    noise_enabled: bool = False
    latency_s: float = 0.0
    dropout_prob: float = 0.0
    max_consecutive_dropouts: int = 2
    ema_alpha: float = 0.65
    seed: int = 0


@dataclass(frozen=True, slots=True)
class PlateRelativeEstimate:
    """Pure body-horizontal fused PnP target estimate (immune to global VIO position drift)."""

    valid: bool
    source: str  # "none" | "front" | "down" | "both"
    front_visible: bool
    down_visible: bool
    pos_bh_m: tuple[float, float, float]
    normal_bh: tuple[float, float, float]
    distance_m: float
    confidence: float
    capture_time_s: float
    age_s: float
    pos_std_m: float


def _normalize3(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    return vec / norm


def _project_into_camera(
    p_body: np.ndarray,
    n_body: np.ndarray,
    spec: CameraMountSpec,
) -> tuple[bool, float, float]:
    """Return ``(visible, distance_m, viewing_cos)`` for a plate center/normal in 3D body frame.

    Body frame: ``+X`` forward, ``+Y`` left, ``+Z`` up.
    Camera pitch ``pitch_deg``: ``0`` = forward along ``+X``, ``-90`` = straight down along ``-Z``.
    """
    dist = float(np.linalg.norm(p_body))
    if dist < spec.min_range_m or dist > spec.max_range_m:
        return False, dist, 0.0

    p_rad = math.radians(spec.pitch_deg)
    cp = math.cos(p_rad)
    sp = math.sin(p_rad)
    # Right-handed OpenCV optical axes expressed in body frame:
    # +Z_cam (optical axis): (cos p, 0, sin p)
    # +X_cam (image right):  (0, -1, 0)
    # +Y_cam (image down):   (sin p, 0, -cos p)
    z_c = cp * float(p_body[0]) + sp * float(p_body[2])
    if z_c <= max(0.05, spec.min_range_m * 0.5):
        return False, dist, 0.0
    x_c = -float(p_body[1])
    y_c = sp * float(p_body[0]) - cp * float(p_body[2])

    half_h = math.radians(spec.hfov_deg * 0.5)
    half_v = math.radians(spec.vfov_deg * 0.5)
    if abs(math.atan2(x_c, z_c)) > half_h or abs(math.atan2(y_c, z_c)) > half_v:
        return False, dist, 0.0

    # Plate outward normal must face back toward the camera (line-of-sight = -p_body / dist).
    los_to_cam = -p_body / dist
    viewing_cos = float(np.dot(_normalize3(n_body), los_to_cam))
    min_cos = math.cos(math.radians(spec.max_incidence_deg))
    if viewing_cos < min_cos:
        return False, dist, viewing_cos
    return True, dist, viewing_cos


def _perturb_normal(normal: np.ndarray, angle_std_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Rotate unit normal by a small isotropic Gaussian angular perturbation."""
    n = _normalize3(normal)
    if angle_std_deg <= 0.0:
        return n
    sigma_rad = math.radians(angle_std_deg)
    noise = rng.normal(0.0, sigma_rad, size=3)
    # Project perturbation onto tangent plane orthogonal to n.
    tangent = noise - float(np.dot(noise, n)) * n
    return _normalize3(n + tangent)


def _body_to_bh_matrix(rot_wb: np.ndarray, yaw_rad: float) -> np.ndarray:
    """Rotation matrix from full 3D body frame to body-horizontal frame (cancels roll/pitch via IMU)."""
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    # R_bh_w maps world -> body-horizontal; R_bh_b = R_bh_w @ R_wb.
    r_bh_w = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return r_bh_w @ rot_wb


def _bh_to_world_vec(vec_bh: np.ndarray, yaw_rad: float) -> tuple[float, float, float]:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return (
        float(c * vec_bh[0] - s * vec_bh[1]),
        float(s * vec_bh[0] + c * vec_bh[1]),
        float(vec_bh[2]),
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
        source=ReportSource.SIM_VISION,
    )


def _invalid_relative(time_s: float) -> PlateRelativeEstimate:
    return PlateRelativeEstimate(
        valid=False,
        source="none",
        front_visible=False,
        down_visible=False,
        pos_bh_m=(0.0, 0.0, 0.0),
        normal_bh=(1.0, 0.0, 0.0),
        distance_m=0.0,
        confidence=0.0,
        capture_time_s=time_s,
        age_s=0.0,
        pos_std_m=99.0,
    )


class DualCamPnPObserver:
    """Front + downward camera PnP fusion observer conforming to ``TargetObserver``."""

    def __init__(self, config: DualCamPnPConfig | None = None) -> None:
        self.config = config if config is not None else DualCamPnPConfig()
        self._rng = np.random.default_rng(self.config.seed)
        self._queue: deque[tuple[float, PlateRelativeEstimate, PlateReport]] = deque()
        self._ema_pos_bh: np.ndarray | None = None
        self._ema_normal_bh: np.ndarray | None = None
        self._last_valid_time_s: float | None = None
        self._consec_drops: int = 0
        self._last_relative: PlateRelativeEstimate | None = None

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(self.config.seed if seed is None else int(seed))
        self._queue.clear()
        self._ema_pos_bh = None
        self._ema_normal_bh = None
        self._last_valid_time_s = None
        self._consec_drops = 0
        self._last_relative = None

    @property
    def last_relative_estimate(self) -> PlateRelativeEstimate | None:
        return self._last_relative

    def observe(
        self,
        state: StateEstimate,
        layout: object,
        time_s: float,
        frame_id: int = 0,
        frame: object | None = None,
        *,
        true_state: StateEstimate | None = None,
    ) -> ObserverOutput:
        """Compute fused front+downward PnP estimate.

        When ``true_state`` is provided (e.g. during VIO global drift stress tests), camera
        projection uses ``true_state`` (the real physical drone pose), while world-frame
        reconstruction attaches the body-relative PnP vector to ``state`` (the drifted VIO pose)
        so relative geometry cancels global VIO drift identically to real hardware.
        """
        del frame
        if not isinstance(state, StateEstimate):
            raise ContractError("state must be a StateEstimate")

        phys_state = true_state if true_state is not None else state
        target = None
        getter = getattr(layout, "target_plate", None)
        if callable(getter):
            target = getter()

        raw_rel = _invalid_relative(time_s)
        raw_plate = _invalid_plate(time_s)

        if target is not None and phys_state.validity:
            try:
                team = Team(target.team)
                size_class = SizeClass(target.size_class)
            except (AttributeError, ValueError) as exc:
                raise ContractError(f"invalid target plate truth: {exc}") from exc

            p_drone_w = np.asarray(phys_state.position_world_m, dtype=float)
            p_plate_w = np.asarray(target.center_world, dtype=float)
            n_plate_w = _normalize3(np.asarray(target.normal_world, dtype=float))
            rot_wb = quat_xyzw_to_matrix(phys_state.orientation_world_xyzw)
            yaw_phys = yaw_from_quat_xyzw(phys_state.orientation_world_xyzw)

            p_body = rot_wb.T @ (p_plate_w - p_drone_w)
            n_body = rot_wb.T @ n_plate_w
            r_bh_b = _body_to_bh_matrix(rot_wb, yaw_phys)
            p_bh_true = r_bh_b @ p_body
            n_bh_true = _normalize3(r_bh_b @ n_body)

            f_vis, f_dist, f_cos = _project_into_camera(p_body, n_body, self.config.front)
            d_vis, d_dist, d_cos = _project_into_camera(p_body, n_body, self.config.downward)

            # Optional random motion-blur / exposure frame dropout (capped to realistic bursts).
            dropped = False
            if (
                (f_vis or d_vis)
                and self.config.dropout_prob > 0.0
                and self._consec_drops < self.config.max_consecutive_dropouts
                and float(self._rng.random()) < self.config.dropout_prob
            ):
                dropped = True
                self._consec_drops += 1
            elif f_vis or d_vis:
                self._consec_drops = 0

            if (f_vis or d_vis) and not dropped:
                estimates_p: list[np.ndarray] = []
                estimates_n: list[np.ndarray] = []
                weights: list[float] = []
                confs: list[float] = []

                for vis, dist, vcos, spec in (
                    (f_vis, f_dist, f_cos, self.config.front),
                    (d_vis, d_dist, d_cos, self.config.downward),
                ):
                    if not vis:
                        continue
                    # Distance-squared PnP position std + grazing-angle penalty.
                    angle_factor = 1.0 / max(0.35, vcos)
                    pos_std = spec.pos_noise_m_at_1m * max(0.35, dist * dist) * angle_factor
                    ang_std = spec.normal_noise_deg * angle_factor
                    if self.config.noise_enabled:
                        p_meas = p_bh_true + self._rng.normal(0.0, pos_std, size=3)
                        n_meas = _perturb_normal(n_bh_true, ang_std, self._rng)
                    else:
                        p_meas = p_bh_true.copy()
                        n_meas = n_bh_true.copy()
                    estimates_p.append(p_meas)
                    estimates_n.append(n_meas)
                    weights.append(1.0 / max(pos_std * pos_std, 1e-6))
                    confs.append(float(np.clip(0.55 + 0.43 * vcos - 0.03 * dist, 0.55, 0.98)))

                w_sum = sum(weights)
                p_fused = sum(w * p for w, p in zip(weights, estimates_p)) / w_sum
                n_fused = _normalize3(sum(w * n for w, n in zip(weights, estimates_n)))
                fused_std = math.sqrt(1.0 / w_sum)

                # Reset EMA if prior observation is stale (> 0.20 s) so we never drag old poses.
                if (
                    self.config.noise_enabled
                    and self._ema_pos_bh is not None
                    and self._ema_normal_bh is not None
                    and self._last_valid_time_s is not None
                    and (time_s - self._last_valid_time_s) <= 0.20
                ):
                    a = float(np.clip(self.config.ema_alpha, 0.1, 1.0))
                    p_fused = a * p_fused + (1.0 - a) * self._ema_pos_bh
                    n_fused = _normalize3(a * n_fused + (1.0 - a) * self._ema_normal_bh)
                self._ema_pos_bh = p_fused.copy()
                self._ema_normal_bh = n_fused.copy()
                self._last_valid_time_s = float(time_s)

                if f_vis and d_vis:
                    src = "both"
                    conf = min(0.99, max(confs) + 0.06)
                elif d_vis:
                    src = "down"
                    conf = confs[0]
                else:
                    src = "front"
                    conf = confs[0]

                # Attach relative PnP pose to reported VIO ``state`` so world_to_bh(plate - state)
                # recovers the drift-free body-horizontal PnP estimate.
                yaw_est = yaw_from_quat_xyzw(state.orientation_world_xyzw)
                dp_w_est = _bh_to_world_vec(p_fused, yaw_est)
                n_w_est = _bh_to_world_vec(n_fused, yaw_est)
                plate_pos_w_est = (
                    float(state.position_world_m[0]) + dp_w_est[0],
                    float(state.position_world_m[1]) + dp_w_est[1],
                    float(state.position_world_m[2]) + dp_w_est[2],
                )
                raw_rel = PlateRelativeEstimate(
                    valid=True,
                    source=src,
                    front_visible=f_vis,
                    down_visible=d_vis,
                    pos_bh_m=(float(p_fused[0]), float(p_fused[1]), float(p_fused[2])),
                    normal_bh=(float(n_fused[0]), float(n_fused[1]), float(n_fused[2])),
                    distance_m=float(np.linalg.norm(p_fused)),
                    confidence=float(conf),
                    capture_time_s=float(time_s),
                    age_s=0.0,
                    pos_std_m=float(fused_std),
                )
                raw_plate = PlateReport(
                    plate_id=int(target.plate_id),
                    team=team,
                    size_class=size_class,
                    position_world=plate_pos_w_est,
                    normal_world=n_w_est,
                    confidence=float(conf),
                    capture_time_s=float(time_s),
                    arrival_time_s=float(time_s) + float(self.config.latency_s),
                    valid=True,
                    source=ReportSource.SIM_VISION,
                )

        # Latency pipeline (FIFO delay buffer).
        latency = max(0.0, float(self.config.latency_s))
        if latency <= 1e-6:
            out_rel = raw_rel
            out_plate = raw_plate
        else:
            self._queue.append((float(time_s) + latency, raw_rel, raw_plate))
            out_rel = _invalid_relative(time_s)
            out_plate = _invalid_plate(time_s)
            while self._queue and self._queue[0][0] <= float(time_s) + 1e-9:
                _, cand_rel, cand_plate = self._queue.popleft()
                out_rel = PlateRelativeEstimate(
                    valid=cand_rel.valid,
                    source=cand_rel.source,
                    front_visible=cand_rel.front_visible,
                    down_visible=cand_rel.down_visible,
                    pos_bh_m=cand_rel.pos_bh_m,
                    normal_bh=cand_rel.normal_bh,
                    distance_m=cand_rel.distance_m,
                    confidence=cand_rel.confidence,
                    capture_time_s=cand_rel.capture_time_s,
                    age_s=max(0.0, float(time_s) - cand_rel.capture_time_s),
                    pos_std_m=cand_rel.pos_std_m,
                )
                out_plate = cand_plate

        self._last_relative = out_rel
        dart = DartReport(
            position_world=(0.0, 0.0, 0.0),
            velocity_world=(0.0, 0.0, 0.0),
            confidence=0.0,
            capture_time_s=time_s,
            arrival_time_s=time_s,
            valid=False,
            source=ReportSource.SIM_VISION,
        )
        health = PoseHealth(
            valid=state.validity,
            age_s=state.age_s(),
            precision_m=state.position_precision_m,
            loss_reason=LossReason.NONE if state.validity else LossReason.TIMEOUT,
        )
        return ObserverOutput(
            plate=out_plate,
            dart=dart,
            pose_health=health,
            frame_id=frame_id,
            capture_time_s=time_s,
        )
