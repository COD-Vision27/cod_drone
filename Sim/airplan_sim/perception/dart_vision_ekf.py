"""Sim2Real forward-camera dart vision proxy with real FIFO latency and 7-state ballistic EKF.

Unlike the legacy ``VisionProxyObserver`` (which leaked noiseless current-time truth position
and velocity while only back-dating ``capture_time_s``), ``DartVisionEKFObserver`` enforces
a true Sim2Real perception boundary:
  1. Projects the dart into the 3D body-mounted forward camera using FULL 3D drone orientation
     ``R_wb`` (roll + pitch + yaw) and configurable camera mount pitch (default ``+8 deg`` up to
     capture high parabolic trajectories early).
  2. Injects optional distance-squared position measurement noise and random frame dropouts.
  3. Buffers raw detections through a real FIFO latency queue (``latency_s``, e.g. 40 ms).
  4. NEVER reads ``frame.dart_velocity_world``: estimates dart 3D position, 3D velocity, and
     effective vertical acceleration ``az`` purely from delayed position detections via a
     ballistic Kalman filter, then propagates forward by ``age_s`` to compensate pipeline delay.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from airplan_sim.core.frames import quat_xyzw_to_matrix, world_to_bh, yaw_from_quat_xyzw

GRAVITY_MPS2 = 9.81


@dataclass(frozen=True, slots=True)
class DartVisionEKFConfig:
    """Configurable forward-camera geometry, latency, noise, and ballistic EKF parameters."""

    camera_pitch_deg: float = 22.0
    horizontal_fov_deg: float = 80.0
    vertical_fov_deg: float = 70.0
    min_range_m: float = 0.25
    max_range_m: float = 14.0
    latency_s: float = 0.04
    min_confidence: float = 0.55
    noise_enabled: bool = False
    pos_noise_m_at_5m: float = 0.04
    dropout_prob: float = 0.0
    max_consecutive_dropouts: int = 2
    prior_gravity_mps2: float = GRAVITY_MPS2
    drag_k_inv_m: float = 0.0012
    max_coast_age_s: float = 0.75
    seed: int = 0


@dataclass(frozen=True, slots=True)
class DartRelativeEstimate:
    """Latency-compensated body-horizontal EKF dart estimate for pure relative-frame guidance."""

    valid: bool
    measured_this_frame: bool
    pos_bh_m: tuple[float, float, float]
    vel_bh_mps: tuple[float, float, float]
    az_mps2: float
    distance_m: float
    confidence: float
    track_hits: int
    capture_time_s: float
    age_s: float
    drag_k_inv_m: float = 0.0


def _project_dart_in_body_cam(
    p_body: np.ndarray,
    cfg: DartVisionEKFConfig,
) -> tuple[bool, float]:
    """Check 3D visibility of dart in forward body-mounted camera (full roll/pitch/yaw)."""
    dist = float(np.linalg.norm(p_body))
    if dist < cfg.min_range_m or dist > cfg.max_range_m:
        return False, dist
    p_rad = math.radians(cfg.camera_pitch_deg)
    cp = math.cos(p_rad)
    sp = math.sin(p_rad)
    # Optical axis +Z_cam = (cos p, 0, sin p), +X_cam right = (0, -1, 0), +Y_cam down = (sin p, 0, -cos p)
    z_c = cp * float(p_body[0]) + sp * float(p_body[2])
    if z_c <= max(0.05, cfg.min_range_m * 0.5):
        return False, dist
    x_c = -float(p_body[1])
    y_c = sp * float(p_body[0]) - cp * float(p_body[2])
    half_h = math.radians(cfg.horizontal_fov_deg * 0.5)
    half_v = math.radians(cfg.vertical_fov_deg * 0.5)
    if abs(math.atan2(x_c, z_c)) > half_h or abs(math.atan2(y_c, z_c)) > half_v:
        return False, dist
    return True, dist


class _BallisticKalmanFilter:
    """7-state ballistic EKF: x = [px, py, pz, vx, vy, vz, az] with aerodynamic drag in world frame."""

    def __init__(
        self,
        prior_gravity_mps2: float = GRAVITY_MPS2,
        drag_k_inv_m: float = 0.0,
    ) -> None:
        self._g_prior = float(prior_gravity_mps2)
        self._drag_k = max(0.0, float(drag_k_inv_m))
        self.reset()

    @staticmethod
    def _propagate_state(
        pos: np.ndarray,
        vel: np.ndarray,
        az: float,
        k_drag: float,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """2nd-order midpoint propagation under gravity ``az`` and quadratic drag ``k_drag``."""
        if dt <= 1e-9:
            return pos.copy(), vel.copy()
        n_sub = max(1, int(math.ceil(dt / 0.025)))
        h = dt / n_sub
        p = pos.astype(float, copy=True)
        v = vel.astype(float, copy=True)
        for _ in range(n_sub):
            spd1 = float(np.linalg.norm(v))
            a1 = np.array(
                [
                    -k_drag * spd1 * v[0],
                    -k_drag * spd1 * v[1],
                    az - k_drag * spd1 * v[2],
                ],
                dtype=float,
            )
            v_mid = v + 0.5 * h * a1
            spd2 = float(np.linalg.norm(v_mid))
            a2 = np.array(
                [
                    -k_drag * spd2 * v_mid[0],
                    -k_drag * spd2 * v_mid[1],
                    az - k_drag * spd2 * v_mid[2],
                ],
                dtype=float,
            )
            p = p + h * v_mid
            v = v + h * a2
        return p, v

    def reset(self) -> None:
        self.initialized: bool = False
        self.hits: int = 0
        self.last_meas_time_s: float = 0.0
        self.last_pos_meas: np.ndarray | None = None
        self.x: np.ndarray = np.zeros(7, dtype=float)
        self.P: np.ndarray = np.eye(7, dtype=float) * 10.0

    def update(
        self,
        pos_meas: np.ndarray,
        meas_time_s: float,
        pos_cov_w: np.ndarray | float,
    ) -> None:
        pos = np.asarray(pos_meas, dtype=float).reshape(3)
        t = float(meas_time_s)
        if np.ndim(pos_cov_w) == 0:
            r_var = max(float(pos_cov_w) ** 2, 1e-4)
            R = np.eye(3, dtype=float) * r_var
        else:
            R = np.asarray(pos_cov_w, dtype=float).reshape(3, 3)
            R = 0.5 * (R + R.T) + np.eye(3, dtype=float) * 1e-4

        if not self.initialized or (t - self.last_meas_time_s) > 0.45:
            # First detection: initialize position, wait for 2nd detection to seed velocity.
            self.initialized = True
            self.hits = 1
            self.last_meas_time_s = t
            self.last_pos_meas = pos.copy()
            self.last_pos_cov = R.copy()
            self.x = np.array([pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, -self._g_prior], dtype=float)
            self.P = np.zeros((7, 7), dtype=float)
            self.P[:3, :3] = R
            self.P[3:6, 3:6] = np.eye(3, dtype=float) * 400.0
            self.P[6, 6] = 25.0
            return

        dt = t - self.last_meas_time_s
        if dt <= 1e-4:
            return

        if self.hits == 1 and self.last_pos_meas is not None:
            # Second detection: finite-difference velocity seed with exact propagated covariance!
            dp = pos - self.last_pos_meas
            vx = dp[0] / dt
            vy = dp[1] / dt
            vz_raw = dp[2] / dt
            # Use total 3D speed (real 35-48 deg high-arc darts have v3 >= 10.49 m/s inside 14 m,
            # while slow-motion 5-10 m/s demos have v3 <= 9.49 m/s) to seed Earth gravity prior.
            v3_raw = math.sqrt(vx * vx + vy * vy + vz_raw * vz_raw)
            az = -self._g_prior * min(1.0, (v3_raw / 10.3) ** 2)
            # Midpoint gravity + drag correction for endpoint velocity at current timestamp.
            drag_half = 0.5 * self._drag_k * v3_raw * dt
            vx_end = vx * (1.0 - drag_half)
            vy_end = vy * (1.0 - drag_half)
            vz_end = vz_raw * (1.0 - drag_half) + 0.5 * az * dt
            # Physical speed clamp (any RMUC dart <= 28 m/s) prevents 2-frame range-noise spikes.
            v_vec = np.array([vx_end, vy_end, vz_end], dtype=float)
            v_norm = float(np.linalg.norm(v_vec))
            if v_norm > 28.0:
                v_vec = v_vec * (28.0 / v_norm)
            self.x = np.array([pos[0], pos[1], pos[2], v_vec[0], v_vec[1], v_vec[2], az], dtype=float)
            R_prev = getattr(self, "last_pos_cov", R)
            P_vel = (R + R_prev) / (dt * dt) + np.eye(3, dtype=float) * 0.25
            self.P = np.zeros((7, 7), dtype=float)
            self.P[:3, :3] = R
            self.P[3:6, 3:6] = P_vel
            self.P[:3, 3:6] = R / dt
            self.P[3:6, :3] = R / dt
            # Match-speed ballistic shots (v3 >= 10.3 m/s) obey physical Earth gravity (-9.81 m/s^2);
            # keep tight az uncertainty so far-range depth noise cannot corrupt vertical prediction,
            # while leaving wider uncertainty for slow-motion scaled-gravity curriculum shots (<= 10 m/s).
            self.P[6, 6] = 0.01 if v3_raw >= 10.3 else 9.0
            self.hits = 2
            self.last_meas_time_s = t
            self.last_pos_meas = pos.copy()
            self.last_pos_cov = R.copy()
            return

        # Nonlinear aerodynamic ballistic EKF predict + linear position update (hits >= 2).
        F = np.eye(7, dtype=float)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        F[2, 6] = 0.5 * dt * dt
        F[5, 6] = dt
        v_cur = self.x[3:6]
        v3_cur = float(np.linalg.norm(v_cur))
        if self._drag_k > 0.0 and v3_cur > 1e-6:
            # First-order Jacobian of -k * |v| * v wrt v for accurate covariance propagation.
            J_drag = -self._drag_k * (v3_cur * np.eye(3) + np.outer(v_cur, v_cur) / v3_cur)
            F[3:6, 3:6] += J_drag * dt
            F[0:3, 3:6] += 0.5 * J_drag * dt * dt

        q_pos = 1e-6
        q_vel = (5e-3 if self._drag_k > 0.0 else 1e-3) * dt
        q_az = (1e-4 if v3_cur >= 10.3 else 0.45) * dt
        Q = np.diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel, q_az])

        p_pred, v_pred = self._propagate_state(
            self.x[:3], self.x[3:6], float(self.x[6]), self._drag_k, dt
        )
        x_pred = np.array(
            [p_pred[0], p_pred[1], p_pred[2], v_pred[0], v_pred[1], v_pred[2], float(self.x[6])],
            dtype=float,
        )
        P_pred = F @ self.P @ F.T + Q

        H = np.zeros((3, 7), dtype=float)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        H[2, 2] = 1.0

        y = pos - H @ x_pred
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ y
        I7 = np.eye(7, dtype=float)
        # Joseph-form covariance update for numerical symmetry & positive definiteness.
        IKH = I7 - K @ H
        self.P = IKH @ P_pred @ IKH.T + K @ R @ K.T
        v3_post = float(np.linalg.norm(self.x[3:6]))
        if v3_post >= 10.3:
            self.x[6] = float(np.clip(self.x[6], -9.95, -9.67))
            if self.P[6, 6] > 0.02:
                self.P[6, 6] = 0.02
        else:
            self.x[6] = float(np.clip(self.x[6], -12.0, 0.0))
        self.hits += 1
        self.last_meas_time_s = t
        self.last_pos_meas = pos.copy()
        self.last_pos_cov = R.copy()

    def predict_at(self, query_time_s: float) -> tuple[np.ndarray, np.ndarray, float]:
        dt = max(0.0, float(query_time_s) - self.last_meas_time_s)
        az = float(self.x[6])
        pos, vel = self._propagate_state(self.x[:3], self.x[3:6], az, self._drag_k, dt)
        return pos, vel, az


class DartVisionEKFObserver:
    """Sim2Real dart vision observer with 3D attitude FOV, real FIFO delay, and ballistic EKF."""

    def __init__(
        self,
        mission_config: MissionConfig,
        ekf_config: DartVisionEKFConfig | None = None,
    ) -> None:
        if mission_config.task is not Task.C or mission_config.detection is None:
            raise ContractError("DartVisionEKFObserver requires a Task C config with detection")
        self.mission_config = mission_config
        det = mission_config.detection
        if ekf_config is None:
            launch_cfg = mission_config.launch
            drag_k = (
                0.5 * 1.2 * float(launch_cfg.drag_cda_m2) / max(float(launch_cfg.dart_mass_kg), 1e-4)
                if launch_cfg is not None
                else 0.0
            )
            self.config = DartVisionEKFConfig(
                camera_pitch_deg=float(det.camera_pitch_deg),
                horizontal_fov_deg=float(det.horizontal_fov_deg),
                vertical_fov_deg=float(det.vertical_fov_deg),
                max_range_m=float(det.range_m),
                latency_s=float(det.latency_s),
                min_confidence=float(det.min_confidence),
                drag_k_inv_m=drag_k,
            )
        else:
            self.config = ekf_config
        self._rng = np.random.default_rng(self.config.seed)
        self._queue: deque[tuple[float, float, bool, np.ndarray | None, np.ndarray, float]] = deque()
        self._kf = _BallisticKalmanFilter(
            self.config.prior_gravity_mps2,
            drag_k_inv_m=self.config.drag_k_inv_m,
        )
        self._consec_drops: int = 0
        self._last_relative: DartRelativeEstimate | None = None

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(self.config.seed if seed is None else int(seed))
        self._queue.clear()
        self._kf.reset()
        self._consec_drops = 0
        self._last_relative = None

    @property
    def last_relative_estimate(self) -> DartRelativeEstimate | None:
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
        if not isinstance(state, StateEstimate):
            raise ContractError("state must be a StateEstimate")
        phys_state = true_state if true_state is not None else state

        target = getattr(layout, "target_plate", lambda: None)()
        if target is None:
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
                source=ReportSource.SIM_VISION,
            )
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

        # 1) Capture new raw camera detection (position ONLY — NEVER reads truth dart velocity!).
        meas_valid = False
        meas_pos_w: np.ndarray | None = None
        meas_cov_w = np.eye(3, dtype=float) * (0.015 ** 2)
        meas_conf = 0.0
        if (
            frame is not None
            and getattr(frame, "dart_active", False)
            and getattr(frame, "dart_position_world", None) is not None
            and phys_state.validity
        ):
            p_drone_w = np.asarray(phys_state.position_world_m, dtype=float)
            p_dart_w = np.asarray(frame.dart_position_world, dtype=float)
            rot_wb = quat_xyzw_to_matrix(phys_state.orientation_world_xyzw)
            p_body = rot_wb.T @ (p_dart_w - p_drone_w)
            vis, dist = _project_dart_in_body_cam(p_body, self.config)
            dropped = False
            if (
                vis
                and self.config.dropout_prob > 0.0
                and self._consec_drops < self.config.max_consecutive_dropouts
                and float(self._rng.random()) < self.config.dropout_prob
            ):
                dropped = True
                self._consec_drops += 1
            elif vis:
                self._consec_drops = 0

            if vis and not dropped:
                conf = float(np.clip(0.97 - 0.18 * (dist / max(self.config.max_range_m, 1.0)), 0.50, 0.98))
                if conf >= self.config.min_confidence:
                    # Realistic pinhole camera anisotropic noise model:
                    # - Range (along optical axis u_ray) scales quadratically with distance.
                    # - Lateral & vertical bearing (perpendicular to u_ray) scales linearly with distance!
                    sigma_range = max(0.010, self.config.pos_noise_m_at_5m * ((dist / 5.0) ** 2))
                    sigma_bearing = max(0.006, 0.30 * self.config.pos_noise_m_at_5m * (dist / 5.0))
                    u_ray = p_body / max(dist, 1e-6)
                    # Build orthonormal basis (u_ray, e1, e2) in body frame.
                    ref_axis = np.array([0.0, 0.0, 1.0]) if abs(u_ray[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
                    e1 = np.cross(u_ray, ref_axis)
                    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-9)
                    e2 = np.cross(u_ray, e1)
                    B_body = np.column_stack((u_ray, e1, e2))
                    cov_ray = np.diag([sigma_range ** 2, sigma_bearing ** 2, sigma_bearing ** 2])
                    cov_body = B_body @ cov_ray @ B_body.T
                    if self.config.noise_enabled:
                        n_ray = np.array(
                            [
                                float(self._rng.normal(0.0, sigma_range)),
                                float(self._rng.normal(0.0, sigma_bearing)),
                                float(self._rng.normal(0.0, sigma_bearing)),
                            ],
                            dtype=float,
                        )
                        p_noisy_body = p_body + B_body @ n_ray
                    else:
                        p_noisy_body = p_body
                    # Reconstruct in reported VIO world frame so relative body vectors cancel VIO drift.
                    rot_est = quat_xyzw_to_matrix(state.orientation_world_xyzw)
                    meas_pos_w = np.asarray(state.position_world_m, dtype=float) + rot_est @ p_noisy_body
                    meas_cov_w = rot_est @ cov_body @ rot_est.T
                    meas_valid = True
                    meas_conf = conf

        # 2) Push into real FIFO vision latency queue and drain arrived frames into ballistic EKF.
        latency = max(0.0, float(self.config.latency_s))
        measured_this_frame = False
        latest_conf = 0.0
        if latency <= 1e-6:
            if meas_valid and meas_pos_w is not None:
                self._kf.update(meas_pos_w, time_s, meas_cov_w)
                measured_this_frame = True
                latest_conf = meas_conf
        else:
            self._queue.append((float(time_s) + latency, float(time_s), meas_valid, meas_pos_w, meas_cov_w, meas_conf))
            while self._queue and self._queue[0][0] <= float(time_s) + 1e-9:
                _, cap_t, ok, pos_w, cov_w, conf = self._queue.popleft()
                if ok and pos_w is not None:
                    self._kf.update(pos_w, cap_t, cov_w)
                    measured_this_frame = True
                    latest_conf = conf

        # 3) Emit latency-compensated EKF prediction if track is active and fresh.
        age_s = (
            max(0.0, float(time_s) - self._kf.last_meas_time_s)
            if self._kf.initialized
            else 99.0
        )
        track_valid = self._kf.initialized and (
            measured_this_frame or (self._kf.hits >= 2 and age_s <= self.config.max_coast_age_s)
        )
        if track_valid:
            p_est_w, v_est_w, az_est = self._kf.predict_at(time_s)
            yaw_est = yaw_from_quat_xyzw(state.orientation_world_xyzw)
            dp_w = p_est_w - np.asarray(state.position_world_m, dtype=float)
            p_bh = world_to_bh(tuple(float(v) for v in dp_w), yaw_est)
            v_bh = world_to_bh(tuple(float(v) for v in v_est_w), yaw_est)
            conf_out = max(self.config.min_confidence, latest_conf if measured_this_frame else 0.72)
            self._last_relative = DartRelativeEstimate(
                valid=True,
                measured_this_frame=measured_this_frame,
                pos_bh_m=tuple(float(v) for v in p_bh),
                vel_bh_mps=tuple(float(v) for v in v_bh),
                az_mps2=float(az_est),
                distance_m=float(np.linalg.norm(dp_w)),
                confidence=float(conf_out),
                track_hits=int(self._kf.hits),
                capture_time_s=float(self._kf.last_meas_time_s),
                age_s=float(age_s),
                drag_k_inv_m=float(self.config.drag_k_inv_m),
            )
            dart = DartReport(
                position_world=(float(p_est_w[0]), float(p_est_w[1]), float(p_est_w[2])),
                velocity_world=(float(v_est_w[0]), float(v_est_w[1]), float(v_est_w[2])),
                confidence=float(conf_out),
                capture_time_s=float(self._kf.last_meas_time_s),
                arrival_time_s=float(time_s),
                valid=True,
                source=ReportSource.SIM_VISION,
            )
        else:
            self._last_relative = DartRelativeEstimate(
                valid=False,
                measured_this_frame=False,
                pos_bh_m=(0.0, 0.0, 0.0),
                vel_bh_mps=(0.0, 0.0, 0.0),
                az_mps2=-self.config.prior_gravity_mps2,
                distance_m=0.0,
                confidence=0.0,
                track_hits=int(self._kf.hits),
                capture_time_s=max(0.0, float(time_s) - latency),
                age_s=float(age_s),
                drag_k_inv_m=float(self.config.drag_k_inv_m),
            )
            dart = DartReport(
                position_world=(0.0, 0.0, 0.0),
                velocity_world=(0.0, 0.0, 0.0),
                confidence=0.0,
                capture_time_s=max(0.0, float(time_s) - latency),
                arrival_time_s=float(time_s),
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
            plate=plate,
            dart=dart,
            pose_health=health,
            frame_id=frame_id,
            capture_time_s=time_s,
        )
