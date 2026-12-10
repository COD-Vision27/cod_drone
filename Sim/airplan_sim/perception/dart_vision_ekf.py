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
# Physical RMUC dart bounding dimensions for realistic projected pixel-size visibility gating.
DART_PHYSICAL_LENGTH_M = 0.28
DART_PHYSICAL_DIAMETER_M = 0.05
# Static RMUC2027 central Big Rune tower AABB for realistic line-of-sight occlusion raycasting.
BIG_RUNE_OCCLUSION_MIN_W = (-2.05, -1.58, 0.0)
BIG_RUNE_OCCLUSION_MAX_W = (2.06, 1.58, 3.55)


@dataclass(frozen=True, slots=True)
class DartVisionEKFConfig:
    """Configurable forward-camera geometry, TideSense stereo specs, latency, noise, and EKF."""

    camera_pitch_deg: float = 5.0
    horizontal_fov_deg: float = 90.0
    vertical_fov_deg: float = 62.0
    min_range_m: float = 0.25
    max_range_m: float = 18.0
    latency_s: float = 0.045
    min_confidence: float = 0.55
    noise_enabled: bool = False
    pos_noise_m_at_5m: float = 0.04
    dropout_prob: float = 0.0
    max_consecutive_dropouts: int = 2
    prior_gravity_mps2: float = GRAVITY_MPS2
    drag_k_inv_m: float = 0.0024
    max_coast_age_s: float = 0.75
    seed: int = 0
    # Real onboard TideSense OV9281 VIO depth camera parameters:
    sensor_mode: str = "tidesense_bearing_stereo"
    image_width_px: int = 640
    image_height_px: int = 400
    stereo_baseline_m: float = 0.050
    stereo_max_range_m: float = 5.5
    pixel_noise_px: float = 1.2
    disparity_noise_px: float = 0.5
    min_detect_px: float = 2.5
    occlusion_enabled: bool = True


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
    pos_std_m: float = 0.0
    stereo_active: bool = False


def _ray_hits_aabb(
    p0: np.ndarray,
    p1: np.ndarray,
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> bool:
    """Slab ray-AABB intersection test for central-tower visual occlusion."""
    d = p1 - p0
    tmin, tmax = 0.0, 1.0
    for i in range(3):
        di = float(d[i])
        if abs(di) < 1e-9:
            if float(p0[i]) < bmin[i] or float(p0[i]) > bmax[i]:
                return False
        else:
            t1 = (bmin[i] - float(p0[i])) / di
            t2 = (bmax[i] - float(p0[i])) / di
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def _camera_rotation_body_to_cam(camera_pitch_deg: float) -> np.ndarray:
    """Rotation matrix R_cb mapping body-frame vectors to pinhole camera frame (+X right, +Y down, +Z forward)."""
    p_rad = math.radians(camera_pitch_deg)
    cp = math.cos(p_rad)
    sp = math.sin(p_rad)
    return np.array(
        [
            [0.0, -1.0, 0.0],
            [sp, 0.0, -cp],
            [cp, 0.0, sp],
        ],
        dtype=float,
    )


def _project_dart_in_body_cam(
    p_body: np.ndarray,
    cfg: DartVisionEKFConfig,
) -> tuple[bool, float]:
    """Check 3D visibility of dart in forward body-mounted camera (full roll/pitch/yaw)."""
    dist = float(np.linalg.norm(p_body))
    if dist < cfg.min_range_m or dist > cfg.max_range_m:
        return False, dist
    R_cb = _camera_rotation_body_to_cam(cfg.camera_pitch_deg)
    p_cam = R_cb @ p_body
    z_c = float(p_cam[2])
    if z_c <= max(0.05, cfg.min_range_m * 0.5):
        return False, dist
    half_h = math.radians(cfg.horizontal_fov_deg * 0.5)
    half_v = math.radians(cfg.vertical_fov_deg * 0.5)
    if abs(math.atan2(float(p_cam[0]), z_c)) > half_h or abs(math.atan2(float(p_cam[1]), z_c)) > half_v:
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
            az = -self._g_prior if v3_raw >= 10.8 else -self._g_prior * (v3_raw / 15.5) ** 2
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
        q_az = (1e-4 if v3_cur >= 10.8 else 0.45) * dt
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
            if self.P[6, 6] > 0.02:
                # Proper Joseph-form scalar prior update on az = -g_prior:
                # keeps P strictly symmetric positive-definite (prevents negative eigenvalues
                # and innovation S singularity) while correcting correlated pz/vz bias.
                r_az = 0.01
                s_az = float(self.P[6, 6]) + r_az
                k_az = self.P[:, 6] / s_az
                y_az = -self._g_prior - float(self.x[6])
                self.x = self.x + k_az * y_az
                h_az = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=float)
                ikh_az = I7 - np.outer(k_az, h_az)
                self.P = ikh_az @ self.P @ ikh_az.T + np.outer(k_az, k_az) * r_az
                self.P = 0.5 * (self.P + self.P.T)
            self.x[6] = float(np.clip(self.x[6], -9.95, -9.67))
        else:
            self.x[6] = float(np.clip(self.x[6], -12.0, 0.0))
        self.hits += 1
        self.last_meas_time_s = t
        self.last_pos_meas = pos.copy()
        self.last_pos_cov = R.copy()

    def _joseph_scalar_update(
        self,
        h_vec: np.ndarray,
        innovation: float,
        r_var: float,
    ) -> None:
        """Strictly symmetric PSD Joseph-form scalar Kalman update on 7-state vector."""
        I7 = np.eye(7, dtype=float)
        r_safe = max(float(r_var), 1e-8)
        s = float(h_vec @ self.P @ h_vec) + r_safe
        if s <= 1e-10:
            return
        k = (self.P @ h_vec) / s
        self.x = self.x + k * float(innovation)
        ikh = I7 - np.outer(k, h_vec)
        self.P = ikh @ self.P @ ikh.T + np.outer(k, k) * r_safe
        self.P = 0.5 * (self.P + self.P.T)

    def update_bearing_stereo(
        self,
        z_uv: np.ndarray,
        su: float,
        sv: float,
        R_cw: np.ndarray,
        p_cam_w: np.ndarray,
        meas_time_s: float,
        *,
        z_depth: float | None = None,
        sigma_z: float | None = None,
        gate_pos_w: np.ndarray | None = None,
        plane_normal_w: np.ndarray | None = None,
    ) -> None:
        """Nonlinear 2D pinhole bearing-only + short-range stereo ballistic EKF update.

        Far-range frames (> stereo_max_range_m) supply ONLY 2D normalized image coordinates
        ``z_uv = [x_c/z_c, y_c/z_c]``; short-range frames additionally fuse real B=50 mm
        stereo depth ``z_depth`` with realistic ``sigma_z = z^2 * sigma_d / (f * B)``.
        """
        t = float(meas_time_s)
        uv = np.asarray(z_uv, dtype=float).reshape(2)
        ray_c = np.array([uv[0], uv[1], 1.0], dtype=float)
        ray_w = R_cw.T @ ray_c
        ray_w_norm = max(float(np.linalg.norm(ray_w)), 1e-9)
        ray_u = ray_w / ray_w_norm

        def _estimate_ray_point() -> tuple[np.ndarray, float]:
            if z_depth is not None and z_depth > 0.1:
                p_est = p_cam_w + R_cw.T @ (ray_c * float(z_depth))
                r_unc = max(0.20, float(sigma_z or 0.35))
                return p_est, r_unc
            if gate_pos_w is not None and plane_normal_w is not None:
                denom = float(np.dot(ray_u, plane_normal_w))
                if abs(denom) > 0.03:
                    s_hit = float(np.dot(gate_pos_w - p_cam_w, plane_normal_w)) / denom
                    if 1.0 <= s_hit <= 28.0:
                        r_unc = min(3.5, 0.50 / max(abs(denom), 0.12))
                        return p_cam_w + s_hit * ray_u, r_unc
                # Camera lies in the firing corridor plane (e.g. overhead apex station):
                # seed initial range from static distance to enemy dart bay (zero truth leak).
                d_gate = float(np.linalg.norm(gate_pos_w - p_cam_w))
                s_guess = float(np.clip(0.68 * d_gate, 4.0, 14.0))
                return p_cam_w + s_guess * ray_u, 4.0
            return p_cam_w + 10.0 * ray_u, 6.0

        if not self.initialized or (t - self.last_meas_time_s) > 0.45:
            p0, r_unc = _estimate_ray_point()
            self.initialized = True
            self.hits = 1
            self.last_meas_time_s = t
            self.last_pos_meas = p0.copy()
            self._init_r_unc = float(r_unc)
            if gate_pos_w is not None:
                v_dir = p0 - gate_pos_w
                v_dir = v_dir / max(float(np.linalg.norm(v_dir)), 1e-3)
                v_guess = 12.5 * v_dir
            else:
                v_guess = np.zeros(3, dtype=float)
            self.x = np.array(
                [p0[0], p0[1], p0[2], v_guess[0], v_guess[1], v_guess[2], -self._g_prior],
                dtype=float,
            )
            self.P = np.diag([r_unc**2, r_unc**2, r_unc**2, 25.0, 25.0, 25.0, 9.0])
            return

        dt = t - self.last_meas_time_s
        if dt <= 1e-4:
            return

        if self.hits == 1 and self.last_pos_meas is not None:
            p1, r_unc = _estimate_ray_point()
            dp = p1 - self.last_pos_meas
            v_raw = dp / dt
            v3_raw = float(np.linalg.norm(v_raw))
            if v3_raw > 26.0:
                v_raw = v_raw * (26.0 / v3_raw)
                v3_raw = 26.0
            az = -self._g_prior if v3_raw >= 10.8 else -self._g_prior * (v3_raw / 15.5) ** 2
            drag_half = 0.5 * self._drag_k * v3_raw * dt
            v_end = v_raw * max(0.5, 1.0 - drag_half)
            v_end[2] += 0.5 * az * dt
            self.x = np.array(
                [p1[0], p1[1], p1[2], v_end[0], v_end[1], v_end[2], az],
                dtype=float,
            )
            r0 = getattr(self, "_init_r_unc", r_unc)
            # Anisotropic initial covariance: tight perpendicular to ray, wide along range.
            u_r = ray_u
            ref_a = np.array([0.0, 0.0, 1.0]) if abs(u_r[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
            e1 = np.cross(u_r, ref_a)
            e1 = e1 / max(float(np.linalg.norm(e1)), 1e-9)
            e2 = np.cross(u_r, e1)
            B = np.column_stack((u_r, e1, e2))
            dist_est = max(1.0, float(np.linalg.norm(p1 - p_cam_w)))
            lat_sig = max(0.05, dist_est * max(su, sv) * 3.0)
            P_pos = B @ np.diag([r_unc**2, lat_sig**2, lat_sig**2]) @ B.T
            vel_sig_sq = min(144.0, max(4.0, (r_unc**2 + r0**2) / max(dt * dt, 1e-4) * 0.15))
            self.P = np.zeros((7, 7), dtype=float)
            self.P[:3, :3] = P_pos
            self.P[3:6, 3:6] = np.eye(3, dtype=float) * vel_sig_sq
            self.P[6, 6] = 0.02 if v3_raw >= 10.8 else 9.0
            self.hits = 2
            self.last_meas_time_s = t
            self.last_pos_meas = p1.copy()
            return

        # Nonlinear ballistic predict step (hits >= 2)
        F = np.eye(7, dtype=float)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        F[2, 6] = 0.5 * dt * dt
        F[5, 6] = dt
        v_cur = self.x[3:6]
        v3_cur = float(np.linalg.norm(v_cur))
        if self._drag_k > 0.0 and v3_cur > 1e-6:
            J_drag = -self._drag_k * (v3_cur * np.eye(3) + np.outer(v_cur, v_cur) / v3_cur)
            F[3:6, 3:6] += J_drag * dt
            F[0:3, 3:6] += 0.5 * J_drag * dt * dt

        q_pos = 1e-6
        q_vel = 0.008 * dt
        q_az = (1e-4 if v3_cur >= 10.8 else 0.45) * dt
        Q = np.diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel, q_az])

        p_pred, v_pred = self._propagate_state(
            self.x[:3], self.x[3:6], float(self.x[6]), self._drag_k, dt
        )
        self.x = np.array(
            [p_pred[0], p_pred[1], p_pred[2], v_pred[0], v_pred[1], v_pred[2], float(self.x[6])],
            dtype=float,
        )
        self.P = F @ self.P @ F.T + Q

        # 1) Exact nonlinear 2D pinhole bearing EKF update (Joseph form)
        dp_c = R_cw @ (self.x[:3] - p_cam_w)
        zc = max(float(dp_c[2]), 0.25)
        h_uv = np.array([float(dp_c[0]) / zc, float(dp_c[1]) / zc], dtype=float)
        J_proj = np.array(
            [
                [1.0 / zc, 0.0, -float(dp_c[0]) / (zc * zc)],
                [0.0, 1.0 / zc, -float(dp_c[1]) / (zc * zc)],
            ],
            dtype=float,
        )
        H_uv = np.zeros((2, 7), dtype=float)
        H_uv[:, :3] = J_proj @ R_cw
        R_uv = np.diag([max(su * su, 1e-8), max(sv * sv, 1e-8)])
        y_uv = uv - h_uv
        S_uv = H_uv @ self.P @ H_uv.T + R_uv
        K_uv = self.P @ H_uv.T @ np.linalg.inv(S_uv)
        self.x = self.x + K_uv @ y_uv
        I7 = np.eye(7, dtype=float)
        ikh = I7 - K_uv @ H_uv
        self.P = ikh @ self.P @ ikh.T + K_uv @ R_uv @ K_uv.T
        self.P = 0.5 * (self.P + self.P.T)

        # 2) Weak static RMUC corridor plane soft prior on early far-range frames (sigma = 0.45 m
        # matching static gate+base firing corridor width; resolves far-range monocular depth
        # ambiguity while close-range <=5.5 m stereo still dominates for +-0.5 m off-center aims!)
        if self.hits <= 8 and z_depth is None and gate_pos_w is not None and plane_normal_w is not None:
            h_pl = np.zeros(7, dtype=float)
            h_pl[:3] = plane_normal_w
            err_pl = -float(np.dot(self.x[:3] - gate_pos_w, plane_normal_w))
            self._joseph_scalar_update(h_pl, err_pl, 0.45 ** 2)

        # 3) Real TideSense B = 50 mm stereo depth fusion ONLY when z <= stereo_max_range_m!
        if z_depth is not None and sigma_z is not None and z_depth > 0.1:
            dp_c2 = R_cw @ (self.x[:3] - p_cam_w)
            if float(dp_c2[2]) < 0.35 * float(z_depth):
                # Defensive re-anchor if far-range bearing-only drifted near/behind camera plane.
                p_st = p_cam_w + R_cw.T @ (ray_c * float(z_depth))
                self.x[:3] = p_st
                r_re = max(0.35, float(sigma_z))
                self.P[:3, :3] = np.eye(3, dtype=float) * (r_re * r_re)
                self.P[:3, 3:] = 0.0
                self.P[3:, :3] = 0.0
            else:
                h_z = np.zeros(7, dtype=float)
                h_z[:3] = R_cw[2, :]
                self._joseph_scalar_update(h_z, float(z_depth) - float(dp_c2[2]), float(sigma_z) ** 2)

        # 4) Earth gravity prior for real-speed ballistic shots (slow-motion <= 10 m/s stays open)
        v3_post = float(np.linalg.norm(self.x[3:6]))
        if v3_post >= 10.8:
            if self.P[6, 6] > 0.02:
                h_az = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=float)
                self._joseph_scalar_update(h_az, -self._g_prior - float(self.x[6]), 0.01)
            self.x[6] = float(np.clip(self.x[6], -9.95, -9.67))
        else:
            self.x[6] = float(np.clip(self.x[6], -12.0, 0.0))

        self.hits += 1
        self.last_meas_time_s = t
        self.last_pos_meas = self.x[:3].copy()

    @property
    def pos_std_m(self) -> float:
        return math.sqrt(max(0.0, float(np.trace(self.P[:3, :3]))))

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
                sensor_mode=str(det.sensor_mode),
                camera_pitch_deg=float(det.camera_pitch_deg),
                horizontal_fov_deg=float(det.horizontal_fov_deg),
                vertical_fov_deg=float(det.vertical_fov_deg),
                image_width_px=int(det.image_width_px),
                image_height_px=int(det.image_height_px),
                stereo_baseline_m=float(det.stereo_baseline_m),
                stereo_max_range_m=float(det.stereo_max_range_m),
                pixel_noise_px=float(det.pixel_noise_px),
                disparity_noise_px=float(det.disparity_noise_px),
                min_detect_px=float(det.min_detect_px),
                max_range_m=float(det.range_m),
                latency_s=float(det.latency_s),
                min_confidence=float(det.min_confidence),
                drag_k_inv_m=drag_k,
            )
        else:
            self.config = ekf_config
        self._rng = np.random.default_rng(self.config.seed)
        self._queue: deque[dict[str, object]] = deque()
        self._kf = _BallisticKalmanFilter(
            self.config.prior_gravity_mps2,
            drag_k_inv_m=self.config.drag_k_inv_m,
        )
        self._consec_drops: int = 0
        self._last_relative: DartRelativeEstimate | None = None
        self._prev_phys_dart_pos: np.ndarray | None = None
        self._last_stereo_active: bool = False

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(self.config.seed if seed is None else int(seed))
        self._queue.clear()
        self._kf.reset()
        self._consec_drops = 0
        self._last_relative = None
        self._prev_phys_dart_pos = None
        self._last_stereo_active = False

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

        # Static RMUC arena map prior (known enemy dart gate -> own base vertical corridor;
        # zero knowledge of actual launch elevation, muzzle speed, or launch timing!).
        gate_pos_w: np.ndarray | None = None
        plane_normal_w: np.ndarray | None = None
        raw_gate = getattr(layout, "dart_launch_world", None)
        if raw_gate is not None and target is not None:
            gate_pos_w = np.asarray(raw_gate, dtype=float).reshape(3)
            base_pos_w = np.asarray(target.center_world, dtype=float).reshape(3)
            d_gb = base_pos_w[:2] - gate_pos_w[:2]
            norm_gb = float(np.linalg.norm(d_gb))
            if norm_gb > 1e-3:
                u_gb = d_gb / norm_gb
                plane_normal_w = np.array([-u_gb[1], u_gb[0], 0.0], dtype=float)

        # 1) Capture new raw camera detection (NEVER reads frame.dart_velocity_world!).
        use_bearing_stereo = self.config.sensor_mode == "tidesense_bearing_stereo"
        fx = (float(self.config.image_width_px) * 0.5) / max(
            math.tan(math.radians(self.config.horizontal_fov_deg * 0.5)), 1e-4
        )
        fy = (float(self.config.image_height_px) * 0.5) / max(
            math.tan(math.radians(self.config.vertical_fov_deg * 0.5)), 1e-4
        )
        R_cb = _camera_rotation_body_to_cam(self.config.camera_pitch_deg)

        packet: dict[str, object] = {
            "arrive_t": float(time_s) + max(0.0, float(self.config.latency_s)),
            "cap_t": float(time_s),
            "valid": False,
            "conf": 0.0,
        }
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

            # Central Big Rune tower line-of-sight occlusion check.
            if vis and use_bearing_stereo and self.config.occlusion_enabled:
                if _ray_hits_aabb(p_drone_w, p_dart_w, BIG_RUNE_OCCLUSION_MIN_W, BIG_RUNE_OCCLUSION_MAX_W):
                    vis = False

            # Realistic projected silhouette pixel-size gate (uses purely physical dart geometry
            # derived from successive positions inside the optical renderer — zero EKF leakage).
            if vis and use_bearing_stereo and self.config.min_detect_px > 0.0:
                if self._prev_phys_dart_pos is not None:
                    d_axis = p_dart_w - self._prev_phys_dart_pos
                    d_norm = float(np.linalg.norm(d_axis))
                else:
                    d_norm = 0.0
                    d_axis = np.zeros(3, dtype=float)
                if d_norm > 1e-3:
                    u_dart = d_axis / d_norm
                elif gate_pos_w is not None:
                    g_vec = p_dart_w - gate_pos_w
                    u_dart = g_vec / max(float(np.linalg.norm(g_vec)), 1e-3)
                else:
                    u_dart = np.array([1.0, 0.0, 0.0], dtype=float)
                u_los = (p_dart_w - p_drone_w) / max(dist, 1e-6)
                cos_a = min(1.0, abs(float(np.dot(u_los, u_dart))))
                sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
                eff_size_m = math.hypot(DART_PHYSICAL_LENGTH_M * sin_a, DART_PHYSICAL_DIAMETER_M * cos_a)
                px_len = eff_size_m * fx / max(dist, 0.1)
                if px_len < float(self.config.min_detect_px):
                    vis = False
            self._prev_phys_dart_pos = p_dart_w.copy()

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
                    rot_est = quat_xyzw_to_matrix(state.orientation_world_xyzw)
                    p_est_drone = np.asarray(state.position_world_m, dtype=float)
                    if use_bearing_stereo:
                        p_cam = R_cb @ p_body
                        z_c = max(float(p_cam[2]), 0.1)
                        u_true = float(p_cam[0]) / z_c
                        v_true = float(p_cam[1]) / z_c
                        # Scale pixel noise gently when noise_enabled is active (or tight nominal when off)
                        px_sig = float(self.config.pixel_noise_px) if self.config.noise_enabled else 0.35
                        su = max(px_sig / fx, 5e-4)
                        sv = max(px_sig / fy, 5e-4)
                        if self.config.noise_enabled:
                            z_uv = np.array(
                                [
                                    u_true + float(self._rng.normal(0.0, su)),
                                    v_true + float(self._rng.normal(0.0, sv)),
                                ],
                                dtype=float,
                            )
                        else:
                            z_uv = np.array([u_true, v_true], dtype=float)
                        # Real TideSense B=50 mm stereo depth ONLY within <= stereo_max_range_m!
                        z_depth: float | None = None
                        sigma_z: float | None = None
                        if z_c <= float(self.config.stereo_max_range_m):
                            disp_sig = float(self.config.disparity_noise_px) if self.config.noise_enabled else 0.15
                            sigma_z = max(
                                0.015,
                                (z_c * z_c) * disp_sig / max(fx * float(self.config.stereo_baseline_m), 1e-4),
                            )
                            z_depth = (
                                z_c + float(self._rng.normal(0.0, sigma_z))
                                if self.config.noise_enabled
                                else z_c
                            )
                        packet.update(
                            {
                                "valid": True,
                                "conf": conf,
                                "mode": "bearing_stereo",
                                "z_uv": z_uv,
                                "su": su,
                                "sv": sv,
                                "R_cw": R_cb @ rot_est.T,
                                "p_cam_w": p_est_drone,
                                "z_depth": z_depth,
                                "sigma_z": sigma_z,
                                "gate_pos_w": gate_pos_w,
                                "plane_normal_w": plane_normal_w,
                            }
                        )
                    else:
                        # Legacy 3D Cartesian proxy mode (for backward-compatible unit tests).
                        sigma_range = max(0.010, self.config.pos_noise_m_at_5m * ((dist / 5.0) ** 2))
                        sigma_bearing = max(0.006, 0.30 * self.config.pos_noise_m_at_5m * (dist / 5.0))
                        u_ray = p_body / max(dist, 1e-6)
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
                        meas_pos_w = p_est_drone + rot_est @ p_noisy_body
                        meas_cov_w = rot_est @ cov_body @ rot_est.T
                        packet.update(
                            {
                                "valid": True,
                                "conf": conf,
                                "mode": "legacy_3d",
                                "pos_w": meas_pos_w,
                                "cov_w": meas_cov_w,
                            }
                        )

        # 2) Push into real FIFO vision latency queue and drain arrived frames into ballistic EKF.
        latency = max(0.0, float(self.config.latency_s))
        measured_this_frame = False
        latest_conf = 0.0
        stereo_active = False

        def _consume(pkt: dict[str, object]) -> None:
            nonlocal measured_this_frame, latest_conf, stereo_active
            if not pkt.get("valid"):
                return
            if pkt.get("mode") == "bearing_stereo":
                self._kf.update_bearing_stereo(
                    pkt["z_uv"],
                    float(pkt["su"]),
                    float(pkt["sv"]),
                    pkt["R_cw"],
                    pkt["p_cam_w"],
                    float(pkt["cap_t"]),
                    z_depth=pkt["z_depth"],
                    sigma_z=pkt["sigma_z"],
                    gate_pos_w=pkt["gate_pos_w"],
                    plane_normal_w=pkt["plane_normal_w"],
                )
                stereo_active = pkt["z_depth"] is not None
            else:
                self._kf.update(pkt["pos_w"], float(pkt["cap_t"]), pkt["cov_w"])
            measured_this_frame = True
            latest_conf = float(pkt["conf"])

        if latency <= 1e-6:
            _consume(packet)
        else:
            self._queue.append(packet)
            while self._queue and float(self._queue[0]["arrive_t"]) <= float(time_s) + 1e-9:
                _consume(self._queue.popleft())
        if measured_this_frame:
            self._last_stereo_active = stereo_active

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
                pos_std_m=float(self._kf.pos_std_m),
                stereo_active=bool(self._last_stereo_active),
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
                pos_std_m=float(self._kf.pos_std_m),
                stereo_active=bool(self._last_stereo_active),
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
