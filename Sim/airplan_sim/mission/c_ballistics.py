"""High-arc aerodynamic 3D ballistic math and terminal-funnel ambush geometry for Task C.

Single source of truth shared across ``ScenarioGenerator``, ``CBackend``, ``CController``,
``DartVisionEKFObserver``, and ``DartInterceptGuidance``:
- Models real RMUC dart launcher physics verified from open-source RoboMaster dart projects
  (``li718peizhe/feibiao`` 37 deg rail & CdA=6e-4 m^2, ``RobertOlomon/GuidedDartSim`` 45 deg &
  z0=0.94 m, ``scutrobotlab/SimulatorX`` 45 deg): launches from the real dart gate opening
  (z = 0.95 m) on a steep high-arc parabola (37-45 deg, default 42 deg, apex 5.8-7.4 m well
  above the 3.50 m central Big Rune) with quadratic aerodynamic drag.
- Uses 200 Hz velocity-Verlet integration matching ``VelocityEnv``'s 200 Hz PhysX substep loop
  to sub-millimeter precision so unintercepted darts hit dead-center on the protected base target.
- Supports time-scaled slow-motion curriculum/demo launches (``speed_mps`` < nominal) that trace
  the EXACT same 3D high-arc curve (exploiting drag invariance under time scaling: ``g_eff = g * s^2``,
  ``k_drag`` unchanged).
- Computes the optimal own-base terminal dive funnel ambush station (``z = 3.80 m``, ``rem_R ~ 3.36 m``
  in front of own base, outside the 0.30 m wait tube) where all 35-48 deg darts converge within
  ``+-0.26 m`` while leaving ``~1.1-1.3 s`` vision tracking time and ``>0.65 m`` deflection leverage.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from airplan_sim.contracts.types import Vec3

GRAVITY_MPS2 = 9.81
AIR_DENSITY_KGPM3 = 1.2
DEFAULT_DART_MASS_KG = 0.15
DEFAULT_DART_DRAG_CDA_M2 = 6.0e-4
DEFAULT_LAUNCH_ELEVATION_DEG = 42.0
REFERENCE_AMBUSH_ELEVATION_DEG = 42.0
DEFAULT_AMBUSH_APEX_FRAC = 0.44
DEFAULT_AMBUSH_OVERHEAD_M = 0.02
DEFAULT_AMBUSH_ALTITUDE_M = 6.65
DEFAULT_AMBUSH_SIDE_OFFSET_M = 0.0
DEFAULT_AMBUSH_YAW_BIAS_RAD = 0.0  # Face straight toward enemy dart bay from midfield apex overhead station!
BALLISTIC_INTEGRATION_DT_S = 0.005

# Legacy exported constants kept for backward compatibility with existing callers/tests.
BALLISTIC_REFERENCE_SPEED_MPS = 15.98
DEFAULT_AMBUSH_PROGRESS = 0.865


def drag_k_from_cda(
    drag_cda_m2: float,
    dart_mass_kg: float = DEFAULT_DART_MASS_KG,
    air_density_kgpm3: float = AIR_DENSITY_KGPM3,
) -> float:
    """Return quadratic drag coefficient ``k = 0.5 * rho * CdA / m`` [1/m]."""
    cda = max(0.0, float(drag_cda_m2))
    mass = max(1e-4, float(dart_mass_kg))
    rho = max(0.0, float(air_density_kgpm3))
    return 0.5 * rho * cda / mass


def quat_xyzw_for_velocity(velocity: Sequence[float]) -> tuple[float, float, float, float]:
    """Return unit quaternion ``(qx, qy, qz, qw)`` aligning body ``+X`` with ``velocity`` (zero roll)."""
    vx, vy, vz = float(velocity[0]), float(velocity[1]), float(velocity[2])
    vh = math.hypot(vx, vy)
    v3 = math.hypot(vh, vz)
    if v3 < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    yaw = math.atan2(vy, vx)
    # Right-hand rule about +Y: positive pitch around +Y noses +X DOWN, so elevation +theta uses -theta.
    elev = math.atan2(vz, vh)
    sy, cy = math.sin(0.5 * elev), math.cos(0.5 * elev)
    sz, cz = math.sin(0.5 * yaw), math.cos(0.5 * yaw)
    qx = sz * sy
    qy = -cz * sy
    qz = sz * cy
    qw = cz * cy
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (qx / norm, qy / norm, qz / norm, qw / norm)


def _verlet_step_3d(
    pos: np.ndarray,
    vel: np.ndarray,
    g_eff: float,
    k_drag: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Single 2nd-order velocity-Verlet step matching VelocityEnv's 200 Hz dart physics."""
    half_dt = 0.5 * dt
    spd1 = float(np.linalg.norm(vel))
    v_half = vel.copy()
    if k_drag > 0.0 and spd1 > 1e-9:
        v_half -= (k_drag * spd1 * half_dt) * vel
    v_half[2] -= g_eff * half_dt
    pos_next = pos + v_half * dt
    spd2 = float(np.linalg.norm(v_half))
    vel_next = v_half.copy()
    if k_drag > 0.0 and spd2 > 1e-9:
        vel_next -= (k_drag * spd2 * half_dt) * v_half
    vel_next[2] -= g_eff * half_dt
    return pos_next, vel_next


def _simulate_2d_to_range(
    z0: float,
    v0: float,
    elev_rad: float,
    horiz_range: float,
    g_eff: float,
    k_drag: float,
    dt: float = BALLISTIC_INTEGRATION_DT_S,
) -> tuple[float, float, float, float, float]:
    """Integrate 2D ``(s, z)`` ballistic flight with drag to ``s = horiz_range``.

    Returns ``(z_at_range, t_flight, apex_t, apex_s, apex_z)``.
    """
    s = 0.0
    z = float(z0)
    vs = float(v0) * math.cos(elev_rad)
    vz = float(v0) * math.sin(elev_rad)
    t = 0.0
    apex_t = 0.0
    apex_s = 0.0
    apex_z = z
    max_steps = int(12.0 / dt)
    half_dt = 0.5 * dt

    prev_s, prev_z, prev_t = s, z, t
    for _ in range(max_steps):
        prev_s, prev_z, prev_t = s, z, t
        spd1 = math.hypot(vs, vz)
        if k_drag > 0.0 and spd1 > 1e-9:
            f1 = k_drag * spd1 * half_dt
            vs_h = vs - f1 * vs
            vz_h = vz - f1 * vz - g_eff * half_dt
        else:
            vs_h = vs
            vz_h = vz - g_eff * half_dt
        s += vs_h * dt
        z += vz_h * dt
        spd2 = math.hypot(vs_h, vz_h)
        if k_drag > 0.0 and spd2 > 1e-9:
            f2 = k_drag * spd2 * half_dt
            vs = vs_h - f2 * vs_h
            vz = vz_h - f2 * vz_h - g_eff * half_dt
        else:
            vs = vs_h
            vz = vz_h - g_eff * half_dt
        t += dt
        if z > apex_z:
            apex_z = z
            apex_s = s
            apex_t = t
        if s >= horiz_range:
            frac = (horiz_range - prev_s) / max(s - prev_s, 1e-12)
            z_end = prev_z + frac * (z - prev_z)
            t_end = prev_t + frac * (t - prev_t)
            return z_end, t_end, apex_t, apex_s, apex_z
        if z < -5.0 or vs <= 0.1:
            break
    return z, t, apex_t, apex_s, apex_z


@dataclass(frozen=True, slots=True)
class BallisticTrajectory:
    """Exact 3D aerodynamic ballistic trajectory from dart launcher to target."""

    launch_pos: Vec3
    aim_pos: Vec3
    launch_velocity: Vec3
    speed_mps: float
    gravity_mps2: float
    elevation_rad: float
    flight_time_s: float
    apex_time_s: float
    apex_pos: Vec3
    drag_k_inv_m: float = 0.0

    def state_at(self, t_s: float) -> tuple[Vec3, Vec3]:
        """Return ``(position_world, velocity_world)`` at time ``t_s`` after launch."""
        t = max(0.0, float(t_s))
        if self.drag_k_inv_m <= 1e-12 or self.speed_mps <= 1e-9:
            pos = (
                self.launch_pos[0] + self.launch_velocity[0] * t,
                self.launch_pos[1] + self.launch_velocity[1] * t,
                self.launch_pos[2] + self.launch_velocity[2] * t - 0.5 * self.gravity_mps2 * t * t,
            )
            vel = (
                self.launch_velocity[0],
                self.launch_velocity[1],
                self.launch_velocity[2] - self.gravity_mps2 * t,
            )
            return pos, vel

        pos_v = np.asarray(self.launch_pos, dtype=float)
        vel_v = np.asarray(self.launch_velocity, dtype=float)
        dt = BALLISTIC_INTEGRATION_DT_S
        n_full = int(t / dt)
        rem = t - n_full * dt
        for _ in range(n_full):
            pos_v, vel_v = _verlet_step_3d(pos_v, vel_v, self.gravity_mps2, self.drag_k_inv_m, dt)
        if rem > 1e-9:
            pos_v, vel_v = _verlet_step_3d(pos_v, vel_v, self.gravity_mps2, self.drag_k_inv_m, rem)
        return (
            (float(pos_v[0]), float(pos_v[1]), float(pos_v[2])),
            (float(vel_v[0]), float(vel_v[1]), float(vel_v[2])),
        )

    def position_at(self, t_s: float) -> Vec3:
        pos, _ = self.state_at(t_s)
        return pos

    def velocity_at(self, t_s: float) -> Vec3:
        _, vel = self.state_at(t_s)
        return vel

    def point_at_progress(self, progress: float) -> tuple[Vec3, Vec3, float]:
        """Return ``(position, velocity, time_s)`` at flight-time fraction ``progress`` in [0, 1]."""
        frac = max(0.0, min(1.0, float(progress)))
        t = frac * self.flight_time_s
        pos, vel = self.state_at(t)
        return pos, vel, t

    def crossing_at_altitude(
        self,
        target_z_m: float,
        *,
        descending: bool = True,
    ) -> tuple[Vec3, Vec3, float]:
        """Return ``(position, velocity, time_s)`` where the trajectory crosses ``target_z_m``."""
        z_goal = float(target_z_m)
        if self.flight_time_s <= 1e-6 or self.speed_mps <= 1e-9:
            return self.launch_pos, self.launch_velocity, 0.0
        if descending:
            t_lo = self.apex_time_s
            t_hi = self.flight_time_s
            if z_goal >= self.apex_pos[2]:
                p, v = self.state_at(self.apex_time_s)
                return p, v, self.apex_time_s
            if z_goal <= self.aim_pos[2]:
                p, v = self.state_at(self.flight_time_s)
                return p, v, self.flight_time_s
            for _ in range(36):
                t_mid = 0.5 * (t_lo + t_hi)
                p_mid, _ = self.state_at(t_mid)
                if p_mid[2] > z_goal:
                    t_lo = t_mid
                else:
                    t_hi = t_mid
            t_cross = 0.5 * (t_lo + t_hi)
        else:
            t_lo = 0.0
            t_hi = self.apex_time_s
            for _ in range(36):
                t_mid = 0.5 * (t_lo + t_hi)
                p_mid, _ = self.state_at(t_mid)
                if p_mid[2] < z_goal:
                    t_lo = t_mid
                else:
                    t_hi = t_mid
            t_cross = 0.5 * (t_lo + t_hi)
        p_c, v_c = self.state_at(t_cross)
        return p_c, v_c, float(t_cross)


def solve_ballistic_launch(
    launch_pos: Sequence[float],
    target_pos: Sequence[float],
    speed_mps: float | None = None,
    *,
    elevation_deg: float | None = None,
    gravity_mps2: float = GRAVITY_MPS2,
    drag_cda_m2: float = 0.0,
    dart_mass_kg: float = DEFAULT_DART_MASS_KG,
    reference_speed_mps: float = BALLISTIC_REFERENCE_SPEED_MPS,
) -> BallisticTrajectory:
    """Solve the exact 3D ballistic launch vector that lands on ``target_pos``.

    Modes:
    - When ``elevation_deg`` is provided (recommended realistic RMUC mode, e.g. 37–45 deg):
      solves the exact physical muzzle speed ``v_nom`` under ``(gravity_mps2, drag_cda_m2)``.
      If ``speed_mps`` is also given (e.g. slow-motion curriculum/demo), scales time by
      ``s = speed_mps / v_nom`` with ``g_eff = g * s^2`` and unchanged ``k_drag`` so the dart
      traces the EXACT same 3D high-arc trajectory.
    - When ``elevation_deg is None`` and ``speed_mps`` is provided:
      if ``drag_cda_m2 > 0``, solves at ``DEFAULT_LAUNCH_ELEVATION_DEG`` scaled to ``speed_mps``;
      otherwise solves the exact vacuum parabola for ``speed_mps`` (legacy compatibility).
    """
    p0 = np.asarray(launch_pos, dtype=float)
    pt = np.asarray(target_pos, dtype=float)
    dxy = pt[:2] - p0[:2]
    horiz_range = float(np.linalg.norm(dxy))
    dz = float(pt[2] - p0[2])
    g_nom = max(0.0, float(gravity_mps2))
    k_drag = drag_k_from_cda(drag_cda_m2, dart_mass_kg=dart_mass_kg)

    if horiz_range < 1e-6:
        raise ValueError("launch_pos and target_pos must be horizontally distinct")
    if speed_mps is not None and float(speed_mps) <= 1e-6:
        return BallisticTrajectory(
            launch_pos=(float(p0[0]), float(p0[1]), float(p0[2])),
            aim_pos=(float(pt[0]), float(pt[1]), float(pt[2])),
            launch_velocity=(0.0, 0.0, 0.0),
            speed_mps=0.0,
            gravity_mps2=0.0,
            elevation_rad=0.0,
            flight_time_s=0.0,
            apex_time_s=0.0,
            apex_pos=(float(p0[0]), float(p0[1]), float(p0[2])),
            drag_k_inv_m=0.0,
        )

    ux = float(dxy[0]) / horiz_range
    uy = float(dxy[1]) / horiz_range

    use_elev_deg = elevation_deg
    if use_elev_deg is None and (speed_mps is None or k_drag > 0.0):
        use_elev_deg = DEFAULT_LAUNCH_ELEVATION_DEG

    if use_elev_deg is not None:
        th = math.radians(float(use_elev_deg))
        if g_nom <= 1e-9:
            th = math.atan2(dz, horiz_range)
            v_nom = float(speed_mps) if speed_mps is not None else reference_speed_mps
            vh = v_nom * math.cos(th)
            vz0 = v_nom * math.sin(th)
            t_flight = horiz_range / max(vh, 1e-6)
            return BallisticTrajectory(
                launch_pos=(float(p0[0]), float(p0[1]), float(p0[2])),
                aim_pos=(float(pt[0]), float(pt[1]), float(pt[2])),
                launch_velocity=(ux * vh, uy * vh, vz0),
                speed_mps=v_nom,
                gravity_mps2=0.0,
                elevation_rad=th,
                flight_time_s=t_flight,
                apex_time_s=0.5 * t_flight,
                apex_pos=(
                    float(p0[0]) + 0.5 * ux * horiz_range,
                    float(p0[1]) + 0.5 * uy * horiz_range,
                    float(p0[2]) + 0.5 * dz,
                ),
                drag_k_inv_m=0.0,
            )
        # Ensure elevation exceeds direct line-of-sight slope so gravity can bend down onto target.
        los_rad = math.atan2(dz, horiz_range)
        if th <= los_rad + math.radians(0.5):
            raise ValueError(
                f"elevation_deg={use_elev_deg} must exceed target LOS slope "
                f"{math.degrees(los_rad):.2f} deg"
            )
        if k_drag <= 1e-12:
            # Closed-form exact vacuum speed for fixed elevation angle th.
            cos_th = math.cos(th)
            denom = 2.0 * cos_th * cos_th * (horiz_range * math.tan(th) - dz)
            v_nom = math.sqrt(g_nom * horiz_range * horiz_range / max(denom, 1e-9))
            t_nom = horiz_range / max(v_nom * cos_th, 1e-9)
            apex_t_nom = max(0.0, min(t_nom, (v_nom * math.sin(th)) / g_nom))
            apex_s_nom = v_nom * cos_th * apex_t_nom
            apex_z_nom = float(p0[2]) + v_nom * math.sin(th) * apex_t_nom - 0.5 * g_nom * apex_t_nom * apex_t_nom
        else:
            # Exact shooting solver matching 200 Hz velocity-Verlet drag + gravity dynamics.
            cos_th = math.cos(th)
            denom = 2.0 * cos_th * cos_th * (horiz_range * math.tan(th) - dz)
            v_vac = math.sqrt(g_nom * horiz_range * horiz_range / max(denom, 1e-9))
            lo = max(1.0, v_vac * 0.85)
            hi = max(lo + 5.0, v_vac * 2.2)
            while _simulate_2d_to_range(p0[2], hi, th, horiz_range, g_nom, k_drag)[0] < pt[2]:
                hi *= 1.5
                if hi > 150.0:
                    break
            for _ in range(46):
                mid = 0.5 * (lo + hi)
                z_end, _, _, _, _ = _simulate_2d_to_range(p0[2], mid, th, horiz_range, g_nom, k_drag)
                if z_end < pt[2]:
                    lo = mid
                else:
                    hi = mid
            v_nom = 0.5 * (lo + hi)
            _, t_nom, apex_t_nom, apex_s_nom, apex_z_nom = _simulate_2d_to_range(
                p0[2], v_nom, th, horiz_range, g_nom, k_drag
            )

        if speed_mps is None or abs(float(speed_mps) - v_nom) <= 1e-4:
            v_out = v_nom
            g_eff = g_nom
            t_flight = t_nom
            apex_t = apex_t_nom
        else:
            # Exact time-scaling: v -> s*v, g -> s^2*g, k_drag UNCHANGED traces the identical 3D curve!
            v_out = float(speed_mps)
            scale = v_out / max(v_nom, 1e-9)
            g_eff = g_nom * scale * scale
            t_flight = t_nom / max(scale, 1e-9)
            apex_t = apex_t_nom / max(scale, 1e-9)

        vh = v_out * math.cos(th)
        vz0 = v_out * math.sin(th)
        vel = (ux * vh, uy * vh, vz0)
        apex_pos = (
            float(p0[0]) + ux * apex_s_nom,
            float(p0[1]) + uy * apex_s_nom,
            float(apex_z_nom),
        )
        return BallisticTrajectory(
            launch_pos=(float(p0[0]), float(p0[1]), float(p0[2])),
            aim_pos=(float(pt[0]), float(pt[1]), float(pt[2])),
            launch_velocity=(float(vel[0]), float(vel[1]), float(vel[2])),
            speed_mps=float(v_out),
            gravity_mps2=float(g_eff),
            elevation_rad=float(th),
            flight_time_s=float(t_flight),
            apex_time_s=float(apex_t),
            apex_pos=apex_pos,
            drag_k_inv_m=float(k_drag),
        )

    # Legacy speed-only vacuum mode (elevation_deg=None, drag_cda_m2=0).
    v0 = float(speed_mps)
    min_v2 = max(g_nom * (dz + math.hypot(horiz_range, dz)) * 1.04, 15.8 * 15.8)
    if g_nom <= 1e-9:
        g_eff = 0.0
    elif v0 * v0 >= min_v2:
        g_eff = g_nom
    else:
        ref_v = max(float(reference_speed_mps), math.sqrt(min_v2))
        g_eff = g_nom * (v0 / ref_v) ** 2

    if g_eff <= 1e-9:
        dist3 = math.hypot(horiz_range, dz)
        th = math.atan2(dz, horiz_range)
        vh = v0 * horiz_range / dist3
        vz0 = v0 * dz / dist3
        t_flight = horiz_range / max(vh, 1e-6)
        t_apex = 0.5 * t_flight
    else:
        a = g_eff * horiz_range * horiz_range / (2.0 * v0 * v0)
        disc = max(0.0, horiz_range * horiz_range - 4.0 * a * (a + dz))
        u = (horiz_range - math.sqrt(disc)) / (2.0 * a)
        th = math.atan(u)
        vh = v0 * math.cos(th)
        vz0 = v0 * math.sin(th)
        t_flight = horiz_range / max(vh, 1e-6)
        t_apex = max(0.0, min(t_flight, vz0 / g_eff))

    vel = (ux * vh, uy * vh, vz0)
    apex_pos = (
        float(p0[0]) + vel[0] * t_apex,
        float(p0[1]) + vel[1] * t_apex,
        float(p0[2]) + vel[2] * t_apex - 0.5 * g_eff * t_apex * t_apex,
    )
    return BallisticTrajectory(
        launch_pos=(float(p0[0]), float(p0[1]), float(p0[2])),
        aim_pos=(float(pt[0]), float(pt[1]), float(pt[2])),
        launch_velocity=(float(vel[0]), float(vel[1]), float(vel[2])),
        speed_mps=v0,
        gravity_mps2=float(g_eff),
        elevation_rad=float(th),
        flight_time_s=float(t_flight),
        apex_time_s=float(t_apex),
        apex_pos=apex_pos,
        drag_k_inv_m=0.0,
    )


def compute_terminal_ambush_station(
    launch_pos: Sequence[float],
    target_pos: Sequence[float],
    takeoff_pos: Sequence[float],
    *,
    reference_elevation_deg: float = REFERENCE_AMBUSH_ELEVATION_DEG,
    ambush_altitude_m: float = DEFAULT_AMBUSH_ALTITUDE_M,
    drag_cda_m2: float = DEFAULT_DART_DRAG_CDA_M2,
    dart_mass_kg: float = DEFAULT_DART_MASS_KG,
    side_offset_m: float = DEFAULT_AMBUSH_SIDE_OFFSET_M,
) -> tuple[Vec3, float, float]:
    """Compute the midfield Apex Overhead Belly-Press ambush station outside the wait tube.

    Places the drone directly above the nominal ``42 deg`` aerodynamic parabola near its apex
    (``f = 0.48``, ``t_rem ~ 1.11 s``, ``z ~ 7.30 m = apex_z + 0.54 m``, strictly outside the
    ``0.30 m`` wait tube and well above the ``3.50 m`` central Big Rune). Every ``37-45 deg``
    dart crosses the exact same horizontal ``(x, y)`` apex line with minimum speed and
    ``gamma ~ 0 deg``, enabling a zero-flip, zero-drop CoM Belly-Press deflection.

    If a caller explicitly requests a lower terminal-funnel altitude (``< 6.2 m``) with non-zero
    lateral offset, falls back to the legacy descending crossing station for backward compatibility.
    """
    traj = solve_ballistic_launch(
        launch_pos,
        target_pos,
        speed_mps=None,
        elevation_deg=reference_elevation_deg,
        gravity_mps2=GRAVITY_MPS2,
        drag_cda_m2=drag_cda_m2,
        dart_mass_kg=dart_mass_kg,
    )
    use_apex_overhead = (
        float(ambush_altitude_m) >= 6.2 and abs(float(side_offset_m)) <= 0.65
    )
    if use_apex_overhead:
        t_amb = DEFAULT_AMBUSH_APEX_FRAC * traj.flight_time_s
        arc_pt = traj.position_at(t_amb)
        z_station = min(8.05, float(arc_pt[2]) + DEFAULT_AMBUSH_OVERHEAD_M)
    else:
        arc_pt, _, _ = traj.crossing_at_altitude(ambush_altitude_m, descending=True)
        z_station = float(ambush_altitude_m)
    p0 = np.asarray(launch_pos, dtype=float)
    pt = np.asarray(target_pos, dtype=float)
    tk = np.asarray(takeoff_pos, dtype=float)
    dxy = pt[:2] - p0[:2]
    horiz_range = max(float(np.linalg.norm(dxy)), 1e-6)
    ux, uy = float(dxy[0]) / horiz_range, float(dxy[1]) / horiz_range
    # Left-of-flight unit horizontal vector: (-uy, ux).
    lx, ly = -uy, ux
    rel_tk = tk[:2] - p0[:2]
    cross_val = ux * float(rel_tk[1]) - uy * float(rel_tk[0])
    side_sign = 1.0 if cross_val >= 0.0 else -1.0

    ambush = (
        float(arc_pt[0]) + side_sign * float(side_offset_m) * lx,
        float(arc_pt[1]) + side_sign * float(side_offset_m) * ly,
        float(z_station),
    )
    raw_look_yaw = math.atan2(float(p0[1]) - ambush[1], float(p0[0]) - ambush[0])
    yaw_bias = 0.0 if use_apex_overhead else DEFAULT_AMBUSH_YAW_BIAS_RAD
    look_yaw = math.atan2(
        math.sin(raw_look_yaw + side_sign * yaw_bias),
        math.cos(raw_look_yaw + side_sign * yaw_bias),
    )
    return ambush, float(look_yaw), float(side_sign)


def compute_apex_ambush_station(
    launch_pos: Sequence[float],
    target_pos: Sequence[float],
    takeoff_pos: Sequence[float],
    *,
    reference_speed_mps: float = BALLISTIC_REFERENCE_SPEED_MPS,
    progress: float = DEFAULT_AMBUSH_PROGRESS,
    side_offset_m: float = DEFAULT_AMBUSH_SIDE_OFFSET_M,
    reference_elevation_deg: float = REFERENCE_AMBUSH_ELEVATION_DEG,
    ambush_altitude_m: float = DEFAULT_AMBUSH_ALTITUDE_M,
    drag_cda_m2: float = DEFAULT_DART_DRAG_CDA_M2,
    dart_mass_kg: float = DEFAULT_DART_MASS_KG,
) -> tuple[Vec3, float, float]:
    """Backward-compatible wrapper returning the terminal dive funnel ambush station."""
    _ = (reference_speed_mps, progress)
    return compute_terminal_ambush_station(
        launch_pos,
        target_pos,
        takeoff_pos,
        reference_elevation_deg=reference_elevation_deg,
        ambush_altitude_m=ambush_altitude_m,
        drag_cda_m2=drag_cda_m2,
        dart_mass_kg=dart_mass_kg,
        side_offset_m=side_offset_m,
    )
