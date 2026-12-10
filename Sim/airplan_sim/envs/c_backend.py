"""Isaac backend for task C: drone velocity control plus a physical dart."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from airplan_sim.envs.backend import BackendFrame
from airplan_sim.envs.isaac_backend import IsaacBackend
from airplan_sim.envs.scenario import PlatePlacement, ScenarioLayout
from airplan_sim.mission.c_ballistics import (
    DEFAULT_DART_DRAG_CDA_M2,
    DEFAULT_DART_MASS_KG,
    DEFAULT_LAUNCH_ELEVATION_DEG,
    GRAVITY_MPS2,
    quat_xyzw_for_velocity,
    solve_ballistic_launch,
)
from airplan_sim.mission.c_intercept import (
    DartContact,
    direction_change_angle,
    point_plate_distance,
    side_ratio,
)

DART_PRIM = "/World/Arena/Dart"
DART_CONTACT_FORCE_N = 0.2
PLATE_HIT_FORCE_N = 0.1
DART_DRONE_CONTACT_M = 0.55
PLATE_HIT_CONTACT_M = 0.30
PLATE_HIT_RECT_M = {"small": (0.135, 0.125), "large": (0.230, 0.127)}


class CBackend:
    """Advance the VelocityEnv and a separate dart rigid body in one scene."""

    def __init__(
        self,
        isaac: IsaacBackend,
        flight_env,
        *,
        launch_delay_s: float,
        dart_prim: str = DART_PRIM,
        contact_dt_s: float = 0.05,
        manual_launch: bool = False,
        dart_mass_kg: float = DEFAULT_DART_MASS_KG,
        downwash_wake_enabled: bool = False,
    ) -> None:
        if launch_delay_s < 0.0 or not np.isfinite(launch_delay_s):
            raise ValueError("launch_delay_s must be finite and nonnegative.")
        if not getattr(flight_env, "extra_rigids", None):
            raise ValueError("VelocityEnv was built without the dart rigid body.")
        if not getattr(flight_env, "extra_contact_sensors", None):
            raise ValueError("VelocityEnv was built without the dart contact sensor.")
        self._isaac = isaac
        self._flight_env = flight_env
        self._dart_prim = dart_prim
        self._launch_delay_s = float(launch_delay_s)
        self._manual_launch = bool(manual_launch)
        self._dt = float(contact_dt_s)
        self._dart_mass_kg = max(0.02, float(dart_mass_kg))
        self._downwash_wake_enabled = bool(downwash_wake_enabled)
        self._dart = flight_env.extra_rigids[0]
        self._dart_sensor = flight_env.extra_contact_sensors[0]
        self._layout: ScenarioLayout | None = None
        self._plate: PlatePlacement | None = None
        self._plate_rect = (0.135, 0.125)
        self._launch_velocity = np.zeros(3)
        self._launch_gravity_mps2 = GRAVITY_MPS2
        self._launch_drag_k_inv_m = 0.0
        self._launch_elevation_deg: float | None = DEFAULT_LAUNCH_ELEVATION_DEG
        self._launched = False
        self._gravity = False
        self._now_s = 0.0
        self._dart_contact: DartContact | None = None
        self._plate_hit = False
        self._min_plate_distance: float | None = None
        self._last_drone_velocity = np.zeros(3)
        self._last_dart_velocity = np.zeros(3)
        self._last_dart_position = np.zeros(3)
        self._contact_time: float | None = None
        self._post_contact_velocity: np.ndarray | None = None

    def reset(self, layout: ScenarioLayout) -> BackendFrame:
        if layout.dart_launch_world is None or layout.dart_velocity_world is None:
            raise ValueError("Task C layout must contain dart launch state.")
        frame = self._isaac.reset(layout)
        self._layout = layout
        self._plate = layout.target_plate()
        if self._plate is None:
            raise ValueError("The C scene has no protected plate.")
        rect = PLATE_HIT_RECT_M.get(self._plate.size_class)
        if rect is None:
            raise ValueError(f"Unsupported plate size class {self._plate.size_class!r}.")
        self._plate_rect = rect
        self._launch_velocity = np.asarray(layout.dart_velocity_world, dtype=float)
        self._launch_gravity_mps2 = float(getattr(layout, "dart_gravity_mps2", 0.0))
        self._launch_drag_k_inv_m = float(getattr(layout, "dart_drag_k_inv_m", 0.0))
        self._launch_elevation_deg = getattr(layout, "dart_elevation_deg", None)
        self._stationary_dart = float(np.linalg.norm(self._launch_velocity)) < 1e-6
        self._dart.reset()
        self._orient_dart_at_launch(layout.dart_launch_world, self._launch_velocity)
        zero = torch.zeros((1, 6), device=self._dart.device)
        self._dart.write_root_com_velocity_to_sim_index(root_velocity=zero)
        self._dart_sensor.reset()
        if hasattr(self._flight_env, "extra_gravity_mps2"):
            self._flight_env.extra_gravity_mps2 = 0.0
        if hasattr(self._flight_env, "extra_drag_k_inv_m"):
            self._flight_env.extra_drag_k_inv_m = 0.0
        if hasattr(self._flight_env, "extra_weathervane_align"):
            self._flight_env.extra_weathervane_align = False
        if hasattr(self._flight_env, "extra_downwash_enabled"):
            self._flight_env.extra_downwash_enabled = False
        if hasattr(self._flight_env, "extra_dart_mass_kg"):
            self._flight_env.extra_dart_mass_kg = float(self._dart_mass_kg)
        if hasattr(self._flight_env, "extra_wake_impulse_ns"):
            self._flight_env.extra_wake_impulse_ns = 0.0
        if hasattr(self._flight_env, "extra_wake_snapshot"):
            self._flight_env.extra_wake_snapshot = None
        self._launched = False
        self._gravity = False
        self._now_s = float(frame.state.use_time_s)
        self._dart_contact = None
        self._plate_hit = False
        self._min_plate_distance = None
        self._contact_time = None
        self._post_contact_velocity = None
        self._last_drone_velocity = np.asarray(frame.state.velocity_world_mps)
        self._last_dart_velocity = np.zeros(3)
        self._last_dart_position = np.asarray(layout.dart_launch_world, dtype=float)
        return self._decorate(frame)

    def trigger_launch(
        self,
        speed_mps: float | None = None,
        *,
        elevation_deg: float | None = None,
        aim_offset_world_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> bool:
        """Manually launch the dart on an exact high-arc aerodynamic parabola (interactive replay)."""
        if self._launched or self._layout is None or self._plate is None:
            return False
        if speed_mps is not None or elevation_deg is not None or any(abs(v) > 1e-9 for v in aim_offset_world_m):
            req_speed: float | None = None
            if speed_mps is not None:
                req_speed = float(speed_mps)
                if not np.isfinite(req_speed) or req_speed <= 0.0:
                    raise ValueError("speed_mps must be finite and positive.")
            elev = (
                float(elevation_deg)
                if elevation_deg is not None
                else (
                    float(self._launch_elevation_deg)
                    if self._launch_elevation_deg is not None
                    else DEFAULT_LAUNCH_ELEVATION_DEG
                )
            )
            launch = np.asarray(self._layout.dart_launch_world, dtype=float)
            aim = np.asarray(self._plate.center_world, dtype=float) + np.asarray(
                aim_offset_world_m, dtype=float
            )
            # Recover CdA from current layout drag_k (defaults to real feibiao CdA=6e-4).
            cda = (
                self._launch_drag_k_inv_m * DEFAULT_DART_MASS_KG / 0.6
                if self._launch_drag_k_inv_m > 0.0
                else DEFAULT_DART_DRAG_CDA_M2
            )
            traj = solve_ballistic_launch(
                launch,
                aim,
                req_speed,
                elevation_deg=elev,
                gravity_mps2=GRAVITY_MPS2,
                drag_cda_m2=cda,
                dart_mass_kg=self._dart_mass_kg,
            )
            self._launch_velocity = np.asarray(traj.launch_velocity, dtype=float)
            self._launch_gravity_mps2 = float(traj.gravity_mps2)
            self._launch_drag_k_inv_m = float(traj.drag_k_inv_m)
            self._launch_elevation_deg = float(np.degrees(traj.elevation_rad))
            self._orient_dart_at_launch(launch, self._launch_velocity)
        elif float(np.linalg.norm(self._launch_velocity)) < 1e-6:
            return False
        self._stationary_dart = False
        self._set_dart_velocity(self._launch_velocity)
        if hasattr(self._flight_env, "extra_gravity_mps2"):
            self._flight_env.extra_gravity_mps2 = float(self._launch_gravity_mps2)
        if hasattr(self._flight_env, "extra_drag_k_inv_m"):
            self._flight_env.extra_drag_k_inv_m = float(self._launch_drag_k_inv_m)
        if hasattr(self._flight_env, "extra_weathervane_align"):
            self._flight_env.extra_weathervane_align = True
        if hasattr(self._flight_env, "extra_downwash_enabled"):
            self._flight_env.extra_downwash_enabled = bool(self._downwash_wake_enabled)
        if hasattr(self._flight_env, "extra_dart_mass_kg"):
            self._flight_env.extra_dart_mass_kg = float(self._dart_mass_kg)
        self._gravity = self._launch_gravity_mps2 > 0.0
        self._launched = True
        return True

    def _orient_dart_at_launch(self, launch_pos, launch_vel) -> None:
        lp = np.asarray(launch_pos, dtype=float)
        lv = np.asarray(launch_vel, dtype=float)
        v_norm = float(np.linalg.norm(lv))
        if v_norm < 1e-6 and self._plate is not None:
            lv = np.asarray(self._plate.center_world, dtype=float) - lp
            v_norm = float(np.linalg.norm(lv))
        qx, qy, qz, qw = quat_xyzw_for_velocity(lv) if v_norm > 1e-6 else (0.0, 0.0, 0.0, 1.0)
        pose_tensor = self._dart.data.root_link_pose_w.torch[0].clone()
        pose_tensor[0] = float(lp[0])
        pose_tensor[1] = float(lp[1])
        pose_tensor[2] = float(lp[2])
        pose_tensor[3] = float(qx)
        pose_tensor[4] = float(qy)
        pose_tensor[5] = float(qz)
        pose_tensor[6] = float(qw)
        self._dart.write_root_link_pose_to_sim_index(root_pose=pose_tensor.reshape(1, 7))

    def step(
        self, v_fwd_mps: float, v_lat_mps: float, yaw_rate_rad_s: float
    ) -> BackendFrame:
        if (
            not self._launched
            and not self._manual_launch
            and not getattr(self, "_stationary_dart", False)
            and self._now_s >= self._launch_delay_s
        ):
            self._set_dart_velocity(self._launch_velocity)
            if hasattr(self._flight_env, "extra_gravity_mps2"):
                self._flight_env.extra_gravity_mps2 = float(self._launch_gravity_mps2)
            if hasattr(self._flight_env, "extra_drag_k_inv_m"):
                self._flight_env.extra_drag_k_inv_m = float(self._launch_drag_k_inv_m)
            if hasattr(self._flight_env, "extra_weathervane_align"):
                self._flight_env.extra_weathervane_align = True
            if hasattr(self._flight_env, "extra_downwash_enabled"):
                self._flight_env.extra_downwash_enabled = bool(self._downwash_wake_enabled)
            if hasattr(self._flight_env, "extra_dart_mass_kg"):
                self._flight_env.extra_dart_mass_kg = float(self._dart_mass_kg)
            self._gravity = self._launch_gravity_mps2 > 0.0
            self._launched = True
        # Fallback gravity for mock/legacy flight_env without 200 Hz substep extra_gravity_mps2.
        if (
            self._gravity
            and self._launched
            and not hasattr(self._flight_env, "extra_gravity_mps2")
        ):
            g_step = self._launch_gravity_mps2 if self._launch_gravity_mps2 > 0.0 else GRAVITY_MPS2
            velocity = self._dart.data.root_com_vel_w.torch[0].clone()
            velocity[2] -= g_step * self._dt
            self._dart.write_root_com_velocity_to_sim_index(
                root_velocity=velocity.reshape(1, 6)
            )
        frame = self._isaac.step(v_fwd_mps, v_lat_mps, yaw_rate_rad_s)
        self._dart.update(self._dt)
        peaks = getattr(self._flight_env, "extra_contact_peak_forces_w", None)
        if peaks is None:
            self._dart_sensor.update(self._dt)
        self._now_s = float(frame.state.use_time_s)
        dart_position = np.asarray(self._dart_position())
        dart_velocity = np.asarray(self._dart_velocity())
        force = self._contact_force()
        drone_position = np.asarray(frame.state.position_world_m)

        # Use 200 Hz substep snapshots when available so 20 m/s darts NEVER tunnel past contact detection!
        snaps = getattr(self._flight_env, "extra_contact_snapshots", None)
        snap = snaps[0] if snaps and len(snaps) > 0 else None
        sub_positions = getattr(self._flight_env, "extra_substep_positions", None)
        sub_pos_list = sub_positions[0] if sub_positions and len(sub_positions) > 0 else ()

        if snap is not None and float(snap["force_n"]) > DART_CONTACT_FORCE_N:
            contact_drone_dist = float(snap["drone_dart_dist_m"])
            contact_dart_pos = np.asarray(snap["dart_pos"], dtype=float)
            contact_drone_pos = np.asarray(snap["drone_pos"], dtype=float)
            contact_drone_vel = np.asarray(snap["drone_vel_pre"], dtype=float)
            contact_dart_vel = np.asarray(snap["dart_vel_pre"], dtype=float)
            post_dart_vel = np.asarray(snap["dart_vel_post"], dtype=float)
            force = max(force, float(snap["force_n"]))
        else:
            contact_drone_dist = float(np.linalg.norm(dart_position - drone_position))
            contact_dart_pos = dart_position
            contact_drone_pos = drone_position
            contact_drone_vel = self._last_drone_velocity
            contact_dart_vel = self._last_dart_velocity
            post_dart_vel = dart_velocity

        plate_distance = self._plate_distance(dart_position)
        if sub_pos_list:
            for sp in sub_pos_list:
                plate_distance = min(plate_distance, self._plate_distance(np.asarray(sp, dtype=float)))
        if self._launched and not self._plate_hit:
            if self._min_plate_distance is None:
                self._min_plate_distance = plate_distance
            else:
                self._min_plate_distance = min(self._min_plate_distance, plate_distance)

        if (
            self._dart_contact is None
            and self._launched
            and force > DART_CONTACT_FORCE_N
            and contact_drone_dist < DART_DRONE_CONTACT_M
            and not self._plate_hit
        ):
            normal = self._contact_normal(contact_dart_pos, contact_drone_pos)
            # True physical collision impulse J = m_dart * ||v_post - v_pre|| (fallback: F * 5 ms).
            dv_dart = float(np.linalg.norm(post_dart_vel - contact_dart_vel))
            phys_impulse = (
                self._dart_mass_kg * dv_dart
                if dv_dart > 1e-4
                else force * 0.005
            )
            impact_omega = (
                float(snap.get("drone_omega_post", 0.0))
                if snap is not None and isinstance(snap, dict)
                else 0.0
            )
            self._dart_contact = DartContact(
                t_s=self._now_s,
                drone_velocity_world=tuple(float(v) for v in contact_drone_vel),
                dart_velocity_world=tuple(float(v) for v in contact_dart_vel),
                relative_velocity_world=tuple(
                    float(v) for v in (contact_dart_vel - contact_drone_vel)
                ),
                contact_normal_world=tuple(float(v) for v in normal),
                side_ratio=side_ratio(contact_drone_vel, contact_dart_vel),
                active_speed_mps=float(np.linalg.norm(contact_drone_vel)),
                pre_contact_hover_s=0.0,
                contact_point_world=tuple(float(v) for v in contact_dart_pos),
                impulse_ns=phys_impulse,
                impact_angular_speed_rad_s=impact_omega,
                is_wake_deflection=False,
            )
            self._contact_time = self._now_s
            self._post_contact_velocity = post_dart_vel.copy()
            # Deflection verification is about the post-contact trajectory only.
            self._min_plate_distance = self._plate_distance(dart_position)
            self._gravity = True
            if hasattr(self._flight_env, "extra_weathervane_align"):
                self._flight_env.extra_weathervane_align = False
            if hasattr(self._flight_env, "extra_gravity_mps2") and self._flight_env.extra_gravity_mps2 <= 0.0:
                self._flight_env.extra_gravity_mps2 = GRAVITY_MPS2
        elif (
            self._dart_contact is None
            and self._launched
            and self._downwash_wake_enabled
            and not self._plate_hit
        ):
            # Non-contact rotor downwash wake deflection: once the dart has passed beneath the
            # drone's rotor slipstream and received measurable aerodynamic impulse, transition
            # cleanly into VERIFY with zero rigid-body collision shock!
            wake_imp = float(getattr(self._flight_env, "extra_wake_impulse_ns", 0.0))
            wake_snap = getattr(self._flight_env, "extra_wake_snapshot", None)
            dart_spd = float(np.linalg.norm(dart_velocity))
            passed_drone = (
                dart_spd > 0.5
                and float(np.dot(dart_position - drone_position, dart_velocity)) / dart_spd > 0.35
            )
            if wake_imp >= 0.03 and wake_snap is not None and passed_drone:
                w_drone_v = np.asarray(wake_snap["drone_vel_pre"], dtype=float)
                w_dart_v = np.asarray(wake_snap["dart_vel_pre"], dtype=float)
                w_dart_p = np.asarray(wake_snap["dart_pos"], dtype=float)
                w_drone_p = np.asarray(wake_snap["drone_pos"], dtype=float)
                normal = self._contact_normal(w_dart_p, w_drone_p)
                self._dart_contact = DartContact(
                    t_s=self._now_s,
                    drone_velocity_world=tuple(float(v) for v in w_drone_v),
                    dart_velocity_world=tuple(float(v) for v in w_dart_v),
                    relative_velocity_world=tuple(float(v) for v in (w_dart_v - w_drone_v)),
                    contact_normal_world=tuple(float(v) for v in normal),
                    side_ratio=side_ratio(w_drone_v, w_dart_v),
                    active_speed_mps=float(np.linalg.norm(w_drone_v)),
                    pre_contact_hover_s=0.0,
                    contact_point_world=tuple(float(v) for v in w_dart_p),
                    impulse_ns=wake_imp,
                    impact_angular_speed_rad_s=0.0,
                    is_wake_deflection=True,
                )
                self._contact_time = self._now_s
                self._post_contact_velocity = dart_velocity.copy()
                self._min_plate_distance = self._plate_distance(dart_position)
                self._gravity = True

        if (
            self._launched
            and not self._plate_hit
            and (
                (force > PLATE_HIT_FORCE_N and plate_distance < PLATE_HIT_CONTACT_M and contact_drone_dist >= DART_DRONE_CONTACT_M)
                or (plate_distance < 0.14 and contact_drone_dist >= DART_DRONE_CONTACT_M)
            )
        ):
            self._plate_hit = True

        self._last_drone_velocity = np.asarray(frame.state.velocity_world_mps)
        self._last_dart_velocity = dart_velocity
        self._last_dart_position = dart_position
        return self._decorate(frame)

    def close(self) -> None:
        self._isaac.close()

    @property
    def dart_contact(self) -> DartContact | None:
        return self._dart_contact

    @property
    def plate_hit(self) -> bool:
        return self._plate_hit

    @property
    def min_plate_distance_m(self) -> float | None:
        return self._min_plate_distance

    @property
    def post_contact_velocity_world(self) -> tuple[float, float, float] | None:
        if self._post_contact_velocity is None:
            return None
        return tuple(float(v) for v in self._post_contact_velocity)

    def direction_change(self) -> float:
        if self._dart_contact is None or self._post_contact_velocity is None:
            return 0.0
        return direction_change_angle(
            self._dart_contact.dart_velocity_world, self._post_contact_velocity
        )

    def _decorate(self, frame: BackendFrame) -> BackendFrame:
        position = self._dart_position()
        velocity = self._dart_velocity()
        return replace(
            frame,
            dart_position_world=tuple(float(v) for v in position),
            dart_velocity_world=tuple(float(v) for v in velocity),
            dart_launched=self._launched,
            dart_active=self._launched and not self._plate_hit,
            dart_contact=self._dart_contact,
            dart_plate_hit=self._plate_hit,
            dart_plate_distance_m=self._min_plate_distance,
            dart_direction_change_rad=self.direction_change(),
        )

    def _set_dart_velocity(self, velocity: np.ndarray) -> None:
        value = torch.zeros((1, 6), device=self._dart.device)
        value[0, :3] = torch.as_tensor(velocity, dtype=value.dtype, device=value.device)
        self._dart.write_root_com_velocity_to_sim_index(root_velocity=value)

    def set_target_height(self, target_height_m: float) -> None:
        if hasattr(self._isaac, "set_target_height"):
            self._isaac.set_target_height(target_height_m)
        elif hasattr(self._flight_env, "set_target_height"):
            self._flight_env.set_target_height(target_height_m)

    def set_target_vertical_velocity(self, vz_mps: float | None) -> None:
        if hasattr(self._isaac, "set_target_vertical_velocity"):
            self._isaac.set_target_vertical_velocity(vz_mps)
        elif hasattr(self._flight_env, "set_target_vertical_velocity"):
            self._flight_env.set_target_vertical_velocity(vz_mps)

    def set_horizontal_accel_limit(self, accel_mps2: float | None) -> None:
        if hasattr(self._isaac, "set_horizontal_accel_limit"):
            self._isaac.set_horizontal_accel_limit(accel_mps2)
        elif hasattr(self._flight_env, "set_horizontal_accel_limit"):
            self._flight_env.set_horizontal_accel_limit(accel_mps2)

    def _dart_position(self) -> tuple[float, float, float]:
        pose = self._dart.data.root_link_pose_w.torch[0]
        return tuple(float(v) for v in pose[:3].tolist())

    def _dart_velocity(self) -> tuple[float, float, float]:
        velocity = self._dart.data.root_com_vel_w.torch[0]
        return tuple(float(v) for v in velocity[:3].tolist())

    def _peak_force_tensor(self) -> torch.Tensor:
        peaks = getattr(self._flight_env, "extra_contact_peak_forces_w", None)
        if peaks:
            return peaks[0]
        return self._dart_sensor.data.net_normal_forces_w.torch[0, 0]

    def _contact_force(self) -> float:
        force = self._peak_force_tensor()
        magnitude = float(torch.linalg.vector_norm(force))
        return magnitude if np.isfinite(magnitude) else 0.0

    def _contact_normal(
        self, dart_position: np.ndarray, drone_position: np.ndarray
    ) -> np.ndarray:
        force = self._peak_force_tensor()
        vector = np.asarray(force.tolist(), dtype=float)
        norm = float(np.linalg.norm(vector))
        if norm > 1e-9:
            return vector / norm
        delta = dart_position - drone_position
        delta_norm = float(np.linalg.norm(delta))
        if delta_norm < 1e-9:
            return np.array([0.0, 0.0, 1.0])
        return delta / delta_norm

    def _plate_distance(self, point: np.ndarray) -> float:
        if self._plate is None:
            return float("inf")
        return point_plate_distance(
            tuple(float(v) for v in point),
            self._plate.center_world,
            self._plate.normal_world,
            self._plate_rect,
        )
