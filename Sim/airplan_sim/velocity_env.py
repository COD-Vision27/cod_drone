"""Single-airframe velocity control in the composed RMUC PhysX scene."""

from dataclasses import dataclass
from math import cos, hypot, isfinite, sin
from pathlib import Path

import torch
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils.math import matrix_from_quat
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from airplan_sim.airframe import AirframeConfig, read_mass_properties, read_rotor_layout
from airplan_sim.forward_range import ForwardRange, ForwardRangeSensor
from airplan_sim.propulsion import (
    PropulsionConfig,
    QuadrotorPropulsion,
    compute_attitude_recovery_torque,
    desaturate_rotor_thrusts,
)
from airplan_sim.rendered_depth import (
    DEFAULT_DEPTH_CONFIG,
    DepthFrame,
    DepthFrameUnavailable,
    ForwardDepthCamera,
    ForwardDepthConfig,
)


CONTROL_STEPS = 10
MAX_SPEED_MPS = 1.0
MAX_HORIZONTAL_ACCEL_MPS2 = 1.8
DRONE_PRIM = "/World/Arena/Micro150"


@dataclass(frozen=True)
class FlightState:
    time_s: float
    position_w_m: tuple[float, float, float]
    velocity_w_mps: tuple[float, float, float]
    orientation_w_xyzw: tuple[float, float, float, float]
    forward_range: ForwardRange = ForwardRange(None, False)
    depth_frame: DepthFrame | None = None
    contact_peak_n: float | None = None
    angular_velocity_world_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)


class VelocityEnv:
    """Hold altitude and heading while tracking a horizontal body velocity command."""

    def __init__(
        self,
        sim: SimulationContext,
        scene_path: Path,
        airframe: AirframeConfig,
        motor: PropulsionConfig,
        *,
        enable_depth: bool = False,
        depth_config: ForwardDepthConfig | None = None,
        monitor_contacts: bool = False,
        max_speed_mps: float = MAX_SPEED_MPS,
        max_horizontal_accel_mps2: float = MAX_HORIZONTAL_ACCEL_MPS2,
        strike_probe_forward_m: float = 0.0,
        strike_probe_length_m: float = 0.08,
        strike_probe_cross_m: float = 0.016,
        extra_rigid_prims: tuple[str, ...] = (),
        extra_contact_prims: tuple[str, ...] = (),
    ) -> None:
        self.sim = sim
        if not isfinite(max_speed_mps) or max_speed_mps <= 0.0:
            raise ValueError("max_speed_mps must be finite and positive.")
        if not isfinite(max_horizontal_accel_mps2) or max_horizontal_accel_mps2 <= 0.0:
            raise ValueError("max_horizontal_accel_mps2 must be finite and positive.")
        if not isfinite(strike_probe_forward_m) or strike_probe_forward_m < 0.0:
            raise ValueError("strike_probe_forward_m must be finite and nonnegative.")
        self.max_speed_mps = float(max_speed_mps)
        self.max_horizontal_accel_mps2 = float(max_horizontal_accel_mps2)
        self.strike_probe_forward_m = float(strike_probe_forward_m)
        self.physics_dt = sim.get_physics_dt()
        self.tick = 0
        arena = UsdGeom.Xform.Define(sim.stage, "/World/Arena")
        arena.GetPrim().GetReferences().AddReference(str(scene_path.resolve()))
        drone_prim = sim.stage.GetPrimAtPath(DRONE_PRIM)
        if not drone_prim or sim.stage.GetCompositionErrors():
            raise ValueError(f"Unable to load the composed RMUC scene from {scene_path}.")
        bodies = [prim for prim in Usd.PrimRange(drone_prim) if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(bodies) != 1:
            raise ValueError("The RMUC scene must contain one micro150 rigid body.")
        body = bodies[0]
        if self.strike_probe_forward_m > 0.0:
            if not isfinite(strike_probe_length_m) or strike_probe_length_m <= 0.0:
                raise ValueError("strike_probe_length_m must be finite and positive.")
            if not isfinite(strike_probe_cross_m) or strike_probe_cross_m <= 0.0:
                raise ValueError("strike_probe_cross_m must be finite and positive.")
            if strike_probe_forward_m <= strike_probe_length_m:
                raise ValueError("The strike probe must extend beyond the hull front.")
            probe = UsdGeom.Cube.Define(
                sim.stage, body.GetPath().AppendChild("strike_probe")
            )
            probe.GetSizeAttr().Set(1.0)
            probe_xform = UsdGeom.Xformable(probe.GetPrim())
            probe_xform.AddTranslateOp().Set(
                Gf.Vec3d(
                    strike_probe_forward_m - 0.5 * strike_probe_length_m, 0.0, 0.0
                )
            )
            probe_xform.AddScaleOp().Set(
                Gf.Vec3f(
                    strike_probe_length_m,
                    strike_probe_cross_m,
                    strike_probe_cross_m,
                )
            )
            UsdPhysics.CollisionAPI.Apply(probe.GetPrim())
            probe.GetPrim().GetAttribute("physics:collisionEnabled").Set(True)
            probe.GetPrim().CreateAttribute(
                "physics:approximation", Sdf.ValueTypeNames.Token
            ).Set("box")
            # The probe is a collision interface, not a camera-visible part.
            UsdGeom.Imageable(probe.GetPrim()).CreateVisibilityAttr().Set(
                UsdGeom.Tokens.invisible
            )
        # Capture the authored pose before PhysX starts moving the body.
        transforms = UsdGeom.XformCache()
        authored = transforms.GetLocalToWorldTransform(body)
        position = authored.ExtractTranslation()
        orientation = authored.ExtractRotationQuat().GetNormalized()
        self.range_sensor = None
        if sim.cfg.enable_scene_query_support:
            mount = body.GetChild("front_camera_mount")
            if not mount:
                raise ValueError("Forward ranging requires the front_camera_mount prim under the airframe body.")
            mount_w = transforms.GetLocalToWorldTransform(mount).ExtractTranslation()
            mount_b = authored.GetInverse().Transform(mount_w)
            self.range_sensor = ForwardRangeSensor(DRONE_PRIM, mount_b)
        self.depth_camera = None
        if enable_depth:
            config = depth_config or ForwardDepthConfig.from_file(DEFAULT_DEPTH_CONFIG)
            self.depth_camera = ForwardDepthCamera(body, CONTROL_STEPS * self.physics_dt, config)

        self.contact_sensor = None
        self.extra_contact_sensors = []
        if monitor_contacts:
            from isaaclab.sensors import ContactSensor, ContactSensorCfg
            from isaaclab.sim import activate_contact_sensors

            activate_contact_sensors(str(drone_prim.GetPath()))
            self.contact_sensor = ContactSensor(ContactSensorCfg(prim_path=str(body.GetPath())))
            for prim_path in extra_contact_prims:
                activate_contact_sensors(prim_path)
                self.extra_contact_sensors.append(
                    ContactSensor(ContactSensorCfg(prim_path=prim_path))
                )

        self.drone = RigidObject(RigidObjectCfg(prim_path=DRONE_PRIM))
        self.extra_rigids = [
            RigidObject(RigidObjectCfg(prim_path=prim_path))
            for prim_path in extra_rigid_prims
        ]
        x, y, z = position
        sim.set_camera_view(eye=(x + 1.7, y - 2.2, z + 1.2), target=(x + 0.5, y, z + 0.3))
        sim.reset()

        layout = read_rotor_layout(sim.stage, DRONE_PRIM, str(body.GetPath()), airframe.rotors)
        mass_properties = read_mass_properties(self.drone)
        self.mass = mass_properties["mass_kg"]
        pose = self.drone.data.root_link_pose_w.torch
        self.inertia = pose.new_tensor(mass_properties["inertia_about_com_body_kg_m2"])
        self.gravity = -sim.cfg.gravity[2]
        self.propulsion = QuadrotorPropulsion(motor, layout, 1, self.physics_dt, sim.device)
        self.max_thrust = motor.max_thrust_n
        self.motor_time_constant_s = float(motor.motor_time_constant_s)
        com = self.drone.data.body_com_pose_b.torch[:, 0, :3]
        self.motor_mix = torch.linalg.inv(self.propulsion.thrust_allocation_matrix(com)[0].cpu()).to(
            sim.device
        )
        hover_wrench = pose.new_tensor([self.mass * self.gravity, 0.0, 0.0, 0.0])
        hover_thrust = self.motor_mix @ hover_wrench
        if not torch.isfinite(hover_thrust).all() or (hover_thrust <= 0.0).any() or (
            hover_thrust >= self.max_thrust
        ).any():
            raise ValueError("The propulsion configuration cannot trim this airframe in hover.")
        self.start_pose = pose.new_tensor([[*position, *orientation.GetImaginary(), orientation.GetReal()]])
        heading = matrix_from_quat(self.start_pose[0, 3:])[:, 0].clone()
        heading[2] = 0.0
        self.start_heading_w = heading / heading.norm()
        self.heading_w = self.start_heading_w.clone()
        self.start_height_w_m = float(z)
        self.zero_velocity = pose.new_zeros((1, 6))
        self.extra_contact_peak_forces_w: list[torch.Tensor] = [
            pose.new_zeros(3) for _ in self.extra_contact_sensors
        ]
        self.extra_gravity_mps2: float = 0.0
        self.extra_drag_k_inv_m: float = 0.0
        self.extra_weathervane_align: bool = False
        self.extra_downwash_enabled: bool = False
        self.extra_dart_mass_kg: float = 0.15
        self.extra_wake_impulse_ns: float = 0.0
        self.extra_wake_snapshot: dict[str, object] | None = None
        self.extra_contact_snapshots: list[dict[str, object] | None] = [
            None for _ in self.extra_contact_sensors
        ]
        self.extra_substep_positions: list[list[tuple[float, float, float]]] = [
            [] for _ in self.extra_rigids
        ]
        self.reset()

    def set_spawn_pose(
        self, position_w_m: tuple[float, float, float], yaw_rad: float
    ) -> None:
        """Update the reset spawn pose (e.g., switching between blue and red docks)."""
        if not (all(isfinite(float(v)) for v in position_w_m) and isfinite(float(yaw_rad))):
            raise ValueError("Spawn pose and yaw must be finite.")
        half = 0.5 * float(yaw_rad)
        self.start_pose = self.start_pose.new_tensor(
            [[
                float(position_w_m[0]),
                float(position_w_m[1]),
                float(position_w_m[2]),
                0.0,
                0.0,
                sin(half),
                cos(half),
            ]]
        )
        heading = matrix_from_quat(self.start_pose[0, 3:])[:, 0].clone()
        heading[2] = 0.0
        self.start_heading_w = heading / heading.norm()
        self.start_height_w_m = float(position_w_m[2])

    def reset(self) -> FlightState:
        """Restore the spawn pose authored in the scene, with the motors stopped."""
        self.drone.reset()
        self.drone.write_root_link_pose_to_sim_index(root_pose=self.start_pose)
        self.drone.write_root_com_velocity_to_sim_index(root_velocity=self.zero_velocity)
        self.heading_w = self.start_heading_w.clone()
        self.propulsion.reset()
        if self.depth_camera is not None:
            self.depth_camera.reset()
        if self.contact_sensor is not None:
            self.contact_sensor.reset()
        self.extra_contact_peak_forces_w = [
            self.start_pose.new_zeros(3) for _ in self.extra_contact_sensors
        ]
        self.extra_gravity_mps2 = 0.0
        self.extra_drag_k_inv_m = 0.0
        self.extra_weathervane_align = False
        self.extra_downwash_enabled = False
        self.extra_dart_mass_kg = 0.15
        self.extra_wake_impulse_ns = 0.0
        self.extra_wake_snapshot = None
        self.extra_contact_snapshots = [None for _ in self.extra_contact_sensors]
        self.extra_substep_positions = [[] for _ in self.extra_rigids]
        self.target_height_w_m = self.start_height_w_m
        self.target_vz_w_mps: float | None = None
        self.horizontal_accel_override_mps2: float | None = None
        self.tick = 0
        return self._state()

    def set_target_height(self, height_w_m: float) -> None:
        """Set the world-frame height [m] held while tracking horizontal speed."""
        if not isfinite(height_w_m):
            raise ValueError("The target height must be finite.")
        self.target_height_w_m = height_w_m

    def set_target_vertical_velocity(self, vz_w_mps: float | None) -> None:
        """Optional world-Z velocity command [m/s] (e.g. 3D slanted dive); None restores altitude hold."""
        if vz_w_mps is not None and not isfinite(vz_w_mps):
            raise ValueError("The target vertical velocity must be finite.")
        self.target_vz_w_mps = None if vz_w_mps is None else float(vz_w_mps)

    def set_horizontal_accel_limit(self, accel_mps2: float | None) -> None:
        """Optional mode-specific horizontal acceleration cap [m/s^2] (None restores default)."""
        if accel_mps2 is not None and (not isfinite(accel_mps2) or accel_mps2 <= 0.0):
            raise ValueError("Horizontal acceleration limit must be finite and positive.")
        self.horizontal_accel_override_mps2 = None if accel_mps2 is None else float(accel_mps2)

    def step(
        self,
        vx: float,
        vy: float,
        yaw_rate_rad_s: float = 0.0,
        *,
        allow_missing_depth: bool = False,
    ) -> FlightState:
        """Apply speeds (and optional yaw rate) for ten physics steps."""
        if not (isfinite(vx) and isfinite(vy) and isfinite(yaw_rate_rad_s)):
            raise ValueError("Velocity and yaw commands must be finite.")
        if yaw_rate_rad_s != 0.0:
            angle = yaw_rate_rad_s * CONTROL_STEPS * self.physics_dt
            c, s = cos(angle), sin(angle)
            heading = self.heading_w
            self.heading_w = torch.stack(
                (
                    c * heading[0] - s * heading[1],
                    s * heading[0] + c * heading[1],
                    heading[2],
                )
            )
        scale = max(1.0, hypot(vx, vy) / self.max_speed_mps)
        target_b = self.start_pose.new_tensor([vx / scale, vy / scale])
        contact_peak = 0.0
        extra_peaks = [self.start_pose.new_zeros(3) for _ in self.extra_contact_sensors]
        extra_mags = [0.0 for _ in self.extra_contact_sensors]
        extra_snaps: list[dict[str, object] | None] = [None for _ in self.extra_contact_sensors]
        extra_sub_pos: list[list[tuple[float, float, float]]] = [[] for _ in self.extra_rigids]
        for _ in range(CONTROL_STEPS):
            pre_drone_vel = (
                self.drone.data.root_com_vel_w.torch[0, :3].clone()
                if self.extra_rigids
                else None
            )
            pre_extra_vels = [
                rig.data.root_com_vel_w.torch[0, :3].clone()
                for rig in self.extra_rigids
            ]
            if self.extra_rigids and (
                self.extra_gravity_mps2 > 0.0 or self.extra_drag_k_inv_m > 0.0
            ):
                # Velocity-Verlet first half-kick: exact 2nd-order gravity + quadratic air drag
                # matching c_ballistics.py to sub-millimeter precision at 200 Hz.
                vel6 = self.extra_rigids[0].data.root_com_vel_w.torch[0].clone()
                v3 = vel6[:3]
                spd = float(torch.linalg.vector_norm(v3).item())
                half_dt = 0.5 * self.physics_dt
                if self.extra_drag_k_inv_m > 0.0 and spd > 1e-6:
                    drag_factor = float(self.extra_drag_k_inv_m) * spd * half_dt
                    vel6[0] -= drag_factor * v3[0]
                    vel6[1] -= drag_factor * v3[1]
                    vel6[2] -= drag_factor * v3[2]
                if self.extra_gravity_mps2 > 0.0:
                    vel6[2] -= float(self.extra_gravity_mps2) * half_dt
                if self.extra_weathervane_align and spd > 0.5:
                    # Fin-stabilized weathervane pitch/yaw alignment along 3D velocity vector.
                    q_extra = self.extra_rigids[0].data.root_link_pose_w.torch[0, 3:7]
                    body_x = matrix_from_quat(q_extra)[:, 0]
                    v_unit = v3 / spd
                    vel6[3:6] = 18.0 * torch.linalg.cross(body_x, v_unit)
                self.extra_rigids[0].write_root_com_velocity_to_sim_index(
                    root_velocity=vel6.reshape(1, 6)
                )
            commands = self._motor_commands(target_b)
            self.propulsion.queue_wrench(self.drone, commands)
            self.drone.write_data_to_sim()
            self.sim.step(render=False)
            self.drone.update(self.physics_dt)
            drone_pos_sub = self.drone.data.root_link_pose_w.torch[0, :3]
            for r_idx, rig in enumerate(self.extra_rigids):
                rig.update(self.physics_dt)
                epos = rig.data.root_link_pose_w.torch[0, :3]
                extra_sub_pos[r_idx].append(
                    (float(epos[0].item()), float(epos[1].item()), float(epos[2].item()))
                )
            if self.contact_sensor is not None:
                self.contact_sensor.update(self.physics_dt)
                force = self.contact_sensor.data.net_normal_forces_w.torch[0, 0]
                magnitude = torch.linalg.vector_norm(force).item()
                if not isfinite(magnitude):
                    raise RuntimeError("PhysX returned an invalid contact force.")
                contact_peak = max(contact_peak, magnitude)
            sub_extra_contact = False
            for idx, sensor in enumerate(self.extra_contact_sensors):
                sensor.update(self.physics_dt)
                force = sensor.data.net_normal_forces_w.torch[0, 0]
                magnitude = torch.linalg.vector_norm(force).item()
                if not isfinite(magnitude):
                    raise RuntimeError("PhysX returned an invalid extra contact force.")
                if idx == 0 and magnitude > 0.1:
                    sub_extra_contact = True
                if magnitude > extra_mags[idx]:
                    extra_mags[idx] = magnitude
                    extra_peaks[idx] = force.clone()
                    if idx < len(self.extra_rigids) and pre_drone_vel is not None:
                        epos = self.extra_rigids[idx].data.root_link_pose_w.torch[0, :3]
                        evel_post = self.extra_rigids[idx].data.root_com_vel_w.torch[0, :3]
                        ddist = float(torch.linalg.vector_norm(epos - drone_pos_sub).item())
                        drone_omega_post = float(
                            torch.linalg.vector_norm(
                                self.drone.data.root_com_vel_w.torch[0, 3:6]
                            ).item()
                        )
                        prev_snap = extra_snaps[idx]
                        if prev_snap is not None and float(prev_snap["force_n"]) > 0.2:
                            # Keep true pre-impact velocities from the first contact substep;
                            # update peak force, post-impact dart vel, and peak post-impact spin.
                            extra_snaps[idx] = {
                                **prev_snap,
                                "force_n": float(magnitude),
                                "dart_vel_post": tuple(float(v) for v in evel_post.tolist()),
                                "drone_omega_post": max(
                                    float(prev_snap.get("drone_omega_post", 0.0)),
                                    drone_omega_post,
                                ),
                            }
                        else:
                            extra_snaps[idx] = {
                                "force_n": float(magnitude),
                                "drone_pos": tuple(float(v) for v in drone_pos_sub.tolist()),
                                "drone_vel_pre": tuple(float(v) for v in pre_drone_vel.tolist()),
                                "dart_pos": tuple(float(v) for v in epos.tolist()),
                                "dart_vel_pre": tuple(float(v) for v in pre_extra_vels[idx].tolist()),
                                "dart_vel_post": tuple(float(v) for v in evel_post.tolist()),
                                "drone_dart_dist_m": ddist,
                                "drone_omega_post": drone_omega_post,
                            }
            if (
                self.extra_rigids
                and not sub_extra_contact
                and (self.extra_gravity_mps2 > 0.0 or self.extra_drag_k_inv_m > 0.0)
            ):
                # Velocity-Verlet second half-kick after drift (skipped on collision substeps).
                vel6 = self.extra_rigids[0].data.root_com_vel_w.torch[0].clone()
                v3 = vel6[:3]
                spd = float(torch.linalg.vector_norm(v3).item())
                half_dt = 0.5 * self.physics_dt
                if self.extra_drag_k_inv_m > 0.0 and spd > 1e-6:
                    drag_factor = float(self.extra_drag_k_inv_m) * spd * half_dt
                    vel6[0] -= drag_factor * v3[0]
                    vel6[1] -= drag_factor * v3[1]
                    vel6[2] -= drag_factor * v3[2]
                if self.extra_gravity_mps2 > 0.0:
                    vel6[2] -= float(self.extra_gravity_mps2) * half_dt
                if self.extra_downwash_enabled and spd > 0.5:
                    # Actuator-disk momentum-theory rotor downwash wake acting on dart body & fins.
                    drone_pose_sub = self.drone.data.root_link_pose_w.torch[0]
                    dart_pos_sub = self.extra_rigids[0].data.root_link_pose_w.torch[0, :3]
                    u_down = -matrix_from_quat(drone_pose_sub[3:])[:, 2]
                    rel_sub = dart_pos_sub - drone_pose_sub[:3]
                    d_down = float(torch.dot(rel_sub, u_down).item())
                    if 0.02 <= d_down <= 0.95:
                        r_vec = rel_sub - d_down * u_down
                        r_perp = float(torch.linalg.vector_norm(r_vec).item())
                        r_wake = 0.16 + 0.14 * d_down
                        if r_perp <= 2.6 * r_wake:
                            thrust_n = float((commands.pow(2) * self.max_thrust).sum().item())
                            # 4 x 2.5-in rotors: A_disk = 4 * pi * 0.032^2 = 0.01287 m^2
                            v_jet0 = 2.0 * (max(thrust_n, 0.0) / (2.0 * 1.2 * 0.01287)) ** 0.5
                            v_jet = (
                                v_jet0
                                * (0.16 / r_wake)
                                * float(torch.exp(rel_sub.new_tensor(-0.5 * (r_perp / r_wake) ** 2)).item())
                            )
                            v_drone_sub = self.drone.data.root_com_vel_w.torch[0, :3]
                            # Glauert skewed rotor wake: induced jet along -R[:,2] + entrained momentum.
                            v_wake = v_jet * u_down + 0.35 * v_drone_sub
                            u_v = v3 / spd
                            v_wake_perp = v_wake - torch.dot(v_wake, u_v) * u_v
                            w_perp_mag = float(torch.linalg.vector_norm(v_wake_perp).item())
                            # Honest Newton-bounded rotor downwash crossflow (dart intercepts at
                            # most ~20% of rotor jet momentum flux -> <= 0.20 * thrust_n).
                            f_coeff = 0.5 * 1.2 * (0.008 * w_perp_mag + 0.006 * spd)
                            f_wake = f_coeff * v_wake_perp
                            f_mag = float(torch.linalg.vector_norm(f_wake).item())
                            f_cap = max(0.0, 0.20 * thrust_n)
                            if f_mag > f_cap and f_mag > 1e-6:
                                f_wake = f_wake * (f_cap / f_mag)
                            dart_m = max(float(self.extra_dart_mass_kg), 0.05)
                            dv_wake = (f_wake / dart_m) * self.physics_dt
                            vel6[0] += dv_wake[0]
                            vel6[1] += dv_wake[1]
                            vel6[2] += dv_wake[2]
                            step_imp = float(torch.linalg.vector_norm(f_wake).item()) * self.physics_dt
                            self.extra_wake_impulse_ns += step_imp
                            ddist_w = float(torch.linalg.vector_norm(rel_sub).item())
                            prev_w = self.extra_wake_snapshot
                            if prev_w is None:
                                self.extra_wake_snapshot = {
                                    "drone_pos": tuple(float(v) for v in drone_pose_sub[:3].tolist()),
                                    "drone_vel_pre": tuple(
                                        float(v)
                                        for v in (
                                            pre_drone_vel.tolist()
                                            if pre_drone_vel is not None
                                            else self.drone.data.root_com_vel_w.torch[0, :3].tolist()
                                        )
                                    ),
                                    "dart_pos": tuple(float(v) for v in dart_pos_sub.tolist()),
                                    "dart_vel_pre": tuple(float(v) for v in pre_extra_vels[0].tolist()),
                                    "impulse_ns": float(self.extra_wake_impulse_ns),
                                    "min_dist_m": ddist_w,
                                }
                            else:
                                self.extra_wake_snapshot = {
                                    **prev_w,
                                    "impulse_ns": float(self.extra_wake_impulse_ns),
                                    "min_dist_m": min(float(prev_w["min_dist_m"]), ddist_w),
                                }
                self.extra_rigids[0].write_root_com_velocity_to_sim_index(
                    root_velocity=vel6.reshape(1, 6)
                )
        self.extra_contact_peak_forces_w = extra_peaks
        self.extra_contact_snapshots = extra_snaps
        self.extra_substep_positions = extra_sub_pos
        self.tick += 1
        if self.sim.is_rendering:
            self.sim.render()
        return self._state(
            capture_depth=True,
            contact_peak_n=contact_peak if self.contact_sensor is not None else None,
            allow_missing_depth=allow_missing_depth,
        )

    def _motor_commands(self, target_b: torch.Tensor) -> torch.Tensor:
        pose = self.drone.data.root_link_pose_w.torch[0]
        velocity = self.drone.data.root_com_vel_w.torch[0]
        rotation = matrix_from_quat(pose[3:])
        omega_b = rotation.T @ velocity[3:]
        wz_b = float(omega_b[2].item())
        r22 = float(rotation[2, 2].item())

        # Use the horizontal projection of body +X to avoid commanding vertical motion when pitched.
        forward = rotation[:2, 0]
        forward = forward / torch.linalg.vector_norm(forward).clamp_min(1e-6)
        left = torch.stack((-forward[1], forward[0]))
        target_xy = target_b[0] * forward + target_b[1] * left
        kv_xy = 4.0 if self.horizontal_accel_override_mps2 is not None else 3.0
        accel_xy = kv_xy * (target_xy - velocity[:2])
        # Allow stronger emergency braking acceleration when knocked back above normal flight speed
        # (e.g. after a 20 m/s 0.30 kg dart collision on a 0.15 kg airframe).
        speed_xy = float(torch.linalg.vector_norm(velocity[:2]).item())
        vz_w = float(velocity[2].item())
        z_w = float(pose[2].item())
        no_vz_cmd = self.target_vz_w_mps is None
        falling_urgent = no_vz_cmd and ((vz_w < -2.2 and z_w < 1.7) or (vz_w < -1.0 and z_w < 1.2))
        falling_fast = no_vz_cmd and ((vz_w < -1.5 and z_w < 2.8) or (vz_w < -0.5 and z_w < 1.6))
        base_accel = (
            self.horizontal_accel_override_mps2
            if self.horizontal_accel_override_mps2 is not None
            else self.max_horizontal_accel_mps2
        )
        w_perp_pre = float(torch.linalg.vector_norm(omega_b[:2]).item())
        zero_vel_cmd = float(torch.linalg.vector_norm(target_b[:2]).item()) < 1e-3
        high_speed_brake = (
            no_vz_cmd and zero_vel_cmd and speed_xy > 1.5 and r22 >= 0.72 and w_perp_pre <= 15.0
        )
        if no_vz_cmd and (r22 < 0.65 or abs(wz_b) > 45.0):
            # Deep tilt or extreme yaw spin: hold desired_up nearly vertical to dedicate thrust
            # & rotor headroom to uprighting and spin arrest.
            accel_cap = 1.0
        elif no_vz_cmd and abs(wz_b) > 15.0 and (r22 < 0.70 or w_perp_pre > 15.0):
            # Still precessing/tilted under yaw spin: keep horizontal demand gentle until upright.
            accel_cap = 1.5
        elif falling_urgent:
            # Dedicate thrust almost purely to vertical pull-up before hitting floor/obstacles.
            accel_cap = 2.5
        elif no_vz_cmd and abs(wz_b) > 15.0:
            # Already upright (r22 >= 0.70, w_perp <= 15): gyroscopic precession feedforward in
            # Stage B cleanly tracks braking tilt even while yaw spin winds down, preventing the
            # drone from coasting out of the arena after a real dart collision!
            accel_cap = max(base_accel, 12.0) if speed_xy > 1.5 else min(base_accel, 3.0)
        elif no_vz_cmd and abs(wz_b) > 10.0:
            accel_cap = max(base_accel, 12.0) if speed_xy > 1.5 else min(base_accel, 3.0)
        elif falling_fast:
            # Arrest rapid post-impact descent while retaining horizontal braking authority.
            accel_cap = max(base_accel, 10.0) if (zero_vel_cmd and speed_xy > 1.5) else max(base_accel, 5.5)
        elif no_vz_cmd and zero_vel_cmd and speed_xy > 1.5:
            accel_cap = max(base_accel, 12.0)
        elif speed_xy > 6.5:
            accel_cap = max(base_accel, 11.0)
        else:
            accel_cap = base_accel
        accel_xy = accel_xy / (accel_xy.norm() / accel_cap).clamp_min(1.0)
        if self.target_vz_w_mps is not None:
            # Cap downward accel_z at -4.2 m/s^2 during high-G lateral side-cuts (preserving
            # horizontal authority), while allowing -7.0 m/s^2 for steep 62.5 deg Task B dives.
            vz_down_cap = -4.2 if self.horizontal_accel_override_mps2 is not None else -7.0
            accel_z = (7.5 * (self.target_vz_w_mps - velocity[2])).clamp(vz_down_cap, 5.5)
        else:
            height_error = self.target_height_w_m - pose[2]
            ground_escape = (
                (z_w < 0.80)
                and (vz_w < 0.4)
                and (float(height_error.item()) > 1.0)
                and (abs(wz_b) > 8.0)
            )
            z_up_cap = (
                12.0
                if falling_urgent
                else (9.0 if (falling_fast or ground_escape) else (5.5 if speed_xy > 6.5 else 2.5))
            )
            if high_speed_brake and not falling_urgent and (z_w > 1.5 or vz_w >= 0.3):
                # Rapid horizontal knockback (above floor clearance or already climbing away from floor):
                # damp vertical velocity gently without wasting +9 m/s^2 climbing back to 5.5 m,
                # dedicating tilt angle directly to horizontal emergency braking!
                accel_z = (-2.5 * velocity[2]).clamp(-0.5, 4.0) if z_w > 1.2 else (1.5 - 2.0 * velocity[2]).clamp(0.0, 4.0)
            else:
                accel_z = (6.0 * height_error - 4.0 * velocity[2]).clamp(-2.5, z_up_cap)
        desired_accel = torch.cat((accel_xy, (self.gravity + accel_z).reshape(1)))

        # Tilt the rotor thrust axis toward the desired acceleration while holding yaw.
        desired_up = desired_accel / desired_accel.norm()
        desired_left = torch.linalg.cross(desired_up, self.heading_w)
        desired_left = desired_left / desired_left.norm()
        desired_forward = torch.linalg.cross(desired_left, desired_up)
        desired_rotation = torch.stack((desired_forward, desired_left, desired_up), dim=1)
        cur_yaw = torch.atan2(rotation[1, 0], rotation[0, 0])
        des_yaw = torch.atan2(self.heading_w[1], self.heading_w[0])
        yaw_err = torch.atan2(torch.sin(des_yaw - cur_yaw), torch.cos(des_yaw - cur_yaw))
        max_yaw_torque = 0.30 * self.max_thrust / self.motor_mix[:, 3].abs().max().clamp_min(1e-6)
        torque_b, tumble_arrest, reset_heading = compute_attitude_recovery_torque(
            rotation,
            desired_rotation,
            desired_up,
            yaw_err,
            omega_b,
            self.inertia,
            self.motor_time_constant_s,
            max_yaw_torque=max_yaw_torque,
        )
        if reset_heading:
            self.heading_w = torch.stack(
                (torch.cos(cur_yaw), torch.sin(cur_yaw), self.heading_w.new_tensor(0.0))
            )

        bz_dot_v_xy = float((rotation[0, 2] * velocity[0] + rotation[1, 2] * velocity[1]).item())
        wrong_way_thrust = (
            no_vz_cmd
            and z_w > 2.2
            and not falling_urgent
            and speed_xy > 3.0
            and bz_dot_v_xy > 0.20 * speed_xy
        )
        if tumble_arrest:
            # Center collective for maximum symmetric differential tumble braking (~240 rad/s^2);
            # bias upward slightly when upright & falling, throttle back when tilted ALONG knockback
            # velocity high in the air (preventing wall rocket-push), and reduce downward push inverted.
            if r22 >= 0.50 and falling_fast:
                coll_frac = 0.58
            elif wrong_way_thrust:
                coll_frac = 0.20
            elif r22 >= 0.0:
                coll_frac = 0.50
            else:
                coll_frac = 0.44
            thrust = self.start_pose.new_tensor(coll_frac * 4.0 * self.max_thrust)
        elif r22 < 0.35:
            # Sideways/inverted uprighting: center collective at 0.50 sideways (100% differential
            # flip torque) and 0.44 inverted (88% torque headroom) so Stage B exits fast above floor.
            coll_flip = 0.20 if wrong_way_thrust else (0.50 if r22 >= 0.0 else 0.44)
            thrust = self.start_pose.new_tensor(coll_flip * 4.0 * self.max_thrust)
        elif wrong_way_thrust:
            # Precessing/tilted into the knockback direction high in the air: drop collective to
            # 0.20*max_thrust (preserving symmetric differential torque) until b_z swings past
            # vertical into the braking hemisphere!
            thrust = self.start_pose.new_tensor(0.20 * 4.0 * self.max_thrust)
        else:
            thrust = self.mass * desired_accel[2] / rotation[2, 2].clamp_min(0.45)

        w_perp = float(torch.linalg.vector_norm(omega_b[:2]).item())
        urgent_pullup = no_vz_cmd and (
            (vz_w < -3.0 and z_w < 3.0 and w_perp < 12.0)
            or (z_w < 0.80 and vz_w < 0.4 and (self.target_height_w_m - z_w) > 1.0 and abs(wz_b) > 8.0)
        )
        rotor_thrust = desaturate_rotor_thrusts(
            self.motor_mix,
            thrust,
            torque_b,
            self.max_thrust,
            r22=r22,
            wz_b=wz_b,
            tumble_arrest=tumble_arrest,
            falling_fast=falling_fast or (high_speed_brake and not wrong_way_thrust),
            urgent_pullup=urgent_pullup,
            min_coll_frac=0.20 if wrong_way_thrust else 0.45,
        )
        return (rotor_thrust / self.max_thrust).sqrt().unsqueeze(0)

    def _state(
        self,
        *,
        capture_depth: bool = False,
        contact_peak_n: float | None = None,
        allow_missing_depth: bool = False,
    ) -> FlightState:
        pose = self.drone.data.root_link_pose_w.torch[0]
        velocity = self.drone.data.root_link_vel_w.torch[0].tolist()
        position = tuple(pose[:3].tolist())
        quaternion = pose[3:] / torch.linalg.vector_norm(pose[3:]).clamp_min(1e-9)
        orientation = tuple(quaternion.tolist())
        forward_range = self.range_sensor.read(position, orientation) if self.range_sensor else ForwardRange(None, False)
        time_s = self.tick * CONTROL_STEPS * self.physics_dt
        depth = None
        if capture_depth and self.depth_camera is not None:
            try:
                depth = self.depth_camera.capture(time_s, position, orientation)
            except DepthFrameUnavailable:
                if not allow_missing_depth:
                    raise
        return FlightState(
            time_s=time_s,
            position_w_m=position,
            velocity_w_mps=tuple(velocity[:3]),
            orientation_w_xyzw=orientation,
            forward_range=forward_range,
            depth_frame=depth,
            contact_peak_n=contact_peak_n,
            angular_velocity_world_rad_s=tuple(velocity[3:]),
        )
