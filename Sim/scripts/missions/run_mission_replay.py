"""Unified 20 Hz interactive replay & HUD telemetry runner for Tasks A, B, and C.

Supports both Isaac Kit desktop GUI (`--visualizer kit`) with clickable 2D RMUC2027
navigation map + hotkeys, and headless scripted verification (`--visualizer none --headless --scripted-demo`).
"""

from __future__ import annotations

from argparse import ArgumentParser, BooleanOptionalAction
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

SIM_ROOT = Path(__file__).resolve().parents[2]
CONTROL_PERIOD_S = 0.05

TASK_DEFAULT_CONFIG = {
    "A": "config/missions/a_nav.yaml",
    "B": "config/missions/b_strike.yaml",
    "C": "config/missions/c_intercept.yaml",
}


def _build_policy_fn(args, config_task):
    from airplan_sim.config.schema import Task
    from airplan_sim.eval.replay_session import default_reactive_nav_action
    from airplan_sim.training.scripted_b import ScriptedBPolicy
    from airplan_sim.training.scripted_c import ScriptedCPolicy

    use_ppo = args.policy == "ppo" or (args.policy == "auto" and args.model is not None)
    if use_ppo:
        if args.model is None:
            raise ValueError("--policy ppo requires --model /path/to/model.zip")
        from stable_baselines3 import PPO

        model = PPO.load(str(args.model), device="cpu")
        return lambda obs, state, info: model.predict(obs, deterministic=True)[0]

    if config_task is Task.A:
        return lambda obs, state, info: default_reactive_nav_action(obs, max_speed=args.max_speed)
    if config_task is Task.B:
        b_policy = ScriptedBPolicy()
        return lambda obs, state, info: b_policy.act(state, info)
    if config_task is Task.C:
        c_policy = ScriptedCPolicy()
        return lambda obs, state, info: c_policy.act(state, info)
    raise ValueError(f"Unsupported task {config_task!r}")


def _read_kit_camera_eye(flight_env: Any) -> tuple[float, float, float] | None:
    """Read current Kit viewport camera eye position so manual mouse drags can cleanly take over."""
    try:
        sim = getattr(flight_env, "sim", None)
        if sim is None:
            return None
        for viz in getattr(sim, "_visualizers", ()):
            vp_api = getattr(viz, "_viewport_api", None)
            if vp_api is None:
                continue
            from omni.kit.viewport.utility.camera_state import ViewportCameraState

            cam_path = vp_api.get_active_camera() or "/OmniverseKit_Persp"
            pos = ViewportCameraState(cam_path, vp_api).position_world
            return (float(pos[0]), float(pos[1]), float(pos[2]))
    except Exception:
        return None
    return None


class _SmoothReplayCamera:
    """Smooth auto-moving viewport camera with dual-target Auto-Director & mouse-drag takeover.

    Modes:
      0: Auto-Director (default) — smoothly follows drone, automatically pans & pulls back to
         frame drone + incoming dart + protected base simultaneously during Task C engagement,
         never whips on drone roll/pitch/yaw spin, and yields automatically when mouse-dragged.
      1: Smooth Chase — yaw-smoothed 3rd-person follow behind the drone.
      2: Top-Down — overhead tracking view.
      3: Arena — fixed wide tactical overview.
      4: FPV — nose-mounted first-person view.
    """

    def __init__(self) -> None:
        self._eye: tuple[float, float, float] | None = None
        self._target: tuple[float, float, float] | None = None
        self._smooth_yaw: float | None = None
        self._last_written_eye: tuple[float, float, float] | None = None
        self._warned_error: bool = False

    def reset_smoothing(self) -> None:
        self._eye = None
        self._target = None
        self._smooth_yaw = None
        self._last_written_eye = None

    def user_dragged_camera(self, flight_env: Any) -> bool:
        """Return True if the user manually moved/orbited/zoomed the Kit viewport camera."""
        if self._last_written_eye is None:
            return False
        cur_eye = _read_kit_camera_eye(flight_env)
        if cur_eye is None:
            return False
        dx = cur_eye[0] - self._last_written_eye[0]
        dy = cur_eye[1] - self._last_written_eye[1]
        dz = cur_eye[2] - self._last_written_eye[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz) > 0.14

    def _desired_pose(
        self, view_mode: int, session, snap
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        px, py, pz = snap.position_m
        yaw = float(snap.yaw_rad)
        if self._smooth_yaw is None:
            self._smooth_yaw = yaw
        else:
            dyaw = math.atan2(math.sin(yaw - self._smooth_yaw), math.cos(yaw - self._smooth_yaw))
            self._smooth_yaw += 0.10 * dyaw

        if view_mode == 0:
            # Mode 0: Auto-Director (world-stable smooth tracking + dual-target framing)
            plate_pos = (
                tuple(float(v) for v in session.config.plate.pose.position_m)
                if session.config.plate is not None
                else None
            )
            if (
                snap.task == "C"
                and snap.dart_launched
                and snap.dart_position_world is not None
                and snap.phase in ("SEARCH", "DETECT", "TRACK", "INTERCEPT", "STRIKE", "VERIFY")
            ):
                dx_d, dy_d, dz_d = snap.dart_position_world
                if plate_pos is not None:
                    tx = 0.50 * px + 0.35 * dx_d + 0.15 * plate_pos[0]
                    ty = 0.50 * py + 0.35 * dy_d + 0.15 * plate_pos[1]
                    tz = 0.50 * pz + 0.35 * dz_d + 0.15 * plate_pos[2]
                else:
                    tx = 0.55 * px + 0.45 * dx_d
                    ty = 0.55 * py + 0.45 * dy_d
                    tz = 0.55 * pz + 0.45 * dz_d
                sep = math.sqrt((dx_d - px) ** 2 + (dy_d - py) ** 2 + (dz_d - pz) ** 2)
                dist = max(5.2, min(14.5, 0.72 * sep + 4.0))
                # Broadside viewing angle perpendicular to the dart-to-base line (always clear of walls)
                ref_x = (plate_pos[0] - dx_d) if plate_pos is not None else (px - dx_d)
                ref_y = (plate_pos[1] - dy_d) if plate_pos is not None else (py - dy_d)
                rn = math.hypot(ref_x, ref_y)
                if rn > 0.2:
                    # Prefer viewing from the -Y spectator side for blue and +Y for red
                    sx, sy = -ref_y / rn, ref_x / rn
                    if (snap.team == "blue" and sy > 0.0) or (snap.team == "red" and sy < 0.0):
                        sx, sy = -sx, -sy
                else:
                    sx, sy = (0.0, -1.0) if snap.team == "blue" else (0.0, 1.0)
                ex = tx + dist * sx - 0.18 * dist * (ref_x / max(rn, 1.0))
                ey = ty + dist * sy - 0.18 * dist * (ref_y / max(rn, 1.0))
                ez = max(2.8, min(9.8, tz + 0.24 * dist + 0.9))
                return (ex, ey, ez), (tx, ty, tz)

            if (
                snap.task == "B"
                and plate_pos is not None
                and snap.phase in ("OBSERVE", "STRIKE", "RECOVER")
            ):
                tx = 0.60 * px + 0.40 * plate_pos[0]
                ty = 0.60 * py + 0.40 * plate_pos[1]
                tz = 0.60 * pz + 0.40 * plate_pos[2]
                side_y = -4.2 if snap.team == "blue" else 4.2
                return (tx + (2.0 if snap.team == "blue" else -2.0), ty + side_y, max(2.4, tz + 1.8)), (tx, ty, tz)

            # Default smooth world-aligned 3/4 follow (never spins when drone rotates/recovers)
            side_sign = -1.0 if snap.team == "blue" else 1.0
            back_sign = -1.0 if snap.team == "blue" else 1.0
            return (px + 2.8 * back_sign, py + 3.4 * side_sign, max(2.2, pz + 1.85)), (px, py, pz)

        if view_mode == 1:
            sy = self._smooth_yaw
            return (px - 2.8 * math.cos(sy), py - 2.8 * math.sin(sy), pz + 1.25), (
                px + 1.2 * math.cos(sy),
                py + 1.2 * math.sin(sy),
                pz,
            )
        if view_mode == 2:
            if snap.dart_launched and snap.dart_position_world is not None and snap.phase in ("DETECT", "TRACK", "INTERCEPT", "STRIKE", "VERIFY"):
                mx = 0.5 * (px + snap.dart_position_world[0])
                my = 0.5 * (py + snap.dart_position_world[1])
                return (mx, my - 0.01, 16.5), (mx, my, 2.5)
            return (px, py - 0.01, 14.5), (px, py, 1.5)
        if view_mode == 4:
            return (px + 0.08 * math.cos(yaw), py + 0.08 * math.sin(yaw), pz + 0.04), (
                px + 3.0 * math.cos(yaw),
                py + 3.0 * math.sin(yaw),
                pz + 0.02,
            )
        # Mode 3: Arena overview
        if session.config.plate is not None:
            pp = session.config.plate.pose.position_m
            return (0.0, -9.5 if snap.team == "blue" else 9.5, 6.8), (
                float(pp[0]) * 0.45,
                float(pp[1]) * 0.45,
                2.5,
            )
        return (0.0, -11.5, 9.0), (0.0, 0.0, 1.5)

    def apply(
        self,
        flight_env: Any,
        view_mode: int,
        session,
        snap=None,
        *,
        instant: bool = False,
    ) -> None:
        if flight_env is None or not hasattr(flight_env, "sim"):
            return
        try:
            cur_snap = snap if snap is not None else session._build_snapshot()
            des_eye, des_tgt = self._desired_pose(view_mode, session, cur_snap)
            if instant or self._eye is None or self._target is None or view_mode in (3, 4):
                self._eye = des_eye
                self._target = des_tgt
            else:
                alpha = 0.16 if view_mode == 0 else 0.18
                self._eye = tuple(
                    self._eye[i] + alpha * (des_eye[i] - self._eye[i]) for i in range(3)
                )
                self._target = tuple(
                    self._target[i] + alpha * (des_tgt[i] - self._target[i]) for i in range(3)
                )
            flight_env.sim.set_camera_view(eye=self._eye, target=self._target)
            self._last_written_eye = self._eye
        except Exception as exc:
            if not self._warned_error:
                print(f"[CAMERA WARNING] Failed to update viewport camera: {exc}", flush=True)
                self._warned_error = True


class _KitReplayOverlay:
    """Optional omni.ui 2D map, live HUD, action buttons, and keyboard hotkeys."""

    MAP_W = 420
    MAP_H = 240

    def __init__(
        self,
        session,
        flight_env,
        *,
        dart_speed_default: float | None,
        dart_angle_default: float = 42.0,
    ) -> None:
        import carb.input
        import omni.appwindow
        import omni.ui as ui

        self.session = session
        self.flight_env = flight_env
        self._cam = _SmoothReplayCamera()
        self._camera_mode = 0
        self._follow_camera = True
        self._slow_mo = False
        self._last_map_update_wall = 0.0
        self._image_provider = ui.ByteImageProvider()
        self._carb_input = carb.input
        self._keyboard = None
        self._kb_sub = None
        # Deferred interactive command queue: Omniverse Kit UI/keyboard callbacks run INSIDE
        # app.update(), so calling session.reset() / sim.step() synchronously inside a callback
        # re-enters Kit and deadlocks. All simulation-mutating commands are queued here and
        # drained safely at the top of the main while-loop outside app.update().
        self._pending_reset: bool = False
        self._pending_start: bool = False
        self._pending_toggle_pause: bool = False
        self._pending_goal: tuple[float, float] | None = None
        self._pending_dart: tuple[bool, float | None, float | None] | None = None

        self._window = ui.Window("RMUC2027 Replay Control & HUD", width=460, height=780)
        with self._window.frame:
            with ui.VStack(spacing=6, style={"margin": 6}):
                self._banner_label = ui.Label("Initializing...", height=22)
                self._phase_label = ui.Label("Phase: -", height=20)
                self._vel_label = ui.Label("Vel: -", height=20)
                self._extra_label = ui.Label("Metrics: -", height=20)
                self._sensor_label = ui.Label("Sensors: -", height=20)
                self._dart_label = ui.Label("Target/Dart: -", height=20)
                self._events_label = ui.Label("Events: -", height=54, word_wrap=True)

                ui.Label("2D Arena Map (Click anywhere in Task A; use [2] Top below, not Stage/Field):", height=20)
                self._map_image = ui.ImageWithProvider(
                    self._image_provider,
                    width=ui.Pixel(self.MAP_W),
                    height=ui.Pixel(self.MAP_H),
                )
                self._map_image.set_mouse_pressed_fn(self._on_map_click)

                with ui.HStack(height=28, spacing=4):
                    ui.Button("[Space] Pause/Resume", clicked_fn=self._request_toggle_pause)
                    ui.Button("[R] Reset", clicked_fn=self._request_reset)
                    self._slowmo_btn = ui.Button(
                        "[T] Speed: 1.0x",
                        clicked_fn=self._on_toggle_slowmo,
                    )
                    self._astar_btn = ui.Button(
                        f"A*: {'ON' if self.session.use_astar else 'OFF'}",
                        clicked_fn=self._on_toggle_astar,
                    )

                with ui.HStack(height=28, spacing=4):
                    ui.Button("[0] Director", clicked_fn=lambda: self._switch_cam(0))
                    ui.Button("[1] Chase", clicked_fn=lambda: self._switch_cam(1))
                    ui.Button("[2] Top", clicked_fn=lambda: self._switch_cam(2))
                    ui.Button("[3] Arena", clicked_fn=lambda: self._switch_cam(3))
                    ui.Button("[4] FPV", clicked_fn=lambda: self._switch_cam(4))
                    self._follow_btn = ui.Button("AutoCam: ON", clicked_fn=self._on_toggle_follow)

                with ui.HStack(height=30, spacing=4):
                    ui.Button("[G] Start Task B", clicked_fn=self._request_start)
                    launch_lbl = (
                        f"[F] Launch Dart ({dart_angle_default:.0f} deg, {dart_speed_default:.0f}m/s)"
                        if dart_speed_default is not None
                        else f"[F] Launch Dart ({dart_angle_default:.0f} deg)"
                    )
                    ui.Button(
                        launch_lbl,
                        clicked_fn=lambda: self._request_dart_launch(dart_speed_default, dart_angle_default),
                    )

                with ui.HStack(height=26, spacing=4):
                    ui.Button("37 deg", clicked_fn=lambda: self._request_dart_launch(None, 37.0))
                    ui.Button("40 deg", clicked_fn=lambda: self._request_dart_launch(None, 40.0))
                    ui.Button("42 deg", clicked_fn=lambda: self._request_dart_launch(None, 42.0))
                    ui.Button("45 deg", clicked_fn=lambda: self._request_dart_launch(None, 45.0))
                    ui.Button("Slow 8m/s", clicked_fn=lambda: self._request_dart_launch(8.0, 42.0))

        try:
            app_window = omni.appwindow.get_default_app_window()
            if app_window is not None:
                self._keyboard = app_window.get_keyboard()
                input_iface = carb.input.acquire_input_interface()
                self._kb_sub = input_iface.subscribe_to_keyboard_events(
                    self._keyboard, self._on_key_event
                )
        except Exception:
            self._kb_sub = None

    def _request_reset(self) -> None:
        self._pending_reset = True
        self._pending_start = False

    def _request_start(self) -> None:
        self._pending_start = True

    def _request_toggle_pause(self) -> None:
        self._pending_toggle_pause = True

    def _request_dart_launch(
        self, speed_mps: float | None = None, elevation_deg: float | None = None
    ) -> None:
        self._pending_dart = (True, speed_mps, elevation_deg)

    def process_pending(self):
        """Drain deferred UI/keyboard actions safely OUTSIDE omni.kit.app.update()."""
        latest_snap = None
        if self._pending_reset:
            self._pending_reset = False
            latest_snap = self.session.reset()
            self._cam.reset_smoothing()
            if self._follow_camera:
                self._cam.apply(self.flight_env, self._camera_mode, self.session, latest_snap, instant=True)
        if self._pending_start:
            self._pending_start = False
            latest_snap = self.session.trigger_start()
            if self._follow_camera:
                self._cam.apply(self.flight_env, self._camera_mode, self.session, latest_snap, instant=True)
        if self._pending_toggle_pause:
            self._pending_toggle_pause = False
            self.session.toggle_pause()
            latest_snap = self.session._last_snapshot
        if self._pending_goal is not None:
            wx, wy = self._pending_goal
            self._pending_goal = None
            latest_snap = self.session.set_goal(wx, wy)
            print(
                f"[MAP CLICK] world=({wx:.2f}, {wy:.2f}, {self.session.target_z_m:.2f}) "
                f"sub_waypoints={len(latest_snap.sub_waypoints)} astar={self.session.use_astar}",
                flush=True,
            )
        if self._pending_dart is not None:
            _, speed_mps, elevation_deg = self._pending_dart
            self._pending_dart = None
            latest_snap = self.session.trigger_dart_launch(
                speed_mps, elevation_deg=elevation_deg
            )
        return latest_snap

    @property
    def time_scale_multiplier(self) -> float:
        return 0.35 if self._slow_mo else 1.0

    def _on_toggle_slowmo(self) -> None:
        self._slow_mo = not self._slow_mo
        self._slowmo_btn.text = "[T] Speed: 0.35x" if self._slow_mo else "[T] Speed: 1.0x"

    def _on_toggle_astar(self) -> None:
        new_state = not self.session.use_astar
        self.session.set_use_astar(new_state)
        self._astar_btn.text = f"A*: {'ON' if new_state else 'OFF'}"

    def _switch_cam(self, mode: int) -> None:
        self._camera_mode = mode
        self._follow_camera = mode in (0, 1, 2, 4)
        self._cam.reset_smoothing()
        self._follow_btn.text = f"AutoCam: {'ON' if self._follow_camera else 'FREE'}"
        self._cam.apply(self.flight_env, mode, self.session, instant=True)

    def _on_toggle_follow(self) -> None:
        self._follow_camera = not self._follow_camera
        self._follow_btn.text = f"AutoCam: {'ON' if self._follow_camera else 'FREE'}"
        if self._follow_camera:
            self._cam.reset_smoothing()
            self._cam.apply(self.flight_env, self._camera_mode, self.session, instant=True)

    def _on_map_click(self, x: float, y: float, button: int, _modifiers: int) -> None:
        if button != 0:
            return
        try:
            origin_x = float(self._map_image.screen_position_x)
            origin_y = float(self._map_image.screen_position_y)
            width = max(float(self._map_image.computed_width), 1.0)
            height = max(float(self._map_image.computed_height), 1.0)
            local_x = float(x) - origin_x
            local_y = float(y) - origin_y
            if not (0.0 <= local_x <= width and 0.0 <= local_y <= height):
                return
            wx, wy = self.session.pixel_to_world(local_x, local_y, width, height)
            self._pending_goal = (float(wx), float(wy))
        except Exception as exc:
            print(f"[MAP CLICK ERROR] {exc}", flush=True)

    def _on_key_event(self, event, *_args) -> bool:
        ci = self._carb_input
        if event.type != ci.KeyboardEventType.KEY_PRESS:
            return True
        k = event.input
        if k == ci.KeyboardInput.G:
            self._request_start()
        elif k == ci.KeyboardInput.F:
            self._request_dart_launch(None)
        elif k == ci.KeyboardInput.SPACE:
            self._request_toggle_pause()
        elif k == ci.KeyboardInput.R:
            self._request_reset()
        elif k == ci.KeyboardInput.LEFT_BRACKET:
            self.session.adjust_target_z(-0.1)
        elif k == ci.KeyboardInput.RIGHT_BRACKET:
            self.session.adjust_target_z(+0.1)
        elif k == ci.KeyboardInput.KEY_0:
            self._switch_cam(0)
        elif k == ci.KeyboardInput.KEY_1:
            self._switch_cam(1)
        elif k == ci.KeyboardInput.KEY_2:
            self._switch_cam(2)
        elif k == ci.KeyboardInput.KEY_3:
            self._switch_cam(3)
        elif k == ci.KeyboardInput.KEY_4:
            self._switch_cam(4)
        elif k == ci.KeyboardInput.C:
            self._on_toggle_follow()
        elif k == ci.KeyboardInput.T:
            self._on_toggle_slowmo()
        return True

    def update(self, snap, *, force_map: bool = False) -> None:
        self._banner_label.text = f"[{snap.task}/{snap.team.upper()}] {snap.status_banner}"
        self._phase_label.text = (
            f"t={snap.time_s:5.2f}s | Phase={snap.phase} | Mode={snap.mode} | "
            f"Pos=({snap.position_m[0]:.2f}, {snap.position_m[1]:.2f}, {snap.position_m[2]:.2f})"
        )
        vnorm_str = f"{snap.v_normal_to_plate_mps:+.2f}" if snap.v_normal_to_plate_mps is not None else "n/a"
        inc_str = f"{snap.incidence_deg:.1f}deg" if snap.incidence_deg is not None else "n/a"
        self._vel_label.text = (
            f"|v|={snap.speed_3d_mps:.2f} |v_xy|={snap.speed_xy_mps:.2f} "
            f"v_fwd={snap.speed_fwd_mps:+.2f} v_norm={vnorm_str} (peak={snap.peak_speed_mps:.2f})"
        )
        ret_str = f"{snap.return_error_m:.2f}m" if snap.return_error_m is not None else "n/a"
        self._extra_label.text = (
            f"Incidence={inc_str} | GoalZ={self.session.target_z_m:.2f}m | ReturnErr={ret_str}"
        )
        min_sec_str = f"{snap.min_sector_m:.2f}m" if snap.min_sector_m is not None else "n/a"
        tof_str = f"{snap.front_tof_m:.2f}m" if snap.front_tof_valid else "invalid"
        gate_str = snap.protection_reason or "CLEAR"
        self._sensor_label.text = f"FrontToF={tof_str} | MinSector={min_sec_str} | Gate={gate_str}"

        if snap.task == "C":
            ttc_str = f"{snap.dart_ttc_s:.2f}s" if snap.dart_ttc_s is not None else "n/a"
            dp_str = f"{snap.dart_plate_distance_m:.2f}m" if snap.dart_plate_distance_m is not None else "n/a"
            sr_str = f"{snap.side_ratio:.2f}" if snap.side_ratio is not None else "n/a"
            self._dart_label.text = (
                f"DartLaunched={snap.dart_launched} Active={snap.dart_active} "
                f"DartToPlate={dp_str} TTC={ttc_str} SideRatio={sr_str}"
            )
        else:
            wp = snap.active_waypoint_world
            wp_str = f"({wp[0]:.2f}, {wp[1]:.2f}, {wp[2]:.2f})" if wp is not None else "none"
            p_str = f"{snap.plate_distance_m:.2f}m" if snap.plate_distance_m is not None else "n/a"
            self._dart_label.text = f"ActiveWP={wp_str} | PlateValid={snap.plate_valid} PlateDist={p_str}"

        self._events_label.text = "Events: " + (" | ".join(snap.recent_events[-4:]) if snap.recent_events else "none")

        if self._follow_camera and self._camera_mode in (0, 1, 2, 4):
            if self._cam.user_dragged_camera(self.flight_env):
                self._follow_camera = False
                self._follow_btn.text = "AutoCam: FREE"
            else:
                self._cam.apply(self.flight_env, self._camera_mode, self.session, snap)

        now = time.monotonic()
        if force_map or (now - self._last_map_update_wall) >= 0.12:
            rgba = self.session.render_2d_map_rgba(self.MAP_W, self.MAP_H)
            self._image_provider.set_bytes_data(rgba.reshape(-1).tolist(), [self.MAP_W, self.MAP_H])
            self._last_map_update_wall = now

    def close(self) -> None:
        try:
            if self._kb_sub is not None and self._keyboard is not None:
                input_iface = self._carb_input.acquire_input_interface()
                input_iface.unsubscribe_to_keyboard_events(self._keyboard, self._kb_sub)
        except Exception:
            pass
        try:
            self._window.visible = False
        except Exception:
            pass


def _print_hud_line(snap, session=None) -> None:
    vnorm = f" v_norm={snap.v_normal_to_plate_mps:+.2f}" if snap.v_normal_to_plate_mps is not None else ""
    dart = (
        f" dart_launched={snap.dart_launched} dart_plate_dist={snap.dart_plate_distance_m}"
        if snap.task == "C"
        else ""
    )
    term = ""
    if session is not None and (snap.terminated or snap.truncated):
        term = f" term={session._info.get('termination_reason')} events={snap.recent_events}"
    print(
        f"[HUD t={snap.time_s:5.2f}s] phase={snap.phase} pos=({snap.position_m[0]:.2f},{snap.position_m[1]:.2f},{snap.position_m[2]:.2f}) "
        f"|v|={snap.speed_3d_mps:.2f} |v_xy|={snap.speed_xy_mps:.2f} peak={snap.peak_speed_mps:.2f}"
        f"{vnorm}{dart} gate={snap.protection_reason or 'CLEAR'}{term}",
        flush=True,
    )


def _run_scripted_demo(session, args) -> None:
    snap = session.reset(seed=args.seed)
    _print_hud_line(snap)
    team = snap.team

    if args.task == "A":
        # 1) Wait until takeoff climb enters NAVIGATE, then send click Goal 1.
        for _ in range(60):
            snap = session.step()
            if snap.phase == "NAVIGATE":
                break
        g1 = (-8.5, 2.5) if team == "blue" else (8.5, -2.5)
        snap = session.set_goal(g1[0], g1[1], args.target_z)
        p_start = snap.position_m
        for step_idx in range(60):
            snap = session.step()
            if step_idx % 20 == 19:
                _print_hud_line(snap, session)
        # 2) Continuously retarget across the arena without resetting.
        g2 = (2.0, -2.0) if team == "blue" else (-2.0, 2.0)
        snap = session.set_goal(g2[0], g2[1], args.target_z)
        assert snap.goal_world[:2] == g2
        for step_idx in range(80):
            snap = session.step()
            if step_idx % 20 == 19:
                _print_hud_line(snap, session)
        moved = math.hypot(snap.position_m[0] - p_start[0], snap.position_m[1] - p_start[1])
        if snap.phase == "ABORT" or moved < 0.25:
            raise RuntimeError(
                f"Task A scripted demo failed: phase={snap.phase} moved={moved:.3f}m "
                f"term={session._info.get('termination_reason')} events={snap.recent_events} "
                f"wp={snap.active_waypoint_world}"
            )
        print(f"REPLAY_DEMO_A_PASS moved={moved:.2f}m goal={snap.goal_world}", flush=True)
        return

    if args.task == "B":
        # Hold cleanly in READY until trigger_start is pressed.
        for _ in range(10):
            snap = session.step()
            if snap.phase != "READY" or not snap.waiting_for_trigger:
                raise RuntimeError(f"Task B expected READY hold, got {snap.phase}")
        snap = session.trigger_start()
        if snap.phase != "OUTBOUND":
            raise RuntimeError(f"Task B trigger_start expected OUTBOUND, got {snap.phase}")
        last_phase = snap.phase
        max_demo_steps = 850
        steps_run = 0
        saw_landed_event = False
        from airplan_sim.contracts.events import EventType
        from airplan_sim.eval.replay_session import evaluate_task_b_demo_outcome

        for step_idx in range(max_demo_steps):
            snap = session.step()
            steps_run = step_idx + 1
            for ev in session._info.get("events", ()) or ():
                if getattr(ev, "event", None) is EventType.LANDED:
                    saw_landed_event = True
            if snap.phase != last_phase:
                last_phase = snap.phase
                _print_hud_line(snap, session)
            elif step_idx % 40 == 0:
                _print_hud_line(snap, session)
            if snap.terminated or snap.truncated:
                break
        _print_hud_line(snap, session)
        passed, verdict = evaluate_task_b_demo_outcome(
            snap,
            steps_run=steps_run,
            max_steps=max_demo_steps,
            saw_landed_event=saw_landed_event,
            termination_reason=session._info.get("termination_reason"),
        )
        if not passed:
            print(f"REPLAY_DEMO_B_FAIL {verdict}", file=sys.stderr, flush=True)
            raise RuntimeError(f"Task B demo failed: {verdict}")
        print(
            f"REPLAY_DEMO_B_PASS final_phase={snap.phase} peak_speed={snap.peak_speed_mps:.2f} "
            f"return_err={snap.return_error_m}",
            flush=True,
        )
        return

    # Task C: drone starts airborne at SEARCH (apex ambush station), waits cleanly, then user fires dart.
    if snap.phase != "SEARCH" or not snap.waiting_for_trigger or snap.dart_launched:
        raise RuntimeError(f"Task C expected airborne waiting state, got phase={snap.phase}")
    for _ in range(25):
        snap = session.step()
        if snap.phase != "SEARCH" or snap.dart_launched:
            raise RuntimeError(f"Task C moved prematurely before trigger: phase={snap.phase}")
    _print_hud_line(snap, session)
    snap = session.trigger_dart_launch(args.dart_speed, elevation_deg=args.dart_angle)
    last_phase = snap.phase
    saw_launched = False
    for step_idx in range(650):
        snap = session.step()
        if snap.dart_launched:
            saw_launched = True
        if snap.phase != last_phase:
            last_phase = snap.phase
            _print_hud_line(snap, session)
        elif step_idx % 40 == 0:
            _print_hud_line(snap, session)
        if snap.terminated or snap.truncated:
            break
    _print_hud_line(snap, session)
    metrics = session._info.get("metrics") or {}
    if not saw_launched:
        raise RuntimeError("Task C demo did not launch dart after trigger_dart_launch().")
    if (
        snap.phase != "COMPLETE"
        or not bool(metrics.get("dart_contact"))
        or not bool(metrics.get("dart_deflected"))
        or bool(metrics.get("plate_hit"))
    ):
        raise RuntimeError(
            f"Task C demo failed: phase={snap.phase} term={session._info.get('termination_reason')} "
            f"contact={metrics.get('dart_contact')} deflected={metrics.get('dart_deflected')} "
            f"plate_hit={metrics.get('plate_hit')} return_err={snap.return_error_m} "
            f"events={snap.recent_events}"
        )
    spd_desc = f"{args.dart_speed:.1f}m/s" if args.dart_speed is not None else "phys"
    print(
        f"REPLAY_DEMO_C_PASS final_phase={snap.phase} dart_launched={saw_launched} "
        f"angle={args.dart_angle:.1f}deg speed={spd_desc} side_ratio={snap.side_ratio} return_err={snap.return_error_m}",
        flush=True,
    )


def _run(cfg, args) -> None:
    from airplan_sim.config.loader import load_mission_config
    from airplan_sim.envs.isaac_factory import build_isaac_mission_env, resolve_scene_team
    from airplan_sim.eval.replay_session import MissionReplaySession, ReplayConfig
    from airplan_sim.config.schema import Task
    from airplan_sim.contracts.observation import OBSERVATION_SCHEMA_V1, OBSERVATION_SCHEMA_V2
    from airplan_sim.eval.static_map import StaticArenaMap
    from airplan_sim.training.transfer import load_obs_schema_for_model

    config_path = args.config or (SIM_ROOT / TASK_DEFAULT_CONFIG[args.task])
    config = load_mission_config(config_path, SIM_ROOT, require_assets=True)
    scene_team = resolve_scene_team(config, args.team, args.seed)
    dart_speed = args.dart_speed if args.task == "C" else None
    dart_angle = args.dart_angle if args.task == "C" else None
    default_schema = OBSERVATION_SCHEMA_V1 if config.task is Task.A else OBSERVATION_SCHEMA_V2
    obs_schema = (
        load_obs_schema_for_model(args.model, default_schema=default_schema)
        if args.obs_schema == "auto"
        else args.obs_schema
    )

    mission, flight_env, _ = build_isaac_mission_env(
        config,
        config_path,
        cfg,
        seed=args.seed,
        team=scene_team,
        stage=args.stage,
        dart_speed_mps=dart_speed,
        dart_elevation_deg=dart_angle,
        max_speed_mps=args.max_speed,
        max_horizontal_accel_mps2=args.max_accel,
        sim_root=SIM_ROOT,
        interactive_replay=True,
        manual_launch=True,
        obs_schema=obs_schema,
    )
    if args.ideal_dart and config.task is Task.C:
        from airplan_sim.perception.ideal import IdealObserver

        mission._observer = IdealObserver()
    policy_fn = _build_policy_fn(args, config.task)
    default_z = (
        float(args.target_z)
        if args.target_z is not None
        else (
            float(config.waypoint.position_m[2])
            if config.waypoint is not None
            else float(config.plate.pose.position_m[2] if config.plate is not None else 1.75)
        )
    )
    use_ppo = args.policy == "ppo" or (args.policy == "auto" and args.model is not None)
    replay_cfg = ReplayConfig(
        task=config.task,
        team=scene_team,
        stage=args.stage,
        use_astar=args.use_astar,
        target_z_m=default_z,
        dart_speed_mps=None if args.dart_speed is None else float(args.dart_speed),
        dart_elevation_deg=float(args.dart_angle),
        custom_height_schedule=(not use_ppo),
        use_kinematic_envelope=bool(args.kinematic_envelope),
    )
    session = MissionReplaySession(
        mission,
        config=config,
        static_map=StaticArenaMap.from_npz(),
        flight_env=flight_env,
        policy_fn=policy_fn,
        replay_config=replay_cfg,
    )

    overlay = None
    try:
        if args.scripted_demo:
            _run_scripted_demo(session, args)
            return

        snap = session.reset(seed=args.seed)
        _print_hud_line(snap, session)
        use_ui = (not getattr(args, "headless", False)) and (getattr(args, "visualizer", "kit") != "none")
        if use_ui:
            try:
                overlay = _KitReplayOverlay(
                    session,
                    flight_env,
                    dart_speed_default=args.dart_speed,
                    dart_angle_default=args.dart_angle,
                )
                overlay.update(snap, force_map=True)
                overlay._cam.apply(flight_env, 0, session, snap, instant=True)
            except Exception as exc:
                print(f"[HUD UI WARNING] Running console replay only: {exc}", flush=True)
                if overlay is not None:
                    overlay.close()
                overlay = None

        import omni.kit.app

        app = omni.kit.app.get_app()
        step_counter = 0
        next_step_wall = time.monotonic()
        while app.is_running():
            if overlay is not None:
                pending_snap = overlay.process_pending()
                if pending_snap is not None:
                    snap = pending_snap
                    overlay.update(snap, force_map=True)
                    _print_hud_line(snap, session)
                    next_step_wall = time.monotonic()
            eff_scale = args.time_scale * (overlay.time_scale_multiplier if overlay is not None else 1.0)
            budget = (CONTROL_PERIOD_S / eff_scale) if eff_scale > 0.0 else 0.0
            now = time.monotonic()
            if session.paused or session.ended or now < next_step_wall:
                app.update()
                time.sleep(0.004)
                continue
            snap = session.step()
            step_counter += 1
            if overlay is not None:
                overlay.update(snap)
                if step_counter % 20 == 0:
                    _print_hud_line(snap, session)
            elif step_counter % 10 == 0:
                _print_hud_line(snap, session)
            if args.max_steps > 0 and step_counter >= args.max_steps:
                break
            if budget > 0.0:
                next_step_wall = max(next_step_wall + budget, now)
            else:
                next_step_wall = now
    finally:
        if overlay is not None:
            overlay.close()
        mission.close()


def main() -> None:
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab_physx.physics import PhysxCfg

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("A", "B", "C"), required=True)
    parser.add_argument("--team", choices=("auto", "blue", "red"), default="blue")
    parser.add_argument("--stage", default=None)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--obs-schema", default="auto")
    parser.add_argument("--policy", choices=("auto", "ppo", "scripted"), default="auto")
    parser.add_argument("--dart-speed", type=float, default=None)
    parser.add_argument("--dart-angle", type=float, default=42.0)
    parser.add_argument("--ideal-dart", action="store_true")
    parser.add_argument("--use-astar", action=BooleanOptionalAction, default=True)
    parser.add_argument("--kinematic-envelope", action=BooleanOptionalAction, default=True)
    parser.add_argument("--target-z", type=float, default=None)
    parser.add_argument("--max-speed", type=float, default=4.0)
    parser.add_argument("--max-accel", type=float, default=4.5)
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--scripted-demo", action="store_true")
    add_launcher_args(parser)
    parser.set_defaults(device="cpu")
    args = parser.parse_args()
    args.enable_cameras = True
    cfg = SimulationCfg(
        device=args.device,
        dt=0.005,
        render_interval=10,
        enable_scene_query_support=True,
        physics=PhysxCfg(),
    )
    with launch_simulation(cfg, args):
        _run(cfg, args)


if __name__ == "__main__":
    sys.path.insert(0, str(SIM_ROOT))
    main()
