#!/usr/bin/env python3
"""Verify visual-collision alignment and dock rigid-body settling in Isaac Sim."""

from __future__ import annotations

import json
import math
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

SIM_ROOT = Path(__file__).resolve().parents[2]
BASE_SCENE = SIM_ROOT / "assets/scenes/micro150_rmuc2027_field.usda"
META_PATH = SIM_ROOT / "assets/map/rmuc2027/map_metadata.json"


def _collect_visual_triangles(stage, root_path: str = "/World/Field") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract all world-space visual triangles from /World/Field for ray validation."""
    from pxr import Usd, UsdGeom
    cache = UsdGeom.XformCache()
    tri_v0, tri_v1, tri_v2 = [], [], []
    root = stage.GetPrimAtPath(root_path)
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        cnt = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
        if len(pts) == 0 or len(idx) == 0:
            continue
        if not np.all(cnt == 3):
            continue
        xf = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        # USD GfMatrix4d uses row-vector multiplication: v_world = v_local @ xf[:3, :3] + xf[3, :3]
        pts_w = pts @ xf[:3, :3] + xf[3, :3]
        tris = idx.reshape(-1, 3)
        tri_v0.append(pts_w[tris[:, 0]])
        tri_v1.append(pts_w[tris[:, 1]])
        tri_v2.append(pts_w[tris[:, 2]])
    return (
        np.concatenate(tri_v0, axis=0),
        np.concatenate(tri_v1, axis=0),
        np.concatenate(tri_v2, axis=0),
    )


def _visual_ray_z(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, x: float, y: float, z_start: float = 5.0) -> float | None:
    """Vertical downward -Z ray intersection with visual triangles using 2D barycentric projection."""
    # Coarse XY AABB filter first
    min_x = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
    max_x = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
    min_y = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    max_y = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])
    mask = (min_x <= x) & (max_x >= x) & (min_y <= y) & (max_y >= y)
    if not np.any(mask):
        return None
    a = v0[mask]
    b = v1[mask]
    c = v2[mask]
    # 2D barycentric in XY
    ab_x, ab_y = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    ac_x, ac_y = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
    ap_x, ap_y = x - a[:, 0], y - a[:, 1]
    det = ab_x * ac_y - ab_y * ac_x
    valid = np.abs(det) > 1e-12
    u = np.where(valid, (ap_x * ac_y - ap_y * ac_x) / np.where(valid, det, 1.0), -1.0)
    v = np.where(valid, (ab_x * ap_y - ab_y * ap_x) / np.where(valid, det, 1.0), -1.0)
    hit = valid & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6)
    if not np.any(hit):
        return None
    z_hits = a[hit, 2] + u[hit] * (b[hit, 2] - a[hit, 2]) + v[hit] * (c[hit, 2] - a[hit, 2])
    z_hits = z_hits[z_hits <= z_start + 1e-4]
    return float(np.max(z_hits)) if len(z_hits) else None


def _run(cfg) -> None:
    import omni.physx
    from isaaclab.sim import SimulationContext
    from airplan_sim.airframe import read_airframe_config
    from airplan_sim.propulsion import PropulsionConfig
    from airplan_sim.velocity_env import VelocityEnv

    meta = json.loads(META_PATH.read_text())
    sim = SimulationContext(cfg)
    env = VelocityEnv(
        sim,
        BASE_SCENE,
        read_airframe_config(SIM_ROOT / "config/micro150.yaml"),
        PropulsionConfig.from_file(SIM_ROOT / "config/micro150_sim_propulsion.yaml"),
        enable_depth=False,
        monitor_contacts=False,
    )
    try:
        stage = sim.stage
        v0, v1, v2 = _collect_visual_triangles(stage, "/World/Arena/Field")
        print(f"Loaded {len(v0)} visual triangles for ground-truth comparison.", flush=True)

        env.reset()
        sq = omni.physx.get_physx_scene_query_interface()

        def _physx_ray_z(x: float, y: float, z_start: float = 5.0) -> tuple[float | None, str | None]:
            # VelocityEnv nests the scene under /World/Arena
            hit = sq.raycast_closest((x, y, z_start), (0.0, 0.0, -1.0), 10.0)
            if not hit.get("hit", False):
                return None, None
            return float(hit["position"][2]), str(hit.get("collision", ""))

        probe_points = [
            ("center_floor", 0.0, 0.0, 1.5),
            ("center_gantry_beam", 0.0, 0.0, 2.7),
            ("mid_floor_pos", 4.0, -2.0, 2.0),
            ("mid_floor_neg", -4.0, 2.0, 2.0),
            ("red_hangar", -12.6, 4.667, 2.0),
            ("blue_hangar", 12.6, -4.667, 2.0),
            ("red_base_center", -11.6, 0.0, 2.0),
            ("blue_base_center", 11.6, 0.0, 2.0),
            ("red_outpost", -3.13, -3.89, 2.5),
            ("blue_outpost", 3.13, 3.89, 2.5),
            ("red_dart_rail", -12.70, 6.71, 2.5),
            ("blue_dart_rail", 12.70, -6.71, 2.5),
            ("ripple_pos_1", 7.30, 6.52, 1.0),
            ("ripple_pos_2", 7.52, 6.52, 1.0),
            ("ripple_pos_3", 7.75, 6.52, 1.0),
            ("ripple_neg_1", -7.52, -6.52, 1.0),
            ("blue_dock_slot1", 1.03237595, 0.9280777, 1.775),
            ("red_dock_slot4", -1.03237595, -0.9280777, 2.2),
        ]

        max_err = 0.0
        mismatches = []
        for label, px, py, z0 in probe_points:
            z_phys, col_path = _physx_ray_z(px, py, z_start=z0)
            z_vis_cmp = _visual_ray_z(v0, v1, v2, px, py, z_start=z0)
            if z_vis_cmp is None or z_phys is None:
                mismatches.append(f"Missing hit at {label}: visual={z_vis_cmp}, physx={z_phys}")
                print(f"  [{label:18s}] MISSING vis={z_vis_cmp} col={z_phys}", flush=True)
                continue
            err = abs(z_vis_cmp - z_phys)
            max_err = max(max_err, err)
            print(
                f"  [{label:18s}] xy=({px:7.3f},{py:6.3f}) z_vis={z_vis_cmp:7.4f} z_col={z_phys:7.4f} diff={err*1000:6.2f}mm ({col_path.split('/')[-1]})",
                flush=True,
            )
            if err > 0.025:
                mismatches.append(f"Mismatch >25mm at {label}: {err:.4f}m")
        if mismatches:
            raise RuntimeError("; ".join(mismatches))

        # Perimeter wall/curb lateral raycasts (end curbs max z~0.32m, side barriers at x=±10.43 go to z~0.90m)
        for label, origin, dx, dy, exp_min in [
            ("curb_+x", (12.0, 3.2, 0.25), 1.0, 0.0, 1.5),
            ("curb_-x", (-12.0, -3.2, 0.25), -1.0, 0.0, 1.5),
            ("wall_+y", (10.43, 5.5, 0.50), 0.0, 1.0, 1.8),
            ("wall_-y", (-10.43, -5.5, 0.50), 0.0, -1.0, 1.8),
        ]:
            hit = sq.raycast_closest(origin, (dx, dy, 0.0), 25.0)
            if not hit.get("hit", False) or hit["distance"] < exp_min:
                raise RuntimeError(f"Perimeter wall raycast failed for {label}: {hit}")
            print(f"  [{label:18s}] dist={hit['distance']:.4f}m pos={tuple(round(v, 3) for v in hit['position'])}", flush=True)

        # Dock rigid-body gravity settling test (motors off) for both Blue (+X,+Y) and Red (-X,-Y) docks
        for team_key in ("blue", "red"):
            slot = meta["semantics"][team_key]["dock"]["slots_surface_world"]["slot_4"]
            spawn_pos = (float(slot[0]), float(slot[1]), float(slot[2]) + 0.02475 + 0.001)
            q_wxyz = meta["semantics"][team_key]["dock"]["quat_wxyz"]
            # Isaac Lab root_pose uses [x, y, z, qx, qy, qz, qw]
            pose_t = env.start_pose.new_tensor(
                [[spawn_pos[0], spawn_pos[1], spawn_pos[2], float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]), float(q_wxyz[0])]]
            )
            env.drone.reset()
            env.drone.write_root_link_pose_to_sim_index(root_pose=pose_t)
            env.drone.write_root_com_velocity_to_sim_index(root_velocity=env.zero_velocity)
            for _ in range(100):
                sim.step(render=False)
                env.drone.update(env.physics_dt)
            settled_pos = env.drone.data.root_link_pose_w.torch[0, :3].cpu().numpy()
            dz = float(settled_pos[2]) - float(slot[2])
            xy_drift = math.hypot(float(settled_pos[0]) - spawn_pos[0], float(settled_pos[1]) - spawn_pos[1])
            print(
                f"  [dock_{team_key:4s}_settle] pos={tuple(round(float(v), 5) for v in settled_pos)} "
                f"height_above_slot={dz:.5f}m xy_drift={xy_drift:.5f}m",
                flush=True,
            )
            if not (0.022 <= dz <= 0.028) or xy_drift > 0.01:
                raise RuntimeError(f"{team_key} dock settle failed: dz={dz}, xy_drift={xy_drift}")

        print(f"RMUC2027_MAP_VERIFY_PASS max_z_diff={max_err*1000:.2f}mm", flush=True)
    finally:
        pass


def main() -> None:
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab_physx.physics import PhysxCfg

    parser = ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    parser.set_defaults(device="cpu")
    args = parser.parse_args()
    cfg = SimulationCfg(
        device=args.device,
        dt=0.005,
        render_interval=10,
        enable_scene_query_support=True,
        physics=PhysxCfg(),
    )
    with launch_simulation(cfg, args):
        _run(cfg)


if __name__ == "__main__":
    sys.path.insert(0, str(SIM_ROOT))
    main()
