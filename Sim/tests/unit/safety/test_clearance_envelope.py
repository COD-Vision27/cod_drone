"""Unit tests for the shared physics-calibrated motion-direction clearance speed envelope."""

from __future__ import annotations

import numpy as np
import torch

from airplan_sim.safety.clearance_envelope import (
    DEFAULT_CLEARANCE_ENVELOPE,
    apply_clearance_speed_envelope_batch,
    apply_clearance_speed_envelope_scalar,
    max_stoppable_speed_mps,
)


def test_calibrated_stoppable_speed_curve() -> None:
    assert max_stoppable_speed_mps(0.50) == 0.0
    assert max_stoppable_speed_mps(0.62) == 0.0
    assert 1.8 < max_stoppable_speed_mps(1.50) < 2.1
    assert 2.4 < max_stoppable_speed_mps(2.00) < 2.8
    assert 3.4 < max_stoppable_speed_mps(3.00) < 3.8


def test_clearance_envelope_respects_swept_cone_and_never_hijacks_steering() -> None:
    # 1a) Obstacle in far-right bin (col 0 = -27.5 deg) at 1.8 m -> lateral offset = 0.83 m > 0.45 m:
    # outside constant-width swept collision tube -> does NOT slow open-horizon speed, steering untouched.
    dists = np.full((2, 12), 3.0, dtype=np.float32)
    valid = np.ones((2, 12), dtype=bool)
    dists[:, 0] = 1.80
    out = apply_clearance_speed_envelope_scalar(
        (1.0, 0.0, 0.35),
        vel_bh_xy_mps=(2.5, 0.0),
        sector_distance_m=dists.reshape(-1),
        sector_valid=valid.reshape(-1),
        depth_valid=True,
    )
    assert out[0] > 0.88
    assert out[1] == 0.0 and abs(out[2] - 0.35) < 1e-6

    # 1b) Close pillar in far-right bin (col 0 = -27.5 deg) at 0.85 m -> lateral offset = 0.39 m <= 0.45 m:
    # inside constant-width swept collision tube -> brakes v_fwd without touching steering!
    dists[:, 0] = 0.85
    out_close = apply_clearance_speed_envelope_scalar(
        (1.0, 0.0, 0.35),
        vel_bh_xy_mps=(2.5, 0.0),
        sector_distance_m=dists.reshape(-1),
        sector_valid=valid.reshape(-1),
        depth_valid=True,
    )
    assert out_close[0] == 0.0
    assert abs(out_close[2] - 0.35) < 1e-6

    # 2) Obstacle dead ahead at 1.8 m while cruising at 3.4 m/s -> active forward brake (0.0),
    # lateral & yaw steering remain 100% untouched!
    dists.fill(3.0)
    dists[:, 5:7] = 1.8
    out_brk = apply_clearance_speed_envelope_scalar(
        (1.0, -0.65, 0.80),
        vel_bh_xy_mps=(3.4, 0.0),
        sector_distance_m=dists.reshape(-1),
        sector_valid=valid.reshape(-1),
        depth_valid=True,
    )
    assert out_brk[0] == 0.0
    assert abs(out_brk[1] - (-0.65)) < 1e-6
    assert abs(out_brk[2] - 0.80) < 1e-6

    # 3) Missing depth frame (depth_valid=False) passes raw action through unchanged.
    out_nod = apply_clearance_speed_envelope_scalar(
        (1.0, -0.2, 0.5),
        vel_bh_xy_mps=(3.5, 0.0),
        sector_distance_m=np.full(24, 0.6),
        sector_valid=np.ones(24, dtype=bool),
        depth_valid=False,
    )
    assert np.allclose(out_nod, (1.0, -0.2, 0.5))


def test_clearance_envelope_batch_matches_scalar_exact_parity() -> None:
    rng = np.random.default_rng(123)
    n = 48
    raw = rng.uniform(-1.0, 1.0, size=(n, 3)).astype(np.float32)
    vel = rng.uniform(-1.5, 4.0, size=(n, 2)).astype(np.float32)
    sec_d = rng.uniform(0.55, 3.0, size=(n, 24)).astype(np.float32)
    sec_v = rng.random(size=(n, 24)) < 0.75
    depth_v = rng.random(size=(n,)) < 0.85
    tof_d = rng.uniform(0.45, 3.0, size=(n,)).astype(np.float32)
    tof_v = rng.random(size=(n,)) < 0.50

    batch_out = apply_clearance_speed_envelope_batch(
        torch.from_numpy(raw),
        vel_bh_xy_mps=torch.from_numpy(vel),
        sector_distance_m=torch.from_numpy(sec_d),
        sector_valid=torch.from_numpy(sec_v),
        depth_valid=torch.from_numpy(depth_v),
        front_tof_distance_m=torch.from_numpy(tof_d),
        front_tof_valid=torch.from_numpy(tof_v),
        cfg=DEFAULT_CLEARANCE_ENVELOPE,
    ).numpy()

    for i in range(n):
        ref = apply_clearance_speed_envelope_scalar(
            raw[i],
            vel_bh_xy_mps=(float(vel[i, 0]), float(vel[i, 1])),
            sector_distance_m=sec_d[i],
            sector_valid=sec_v[i],
            depth_valid=bool(depth_v[i]),
            front_tof_distance_m=float(tof_d[i]),
            front_tof_valid=bool(tof_v[i]),
            cfg=DEFAULT_CLEARANCE_ENVELOPE,
        )
        assert np.allclose(batch_out[i], ref, atol=1e-5), f"Mismatch at {i}: {batch_out[i]} vs {ref}"
