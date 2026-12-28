"""Physics-based 3D ball motion model: gravity, air drag, court bounces.

Used for (a) short-horizon prediction shown on the dashboard as PREDICTED
(never as measured) and (b) a ballistic least-squares fit for motion analysis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from calibration.court_model import BALL_RADIUS_M, CourtModel

GRAVITY = 9.81


@dataclass
class PredictionParams:
    gravity: float = GRAVITY
    drag: float = 0.08            # 1/s linear air drag (approximate indoor pickleball)
    restitution: float = 0.75     # vertical bounce energy retention
    horizontal_keep: float = 0.85 # tangential velocity retention at bounce
    floor_z: float = BALL_RADIUS_M
    max_bounces: int = 3
    min_bounce_speed: float = 0.4  # m/s; below this vertical bounce is treated as resting


def predict_ballistic(p0, v0, t0: float, horizon_s: float = 0.6, step_s: float = 0.05,
                      params: PredictionParams | None = None, court: CourtModel | None = None,
                      substeps: int = 20) -> list[dict]:
    """Integrate the ball forward from (p0, v0) with simple bounce physics.

    Returns points sampled every ``step_s`` seconds; each point is a dict with
    t, x, y, z, vx, vy, vz, in_bounds, region and a monotonically decreasing
    confidence weight (1.0 at t0).  All points are PREDICTIONS.
    """
    pr = params or PredictionParams()
    p = np.array(p0, dtype=np.float64).reshape(3).copy()
    v = np.array(v0, dtype=np.float64).reshape(3).copy()
    step_s = max(float(step_s), 1e-3)
    horizon_s = max(float(horizon_s), 0.0)
    n_out = int(round(horizon_s / step_s))
    sub_dt = step_s / max(int(substeps), 1)
    bounces = 0
    out: list[dict] = []

    def emit(t_rel: float) -> None:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        in_bounds = bool(court.in_bounds(x, y, margin=pr.floor_z)) if court is not None else True
        region = court.region(x, y) if court is not None else "unknown"
        conf = float(np.exp(-t_rel / max(horizon_s, 1e-6) * 1.2)) if horizon_s > 0 else 1.0
        out.append({"t": float(t0 + t_rel), "t_rel": float(t_rel), "x": x, "y": y, "z": z,
                    "vx": float(v[0]), "vy": float(v[1]), "vz": float(v[2]),
                    "in_bounds": in_bounds, "region": region, "confidence": conf,
                    "state": "predicted"})

    emit(0.0)
    for k in range(n_out):
        for _ in range(max(int(substeps), 1)):
            # Semi-implicit Euler with linear drag and gravity.
            v[2] -= pr.gravity * sub_dt
            if pr.drag > 0:
                v *= np.exp(-pr.drag * sub_dt)
            p += v * sub_dt
            if p[2] <= pr.floor_z and v[2] < 0:
                p[2] = pr.floor_z
                if abs(v[2]) > pr.min_bounce_speed and bounces < pr.max_bounces:
                    v[2] = -pr.restitution * v[2]
                    v[0] *= pr.horizontal_keep
                    v[1] *= pr.horizontal_keep
                    bounces += 1
                else:
                    v[2] = 0.0
                    v[0] *= 0.6
                    v[1] *= 0.6
        emit((k + 1) * step_s)
    return out


def fit_ballistic(samples: list[tuple[float, float, float, float]], gravity: float = GRAVITY) -> dict:
    """Least-squares fit of free-flight motion (no drag, no bounces) to (t,x,y,z) samples."""
    T = np.asarray([s[0] for s in samples], dtype=np.float64)
    if len(T) < 6:
        raise ValueError("need at least 6 samples for a ballistic fit")
    t0 = T[0]
    tau = T - t0
    X = np.asarray([[s[1], s[2], s[3]] for s in samples], dtype=np.float64)
    A = np.column_stack([np.ones_like(tau), tau])
    px, *_ = np.linalg.lstsq(A, X[:, 0], rcond=None)
    py, *_ = np.linalg.lstsq(A, X[:, 1], rcond=None)
    z_adj = X[:, 2] + 0.5 * gravity * tau ** 2
    pz, *_ = np.linalg.lstsq(A, z_adj, rcond=None)
    p0 = np.array([px[0], py[0], pz[0]])
    v0 = np.array([px[1], py[1], pz[1]])
    pred = np.column_stack([p0[0] + v0[0] * tau, p0[1] + v0[1] * tau,
                            p0[2] + v0[2] * tau - 0.5 * gravity * tau ** 2])
    rms = float(np.sqrt(((pred - X) ** 2).sum(axis=1).mean()))
    return {"t0": float(t0), "p0": p0.tolist(), "v0": v0.tolist(), "gravity": float(gravity),
            "rms_m": rms, "samples": int(len(T))}
