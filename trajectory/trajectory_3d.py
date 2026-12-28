"""World-frame 3D trajectory estimation.

Three clearly separated kinds of points are produced:
  * measured  - raw triangulated X/Y/Z from a matched stereo pair
                (source="triangulation", carries reprojection error + sync delta)
  * estimated - UKF-filtered 3D state (source="ukf_filtered") or the UKF prior
                while coasting through missing detections (state="predicted",
                source="ukf_coasted")
  * predicted - short-horizon physics forecast (gravity, drag, bounces) from
                the current UKF state (source="physics_forecast")

Nothing predicted is ever labelled as measured.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np

from calibration.court_model import CourtModel
from tracking.ukf.ukf import UnscentedKalmanFilter
from trajectory.motion_prediction import PredictionParams, predict_ballistic
from trajectory.triangulation import TriangulationResult

_STATE_NAMES = ("t", "x", "y", "z", "vx", "vy", "vz")


def world_fx(X: np.ndarray, dt: float, gravity: float = 9.81, drag: float = 0.0) -> np.ndarray:
    """[x,y,z,vx,vy,vz] with gravity and optional linear drag, vectorised."""
    if dt <= 0:
        return X.copy()
    out = np.array(X, dtype=np.float64, copy=True)
    p, v = X[:, :3], X[:, 3:6]
    if drag > 1e-6:
        e = math.exp(-drag * dt)
        vt = np.array([0.0, 0.0, -gravity / drag])
        out[:, :3] = p + vt * dt + (v - vt) * ((1.0 - e) / drag)
        out[:, 3:6] = vt + (v - vt) * e
    else:
        out[:, :3] = p + v * dt
        out[:, :3][:, 2] -= 0.5 * gravity * dt * dt
        out[:, 3:6] = v
        out[:, 3:6][:, 2] -= gravity * dt
    return out


def world_hx(X: np.ndarray) -> np.ndarray:
    return X[:, :3]


def world_q(dt: float, accel_std: float) -> np.ndarray:
    dt = max(float(dt), 1e-3)
    sa2 = float(accel_std) ** 2
    Q = np.zeros((6, 6))
    for i, j in ((0, 3), (1, 4), (2, 5)):
        Q[i, i] = 0.25 * sa2 * dt ** 4
        Q[i, j] = Q[j, i] = 0.5 * sa2 * dt ** 3
        Q[j, j] = sa2 * dt ** 2
    return Q


@dataclass
class Trajectory3DPoint:
    t: float
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    state: str = "measured"      # measured | estimated | predicted
    source: str = "triangulation"  # triangulation | ukf_filtered | ukf_coasted | physics_forecast
    confidence: float = 0.0
    reproj_error_px: float | None = None
    sync_dt_ms: float | None = None
    region: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("x", "y", "z", "vx", "vy", "vz"):
            d[k] = round(float(d[k]), 4)
        d["t"] = round(float(d["t"]), 4)
        d["confidence"] = round(float(d["confidence"]), 3)
        if self.reproj_error_px is not None:
            d["reproj_error_px"] = round(float(self.reproj_error_px), 2)
        return d


@dataclass
class WorldUpdate:
    measured: Trajectory3DPoint | None = None
    estimate: Trajectory3DPoint | None = None
    predicted: list[Trajectory3DPoint] = field(default_factory=list)
    reconstruction_confidence: float = 0.0
    tracking_confidence: float = 0.0
    accepted: bool = False
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "measured": self.measured.to_dict() if self.measured else None,
            "estimate": self.estimate.to_dict() if self.estimate else None,
            "predicted": [p.to_dict() for p in self.predicted],
            "reconstruction_confidence": round(float(self.reconstruction_confidence), 3),
            "tracking_confidence": round(float(self.tracking_confidence), 3),
            "accepted": bool(self.accepted),
            "message": self.message,
        }


class Trajectory3DEstimator:
    def __init__(self, config: dict | None = None, court: CourtModel | None = None) -> None:
        cfg = dict(config or {})
        self.court = court
        self.gravity = float(cfg.get("gravity", 9.81))
        self.drag = float(cfg.get("drag", 0.0))
        self.process_accel_std = float(cfg.get("process_accel_std", 3.0))
        self.meas_std_min = float(cfg.get("meas_std_min", 0.03))
        self.meas_std_scale = float(cfg.get("meas_std_scale", 0.005))
        self.init_vel_std = float(cfg.get("init_vel_std", 5.0))
        self.gate_chi2 = float(cfg.get("gate_chi2", 16.0))
        self.max_predict_s = float(cfg.get("max_predict_s", 0.5))
        self.history_s = float(cfg.get("history_s", 6.0))
        self.prediction_horizon_s = float(cfg.get("prediction_horizon_s", 0.6))
        self.prediction_step_s = float(cfg.get("prediction_step_s", 0.05))
        pc = cfg.get("prediction", {}) or {}
        self.pred_params = PredictionParams(
            gravity=self.gravity,
            drag=float(pc.get("drag", 0.08)),
            restitution=float(pc.get("restitution", 0.75)),
            horizontal_keep=float(pc.get("horizontal_keep", 0.85)),
            floor_z=float(pc.get("floor_z", 0.037)),
            max_bounces=int(pc.get("max_bounces", 3)),
        )
        self.kf: UnscentedKalmanFilter | None = None
        self.last_t: float | None = None
        self.last_meas_t: float | None = None
        self.last_conf: float = 0.0
        self.last_velocity = np.zeros(3)
        self.history: deque[Trajectory3DPoint] = deque(maxlen=2000)
        self.measured_history: deque[Trajectory3DPoint] = deque(maxlen=2000)
        self.last_update: WorldUpdate = WorldUpdate()

    def reset(self) -> None:
        self.kf = None
        self.last_t = None
        self.last_meas_t = None
        self.last_conf = 0.0
        self.last_velocity = np.zeros(3)
        self.history.clear()
        self.measured_history.clear()
        self.last_update = WorldUpdate()

    # ------------------------------------------------------------------ internals
    def _meas_cov(self, x: np.ndarray, tri: TriangulationResult) -> np.ndarray:
        dist = 0.5 * (tri.depth1_m + tri.depth2_m) if (tri.depth1_m and tri.depth2_m) else 5.0
        std = max(self.meas_std_min, self.meas_std_scale * dist)
        return np.diag([std ** 2, std ** 2, std ** 2])

    def _init_kf(self, x: np.ndarray, t: float, R: np.ndarray, seed_velocity: np.ndarray | None = None) -> None:
        self.kf = UnscentedKalmanFilter(6, 3, world_fx, world_hx)
        self.kf.x = np.concatenate([x, seed_velocity if seed_velocity is not None else np.zeros(3)])
        self.kf.P = np.diag([R[0, 0], R[1, 1], R[2, 2],
                             self.init_vel_std ** 2, self.init_vel_std ** 2, self.init_vel_std ** 2])
        self.last_t = t

    def _predict_to(self, t: float) -> None:
        if self.kf is None:
            return
        dt = t - (self.last_t if self.last_t is not None else t)
        if dt > 1e-6:
            self.kf.predict(dt, world_q(dt, self.process_accel_std), gravity=self.gravity, drag=self.drag)
        self.last_t = t

    def _point(self, t: float, state: str, source: str, confidence: float,
               reproj: float | None = None, sync_ms: float | None = None) -> Trajectory3DPoint:
        x = self.kf.x
        region = self.court.region(float(x[0]), float(x[1])) if self.court is not None else ""
        return Trajectory3DPoint(t=float(t), x=float(x[0]), y=float(x[1]), z=float(x[2]),
                                 vx=float(x[3]), vy=float(x[4]), vz=float(x[5]),
                                 state=state, source=source, confidence=float(max(0.0, min(1.0, confidence))),
                                 reproj_error_px=reproj, sync_dt_ms=sync_ms, region=region)

    def _trim_history(self, t: float) -> None:
        cutoff = t - self.history_s
        while self.history and self.history[0].t < cutoff:
            self.history.popleft()
        while self.measured_history and self.measured_history[0].t < cutoff:
            self.measured_history.popleft()

    # ------------------------------------------------------------------ public API
    def update(self, t: float, tri: TriangulationResult | None, *, tracking_confidence: float = 1.0,
               sync_dt_s: float | None = None, sync_tol_s: float = 0.05,
               estimated_input: bool = False) -> WorldUpdate:
        """Feed one frame.  ``estimated_input=True`` means the 2D inputs to the
        triangulation were themselves filtered estimates (UKF motion filter), so
        the triangulated point is labelled 'estimated' rather than 'measured'."""
        measured: Trajectory3DPoint | None = None
        estimate: Trajectory3DPoint | None = None
        accepted = False
        message = ""
        recon_conf = 0.0

        if tri is not None and tri.ok and tri.X is not None:
            x = np.array(tri.X, dtype=np.float64)
            R = self._meas_cov(x, tri)
            sync_ms = None if sync_dt_s is None else abs(float(sync_dt_s)) * 1000.0
            if self.kf is None:
                self._init_kf(x, t, R)
                accepted = True
                message = "initialised"
            else:
                self._predict_to(t)
                d2 = self.kf.squared_mahalanobis(x, R)
                if d2 <= self.gate_chi2:
                    self.kf.update(x, R)
                    accepted = True
                    message = "updated"
                else:
                    horizon = t - (self.last_meas_t if self.last_meas_t is not None else t)
                    if horizon > self.max_predict_s:
                        seed = self.kf.x[3:6].copy()
                        self._init_kf(x, t, R, seed_velocity=seed * 0.5)
                        accepted = True
                        message = f"outlier gated (d2={d2:.1f}); re-initialised after {horizon:.2f} s gap"
                    else:
                        message = f"triangulation gated as outlier (d2={d2:.1f}); coasting"
            if accepted:
                self.last_meas_t = t
                self.last_velocity = self.kf.x[3:6].copy()
                region = self.court.region(float(x[0]), float(x[1])) if self.court is not None else ""
                measured = Trajectory3DPoint(
                    t=float(t), x=float(x[0]), y=float(x[1]), z=float(x[2]),
                    state="estimated" if estimated_input else "measured",
                    source="triangulation_ukf2d" if estimated_input else "triangulation",
                    confidence=float(tri.confidence),
                    reproj_error_px=float(tri.reproj_error_px), sync_dt_ms=sync_ms, region=region)
                if not estimated_input:
                    self.measured_history.append(measured)
                recon_conf = float(tri.confidence)
                est_conf = float(tri.confidence * (0.5 + 0.5 * max(0.0, min(1.0, tracking_confidence))))
                estimate = self._point(t, "estimated", "ukf_filtered", est_conf,
                                       reproj=float(tri.reproj_error_px), sync_ms=sync_ms)
        else:
            if self.kf is not None:
                self._predict_to(t)
                horizon = t - (self.last_meas_t if self.last_meas_t is not None else t)
                if self.kf.x[2] < self.pred_params.floor_z - 0.05:
                    # Free-fall coasting cannot represent a floor bounce: stop rather than
                    # show a state below the court surface as an estimate.
                    self.kf = None
                    message = "no valid triangulation: 3D track lost (coasting state reached the floor; not measured)"
                elif horizon <= self.max_predict_s:
                    est_conf = self.last_conf * math.exp(-horizon / max(self.max_predict_s, 1e-3)) * \
                        max(0.0, min(1.0, tracking_confidence))
                    estimate = self._point(t, "predicted", "ukf_coasted", est_conf)
                    recon_conf = est_conf
                    message = "no valid triangulation: showing predicted 3D state (not measured)"
                else:
                    self.kf = None
                    message = "no valid triangulation: 3D prediction horizon exceeded"
            else:
                message = "no valid triangulation: 3D unavailable"

        if estimate is not None:
            self.last_conf = estimate.confidence
            self.history.append(estimate)
            self._trim_history(t)
        predicted = self.predict_future() if self.kf is not None else []
        update = WorldUpdate(measured=measured, estimate=estimate, predicted=predicted,
                             reconstruction_confidence=float(max(0.0, min(1.0, recon_conf))),
                             tracking_confidence=float(max(0.0, min(1.0, tracking_confidence))),
                             accepted=accepted, message=message)
        self.last_update = update
        return update

    def predict_future(self, horizon_s: float | None = None, step_s: float | None = None) -> list[Trajectory3DPoint]:
        if self.kf is None or self.last_t is None:
            return []
        horizon = self.prediction_horizon_s if horizon_s is None else float(horizon_s)
        step = self.prediction_step_s if step_s is None else float(step_s)
        pts = predict_ballistic(self.kf.x[:3], self.kf.x[3:6], self.last_t, horizon_s=horizon,
                                step_s=step, params=self.pred_params, court=self.court)
        out: list[Trajectory3DPoint] = []
        for p in pts[1:]:
            out.append(Trajectory3DPoint(
                t=p["t"], x=p["x"], y=p["y"], z=p["z"], vx=p["vx"], vy=p["vy"], vz=p["vz"],
                state="predicted", source="physics_forecast",
                confidence=float(max(0.0, min(1.0, p["confidence"] * self.last_conf))),
                region=p["region"]))
        return out

    def summary(self) -> dict:
        return {
            "filter": "UKF 6-state [x,y,z,vx,vy,vz] constant velocity + gravity",
            "gravity": self.gravity, "drag": self.drag,
            "process_accel_std": self.process_accel_std,
            "gate_chi2": self.gate_chi2, "max_predict_s": self.max_predict_s,
            "history_points": len(self.history), "measured_points": len(self.measured_history),
            "prediction_horizon_s": self.prediction_horizon_s,
        }
