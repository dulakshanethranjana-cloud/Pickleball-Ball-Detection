"""Physics-based Unscented Kalman Filter tracker (per camera, image plane).

State: [x, y, vx, vy] in pixels and px/s.  Process model is constant velocity
with optional linear air drag (v' = -lambda * v) and white-acceleration noise;
the noise magnitude can be raised to represent gravity / bounce dynamics.
Association is Mahalanobis-gated (chi-square) with an additional pixel gate,
solved with the Hungarian algorithm.  Tracks coast through missed detections
for up to ``max_age_s`` seconds and are reported with state="coasted".
"""
from __future__ import annotations

import math

import numpy as np

from detection.base import Detection
from tracking.base import Track, TrackerBase
from tracking.kalman import linear_assignment
from tracking.ukf.ukf import UnscentedKalmanFilter

_BIG = 1.0e6


def cv_drag_fx(X: np.ndarray, dt: float, drag: float = 0.0) -> np.ndarray:
    """Constant-velocity transition with optional exponential drag, vectorised."""
    if dt <= 0:
        return X.copy()
    out = np.array(X, dtype=np.float64, copy=True)
    p = X[:, :2]
    v = X[:, 2:4]
    if drag > 1e-6:
        decay = math.exp(-drag * dt)
        out[:, :2] = p + v * ((1.0 - decay) / drag)
        out[:, 2:4] = v * decay
    else:
        out[:, :2] = p + v * dt
        out[:, 2:4] = v
    return out


def cv_hx(X: np.ndarray) -> np.ndarray:
    return X[:, :2]


def accel_q(dt: float, accel_std: float) -> np.ndarray:
    dt = max(float(dt), 1e-3)
    sa2 = float(accel_std) ** 2
    Q = np.zeros((4, 4))
    for i, j in ((0, 2), (1, 3)):
        Q[i, i] = 0.25 * sa2 * dt ** 4
        Q[i, j] = Q[j, i] = 0.5 * sa2 * dt ** 3
        Q[j, j] = sa2 * dt ** 2
    return Q


class _UKFTrack:
    def __init__(self, det: Detection, timestamp: float, track_id: int, meas_std: float, init_vel_std: float) -> None:
        self.id = track_id
        self.kf = UnscentedKalmanFilter(4, 2, cv_drag_fx, cv_hx)
        self.kf.x = np.array([det.cx, det.cy, 0.0, 0.0], dtype=np.float64)
        self.kf.P = np.diag([meas_std ** 2, meas_std ** 2, init_vel_std ** 2, init_vel_std ** 2])
        self.w = float(det.w)
        self.h = float(det.h)
        self.last_t = float(timestamp)
        self.last_obs_t = float(timestamp)
        self.last_score = float(det.score)
        self.age = 1
        self.hits = 1
        self.time_since_update = 0
        self.confirmed = False

    def predict(self, timestamp: float, accel_std: float, drag: float, coast_inflation: float = 1.0) -> None:
        was_coasting = self.time_since_update >= 1
        dt = float(timestamp) - self.last_t
        if dt <= 0:
            dt = 1.0 / 30.0
        self.kf.predict(dt, accel_q(dt, accel_std), drag=drag)
        if was_coasting and coast_inflation > 1.0:
            # Inflate uncertainty while coasting so a manoeuvring ball can be re-associated.
            self.kf.P = self.kf.P * coast_inflation
        self.last_t = float(timestamp)
        self.age += 1
        self.time_since_update += 1

    def meas_cov(self, scale: float, std_min: float) -> np.ndarray:
        s = max(self.w, self.h, 4.0)
        v = max(std_min, scale * s) ** 2
        return np.diag([v, v])

    def update(self, det: Detection, timestamp: float, *, accel_std: float, drag: float,
               meas_std_scale: float, meas_std_min: float, size_alpha: float, min_hits: int) -> None:
        R = self.meas_cov(meas_std_scale, meas_std_min)
        self.kf.update(np.array([det.cx, det.cy]), R)
        self.w = (1.0 - size_alpha) * self.w + size_alpha * det.w
        self.h = (1.0 - size_alpha) * self.h + size_alpha * det.h
        self.last_obs_t = float(timestamp)
        self.last_t = float(timestamp)
        self.last_score = float(det.score)
        self.hits += 1
        self.time_since_update = 0
        if self.hits >= min_hits:
            self.confirmed = True

    def to_track(self) -> Track:
        x, y, vx, vy = (float(v) for v in self.kf.x)
        tracked = self.time_since_update == 0
        if tracked:
            conf = float(min(1.0, max(0.0, self.last_score)))
        else:
            conf = float(self.last_score * (0.6 ** min(self.time_since_update, 12)))
        return Track(track_id=self.id, cx=x, cy=y, w=self.w, h=self.h,
                     score=self.last_score if tracked else 0.0, confidence=conf,
                     state="tracked" if tracked else "coasted", vx=vx, vy=vy,
                     age=self.age, hits=self.hits, time_since_update=self.time_since_update,
                     confirmed=self.confirmed)


class UKFTracker(TrackerBase):
    name = "ukf"
    kind = "tracker"

    def __init__(self, config: dict | None = None) -> None:
        cfg = dict(config or {})
        self.high_conf = float(cfg.get("high_conf", 0.25))
        self.low_conf = float(cfg.get("low_conf", 0.05))
        self.new_track_conf = float(cfg.get("new_track_conf", 0.2))
        self.gate_chi2 = float(cfg.get("gate_chi2", 16.0))
        self.gate_px = float(cfg.get("gate_px", 80.0))
        self.fallback_gate_px = float(cfg.get("fallback_gate_px", 0.6 * self.gate_px))
        self.second_gate_px = float(cfg.get("second_gate_px", 30.0))
        self.meas_std_min = float(cfg.get("meas_std_min", 2.0))
        self.meas_std_scale = float(cfg.get("meas_std_scale", 0.15))
        self.accel_std = float(cfg.get("process_accel_std", 1500.0))
        self.coast_inflation = float(cfg.get("coast_inflation", 2.0))
        self.init_vel_std = float(cfg.get("init_vel_std", 400.0))
        self.drag = float(cfg.get("drag", 0.0))
        self.max_age_s = float(cfg.get("max_age_s", 0.8))
        self.min_hits = int(cfg.get("min_hits", 2))
        self.size_alpha = float(cfg.get("size_alpha", 0.5))
        self.tracks: list[_UKFTrack] = []
        self._next_id = 1
        self.last_t: float | None = None

    def update(self, detections: list[Detection], timestamp: float) -> list[Track]:
        self.last_t = timestamp
        for tr in self.tracks:
            tr.predict(timestamp, self.accel_std, self.drag, self.coast_inflation)

        dets = sorted(detections, key=lambda d: -d.score)
        high = [d for d in dets if d.score >= self.high_conf]
        low = [d for d in dets if self.low_conf <= d.score < self.high_conf]

        # Round 1: high-confidence detections.  Accepted when the Mahalanobis
        # gate passes OR the detection is within the tighter pixel fallback gate
        # (the fallback keeps fast, manoeuvring balls associated after short gaps).
        n, m = len(self.tracks), len(high)
        cost = np.full((n, m), _BIG, dtype=np.float64)
        for i, tr in enumerate(self.tracks):
            R = tr.meas_cov(self.meas_std_scale, self.meas_std_min)
            z_mean, _ = tr.kf.predict_measurement(R)
            for j, det in enumerate(high):
                dist = math.hypot(det.cx - z_mean[0], det.cy - z_mean[1])
                if dist > self.gate_px:
                    continue
                d2 = tr.kf.squared_mahalanobis(np.array([det.cx, det.cy]), R)
                if d2 <= self.gate_chi2:
                    cost[i, j] = d2
                elif dist <= self.fallback_gate_px:
                    cost[i, j] = self.gate_chi2 + dist
        rows, cols, un_rows, _ = linear_assignment(cost, _BIG / 2)
        for r, c in zip(rows, cols):
            self.tracks[r].update(high[c], timestamp, accel_std=self.accel_std, drag=self.drag,
                                  meas_std_scale=self.meas_std_scale, meas_std_min=self.meas_std_min,
                                  size_alpha=self.size_alpha, min_hits=self.min_hits)

        # Round 2: low-confidence detections against remaining tracks, tight pixel gate.
        rem = [self.tracks[i] for i in un_rows]
        n2, m2 = len(rem), len(low)
        cost2 = np.full((n2, m2), _BIG, dtype=np.float64)
        for i, tr in enumerate(rem):
            for j, det in enumerate(low):
                dist = math.hypot(det.cx - tr.kf.x[0], det.cy - tr.kf.x[1])
                if dist <= self.second_gate_px:
                    cost2[i, j] = dist / max(self.second_gate_px, 1e-6)
        rows2, cols2, _, _ = linear_assignment(cost2, 1.0)
        for r, c in zip(rows2, cols2):
            rem[r].update(low[c], timestamp, accel_std=self.accel_std, drag=self.drag,
                          meas_std_scale=self.meas_std_scale, meas_std_min=self.meas_std_min,
                          size_alpha=self.size_alpha, min_hits=self.min_hits)

        matched_high = {int(c) for c in cols}
        for j, det in enumerate(high):
            if j in matched_high or det.score < self.new_track_conf:
                continue
            meas = max(self.meas_std_min, self.meas_std_scale * max(det.w, det.h, 4.0))
            tr = _UKFTrack(det, timestamp, self._next_id, meas, self.init_vel_std)
            if self.min_hits <= 1:
                tr.confirmed = True
            self._next_id += 1
            self.tracks.append(tr)

        self.tracks = [tr for tr in self.tracks
                       if tr.time_since_update == 0 or (timestamp - tr.last_obs_t) <= self.max_age_s]

        return [tr.to_track() for tr in self.tracks]

    def reset(self) -> None:
        self.tracks = []
        self._next_id = 1
        self.last_t = None

    def info(self) -> dict:
        return {
            "name": self.name, "kind": self.kind,
            "components": ["unscented transform", "constant-velocity + optional drag",
                           "Mahalanobis gating", "chi-square gate"],
            "params": {
                "high_conf": self.high_conf, "low_conf": self.low_conf,
                "new_track_conf": self.new_track_conf, "gate_chi2": self.gate_chi2,
                "gate_px": self.gate_px, "fallback_gate_px": self.fallback_gate_px,
                "coast_inflation": self.coast_inflation, "second_gate_px": self.second_gate_px,
                "meas_std_min": self.meas_std_min, "meas_std_scale": self.meas_std_scale,
                "process_accel_std": self.accel_std, "init_vel_std": self.init_vel_std,
                "drag": self.drag, "max_age_s": self.max_age_s, "min_hits": self.min_hits,
                "size_alpha": self.size_alpha,
            },
        }
