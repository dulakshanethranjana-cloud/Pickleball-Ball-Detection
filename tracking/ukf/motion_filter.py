"""UKF used as a motion-estimation component on top of any tracker output.

When ``tracking.motion_filter`` is ``"ukf"`` the pipeline feeds the primary
track position of each camera into this filter.  Its output is explicitly an
*estimate* (smoothed/predicted), never labelled as a measured detection.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tracking.base import Track
from tracking.ukf.tracker import accel_q, cv_drag_fx, cv_hx
from tracking.ukf.ukf import UnscentedKalmanFilter


@dataclass
class MotionEstimate:
    cx: float
    cy: float
    vx: float
    vy: float
    state: str          # "filtered" (update on measurement) | "predicted" (coasted)
    confidence: float

    def to_dict(self) -> dict:
        return {"cx": round(self.cx, 2), "cy": round(self.cy, 2),
                "vx": round(self.vx, 2), "vy": round(self.vy, 2),
                "state": self.state, "confidence": round(self.confidence, 3)}


class UKFMotionFilter:
    def __init__(self, config: dict | None = None) -> None:
        cfg = dict(config or {})
        self.accel_std = float(cfg.get("process_accel_std", 600.0))
        self.drag = float(cfg.get("drag", 0.0))
        self.meas_std_min = float(cfg.get("meas_std_min", 2.0))
        self.meas_std_scale = float(cfg.get("meas_std_scale", 0.15))
        self.init_vel_std = float(cfg.get("init_vel_std", 400.0))
        self.max_predict_s = float(cfg.get("max_predict_s", 0.5))
        self.kf: UnscentedKalmanFilter | None = None
        self.last_t: float | None = None
        self.last_obs_t: float | None = None
        self.last_conf = 0.0

    def reset(self) -> None:
        self.kf = None
        self.last_t = None
        self.last_obs_t = None
        self.last_conf = 0.0

    def _meas_cov(self, size: float) -> np.ndarray:
        v = max(self.meas_std_min, self.meas_std_scale * max(size, 4.0)) ** 2
        return np.diag([v, v])

    def update(self, track: Track | None, timestamp: float) -> MotionEstimate | None:
        if track is not None and track.state == "tracked":
            R = self._meas_cov(track.size)
            if self.kf is None:
                self.kf = UnscentedKalmanFilter(4, 2, cv_drag_fx, cv_hx)
                self.kf.x = np.array([track.cx, track.cy, track.vx, track.vy], dtype=np.float64)
                self.kf.P = np.diag([R[0, 0], R[1, 1], self.init_vel_std ** 2, self.init_vel_std ** 2])
                self.last_t = timestamp
                self.last_obs_t = timestamp
            else:
                dt = max(timestamp - (self.last_t if self.last_t is not None else timestamp), 1e-3)
                self.kf.predict(dt, accel_q(dt, self.accel_std), drag=self.drag)
                self.last_t = timestamp
                self.kf.update(np.array([track.cx, track.cy]), R)
                self.last_obs_t = timestamp
            self.last_conf = track.confidence
            return MotionEstimate(float(self.kf.x[0]), float(self.kf.x[1]),
                                  float(self.kf.x[2]), float(self.kf.x[3]),
                                  "filtered", float(self.last_conf))
        if self.kf is None:
            return None
        dt = max(timestamp - (self.last_t if self.last_t is not None else timestamp), 1e-3)
        horizon = timestamp - (self.last_obs_t if self.last_obs_t is not None else timestamp)
        if horizon > self.max_predict_s:
            return None
        self.kf.predict(dt, accel_q(dt, self.accel_std), drag=self.drag)
        self.last_t = timestamp
        conf = float(self.last_conf * np.exp(-horizon / max(self.max_predict_s, 1e-3)))
        return MotionEstimate(float(self.kf.x[0]), float(self.kf.x[1]),
                              float(self.kf.x[2]), float(self.kf.x[3]),
                              "predicted", conf)
