"""Linear Kalman box filter + assignment helpers shared by OC-SORT and ByteTrack.

State: [cx, cy, w, h, vx, vy, vw, vh] in pixels and px/s; transition is
constant velocity over dt seconds, so behaviour is independent of frame rate.
The process noise is parameterised by a white-acceleration standard deviation
(px/s^2) which makes coasting uncertainty grow realistically for a ball that is
accelerated by gravity and bounces.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return out


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between two sets of boxes given as (N,4) / (M,4) [cx, cy, w, h]."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ax1, ay1 = a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2
    ax2, ay2 = a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2
    bx1, by1 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2
    bx2, by2 = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    iw = np.clip(np.minimum(ax2[:, None], bx2[None, :]) - np.maximum(ax1[:, None], bx1[None, :]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None, :]) - np.maximum(ay1[:, None], by1[None, :]), 0, None)
    inter = iw * ih
    area_a = (a[:, 2] * a[:, 3])[:, None]
    area_b = (b[:, 2] * b[:, 3])[None, :]
    union = area_a + area_b - inter + 1e-9
    return inter / union


def center_distance_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    d = a[:, None, :2] - b[None, :, :2]
    return np.sqrt((d ** 2).sum(axis=2))


def linear_assignment(cost: np.ndarray, max_cost: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Hungarian assignment; returns (row_idx, col_idx, unmatched_rows, unmatched_cols)."""
    cost = np.asarray(cost, dtype=np.float64)
    n, m = cost.shape
    if n == 0 or m == 0:
        return np.empty(0, int), np.empty(0, int), np.arange(n), np.arange(m)
    # Solve on the full matrix, then discard assignments more expensive than max_cost.
    rows, cols = linear_sum_assignment(cost)
    keep = cost[rows, cols] <= max_cost
    rows, cols = rows[keep], cols[keep]
    unmatched_rows = np.setdiff1d(np.arange(n), rows)
    unmatched_cols = np.setdiff1d(np.arange(m), cols)
    return rows, cols, unmatched_rows, unmatched_cols


class KalmanBoxFilter:
    """Constant-velocity Kalman filter for [cx, cy, w, h] boxes."""

    def __init__(self, bbox: tuple[float, float, float, float], timestamp: float, *,
                 accel_std_px: float = 600.0, init_vel_std_px: float = 300.0,
                 meas_center_scale: float = 0.10, meas_size_scale: float = 0.25,
                 meas_std_min: float = 1.0) -> None:
        cx, cy, w, h = (float(v) for v in bbox)
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.last_t = float(timestamp)
        s = max(w, h, 4.0)
        self.P = np.diag([
            max(meas_std_min, meas_center_scale * s) ** 2 * 4,
            max(meas_std_min, meas_center_scale * s) ** 2 * 4,
            max(1.5, meas_size_scale * s) ** 2 * 4,
            max(1.5, meas_size_scale * s) ** 2 * 4,
            init_vel_std_px ** 2, init_vel_std_px ** 2,
            (init_vel_std_px * 0.2) ** 2, (init_vel_std_px * 0.2) ** 2,
        ])
        self.accel_std_px = float(accel_std_px)
        self.meas_center_scale = float(meas_center_scale)
        self.meas_size_scale = float(meas_size_scale)
        self.meas_std_min = float(meas_std_min)
        self._F = np.eye(8)
        self._H = np.zeros((4, 8))
        self._H[:4, :4] = np.eye(4)
        self._q_cov = None

    def predict(self, timestamp: float) -> np.ndarray:
        dt = float(timestamp) - self.last_t
        if dt <= 1e-6:
            dt = 1.0 / 30.0
        self._F[0, 4] = self._F[1, 5] = self._F[2, 6] = self._F[3, 7] = dt
        sa2 = self.accel_std_px ** 2
        q_pos = 0.25 * sa2 * dt ** 4
        q_vel = sa2 * dt ** 2
        q_cov = 0.5 * sa2 * dt ** 3
        Q = np.zeros((8, 8))
        for i in range(4):
            Q[i, i] = q_pos
            Q[i, i + 4] = q_cov
            Q[i + 4, i] = q_cov
            Q[i + 4, i + 4] = q_vel
        self.x = self._F @ self.x
        self.P = self._F @ self.P @ self._F.T + Q
        self.x[2] = max(self.x[2], 1.0)
        self.x[3] = max(self.x[3], 1.0)
        self.last_t = float(timestamp)
        return self.x.copy()

    def innovation(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.asarray(z, dtype=np.float64).reshape(4)
        y = z - self._H @ self.x
        S = self._H @ self.P @ self._H.T + self._R(z)
        return y, S

    def _R(self, z: np.ndarray) -> np.ndarray:
        s = max(float(max(abs(z[2]), abs(z[3]))), 4.0)
        c = max(self.meas_std_min, self.meas_center_scale * s) ** 2
        sz = max(1.5, self.meas_size_scale * s) ** 2
        return np.diag([c, c, sz, sz])

    def update(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64).reshape(4)
        y, S = self.innovation(z)
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(8) - K @ self._H
        self.P = I_KH @ self.P @ I_KH.T + K @ self._R(z) @ K.T
        self.x[2] = max(self.x[2], 1.0)
        self.x[3] = max(self.x[3], 1.0)
        return self.x.copy()

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[4]), float(self.x[5])
