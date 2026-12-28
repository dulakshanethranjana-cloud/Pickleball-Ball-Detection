"""Clean-room OC-SORT adapted for fast-moving, small pickleball targets.

References (algorithm only, no code copied):
  Cao et al., "Observation-Centric SORT: Rethinking SORT for Robust Multi-Object
  Tracking", CVPR 2023 (https://arxiv.org/abs/2203.14360).

Included OC-SORT components:
  * OCM  - observation-centric momentum: direction consistency term on the
           last two real observations.
  * ORU  - observation-centric re-update: when a track is re-associated after a
           gap, its Kalman filter is rebuilt from the last real observation
           instead of the drifted prediction.
  * OCR  - observation-centric recovery: second association round (low-score
           detections / unmatched tracks) against last observation boxes.

Ball adaptations (documented deviations from the original MOSAIC thresholds):
  * centre-distance gating so a ball moving several box-widths per frame can
    still be associated when IoU is zero;
  * exponential-decay coasting confidence and time-based (seconds) track age.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from detection.base import Detection
from tracking.base import Track, TrackerBase
from tracking.kalman import (KalmanBoxFilter, center_distance_matrix,
                             cxcywh_to_xyxy, iou_matrix, linear_assignment)

_BIG = 1.0e6


class _OCSortTrack:
    def __init__(self, det: Detection, timestamp: float, track_id: int, params: dict, k_history: int) -> None:
        self.id = track_id
        self._kf_params = dict(params)
        self.kf = KalmanBoxFilter((det.cx, det.cy, det.w, det.h), timestamp, **self._kf_params)
        self.first_t = timestamp
        self.last_obs_t = timestamp
        self.last_t = timestamp
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.confirmed = False
        self.last_score = det.score
        self.observations: deque = deque(maxlen=k_history)
        self.observations.append((timestamp, det.cx, det.cy, det.w, det.h))

    def predict(self, timestamp: float) -> None:
        self.kf.predict(timestamp)
        self.age += 1
        self.time_since_update += 1
        self.last_t = timestamp

    def last_obs_box(self) -> tuple[float, float, float, float]:
        _, cx, cy, w, h = self.observations[-1]
        return cx, cy, w, h

    def direction(self) -> tuple[float, float] | None:
        if len(self.observations) < 2:
            return None
        t1, x1, y1, _, _ = self.observations[-2]
        t0, x0, y0, _, _ = self.observations[-1]
        vx, vy = x1 - x0, y1 - y0
        if (vx * vx + vy * vy) ** 0.5 < 1.0:
            return None
        return vx, vy

    def update(self, det: Detection, timestamp: float, min_hits: int) -> None:
        gap = self.time_since_update
        if gap > 1:
            # ORU: rebuild the filter from the last observation instead of trusting the drift.
            t_last, cx, cy, w, h = self.observations[-1]
            self.kf = KalmanBoxFilter((cx, cy, w, h), t_last, **self._kf_params)
            if len(self.observations) >= 2:
                t_prev, px, py, _, _ = self.observations[-2]
                dt = t_last - t_prev
                if dt > 1e-3:
                    self.kf.x[4] = (cx - px) / dt
                    self.kf.x[5] = (cy - py) / dt
            self.kf.predict(timestamp)
        self.kf.update(np.array([det.cx, det.cy, det.w, det.h], dtype=np.float64))
        self.observations.append((timestamp, det.cx, det.cy, det.w, det.h))
        self.last_obs_t = timestamp
        self.hits += 1
        self.time_since_update = 0
        self.last_score = det.score
        if self.hits >= min_hits:
            self.confirmed = True

    def to_track(self, next_timestamp_gap_frames: int = 0) -> Track:
        cx, cy, w, h = self.kf.bbox
        vx, vy = self.kf.velocity
        tracked = self.time_since_update == 0
        if tracked:
            conf = float(min(1.0, max(0.0, self.last_score)))
        else:
            conf = float(self.last_score * (0.6 ** min(self.time_since_update, 12)))
        return Track(track_id=self.id, cx=cx, cy=cy, w=abs(w), h=abs(h),
                     score=self.last_score if tracked else 0.0, confidence=conf,
                     state="tracked" if tracked else "coasted", vx=vx, vy=vy,
                     age=self.age, hits=self.hits, time_since_update=self.time_since_update,
                     confirmed=self.confirmed)


class OCSORTTracker(TrackerBase):
    name = "ocsort"
    kind = "tracker"

    def __init__(self, config: dict | None = None) -> None:
        cfg = dict(config or {})
        self.high_conf = float(cfg.get("high_conf", 0.25))
        self.low_conf = float(cfg.get("low_conf", 0.05))
        self.iou_threshold = float(cfg.get("iou_threshold", 0.2))
        self.center_weight = float(cfg.get("center_weight", 0.5))
        self.gate_px = float(cfg.get("gate_px", 120.0))
        self.rec_gate_px = float(cfg.get("rec_gate_px", 60.0))
        self.inertia = float(cfg.get("inertia", 0.2))
        self.max_age_s = float(cfg.get("max_age_s", 0.8))
        self.min_hits = int(cfg.get("min_hits", 2))
        self.k_history = int(cfg.get("k_history", 5))
        self._kf_params = {
            "accel_std_px": float(cfg.get("accel_std_px", 600.0)),
            "init_vel_std_px": float(cfg.get("init_vel_std_px", 300.0)),
        }
        self.tracks: list[_OCSortTrack] = []
        self._next_id = 1
        self.last_t: float | None = None
        self._det_boxes: np.ndarray = np.zeros((0, 4))

    # ------------------------------------------------------------------ helpers
    def _first_cost(self, track_boxes: np.ndarray, det_boxes: np.ndarray) -> np.ndarray:
        n, m = len(track_boxes), len(det_boxes)
        cost = np.full((n, m), _BIG, dtype=np.float64)
        if n == 0 or m == 0:
            return cost
        iou = iou_matrix(track_boxes, det_boxes)
        dist = center_distance_matrix(track_boxes, det_boxes)
        gated = (iou >= self.iou_threshold) | (dist <= self.gate_px)
        base = (1.0 - self.center_weight) * (1.0 - iou) + \
               self.center_weight * np.minimum(dist / max(self.gate_px, 1e-6), 1.0)
        for i, tr in enumerate(self.tracks):
            d = tr.direction()
            if d is None or tr.time_since_update <= 0:
                continue
            _, lx, ly, _, _ = tr.observations[-1]
            vnorm = (d[0] ** 2 + d[1] ** 2) ** 0.5
            dx = det_boxes[:, 0] - lx
            dy = det_boxes[:, 1] - ly
            dnorm = np.sqrt(dx ** 2 + dy ** 2)
            valid = dnorm > 1.0
            cos = np.zeros(m)
            cos[valid] = (d[0] * dx[valid] + d[1] * dy[valid]) / (vnorm * dnorm[valid])
            angle_cost = 0.5 * (1.0 - np.clip(cos, -1.0, 1.0))
            base[i] += self.inertia * angle_cost
        cost[gated] = base[gated]
        return cost

    def _recovery_cost(self, last_boxes: np.ndarray, det_boxes: np.ndarray) -> np.ndarray:
        n, m = len(last_boxes), len(det_boxes)
        cost = np.full((n, m), _BIG, dtype=np.float64)
        if n == 0 or m == 0:
            return cost
        iou = iou_matrix(last_boxes, det_boxes)
        dist = center_distance_matrix(last_boxes, det_boxes)
        gated = (iou >= 0.05) | (dist <= self.rec_gate_px)
        base = 1.0 - iou
        cost[gated] = base[gated]
        return cost

    # ------------------------------------------------------------------ update
    def update(self, detections: list[Detection], timestamp: float) -> list[Track]:
        self.last_t = timestamp
        for tr in self.tracks:
            tr.predict(timestamp)

        dets = sorted(detections, key=lambda d: -d.score)
        high = [d for d in dets if d.score >= self.high_conf]
        low = [d for d in dets if self.low_conf <= d.score < self.high_conf]

        track_boxes = np.array([tr.kf.bbox for tr in self.tracks], dtype=np.float64).reshape(-1, 4)
        high_boxes = np.array([[d.cx, d.cy, d.w, d.h] for d in high], dtype=np.float64).reshape(-1, 4)
        low_boxes = np.array([[d.cx, d.cy, d.w, d.h] for d in low], dtype=np.float64).reshape(-1, 4)

        # Round 1: high-confidence detections vs Kalman-predicted tracks.
        rows, cols, un_rows, _ = linear_assignment(self._first_cost(track_boxes, high_boxes), _BIG / 2)
        for r, c in zip(rows, cols):
            self.tracks[r].update(high[c], timestamp, self.min_hits)

        # Round 2 (OCR): remaining tracks vs low-confidence detections, gated on last observation.
        rem_tracks = [self.tracks[i] for i in un_rows]
        last_boxes = np.array([tr.last_obs_box() for tr in rem_tracks], dtype=np.float64).reshape(-1, 4)
        rows2, cols2, un_rows2, _ = linear_assignment(self._recovery_cost(last_boxes, low_boxes), _BIG / 2)
        for r, c in zip(rows2, cols2):
            self.tracks[un_rows[r]].update(low[c], timestamp, self.min_hits)
        recovered = {int(un_rows[r]) for r in rows2}
        still_unmatched = [i for i in un_rows if i not in recovered]

        # New tracks from unmatched high-confidence detections.
        matched_high = {int(c) for c in cols}
        for j, det in enumerate(high):
            if j in matched_high:
                continue
            tr = _OCSortTrack(det, timestamp, self._next_id, self._kf_params, self.k_history)
            if self.min_hits <= 1:
                tr.confirmed = True
            self._next_id += 1
            self.tracks.append(tr)

        # Prune stale tracks (time-based, so it is frame-rate independent).
        keep = []
        for i, tr in enumerate(self.tracks):
            stale = (timestamp - tr.last_obs_t) > self.max_age_s and tr.time_since_update > 0
            if not stale:
                keep.append(tr)
        self.tracks = keep
        _ = still_unmatched  # kept for debugging symmetry with the original algorithm

        return [tr.to_track() for tr in self.tracks]

    def reset(self) -> None:
        self.tracks = []
        self._next_id = 1
        self.last_t = None

    def info(self) -> dict:
        return {
            "name": self.name, "kind": self.kind,
            "components": ["OCM direction consistency", "ORU re-update", "OCR recovery"],
            "ball_adaptations": ["centre-distance gating", "time-based max age", "exp-decay coasting confidence"],
            "params": {
                "high_conf": self.high_conf, "low_conf": self.low_conf,
                "iou_threshold": self.iou_threshold, "center_weight": self.center_weight,
                "gate_px": self.gate_px, "rec_gate_px": self.rec_gate_px,
                "inertia": self.inertia, "max_age_s": self.max_age_s,
                "min_hits": self.min_hits, "k_history": self.k_history,
                **self._kf_params,
            },
        }
