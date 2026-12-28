"""Clean-room ByteTrack adapted for small, fast pickleball targets.

Reference (algorithm only, no code copied):
  Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection
  Box", ECCV 2022 (https://arxiv.org/abs/2110.06864).

Two-stage association:
  1. High-confidence detections  <-> tracked + lost tracks
  2. Low-confidence detections   <-> still-unmatched tracked tracks

Ball adaptations (documented deviations from the original MOT thresholds):
  * combined IoU + centre-distance cost with an explicit pixel gate, because a
    ball moving several box widths per frame has zero IoU with its own box;
  * time-based track buffer (seconds) instead of frame count;
  * lost tracks stay in the pool and are reported as "coasted" predictions.
"""
from __future__ import annotations

import numpy as np

from detection.base import Detection
from tracking.base import Track, TrackerBase
from tracking.kalman import KalmanBoxFilter, center_distance_matrix, iou_matrix, linear_assignment

_BIG = 1.0e6


class _ByteTrackTrack:
    def __init__(self, det: Detection, timestamp: float, track_id: int, kf_params: dict) -> None:
        self.id = track_id
        self._kf_params = dict(kf_params)
        self.kf = KalmanBoxFilter((det.cx, det.cy, det.w, det.h), timestamp, **self._kf_params)
        self.last_obs = (det.cx, det.cy, det.w, det.h)
        self.start_t = timestamp
        self.last_obs_t = timestamp
        self.last_score = det.score
        self.tracklet_len = 1
        self.age = 1
        self.activated = False      # True once matched/confirmed (ByteTrack "activated" state)
        self.time_since_update = 0
        self.state = "tracked"      # tracked | lost

    def predict(self, timestamp: float) -> None:
        self.kf.predict(timestamp)
        self.time_since_update += 1
        self.age += 1

    def update(self, det: Detection, timestamp: float, oru: bool = False) -> None:
        if oru and timestamp > self.last_obs_t:
            # Rebuild from the last real observation, then advance and correct with the new one.
            self.kf = KalmanBoxFilter(self.last_obs, self.last_obs_t, **self._kf_params)
            self.kf.predict(timestamp)
        self.kf.update(np.array([det.cx, det.cy, det.w, det.h], dtype=np.float64))
        self.last_obs = (det.cx, det.cy, det.w, det.h)
        self.last_obs_t = timestamp
        self.last_score = det.score
        self.tracklet_len += 1
        self.time_since_update = 0
        self.state = "tracked"

    def to_track(self) -> Track:
        cx, cy, w, h = self.kf.bbox
        vx, vy = self.kf.velocity
        tracked = self.state == "tracked" and self.time_since_update == 0
        if tracked:
            conf = float(min(1.0, max(0.0, self.last_score)))
        else:
            conf = float(self.last_score * (0.6 ** min(self.time_since_update, 12)))
        return Track(track_id=self.id, cx=cx, cy=cy, w=abs(w), h=abs(h),
                     score=self.last_score if tracked else 0.0, confidence=conf,
                     state="tracked" if tracked else "coasted", vx=vx, vy=vy,
                     age=self.age, hits=self.tracklet_len,
                     time_since_update=self.time_since_update, confirmed=self.activated)


class ByteTrackTracker(TrackerBase):
    name = "bytetrack"
    kind = "tracker"

    def __init__(self, config: dict | None = None) -> None:
        cfg = dict(config or {})
        self.track_thresh = float(cfg.get("track_thresh", 0.25))
        self.low_thresh = float(cfg.get("low_thresh", 0.05))
        self.new_track_thresh = float(cfg.get("new_track_thresh", self.track_thresh))
        self.match_thresh = float(cfg.get("match_thresh", 0.8))
        self.second_match_thresh = float(cfg.get("second_match_thresh", 0.7))
        self.center_weight = float(cfg.get("center_weight", 0.6))
        self.gate_px = float(cfg.get("gate_px", 120.0))
        self.second_gate_px = float(cfg.get("second_gate_px", 40.0))
        self.track_buffer_s = float(cfg.get("track_buffer_s", 0.8))
        self.min_box_area = float(cfg.get("min_box_area", 4.0))
        self.activated_after = int(cfg.get("activated_after", 2))
        self._kf_params = {
            "accel_std_px": float(cfg.get("accel_std_px", 600.0)),
            "init_vel_std_px": float(cfg.get("init_vel_std_px", 300.0)),
        }
        self.tracks: list[_ByteTrackTrack] = []
        self._next_id = 1
        self.last_t: float | None = None

    def _cost(self, track_boxes: np.ndarray, det_boxes: np.ndarray, gate_px: float) -> np.ndarray:
        n, m = len(track_boxes), len(det_boxes)
        cost = np.full((n, m), _BIG, dtype=np.float64)
        if n == 0 or m == 0:
            return cost
        iou = iou_matrix(track_boxes, det_boxes)
        dist = center_distance_matrix(track_boxes, det_boxes)
        c = (1.0 - self.center_weight) * (1.0 - iou) + \
            self.center_weight * np.minimum(dist / max(gate_px, 1e-6), 1.0)
        gated = dist <= gate_px
        cost[gated] = c[gated]
        return cost

    def update(self, detections: list[Detection], timestamp: float) -> list[Track]:
        self.last_t = timestamp
        for tr in self.tracks:
            tr.predict(timestamp)

        dets = [d for d in detections if (d.w * d.h) >= self.min_box_area and d.score >= self.low_thresh]
        dets.sort(key=lambda d: -d.score)
        high = [d for d in dets if d.score >= self.track_thresh]
        low = [d for d in dets if d.score < self.track_thresh]
        high_boxes = np.array([[d.cx, d.cy, d.w, d.h] for d in high], dtype=np.float64).reshape(-1, 4)
        low_boxes = np.array([[d.cx, d.cy, d.w, d.h] for d in low], dtype=np.float64).reshape(-1, 4)

        track_boxes = np.array([tr.kf.bbox for tr in self.tracks], dtype=np.float64).reshape(-1, 4)

        # Stage 1: high-confidence detections.
        rows, cols, un_rows, _ = linear_assignment(self._cost(track_boxes, high_boxes, self.gate_px), self.match_thresh)
        for r, c in zip(rows, cols):
            tr = self.tracks[r]
            tr.update(high[c], timestamp, oru=tr.time_since_update > 1)
            tr.activated = True
        matched_high = {int(c) for c in cols}

        # Tracks still "tracked" that missed stage 1 get a second chance with low-confidence
        # detections; lost tracks are only re-matched through stage 1 until the buffer expires.
        unmatched_active_idx = [int(i) for i in un_rows if self.tracks[i].state == "tracked"]

        # Stage 2: low-confidence detections against still-active unmatched tracks.
        active = [self.tracks[i] for i in unmatched_active_idx]
        active_boxes = np.array([tr.kf.bbox for tr in active], dtype=np.float64).reshape(-1, 4)
        rows2, cols2, un_rows2, _ = linear_assignment(
            self._cost(active_boxes, low_boxes, self.second_gate_px), self.second_match_thresh)
        for r, c in zip(rows2, cols2):
            tr = active[r]
            tr.update(low[c], timestamp, oru=False)
            tr.activated = True
        for r in un_rows2:
            tr = active[r]
            if tr.activated:
                tr.state = "lost"

        # New tracks from unmatched high-confidence detections.
        for j, det in enumerate(high):
            if j in matched_high or det.score < self.new_track_thresh:
                continue
            tr = _ByteTrackTrack(det, timestamp, self._next_id, self._kf_params)
            if self.activated_after <= 1:
                tr.activated = True
            self._next_id += 1
            self.tracks.append(tr)

        # Prune tracks that stayed lost longer than the buffer.
        self.tracks = [tr for tr in self.tracks
                       if (timestamp - tr.last_obs_t) <= self.track_buffer_s or tr.state == "tracked"]
        for tr in self.tracks:
            if tr.tracklet_len >= self.activated_after:
                tr.activated = True

        return [tr.to_track() for tr in self.tracks]

    def reset(self) -> None:
        self.tracks = []
        self._next_id = 1
        self.last_t = None

    def info(self) -> dict:
        return {
            "name": self.name, "kind": self.kind,
            "components": ["high-confidence association", "low-confidence second association",
                           "lost-track buffer"],
            "ball_adaptations": ["centre-distance gated cost", "time-based track buffer"],
            "params": {
                "track_thresh": self.track_thresh, "low_thresh": self.low_thresh,
                "new_track_thresh": self.new_track_thresh, "match_thresh": self.match_thresh,
                "second_match_thresh": self.second_match_thresh,
                "center_weight": self.center_weight, "gate_px": self.gate_px,
                "second_gate_px": self.second_gate_px, "track_buffer_s": self.track_buffer_s,
                "min_box_area": self.min_box_area, "activated_after": self.activated_after,
                **self._kf_params,
            },
        }
