"""Multi-object ball tracker with a constant-velocity Kalman filter."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..datatypes import BallDetection, TrackSample

try:  # scipy is optional at run time but installed in this project
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None


class KalmanCV:
    """Constant-velocity Kalman filter on (x, y, vx, vy)."""

    def __init__(self, cx: float, cy: float, meas_var: float = 4.0, accel_var: float = 400.0) -> None:
        self.x = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([meas_var, meas_var, 500.0, 500.0]).astype(np.float64)
        self.meas_var = float(meas_var)
        self.accel_var = float(accel_var)
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        self.R = np.eye(2, dtype=np.float64) * self.meas_var
        self.I = np.eye(4, dtype=np.float64)

    def predict(self, dt: float) -> None:
        dt = max(1e-3, float(dt))
        f = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q = np.array(
            [
                [dt**4 / 4.0, 0.0, dt**3 / 2.0, 0.0],
                [0.0, dt**4 / 4.0, 0.0, dt**3 / 2.0],
                [dt**3 / 2.0, 0.0, dt**2, 0.0],
                [0.0, dt**3 / 2.0, 0.0, dt**2],
            ],
            dtype=np.float64,
        ) * self.accel_var
        self.x = f @ self.x
        self.P = f @ self.P @ f.T + q

    def update(self, z: np.ndarray) -> None:
        y = np.asarray(z, dtype=np.float64) - self.H @ self.x
        s = self.H @ self.P @ self.H.T + self.R
        k = self.P @ self.H.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        self.P = (self.I - k @ self.H) @ self.P

    @property
    def position(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[2]), float(self.x[3])


@dataclass
class Track:
    track_id: int
    kalman: KalmanCV
    radius_px: float
    conf: float
    first_ts: float
    last_ts: float
    hits: int = 1
    misses: int = 0
    age: int = 1
    emitted: bool = False
    history: deque = field(default_factory=lambda: deque(maxlen=120))

    @property
    def position(self) -> tuple[float, float]:
        return self.kalman.position

    @property
    def velocity(self) -> tuple[float, float]:
        return self.kalman.velocity


@dataclass
class TrackUpdate:
    track: Track
    samples: list[TrackSample]
    confirmed: bool


class BallTracker:
    """Associates per-frame detections into persistent tracks.

    The tracker survives short occlusions (``max_coast`` update calls) and
    emits each confirmed sample exactly once, which keeps long-lived bounce
    logic free of duplicates.
    """

    def __init__(
        self,
        min_hits: int = 2,
        max_coast: int = 8,
        gate_px: float = 80.0,
        gate_radius_factor: float = 5.0,
        max_speed_px_s: float = 5000.0,
        meas_var: float = 4.0,
        accel_var: float = 500.0,
        recovery_gate_px: float = 90.0,
    ) -> None:
        self.min_hits = int(min_hits)
        self.max_coast = int(max_coast)
        self.gate_px = float(gate_px)
        self.gate_radius_factor = float(gate_radius_factor)
        self.max_speed_px_s = float(max_speed_px_s)
        self.meas_var = float(meas_var)
        self.accel_var = float(accel_var)
        self.recovery_gate_px = float(recovery_gate_px)
        self.tracks: dict[int, Track] = {}
        self._next_id = 1
        self.last_ts: Optional[float] = None
        self.recovery_matches = 0
        self.recovery_unmatched = 0

    # -- helpers -----------------------------------------------------------
    def _gate(self, track: Track, detection: BallDetection, dt: float) -> float:
        radius = max(track.radius_px, detection.radius_px, 2.0)
        motion_gate = self.max_speed_px_s * max(dt, 1e-2)
        return max(self.gate_px, self.gate_radius_factor * radius, motion_gate)

    def _make_sample(self, track: Track, detection: BallDetection, frame_index: int, ts: float) -> TrackSample:
        return TrackSample(
            track_id=track.track_id,
            frame_index=int(frame_index),
            timestamp=float(ts),
            cx=float(detection.cx),
            cy=float(detection.cy),
            radius_px=float(detection.radius_px),
            conf=float(detection.conf),
            detected=True,
        )

    # -- main update -------------------------------------------------------
    def update(
        self,
        timestamp: float,
        detections: list[BallDetection],
        frame_index: int = 0,
    ) -> list[TrackUpdate]:
        timestamp = float(timestamp)
        dt = 0.0 if self.last_ts is None else max(1e-3, timestamp - self.last_ts)
        self.last_ts = timestamp
        for track in self.tracks.values():
            track.kalman.predict(dt if dt > 0 else 1.0 / 30.0)
            track.age += 1

        track_ids = list(self.tracks)
        assignments: list[tuple[int, int]] = []
        if track_ids and detections:
            cost = np.full((len(track_ids), len(detections)), 1e9, dtype=np.float64)
            for i, tid in enumerate(track_ids):
                track = self.tracks[tid]
                px, py = track.position
                for j, det in enumerate(detections):
                    dist = float(np.hypot(det.cx - px, det.cy - py))
                    gate = self._gate(track, det, dt)
                    conf_penalty = 0.0
                    if det.recovery_only:
                        # Weak boxes may only extend a confirmed track, and only
                        # inside a tighter gate; they are penalised so a strong
                        # detection always wins an otherwise equal assignment.
                        if track.hits < self.min_hits:
                            continue
                        gate = min(
                            gate, max(self.recovery_gate_px, 3.0 * max(track.radius_px, 2.0))
                        )
                        conf_penalty = 8.0 * (1.0 - float(det.conf))
                    if dist > gate:
                        continue
                    size_penalty = abs(det.radius_px - track.radius_px) / max(
                        det.radius_px, track.radius_px, 1.0
                    )
                    cost[i, j] = dist + 0.5 * gate * size_penalty + conf_penalty
            if linear_sum_assignment is not None:
                rows, cols = linear_sum_assignment(cost)
                assignments = [
                    (int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] < 1e8
                ]
            else:  # greedy fallback
                flat = np.argsort(cost, axis=None)
                used_r, used_c = set(), set()
                for idx in flat:
                    r, c = divmod(int(idx), len(detections))
                    if cost[r, c] >= 1e8:
                        break
                    if r in used_r or c in used_c:
                        continue
                    used_r.add(r)
                    used_c.add(c)
                    assignments.append((r, c))

        matched_tracks = set()
        matched_dets = set()
        updates: list[TrackUpdate] = []
        for r, c in assignments:
            track = self.tracks[track_ids[r]]
            det = detections[c]
            matched_tracks.add(track.track_id)
            matched_dets.add(c)
            if det.recovery_only:
                self.recovery_matches += 1
            track.kalman.update(np.array([det.cx, det.cy], dtype=np.float64))
            track.radius_px = 0.7 * track.radius_px + 0.3 * det.radius_px
            track.conf = det.conf
            track.hits += 1
            track.misses = 0
            track.last_ts = timestamp
            sample = self._make_sample(track, det, frame_index, timestamp)
            track.history.append(sample)
            if track.hits >= self.min_hits:
                if not track.emitted:
                    # Emit the whole history the moment the track is confirmed.
                    updates.append(TrackUpdate(track, list(track.history), True))
                    track.emitted = True
                else:
                    updates.append(TrackUpdate(track, [sample], True))

        # Unmatched tracks coast briefly.
        for tid, track in list(self.tracks.items()):
            if tid in matched_tracks:
                continue
            track.misses += 1
            if track.misses > self.max_coast:
                del self.tracks[tid]

        # Unmatched detections start new tracks only when they cleared the
        # primary confidence threshold.  Weak recovery boxes never spawn a
        # track, which is what keeps low-confidence clutter out of the pipeline.
        for j, det in enumerate(detections):
            if j in matched_dets:
                continue
            if det.recovery_only:
                self.recovery_unmatched += 1
                continue
            track = Track(
                track_id=self._next_id,
                kalman=KalmanCV(det.cx, det.cy, self.meas_var, self.accel_var),
                radius_px=float(det.radius_px),
                conf=float(det.conf),
                first_ts=timestamp,
                last_ts=timestamp,
                history=deque(
                    [
                        TrackSample(
                            track_id=self._next_id,
                            frame_index=int(frame_index),
                            timestamp=timestamp,
                            cx=float(det.cx),
                            cy=float(det.cy),
                            radius_px=float(det.radius_px),
                            conf=float(det.conf),
                            detected=True,
                        )
                    ],
                    maxlen=120,
                ),
            )
            self.tracks[track.track_id] = track
            self._next_id += 1

        return updates

    def active_tracks(self) -> list[Track]:
        return list(self.tracks.values())

    def confirmed_tracks(self) -> list[Track]:
        return [t for t in self.tracks.values() if t.hits >= self.min_hits]

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self.last_ts = None
