"""Per-camera 2D trajectory history (measured vs estimated samples kept separate)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict

from tracking.base import Track


@dataclass
class Sample2D:
    t: float
    cx: float
    cy: float
    w: float = 0.0
    h: float = 0.0
    score: float = 0.0
    state: str = "measured"     # "measured" (tracked detection) | "estimated" (coasted / filtered)
    confidence: float = 0.0
    track_id: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class Trajectory2D:
    def __init__(self, camera_id: str, max_points: int = 180, max_age_s: float = 4.0) -> None:
        self.camera_id = camera_id
        self.max_points = int(max_points)
        self.max_age_s = float(max_age_s)
        self.samples: deque[Sample2D] = deque(maxlen=self.max_points)

    def clear(self) -> None:
        self.samples.clear()

    def add(self, sample: Sample2D) -> None:
        self.samples.append(sample)
        while self.samples and (sample.t - self.samples[0].t) > self.max_age_s:
            self.samples.popleft()

    def add_track(self, track: Track, t: float) -> Sample2D:
        s = Sample2D(t=float(t), cx=float(track.cx), cy=float(track.cy), w=float(track.w), h=float(track.h),
                     score=float(track.score), state="measured" if track.state == "tracked" else "estimated",
                     confidence=float(track.confidence), track_id=int(track.track_id))
        self.add(s)
        return s

    def add_estimated(self, cx: float, cy: float, t: float, confidence: float, w: float = 0.0, h: float = 0.0) -> Sample2D:
        s = Sample2D(t=float(t), cx=float(cx), cy=float(cy), w=w, h=h, score=0.0,
                     state="estimated", confidence=float(confidence))
        self.add(s)
        return s

    def measured_points(self) -> list[tuple[float, float]]:
        return [(s.cx, s.cy) for s in self.samples if s.state == "measured"]

    def estimated_points(self) -> list[tuple[float, float]]:
        return [(s.cx, s.cy) for s in self.samples if s.state != "measured"]

    def all_points(self, state: str | None = None) -> list[tuple[float, float]]:
        return [(s.cx, s.cy) for s in self.samples if state is None or s.state == state]

    def velocity(self) -> tuple[float, float]:
        """px/s from the last two measured samples (falls back to consecutive samples)."""
        pts = [s for s in self.samples if s.state == "measured"]
        if len(pts) < 2:
            pts = list(self.samples)
        if len(pts) < 2:
            return 0.0, 0.0
        a, b = pts[-2], pts[-1]
        dt = b.t - a.t
        if dt <= 1e-6:
            return 0.0, 0.0
        return (b.cx - a.cx) / dt, (b.cy - a.cy) / dt

    def latest(self, state: str | None = None) -> Sample2D | None:
        for s in reversed(self.samples):
            if state is None or s.state == state:
                return s
        return None
