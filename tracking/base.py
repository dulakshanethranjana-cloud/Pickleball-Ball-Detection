"""Common tracker interfaces and output types."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from detection.base import Detection


class TrackerUnavailableError(RuntimeError):
    """Raised when a requested tracking method has no usable implementation/weights."""


@dataclass
class Track:
    track_id: int
    cx: float
    cy: float
    w: float
    h: float
    score: float = 0.0          # detection confidence for THIS frame (0 when coasted)
    confidence: float = 0.0     # tracking confidence in [0, 1]
    state: str = "tracked"      # "tracked" = matched a detection this frame, "coasted" = predicted only
    vx: float = 0.0             # px/s (image space)
    vy: float = 0.0
    age: int = 1                # frames since creation
    hits: int = 1               # number of matched detections
    time_since_update: int = 0  # frames since last matched detection
    confirmed: bool = True

    @property
    def size(self) -> float:
        return max(self.w, self.h, 1.0)

    @property
    def speed(self) -> float:
        return float((self.vx ** 2 + self.vy ** 2) ** 0.5)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["speed"] = round(self.speed, 2)
        return d


class TrackerBase:
    """Detection-to-track pipeline interface (OC-SORT, ByteTrack, UKF tracker)."""

    name: str = "base"
    kind: str = "tracker"

    def update(self, detections: list[Detection], timestamp: float) -> list[Track]:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind}


def select_primary(tracks: list[Track]) -> Track | None:
    """Pick the ball track to follow: tracked+confirmed, tracked, confirmed coasted, coasted."""
    if not tracks:
        return None

    def rank(t: Track) -> tuple:
        tracked = t.state == "tracked"
        bucket = 0 if (tracked and t.confirmed) else 1 if tracked else 2 if t.confirmed else 3
        return (bucket, -t.confidence, t.track_id)

    return sorted(tracks, key=rank)[0]
