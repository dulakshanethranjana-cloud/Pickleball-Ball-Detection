"""Shared plain-data types for the pickleball AI pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Detection / tracking
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BallDetection:
    """One bounding box produced by the ball detector for one frame."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls_name: str = "pickleball"
    # True when the score is below the detector's primary threshold and the box
    # may only be used to keep an already-confirmed track alive.
    recovery_only: bool = False

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def radius_px(self) -> float:
        return 0.5 * max(self.width, self.height)

    @property
    def bottom_center(self) -> tuple[float, float]:
        return self.cx, self.y2


@dataclass(frozen=True)
class TrackSample:
    """A single (possibly coasted) observation of a tracked ball."""

    track_id: int
    frame_index: int
    timestamp: float
    cx: float
    cy: float
    radius_px: float
    conf: float
    detected: bool = True

    @property
    def bottom_center(self) -> tuple[float, float]:
        return self.cx, self.cy + self.radius_px


# ---------------------------------------------------------------------------
# Bounce observations / decisions
# ---------------------------------------------------------------------------
@dataclass
class BounceCandidate:
    """One camera's estimate of a ball-ground contact event."""

    camera_id: str
    timestamp: float
    frame_index: int
    track_id: int
    center_px: tuple[float, float]
    contact_px: tuple[float, float]
    radius_px: float
    detection_conf: float
    support: int
    fit_residual_px: float
    pre_speed_px_s: float
    post_speed_px_s: float
    court_point: Optional[tuple[float, float]] = None
    uncertainty_ft: float = 0.0
    calibration_source: str = "none"
    notes: tuple[str, ...] = ()
    # first_contact / subsequent_contact / rolling / stopped / unknown
    phase: str = "unknown"
    # Track samples that produced this bounce; used for binocular refinement.
    samples: tuple[TrackSample, ...] = field(default=(), repr=False, compare=False)

    @property
    def is_landing(self) -> bool:
        return self.phase in ("first_contact", "unknown")

    def to_dict(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "timestamp": round(float(self.timestamp), 4),
            "frame_index": int(self.frame_index),
            "track_id": int(self.track_id),
            "center_px": [round(v, 2) for v in self.center_px],
            "contact_px": [round(v, 2) for v in self.contact_px],
            "radius_px": round(float(self.radius_px), 2),
            "detection_conf": round(float(self.detection_conf), 3),
            "support": int(self.support),
            "fit_residual_px": round(float(self.fit_residual_px), 3),
            "pre_speed_px_s": round(float(self.pre_speed_px_s), 2),
            "post_speed_px_s": round(float(self.post_speed_px_s), 2),
            "phase": self.phase,
            "is_landing": bool(self.is_landing),
            "court_point_ft": None
            if self.court_point is None
            else [round(float(self.court_point[0]), 3), round(float(self.court_point[1]), 3)],
            "uncertainty_ft": round(float(self.uncertainty_ft), 3),
            "calibration_source": self.calibration_source,
            "notes": list(self.notes),
            "trajectory_px": [
                [
                    round(float(sample.timestamp), 4),
                    round(float(sample.cx), 2),
                    round(float(sample.cy), 2),
                    round(float(sample.radius_px), 2),
                    round(float(sample.conf), 3),
                    bool(sample.detected),
                ]
                for sample in self.samples
            ],
        }


@dataclass
class BounceDecision:
    """Final fused decision for one bounce event."""

    event_id: int
    timestamp: float
    timestamp_text: str
    technical: str  # "IN", "OUT", "ON LINE" or "UNCERTAIN"
    official: str  # "IN", "OUT" or "UNDETERMINED"
    evidence_status: str  # "CONFIRMED", "LOW_EVIDENCE", "UNCERTAIN"
    evidence_score: float
    contact_court_ft: Optional[tuple[float, float]]
    signed_distance_ft: Optional[float]
    nearest_line: Optional[str]
    borderline: bool
    uncertainty_ft: float
    cameras: list[str] = field(default_factory=list)
    observations: list[BounceCandidate] = field(default_factory=list)
    explanation: str = ""
    refinement: str = "monocular-fusion"
    evidence_dir: Optional[str] = None
    replay_paths: dict[str, str] = field(default_factory=dict)
    still_paths: dict[str, str] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"Bounce {self.event_id:03d}"

    @property
    def display_technical(self) -> str:
        """User-facing label; the rulebook has ON, not the internal "ON LINE"."""
        return "ON" if self.technical == "ON LINE" else self.technical

    def to_dict(self) -> dict:
        return {
            "event_id": int(self.event_id),
            "label": self.label,
            "timestamp_s": round(float(self.timestamp), 4),
            "timestamp": self.timestamp_text,
            "technical_classification": self.display_technical,
            "official_ruling": self.official,
            "evidence_status": self.evidence_status,
            "evidence_score": round(float(self.evidence_score), 4),
            "contact_court_ft": None
            if self.contact_court_ft is None
            else [round(float(self.contact_court_ft[0]), 3), round(float(self.contact_court_ft[1]), 3)],
            "signed_distance_to_boundary_ft": None
            if self.signed_distance_ft is None
            else round(float(self.signed_distance_ft), 3),
            "nearest_boundary_line": self.nearest_line,
            "borderline": bool(self.borderline),
            "uncertainty_ft": round(float(self.uncertainty_ft), 3),
            "cameras": list(self.cameras),
            "observations": [obs.to_dict() for obs in self.observations],
            "explanation": self.explanation,
            "refinement": self.refinement,
            "evidence_dir": self.evidence_dir,
            "replays": dict(self.replay_paths),
            "stills": dict(self.still_paths),
        }


@dataclass(frozen=True)
class CourtClassification:
    technical: str
    official: str
    signed_distance_ft: float
    nearest_line: str
    borderline: bool
    official_uncertain: bool
    margin_ft: float


@dataclass(frozen=True)
class ContactEstimate:
    """Ground-contact estimate for one camera."""

    court_point: Optional[tuple[float, float]]
    uncertainty_ft: float
    calibration_source: str
    notes: tuple[str, ...] = ()


def distance_ft(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))
