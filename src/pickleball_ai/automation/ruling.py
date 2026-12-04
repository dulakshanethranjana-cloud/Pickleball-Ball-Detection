"""Single-line IN / OUT / ON LINE ruling engine.

Geometry, not heuristics:

* the painted line is ``line_width_ft`` wide (2 in) and the line *centre* is the
  calibration boundary; the paint spans +/- line_width_ft/2 around it;
* the ground-contact point is the measured quantity, so a contact anywhere on
  the paint is ON LINE;
* calibration, synchronization and contact-estimation errors are combined into
  one distance uncertainty ``u``.  A contact that is not clearly outside the
  uncertainty band is UNCERTAIN, never guessed.

Official rule: ON LINE is IN.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

from ..calibration.court_calibration import CourtCalibration
from .line_detection import TargetLine

IN = "IN"
OUT = "OUT"
ON_LINE = "ON LINE"
UNCERTAIN = "UNCERTAIN"

OFFICIAL = {IN: IN, ON_LINE: IN, OUT: OUT, UNCERTAIN: UNCERTAIN}


@dataclass(frozen=True)
class Ruling:
    label: str
    official: str
    distance_ft: float
    line_width_ft: float
    uncertainty_ft: float
    reason: str

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "official": self.official,
            "distance_ft": round(self.distance_ft, 4),
            "uncertainty_ft": round(self.uncertainty_ft, 4),
            "reason": self.reason,
        }


def classify_distance(
    distance_ft: float,
    line_width_ft: float,
    uncertainty_ft: float,
    ball_radius_ft: float = 0.0,
) -> Ruling:
    """Classify a contact by its signed distance from the line centre.

    ``distance_ft`` is positive inside the court.  The ball radius does not
    widen the paint band: at the moment of contact a sphere touches the ground
    at one point, and that point is what the calibration measures.  The radius
    enters through the contact-point uncertainty instead (the detector may
    report the ball centre), which keeps the ON band physically exact and the
    near-line calls conservative.
    """
    d = float(distance_ft)
    if not math.isfinite(d):
        return Ruling(UNCERTAIN, UNCERTAIN, d, line_width_ft, uncertainty_ft,
                      "contact point is not finite")
    half = max(0.0, float(line_width_ft)) / 2.0
    u = max(0.0, float(uncertainty_ft))
    if abs(d) <= half:
        return Ruling(
            ON_LINE, OFFICIAL[ON_LINE], d, line_width_ft, u,
            f"contact within the painted {line_width_ft * 12:.1f} in line",
        )
    if d > 0:
        if d - half > u:
            return Ruling(IN, IN, d, line_width_ft, u,
                          f"contact {d - half:.3f} ft inside the paint edge")
        return Ruling(
            UNCERTAIN, UNCERTAIN, d, line_width_ft, u,
            f"inside by {d - half:.3f} ft, within the {u:.3f} ft uncertainty band",
        )
    if -d - half > u:
        return Ruling(
            OUT, OUT, d, line_width_ft, u,
            f"contact {-d - half:.3f} ft outside the paint edge",
        )
    return Ruling(
        UNCERTAIN, UNCERTAIN, d, line_width_ft, u,
        f"outside by {-d - half:.3f} ft, within the {u:.3f} ft uncertainty band",
    )


def contact_uncertainty_ft(
    calibration: CourtCalibration,
    contact_px: tuple[float, float],
    pre_speed_px_s: float,
    sync_skew_s: float,
    pixel_sigma_px: float = 2.0,
) -> float:
    """Combine measurement, synchronization and contact bias into one sigma.

    * pixel/calibration term: existing ``CourtCalibration.uncertainty_ft``;
    * sync term: ``speed * skew`` (a 30 ms pairing error moves a 60 ft/s ball
      by 1.8 ft);
    * contact-bias term: half a ball radius, because the ground-contact pixel
      can sit up to that far from the ball centre's ground projection.
    """
    base = calibration.uncertainty_ft(
        contact_px[0], contact_px[1], pixel_sigma_px=pixel_sigma_px
    )
    scale = calibration.pixel_scale_ft(contact_px[0], contact_px[1])
    motion = abs(float(pre_speed_px_s)) * scale * max(0.0, float(sync_skew_s))
    bias = 0.5 * float(calibration.ball_radius_ft)
    metric = float(calibration.metadata.get("scale_uncertainty_ft", 0.0) or 0.0)
    return float(
        math.sqrt(base * base + motion * motion + bias * bias + metric * metric)
    )


@dataclass(frozen=True)
class CameraRuling:
    camera_id: str
    distance_ft: float
    uncertainty_ft: float
    ruling: Ruling
    court_point: tuple[float, float]
    estimate: str = "tracker"

    def as_dict(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "court_point": [round(v, 3) for v in self.court_point],
            "estimate": self.estimate,
            **self.ruling.as_dict(),
        }


@dataclass(frozen=True)
class FusedRuling:
    label: str
    official: str
    reason: str
    per_camera: tuple[CameraRuling, ...] = ()
    disagreement_ft: float = 0.0
    single_camera: bool = False
    stereo: bool = False
    diagnostic_label: str = ""
    # Ground contact the label was computed from; None when the fused label
    # rests on two independent per-camera points with no single best estimate.
    contact_ft: Optional[tuple[float, float]] = None

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "official": self.official,
            "reason": self.reason,
            "single_camera": self.single_camera,
            "stereo": self.stereo,
            "diagnostic_label": self.diagnostic_label,
            "contact_ft": None
            if self.contact_ft is None
            else [round(float(v), 3) for v in self.contact_ft],
            "camera_disagreement_ft": round(self.disagreement_ft, 4),
            "cameras": [item.as_dict() for item in self.per_camera],
        }


def fuse_camera_rulings(
    items: Sequence[CameraRuling],
    max_disagreement_ft: float = 1.5,
) -> FusedRuling:
    """Combine the per-camera rulings conservatively.

    * both cameras agree -> that label;
    * one camera only -> UNCERTAIN officially; the single-view label is kept
      as a diagnostic only, because a normal ruling must rest on two cameras;
    * cameras disagree, or their measured distances differ by more than
      ``max_disagreement_ft`` (a mirrored or inconsistent coordinate frame) ->
      UNCERTAIN.  No silent averaging.
    """
    unique = {item.camera_id: item for item in items}
    ordered = tuple(unique[key] for key in sorted(unique))
    if not ordered:
        return FusedRuling(UNCERTAIN, UNCERTAIN, "no calibrated camera observation")
    if len(ordered) == 1:
        only = ordered[0]
        return FusedRuling(
            UNCERTAIN,
            UNCERTAIN,
            (
                f"single-camera observation ({only.camera_id}) suggests "
                f"{only.ruling.label} ({only.ruling.reason}); two-camera evidence "
                "is required for an official ruling"
            ),
            ordered,
            single_camera=True,
            diagnostic_label=only.ruling.label,
            contact_ft=only.court_point,
        )
    labels = {item.ruling.label for item in ordered}
    distances = [item.distance_ft for item in ordered]
    disagreement = float(max(distances) - min(distances))
    if len(labels) == 1 and disagreement <= max_disagreement_ft:
        label = labels.pop()
        return FusedRuling(
            label,
            OFFICIAL[label],
            f"both cameras agree ({label}); distance spread {disagreement:.2f} ft",
            ordered,
            disagreement_ft=disagreement,
        )
    if disagreement > max_disagreement_ft:
        reason = (
            "cameras disagree by "
            f"{disagreement:.2f} ft (limit {max_disagreement_ft:.2f} ft): "
            "possible mirrored or inconsistent coordinate frames; fusion rejected"
        )
    else:
        reason = f"cameras disagree on the label {sorted(labels)}; fusion rejected"
    return FusedRuling(UNCERTAIN, UNCERTAIN, reason, ordered, disagreement_ft=disagreement)


def stereo_consistency_ft(
    point: tuple[float, float], items: Sequence[CameraRuling]
) -> float:
    """Largest gap between the 3-D contact and any single-view contact."""
    if not items:
        return float("inf")
    return float(
        max(
            math.hypot(item.court_point[0] - point[0], item.court_point[1] - point[1])
            for item in items
        )
    )


def stereo_fused_ruling(
    point: tuple[float, float],
    target: TargetLine,
    ball_radius_ft: float,
    line_width_ft: float,
    items: Sequence[CameraRuling],
    uncertainty_ft: float,
    max_consistency_ft: float = 2.0,
    max_disagreement_ft: float = 1.5,
) -> Optional[FusedRuling]:
    """Rule from a triangulated 3-D contact that both cameras support.

    The 3-D ballistic contact removes the image-space apex bias of a
    monocular estimate, but it is only accepted when two cameras contributed
    and its position is consistent with both single-view contacts.  When the
    two single-view distances disagree by more than ``max_disagreement_ft``
    the coordinate frames are inconsistent and the stereo point is rejected
    (``None``) rather than trusted.
    """
    unique = {item.camera_id: item for item in items}
    ordered = tuple(unique[key] for key in sorted(unique))
    if len(ordered) < 2:
        return None
    if stereo_consistency_ft(point, ordered) > float(max_consistency_ft):
        return None
    distances = [item.distance_ft for item in ordered]
    disagreement = float(max(distances) - min(distances))
    if disagreement > float(max_disagreement_ft):
        return None
    distance = target.distance_ft(point)
    ruling = classify_distance(distance, line_width_ft, uncertainty_ft, ball_radius_ft)
    return FusedRuling(
        ruling.label,
        ruling.official,
        (
            f"binocular 3-D ground contact at z=ball radius; "
            f"{ruling.reason}; two-camera spread {disagreement:.2f} ft"
        ),
        ordered,
        disagreement_ft=disagreement,
        stereo=True,
        contact_ft=point,
    )

