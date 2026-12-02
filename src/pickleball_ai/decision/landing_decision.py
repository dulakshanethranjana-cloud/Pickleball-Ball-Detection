"""Fuse calibrated camera observations and issue the line-call decision.

The fusion is done in court coordinates, never by averaging image pixels.
``ON LINE`` is kept separate from the official ruling: a ball touching the
line is officially IN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from ..datatypes import BounceCandidate, BounceDecision, ContactEstimate, distance_ft
from ..geometry.court_geometry import CourtSpec


@dataclass
class DecisionParams:
    min_detection_conf: float = 0.25
    min_support: int = 5
    support_full: int = 7
    fit_residual_scale_px: float = 4.0
    min_evidence_score: float = 0.35
    max_uncertainty_ft: float = 1.5
    max_inconsistency_ft: float = 4.0
    agreement_scale_ft: float = 1.5
    max_sync_gap_s: float = 0.30
    max_pair_distance_ft: float = 6.0
    pair_wait_s: float = 0.75
    # A single viewpoint has no independent check for contact bias, so a
    # contact this close to a boundary is reported UNCERTAIN, not guessed.
    monocular_margin_ft: float = 1.0


@dataclass
class DecisionContext:
    event_id: int
    timestamp: float
    timestamp_text: str
    session_notes: list[str] = field(default_factory=list)


class LandingDecisionEngine:
    def __init__(self, court: CourtSpec, params: Optional[DecisionParams] = None) -> None:
        self.court = court
        self.params = params or DecisionParams()

    def decide(
        self,
        context: DecisionContext,
        candidates: Iterable[BounceCandidate],
        stereo: Optional[ContactEstimate] = None,
    ) -> BounceDecision:
        observations = list(candidates)
        calibrated = [c for c in observations if c.court_point is not None]
        p = self.params

        if not calibrated:
            return self._uncertain(
                context,
                observations,
                "no calibrated camera observation for this bounce",
                0.0,
                float("inf"),
            )

        weights = np.array(
            [1.0 / (max(c.uncertainty_ft, 0.05) ** 2) for c in calibrated], dtype=np.float64
        )
        points = np.array([c.court_point for c in calibrated], dtype=np.float64)
        fused = (points * weights[:, None]).sum(axis=0) / weights.sum()
        fused_point = (float(fused[0]), float(fused[1]))

        per_camera_unc = float(np.sqrt(1.0 / float(weights.sum())))
        cams = sorted({c.camera_id for c in calibrated})
        disagreement = 0.0
        if len(cams) >= 2:
            for i in range(len(points)):
                for j in range(i + 1, len(points)):
                    disagreement = max(disagreement, distance_ft(points[i], points[j]))
        refinement = "monocular-fusion"
        uncertainty = float(
            np.hypot(per_camera_unc, disagreement / 2.0) if disagreement else per_camera_unc
        )
        if stereo is not None and stereo.court_point is not None:
            # The triangulated 3-D fit supersedes the per-camera apex estimates;
            # its residual already accounts for how well the two views agree.
            fused_point = (float(stereo.court_point[0]), float(stereo.court_point[1]))
            uncertainty = float(stereo.uncertainty_ft)
            refinement = "binocular-stereo"

        classification = self.court.classify(fused_point, uncertainty)
        score = self._evidence_score(
            calibrated, 0.0 if refinement == "binocular-stereo" else disagreement, len(cams)
        )
        notes = [note for c in calibrated for note in c.notes]

        status = "CONFIRMED"
        reasons: list[str] = []
        if score < p.min_evidence_score:
            status = "UNCERTAIN"
            reasons.append(f"evidence score {score:.2f} below {p.min_evidence_score:.2f}")
        if uncertainty > p.max_uncertainty_ft:
            status = "UNCERTAIN"
            reasons.append(
                f"measurement uncertainty {uncertainty:.2f} ft exceeds {p.max_uncertainty_ft:.2f} ft"
            )
        if disagreement > p.max_inconsistency_ft:
            status = "UNCERTAIN"
            reasons.append(
                f"cameras disagree by {disagreement:.2f} ft (limit {p.max_inconsistency_ft:.2f} ft)"
            )
        if classification.official_uncertain:
            status = "UNCERTAIN"
            reasons.append(
                f"contact is within uncertainty of the OUT boundary "
                f"({classification.signed_distance_ft:+.3f} ft)"
            )
        if len(cams) < 2 and abs(classification.signed_distance_ft) < p.monocular_margin_ft:
            status = "UNCERTAIN"
            reasons.append(
                "single viewpoint contact is within "
                f"{p.monocular_margin_ft:.2f} ft of a boundary; use two cameras"
            )
        if status == "CONFIRMED" and classification.borderline:
            status = "LOW_EVIDENCE"
            reasons.append("technical label is close to the IN / ON LINE threshold")
        if status == "CONFIRMED" and min(c.detection_conf for c in calibrated) < p.min_detection_conf:
            status = "LOW_EVIDENCE"
            reasons.append("low detection confidence")

        technical = classification.technical if status != "UNCERTAIN" else "UNCERTAIN"
        official = classification.official if status != "UNCERTAIN" else "UNDETERMINED"

        explanation = (
            f"{len(cams)} calibrated camera(s); fused contact "
            f"({fused_point[0]:.2f}, {fused_point[1]:.2f}) ft; "
            f"signed distance to outer boundary {classification.signed_distance_ft:+.3f} ft "
            f"(+ inside, - outside), nearest line {classification.nearest_line}; "
            f"uncertainty +/-{uncertainty:.3f} ft"
        )
        if refinement == "binocular-stereo" and stereo is not None:
            explanation += "; binocular 3-D ballistic contact"
            for note in stereo.notes:
                explanation += f"; {note}"
        if len(cams) >= 2:
            explanation += f"; inter-camera disagreement {disagreement:.3f} ft"
        if reasons:
            explanation += "; " + "; ".join(reasons)

        return BounceDecision(
            event_id=context.event_id,
            timestamp=context.timestamp,
            timestamp_text=context.timestamp_text,
            technical=technical,
            official=official,
            evidence_status=status,
            evidence_score=score,
            contact_court_ft=fused_point,
            signed_distance_ft=classification.signed_distance_ft,
            nearest_line=classification.nearest_line,
            borderline=classification.borderline,
            uncertainty_ft=uncertainty,
            cameras=cams,
            observations=observations,
            explanation=explanation,
            refinement=refinement,
        )

    # -- scoring -----------------------------------------------------------
    def _evidence_score(
        self, calibrated: list[BounceCandidate], disagreement: float, camera_count: int
    ) -> float:
        """Deterministic quality score in [0, 1]; not a probability."""
        p = self.params
        conf = float(np.mean([c.detection_conf for c in calibrated]))
        support = min(1.0, min(c.support for c in calibrated) / max(1.0, p.support_full))
        residual = float(np.mean([c.fit_residual_px for c in calibrated]))
        fit = float(np.exp(-residual / max(1e-3, p.fit_residual_scale_px)))
        calib = 1.0 if all(c.calibration_source == "pose" for c in calibrated) else 0.72
        cam_term = 1.0 if camera_count >= 2 else 0.62
        agreement = (
            1.0
            if camera_count < 2
            else 1.0 / (1.0 + (disagreement / max(1e-3, p.agreement_scale_ft)) ** 2)
        )
        terms = (
            0.28 * max(0.0, conf)
            + 0.20 * support
            + 0.20 * fit
            + 0.14 * calib
            + 0.10 * cam_term
            + 0.08 * agreement
        )
        return float(max(0.0, min(1.0, terms)))

    def _uncertain(
        self,
        context: DecisionContext,
        observations: list[BounceCandidate],
        reason: str,
        score: float,
        uncertainty: float,
    ) -> BounceDecision:
        return BounceDecision(
            event_id=context.event_id,
            timestamp=context.timestamp,
            timestamp_text=context.timestamp_text,
            technical="UNCERTAIN",
            official="UNDETERMINED",
            evidence_status="UNCERTAIN",
            evidence_score=score,
            contact_court_ft=None,
            signed_distance_ft=None,
            nearest_line=None,
            borderline=False,
            uncertainty_ft=uncertainty,
            cameras=sorted({c.camera_id for c in observations}),
            observations=observations,
            explanation=reason,
            refinement="none",
        )
