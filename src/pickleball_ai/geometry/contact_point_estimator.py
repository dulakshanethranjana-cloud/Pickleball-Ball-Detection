"""Estimate the physical ground contact of a detected bounce."""

from __future__ import annotations

from typing import Optional, TYPE_CHECKING

from ..calibration.court_calibration import DEFAULT_BALL_RADIUS_FT, CourtCalibration
from ..datatypes import BounceCandidate, ContactEstimate

if TYPE_CHECKING:  # pragma: no cover
    from ..tracking.bounce_detector import BounceHit


class ContactPointEstimator:
    """Turns a fitted bounce peak into a court-plane contact point."""

    def __init__(
        self,
        pixel_sigma_px: float = 2.0,
        ball_radius_ft: float = DEFAULT_BALL_RADIUS_FT,
        max_off_court_ft: float = 20.0,
    ) -> None:
        self.pixel_sigma_px = float(pixel_sigma_px)
        self.ball_radius_ft = float(ball_radius_ft)
        self.max_off_court_ft = float(max_off_court_ft)

    def estimate(
        self,
        hit: "BounceHit",
        calibration: Optional[CourtCalibration],
    ) -> ContactEstimate:
        if calibration is None:
            return ContactEstimate(
                court_point=None,
                uncertainty_ft=float("inf"),
                calibration_source="none",
                notes=("no court calibration available; pixel contact recorded only",),
            )
        contact = calibration.contact_point(
            center_px=hit.center_px,
            bottom_px=hit.contact_px,
            ball_radius_ft=self.ball_radius_ft,
        )
        if contact.court_point is None:
            return ContactEstimate(
                court_point=None,
                uncertainty_ft=float("inf"),
                calibration_source=contact.calibration_source,
                notes=contact.notes + ("contact point could not be mapped",),
            )
        # Convert the trajectory-fit residual into court feet.  ``pixel_scale_ft``
        # expects image pixels, so use the fitted bounce centre rather than the
        # court-space contact point.
        scale = calibration.pixel_scale_ft(hit.center_px[0], hit.center_px[1])
        fit_ft = float(scale) * float(hit.fit_residual_px) / 2.0
        uncertainty = float(contact.uncertainty_ft + fit_ft)
        notes = list(contact.notes)
        gap_s = float(getattr(hit, "bridged_gap_s", 0.0))
        if gap_s > 0:
            notes.append(
                f"contact time bridged a {gap_s:.2f} s detection gap; trajectory fit only"
            )
        x, y = contact.court_point
        spec = calibration.court
        margin = self.max_off_court_ft
        if not (-margin <= x <= spec.width_ft + margin and -margin <= y <= spec.length_ft + margin):
            notes.append("contact is far outside the court; may not be a court landing")
        if calibration.reprojection_error_ft > 0:
            notes.append(f"calibration reprojection error {calibration.reprojection_error_ft:.3f} ft")
        return ContactEstimate(
            court_point=(float(x), float(y)),
            uncertainty_ft=uncertainty,
            calibration_source=contact.calibration_source,
            notes=tuple(notes),
        )

    def build_candidate(
        self,
        camera_id: str,
        hit: "BounceHit",
        calibration: Optional[CourtCalibration],
    ) -> BounceCandidate:
        contact = self.estimate(hit, calibration)
        return BounceCandidate(
            camera_id=camera_id,
            timestamp=float(hit.timestamp),
            frame_index=int(hit.frame_index),
            track_id=int(hit.track_id),
            center_px=(float(hit.center_px[0]), float(hit.center_px[1])),
            contact_px=(float(hit.contact_px[0]), float(hit.contact_px[1])),
            radius_px=float(hit.radius_px),
            detection_conf=float(hit.detection_conf),
            support=int(hit.support),
            fit_residual_px=float(hit.fit_residual_px),
            pre_speed_px_s=float(hit.pre_speed_px_s),
            post_speed_px_s=float(hit.post_speed_px_s),
            court_point=contact.court_point,
            uncertainty_ft=float(contact.uncertainty_ft),
            calibration_source=contact.calibration_source,
            notes=contact.notes,
            samples=tuple(hit.samples),
        )
