"""Fusion and the IN / OUT / ON LINE decision rules."""

from __future__ import annotations

import pytest

from pickleball_ai.datatypes import BounceCandidate, ContactEstimate
from pickleball_ai.decision.landing_decision import (
    DecisionContext,
    DecisionParams,
    LandingDecisionEngine,
)
from pickleball_ai.geometry.court_geometry import CourtSpec


def candidate(camera: str, point, uncertainty: float = 0.3) -> BounceCandidate:
    return BounceCandidate(
        camera_id=camera,
        timestamp=1.65,
        frame_index=49,
        track_id=1,
        center_px=(500.0, 300.0),
        contact_px=(500.0, 304.0),
        radius_px=4.0,
        detection_conf=0.95,
        support=7,
        fit_residual_px=1.5,
        pre_speed_px_s=120.0,
        post_speed_px_s=80.0,
        court_point=point,
        uncertainty_ft=uncertainty,
        calibration_source="pose",
    )


def context(event_id: int = 1) -> DecisionContext:
    return DecisionContext(event_id=event_id, timestamp=1.65, timestamp_text="00:00:01.650")


@pytest.fixture()
def engine() -> LandingDecisionEngine:
    return LandingDecisionEngine(CourtSpec(), DecisionParams())


def test_on_line_is_officially_in(engine: LandingDecisionEngine) -> None:
    stereo = ContactEstimate(
        court_point=(19.80, 26.0),
        uncertainty_ft=0.10,
        calibration_source="stereo",
        notes=("test",),
    )
    decision = engine.decide(
        context(),
        [candidate("camera1", (19.8, 26.2)), candidate("camera2", (20.0, 25.8))],
        stereo=stereo,
    )
    assert decision.technical == "ON LINE"
    assert decision.display_technical == "ON"
    assert decision.to_dict()["technical_classification"] == "ON"
    assert decision.official == "IN"
    assert decision.contact_court_ft == pytest.approx((19.80, 26.0))
    assert decision.refinement == "binocular-stereo"


def test_out(engine: LandingDecisionEngine) -> None:
    stereo = ContactEstimate(
        court_point=(22.2, 34.0), uncertainty_ft=0.12, calibration_source="stereo"
    )
    decision = engine.decide(
        context(),
        [candidate("camera1", (21.9, 33.6)), candidate("camera2", (22.5, 34.4))],
        stereo=stereo,
    )
    assert decision.technical == "OUT"
    assert decision.official == "OUT"
    assert decision.evidence_status == "CONFIRMED"


def test_stereo_uncertainty_drives_uncertain_status(engine: LandingDecisionEngine) -> None:
    stereo = ContactEstimate(
        court_point=(20.0, 26.0), uncertainty_ft=2.0, calibration_source="stereo"
    )
    decision = engine.decide(
        context(),
        [candidate("camera1", (19.9, 26.0)), candidate("camera2", (20.1, 26.0))],
        stereo=stereo,
    )
    assert decision.evidence_status == "UNCERTAIN"
    assert decision.technical == "UNCERTAIN"
    assert decision.official == "UNDETERMINED"


def test_monocular_fusion_uses_inverse_variance(engine: LandingDecisionEngine) -> None:
    decision = engine.decide(
        context(),
        [
            candidate("camera1", (19.7, 26.2), uncertainty=0.2),
            candidate("camera2", (20.3, 25.8), uncertainty=2.0),
        ],
    )
    assert decision.refinement == "monocular-fusion"
    assert decision.contact_court_ft[0] < 19.8  # closer to the confident camera
    assert decision.contact_court_ft[1] > 26.0


def test_no_calibration_is_uncertain(engine: LandingDecisionEngine) -> None:
    bare = candidate("camera1", None, uncertainty=float("inf"))
    bare.calibration_source = "none"
    decision = engine.decide(context(), [bare])
    assert decision.evidence_status == "UNCERTAIN"
    assert decision.contact_court_ft is None
    assert decision.official == "UNDETERMINED"


def test_single_camera_near_boundary_is_uncertain(engine: LandingDecisionEngine) -> None:
    decision = engine.decide(context(), [candidate("camera1", (20.6, 26.0))])
    assert decision.evidence_status == "UNCERTAIN"
    assert decision.technical == "UNCERTAIN"
    assert decision.official == "UNDETERMINED"
    assert "single viewpoint" in decision.explanation


def test_single_camera_evidence_is_lower(engine: LandingDecisionEngine) -> None:
    one = engine.decide(context(1), [candidate("camera1", (10.0, 22.0))])
    two = engine.decide(
        context(2),
        [candidate("camera1", (10.0, 22.0)), candidate("camera2", (10.1, 22.1))],
    )
    assert two.evidence_score > one.evidence_score
    assert one.cameras == ["camera1"]
    assert two.cameras == ["camera1", "camera2"]


def test_duplicate_flag_on_bounce_decision_serialisation(engine: LandingDecisionEngine) -> None:
    decision = engine.decide(context(), [candidate("camera1", (10.0, 22.0))])
    data = decision.to_dict()
    assert data["refinement"] == "monocular-fusion"
    assert data["observations"][0]["court_point_ft"] == [10.0, 22.0]
    assert "samples" not in data["observations"][0]
