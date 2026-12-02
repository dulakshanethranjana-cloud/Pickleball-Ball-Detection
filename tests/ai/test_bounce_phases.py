"""Bounce phase state machine: first contact vs rolling/stopped."""

from __future__ import annotations

import pytest

from pickleball_ai.datatypes import TrackSample
from pickleball_ai.tracking.bounce_detector import BounceHit
from pickleball_ai.tracking.bounce_phases import (
    PHASE_AIRBORNE,
    PHASE_BOUNCING_UP,
    PHASE_FIRST_CONTACT,
    PHASE_ROLLING,
    PHASE_STOPPED,
    PHASE_SUBSEQUENT_CONTACT,
    BouncePhaseAnalyzer,
)


def sample(t: float, cx: float, cy: float, radius: float = 10.0) -> TrackSample:
    return TrackSample(track_id=7, frame_index=int(round(t * 30)), timestamp=t, cx=cx, cy=cy, radius_px=radius, conf=0.9)


def hit(t: float, cx: float, cy: float, radius: float = 10.0) -> BounceHit:
    return BounceHit(
        track_id=7,
        timestamp=t,
        frame_index=int(round(t * 30)),
        center_px=(cx, cy),
        radius_px=radius,
        contact_px=(cx, cy + radius),
        detection_conf=0.9,
        support=6,
        fit_residual_px=1.0,
        pre_speed_px_s=300.0,
        post_speed_px_s=180.0,
        vertex_y_px=cy,
    )


def test_airborne_then_first_contact_then_bouncing_up() -> None:
    analyzer = BouncePhaseAnalyzer()
    for index, cy in enumerate((80, 100, 120, 140, 155)):
        phase = analyzer.update(sample(index / 30.0, 300.0, float(cy)))
        assert phase == PHASE_AIRBORNE
    assert analyzer.register_contact(hit(5 / 30.0, 300.0, 155.0)) == PHASE_FIRST_CONTACT
    previous = 155.0
    for index, cy in enumerate((145, 125, 105), start=6):
        assert analyzer.update(sample(index / 30.0, 300.0, float(cy))) == PHASE_BOUNCING_UP
        previous = float(cy)
    assert previous < 155.0


def test_micro_bounce_is_subsequent_but_new_flight_is_first() -> None:
    analyzer = BouncePhaseAnalyzer()
    analyzer.update(sample(0.0, 300.0, 150.0))
    assert analyzer.register_contact(hit(0.1, 300.0, 150.0)) == PHASE_FIRST_CONTACT

    # Small lift after the contact: this is a micro-bounce of the same landing.
    analyzer.update(sample(0.2, 300.0, 148.0))
    assert analyzer.register_contact(hit(0.3, 300.0, 148.0)) == PHASE_SUBSEQUENT_CONTACT

    # A real rebound clears several ball radii before the next contact.
    for index, cy in enumerate((120, 80, 60, 90, 130), start=10):
        analyzer.update(sample(index / 30.0, 300.0, float(cy)))
    assert analyzer.register_contact(hit(16 / 30.0, 300.0, 150.0)) == PHASE_FIRST_CONTACT


def test_long_gap_restarts_the_interaction() -> None:
    analyzer = BouncePhaseAnalyzer()
    assert analyzer.register_contact(hit(0.0, 300.0, 150.0)) == PHASE_FIRST_CONTACT
    assert analyzer.register_contact(hit(1.5, 320.0, 150.0)) == PHASE_FIRST_CONTACT


def test_rolling_then_stopped() -> None:
    analyzer = BouncePhaseAnalyzer()
    analyzer.update(sample(0.0, 300.0, 150.0))
    analyzer.register_contact(hit(0.05, 300.0, 150.0))

    # Constant height, bottom touching the contact line, horizontal motion.
    phase = None
    for index in range(1, 12):
        t = 0.05 + index / 30.0
        phase = analyzer.update(sample(t, 300.0 + 2.0 * index, 158.0))
    assert phase == PHASE_ROLLING

    # Horizontal motion stops; the ball must remain still for the hold time.
    stopped_at = 0.05 + 12 / 30.0
    last = None
    for index in range(0, 18):
        last = analyzer.update(sample(stopped_at + index / 30.0, 322.0, 158.0))
    assert last == PHASE_STOPPED


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
