"""Weak-detection recovery must extend confirmed tracks only."""

from __future__ import annotations

from pickleball_ai.datatypes import BallDetection
from pickleball_ai.tracking.ball_tracker import BallTracker


def detection(cx: float, cy: float, conf: float, recovery: bool = False) -> BallDetection:
    radius = 6.0
    return BallDetection(
        cx - radius,
        cy - radius,
        cx + radius,
        cy + radius,
        conf=conf,
        recovery_only=recovery,
    )


def make_tracker() -> BallTracker:
    return BallTracker(min_hits=2, gate_px=80.0, recovery_gate_px=90.0)


def test_recovery_box_extends_confirmed_track() -> None:
    tracker = make_tracker()
    tracker.update(0.000, [detection(100.0, 100.0, 0.80)])
    tracker.update(0.033, [detection(110.0, 102.0, 0.75)])
    updates = tracker.update(0.067, [detection(120.0, 104.0, 0.20, recovery=True)])
    samples = [sample for update in updates for sample in update.samples]
    assert samples, "recovery detection did not extend the confirmed track"
    assert samples[-1].conf == 0.20
    assert tracker.recovery_matches == 1
    assert len(tracker.tracks) == 1


def test_recovery_box_never_starts_a_track() -> None:
    tracker = make_tracker()
    updates = tracker.update(0.0, [detection(400.0, 300.0, 0.18, recovery=True)])
    assert updates == []
    assert tracker.tracks == {}
    assert tracker.recovery_unmatched == 1


def test_recovery_box_cannot_confirm_an_unconfirmed_track() -> None:
    tracker = make_tracker()
    tracker.update(0.0, [detection(100.0, 100.0, 0.80)])
    updates = tracker.update(0.033, [detection(105.0, 100.0, 0.20, recovery=True)])
    assert updates == []
    track = next(iter(tracker.tracks.values()))
    assert track.hits == 1
    assert len(tracker.tracks) == 1


def test_recovery_box_far_from_prediction_is_ignored() -> None:
    tracker = make_tracker()
    tracker.update(0.0, [detection(100.0, 100.0, 0.80)])
    tracker.update(0.033, [detection(110.0, 102.0, 0.75)])
    tracker.update(0.067, [detection(400.0, 300.0, 0.20, recovery=True)])
    assert tracker.recovery_matches == 0
    assert tracker.recovery_unmatched == 1
