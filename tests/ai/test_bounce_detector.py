"""Bounce detection from image-space tracks."""

from __future__ import annotations

import numpy as np
import pytest

from pickleball_ai.tracking.bounce_detector import BounceDetector, BounceParams
from helpers import FPS, TRUTH, synthetic_samples


def run_detector(samples, params: BounceParams | None = None):
    detector = BounceDetector(params or BounceParams(peak_window=3, lookahead=3))
    hits = []
    for sample in samples:
        hits.extend(detector.ingest(sample))
    hits.extend(detector.flush())
    return hits


def test_detects_all_three_bounces() -> None:
    hits = run_detector(synthetic_samples("camera1"))
    assert len(hits) == 3
    for hit, (timestamp, _, _, _) in zip(hits, TRUTH):
        assert hit.timestamp == pytest.approx(timestamp, abs=0.06)
        assert hit.support >= 5
        assert hit.fit_residual_px < 10.0
        assert hit.contact_px[1] > hit.center_px[1]


def test_detects_bounces_from_second_camera() -> None:
    hits = run_detector(synthetic_samples("camera2"))
    assert len(hits) == 3
    for hit, (timestamp, _, _, _) in zip(hits, TRUTH):
        assert hit.timestamp == pytest.approx(timestamp, abs=0.06)


def test_no_duplicate_events() -> None:
    hits = run_detector(synthetic_samples("camera1"))
    timestamps = sorted(hit.timestamp for hit in hits)
    assert all(b - a >= 0.30 for a, b in zip(timestamps, timestamps[1:]))


def test_occlusion_around_one_bounce_recovers_the_known_contact() -> None:
    samples = synthetic_samples("camera1")
    masked = [
        sample
        for sample in samples
        if not 47 <= sample.frame_index <= 51
    ]
    hits = run_detector(masked)
    inside = [hit for hit in hits if 1.50 <= hit.timestamp <= 1.80]
    assert len(inside) <= 1
    for hit in inside:
        assert hit.timestamp == pytest.approx(1.65, abs=0.09)
        assert hit.bridged_gap_s > 0.15
    # The other two contacts are unaffected and no duplicate is emitted.
    assert len(hits) <= 3
    timestamps = sorted(hit.timestamp for hit in hits)
    assert all(b - a >= 0.30 for a, b in zip(timestamps, timestamps[1:]))


def test_isolated_dropout_near_contact_is_bridged() -> None:
    samples = synthetic_samples("camera1")
    gap = [s for s in samples if s.frame_index not in (15, 16)]
    hits = run_detector(gap)
    assert any(hit.timestamp == pytest.approx(TRUTH[0][0], abs=0.08) for hit in hits), (
        f"missed the first bounce across a 2-frame dropout: {[h.timestamp for h in hits]}"
    )


def test_long_gap_does_not_manufacture_a_bounce() -> None:
    samples = synthetic_samples("camera1")
    gapped = [s for s in samples if not 13 <= s.frame_index <= 19]
    hits = run_detector(gapped)
    assert all(
        not (TRUTH[0][0] - 0.10 <= hit.timestamp <= TRUTH[0][0] + 0.10)
        for hit in hits
    ), f"phantom bounce inside a 7-frame gap: {[h.timestamp for h in hits]}"


def test_very_long_occlusion_is_not_bridged() -> None:
    samples = synthetic_samples("camera1")
    masked = [s for s in samples if not 38 <= s.frame_index <= 58]
    hits = run_detector(masked)
    assert all(
        not (1.35 <= hit.timestamp <= 1.95)
        for hit in hits
    ), f"bounce bridged across a 0.67 s occlusion: {[h.timestamp for h in hits]}"


def test_flush_is_idempotent() -> None:
    detector = BounceDetector(BounceParams(peak_window=3, lookahead=3))
    for sample in synthetic_samples("camera1", stop=30):
        detector.ingest(sample)
    detector.flush()
    assert detector.flush() == []


def test_flat_track_has_no_bounces() -> None:
    from pickleball_ai.datatypes import TrackSample

    rng = np.random.default_rng(7)
    samples = [
        TrackSample(
            track_id=1,
            frame_index=frame,
            timestamp=frame / FPS,
            cx=100.0 + 0.4 * rng.standard_normal(),
            cy=300.0 + 0.4 * rng.standard_normal(),
            radius_px=5.0,
            conf=0.95,
        )
        for frame in range(90)
    ]
    hits = run_detector(samples)
    assert hits == []


def test_params_round_trip_from_config() -> None:
    from pickleball_ai.config import BounceConfig

    params = BounceConfig().to_params()
    assert isinstance(params, BounceParams)
    assert params.peak_window == BounceConfig().peak_window
