"""JSON history and visual evidence (stills + slow-motion replays)."""

from __future__ import annotations

import json

import cv2
import numpy as np

from pickleball_ai.calibration.court_calibration import CourtCalibration
from pickleball_ai.datatypes import BounceCandidate, ContactEstimate
from pickleball_ai.decision.landing_decision import (
    DecisionContext,
    DecisionParams,
    LandingDecisionEngine,
)
from pickleball_ai.evidence.bounce_replay import EvidenceParams, EvidenceWriter
from pickleball_ai.evidence.decision_history import DecisionHistory
from pickleball_ai.evidence.frame_recorder import FrameRecorder
from pickleball_ai.geometry.court_geometry import CourtSpec


def make_decision():
    observation = BounceCandidate(
        camera_id="camera1",
        timestamp=1.0,
        frame_index=30,
        track_id=1,
        center_px=(320.0, 240.0),
        contact_px=(320.0, 245.0),
        radius_px=5.0,
        detection_conf=0.95,
        support=7,
        fit_residual_px=1.2,
        pre_speed_px_s=100.0,
        post_speed_px_s=70.0,
        court_point=(10.0, 22.0),
        uncertainty_ft=0.2,
        calibration_source="pose",
    )
    engine = LandingDecisionEngine(CourtSpec(), DecisionParams())
    stereo = ContactEstimate(
        court_point=(10.0, 22.0), uncertainty_ft=0.15, calibration_source="stereo"
    )
    return engine.decide(
        DecisionContext(event_id=1, timestamp=1.0, timestamp_text="00:00:01.000"),
        [observation],
        stereo=stereo,
    )


def test_history_round_trip(tmp_path) -> None:
    history = DecisionHistory(tmp_path, "test_session", court_info={"width_ft": 20.0})
    history.append(make_decision())
    path = tmp_path / "bounce_decisions.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["session_id"] == "test_session"
    assert data["summary"]["bounces"] == 1
    assert data["bounces"][0]["official_ruling"] == "IN"
    assert data["bounces"][0]["refinement"] == "binocular-stereo"
    assert data["bounces"][0]["observations"][0]["court_point_ft"] == [10.0, 22.0]


def test_history_records_adopted_calibration(tmp_path) -> None:
    calibration = CourtCalibration.from_corners(
        [[400.0, 100.0], [900.0, 120.0], [820.0, 620.0], [180.0, 600.0]],
        source="auto-boundary",
    )
    history = DecisionHistory(
        tmp_path,
        "test_session",
        camera_info={"camera1": {"source": "demo.mp4", "calibration": None}},
    )
    history.set_calibration("camera1", calibration)
    history.append(make_decision())
    data = json.loads(history.path.read_text(encoding="utf-8"))
    cam = data["cameras"]["camera1"]
    assert cam["calibration"]["source"] == "auto-boundary"
    assert cam["calibration"]["pose"] is False
    assert len(cam["calibration"]["corners_px"]) == 4


def test_evidence_writes_stills_and_replays(tmp_path) -> None:
    recorder = FrameRecorder(max_frames=90, jpeg_quality=85)
    for index in range(90):
        frame = np.full((180, 320, 3), (40, 90, 60), dtype=np.uint8)
        cv2.circle(frame, (160, 120), 6, (0, 230, 255), -1)
        recorder.add(frame, index, index / 30.0)
    params = EvidenceParams(
        output_dir=str(tmp_path / "ev"),
        replay_before_s=1.5,
        replay_after_s=1.5,
        slowmo_factor=3.0,
        max_width=320,
    )
    writer = EvidenceWriter(params)
    decision = make_decision()
    writer.write(decision, {"camera1": recorder}, {"camera1": None})
    assert decision.evidence_dir is not None
    for path in decision.still_paths.values():
        assert path and cv2.imread(path) is not None
    for path in decision.replay_paths.values():
        assert path
        capture = cv2.VideoCapture(path)
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) >= 10
        capture.release()
    # The slow-motion replay is three times slower than the 30 fps source.
    meta_path = tmp_path / "ev" / "bounce_001" / "event.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["evidence"]["cameras"]["camera1"]["playback_fps"] == 10.0
    assert meta["evidence"]["cameras"]["camera1"]["calibration"] is None
    original = meta["evidence"]["cameras"]["camera1"]["original_still"]
    assert original and cv2.imread(original) is not None
