"""Tests for manual video annotation and annotation-based evaluation.

All fixtures here are synthetic: recordings written by the test itself and
hand-authored label/prediction JSON.  Nothing in this file measures real
footage.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.annotation.player import VideoAnnotation
from pickleball_ai.annotation.schema import (
    Annotation,
    AnnotationError,
    AnnotationFile,
    load_annotations,
)
from pickleball_ai.evaluation.annotation_evaluation import (
    combine_reports,
    evaluate_case,
    to_markdown,
)

FPS = 30.0
FRAME_COUNT = 90


def make_video(path: Path, frames: int = FRAME_COUNT, fps: float = FPS) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480)
    )
    assert writer.isOpened(), "could not create test video"
    try:
        for index in range(frames):
            frame = np.full((480, 640, 3), (25, 40, 25), dtype=np.uint8)
            cv2.circle(frame, (80 + index * 4, 200), 12, (30, 140, 240), -1)
            cv2.putText(
                frame,
                str(index),
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (220, 220, 220),
                1,
            )
            writer.write(frame)
    finally:
        writer.release()


def annotation_file(
    video_id: str,
    records: list[dict],
    reviewed: bool = True,
    frame_count: int = 300,
    fps: float = FPS,
) -> AnnotationFile:
    data = AnnotationFile(
        video_id=video_id,
        source=f"{video_id}.mp4",
        fps=fps,
        frame_count=frame_count,
        width=640,
        height=480,
    )
    for record in records:
        data.upsert(Annotation.from_dict(record))
    if reviewed:
        data.mark_reviewed()
    return data


def record(frame: int, phase: str, visible: bool = True, x: float = 100, y: float = 200, notes: str = "") -> dict:
    return {
        "frame_number": frame,
        "timestamp": frame / FPS,
        "ball_visible": visible,
        "ball_center_x": x if visible else None,
        "ball_center_y": y if visible else None,
        "phase": phase,
        "is_first_ground_contact": phase == "first_contact",
        "notes": notes,
    }


def prediction_session(bounces: list[dict]) -> dict:
    return {"session_id": "synthetic_fixture", "bounces": bounces}


def prediction(event_id: int, timestamp: float, frame: int, phase: str, center, contact=None) -> dict:
    return {
        "event_id": event_id,
        "timestamp_s": timestamp,
        "technical_classification": "UNCERTAIN",
        "official_ruling": "UNDETERMINED",
        "observations": [
            {
                "camera_id": "camera1",
                "frame_index": frame,
                "timestamp": timestamp,
                "phase": phase,
                "center_px": list(center),
                "contact_px": list(contact or (center[0], center[1] + 10)),
            }
        ],
    }


# ---------------------------------------------------------------------------
# Schema and controller
# ---------------------------------------------------------------------------
def test_annotation_schema_roundtrip(tmp_path) -> None:
    controller = VideoAnnotation(
        _video(tmp_path), tmp_path / "labels.json", video_id="clip", autosave=False
    )
    try:
        controller.seek(5)
        controller.mark_ball(123.4, 234.5)
        controller.set_phase("first_contact")
        controller.set_note("ball touches inside the baseline")
        controller.seek(9)
        controller.set_phase("rolling")
        controller.mark_reviewed()
    finally:
        controller.close()
    path = controller.save()

    loaded = load_annotations(path)
    assert loaded.video_id == "clip"
    assert loaded.reviewed is True
    assert loaded.reviewed_at
    assert loaded.fps == pytest.approx(FPS)
    assert loaded.get(9).phase == "rolling"
    item = loaded.get(5)
    assert item.ball_visible is True
    assert item.ball_center_x == pytest.approx(123.4)
    assert item.ball_center_y == pytest.approx(234.5)
    assert item.phase == "first_contact"
    assert item.is_first_ground_contact is True
    assert item.notes.startswith("ball touches")
    assert item.timestamp == pytest.approx(round(5 / FPS, 4))

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["format"] == "pickleball-annotations"
    assert payload["version"] == 1
    assert set(payload["annotations"][0]) == {
        "frame_number",
        "timestamp",
        "ball_visible",
        "ball_center_x",
        "ball_center_y",
        "phase",
        "is_first_ground_contact",
        "notes",
    }


def test_annotation_schema_rejects_inconsistent_records(tmp_path) -> None:
    bad_phase = Annotation.from_dict(record(1, "hovering"))
    assert any("phase" in problem for problem in bad_phase.errors(FPS, FRAME_COUNT))

    no_coords = Annotation.from_dict(record(1, "flying"))
    no_coords.ball_center_x = None
    assert any("visible ball" in problem for problem in no_coords.errors(FPS, FRAME_COUNT))

    wrong_flag = Annotation.from_dict(record(1, "flying"))
    wrong_flag.is_first_ground_contact = True
    assert any("is_first_ground_contact" in problem for problem in wrong_flag.errors(FPS, FRAME_COUNT))

    drifted = Annotation.from_dict(record(1, "flying"))
    drifted.timestamp = 1.0
    assert any("does not match" in problem for problem in drifted.errors(FPS, FRAME_COUNT))

    raw = annotation_file("clip", [record(3, "flying")]).to_dict()
    raw["annotations"].append(dict(raw["annotations"][0]))
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(AnnotationError, match="duplicate"):
        load_annotations(path)


def test_controller_phase_flags_navigation_and_autosave(tmp_path) -> None:
    path = tmp_path / "live_labels.json"
    controller = VideoAnnotation(_video(tmp_path), path, video_id="clip")
    try:
        assert controller.seek(2)
        controller.mark_ball(50, 60)
        controller.set_phase("bouncing")
        assert controller.current().is_first_ground_contact is False

        controller.set_phase("first_contact")
        assert controller.current().is_first_ground_contact is True

        controller.set_phase("rolling")
        assert controller.current().is_first_ground_contact is False

        controller.toggle_ball_visible()
        assert controller.current().ball_visible is False
        assert controller.current().ball_center_x is None

        controller.seek(10)
        controller.set_phase("stopped")
        assert controller.next_annotated() is None
        controller.seek(0)
        assert controller.next_annotated() == 2
        assert controller.previous_annotated() is None

        controller.step(1)
        assert controller.frame_number == 1
        assert controller.frame is not None
        controller.step(-1)
        assert controller.frame_number == 0
        assert controller.step(-1) is False

        assert controller.set_speed(1) == 2.0
        assert controller.set_speed(-1) == 1.0
        assert controller.set_speed(-5) == 0.1
    finally:
        controller.close()

    reloaded = load_annotations(path)
    assert sorted(reloaded.annotations) == [2, 10]
    assert reloaded.get(2).phase == "rolling"
    assert reloaded.get(10).phase == "stopped"


def test_controller_playback_stops_at_end(tmp_path) -> None:
    controller = VideoAnnotation(_video(tmp_path), tmp_path / "labels.json", autosave=False)
    try:
        controller.seek(FRAME_COUNT - 1)
        assert controller.toggle_play() is False
        controller.seek(FRAME_COUNT - 2)
        assert controller.advance() is True
        assert controller.frame_number == FRAME_COUNT - 1
        assert controller.advance() is False
    finally:
        controller.close()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _truth_records() -> list[dict]:
    return [
        record(30, "first_contact", x=100, y=200),
        record(60, "bouncing", x=120, y=260),
        record(90, "first_contact", x=300, y=300),
        record(150, "first_contact", x=400, y=300),
        record(200, "rolling", visible=False),
        record(230, "rolling", visible=False),
        record(280, "stopped", visible=False),
    ]


def _predictions() -> list[dict]:
    return [
        prediction(1, 1.02, 31, "first_contact", (103, 205)),
        prediction(2, 3.03, 91, "first_contact", (500, 500)),
        prediction(3, 2.01, 60, "subsequent_contact", (130, 270)),
        prediction(4, 4.00, 120, "first_contact", (200, 200)),
        prediction(5, 7.00, 210, "first_contact", (90, 90)),
        prediction(6, 1.05, 32, "first_contact", (101, 202)),
    ]


def _write_case(tmp_path, video_id="clip", reviewed=True, allow_unreviewed=False, synthetic=True):
    annotations_path = tmp_path / f"{video_id}.json"
    annotation_file(video_id, _truth_records(), reviewed=reviewed).save(annotations_path)
    predictions_path = tmp_path / "predictions" / video_id / "bounce_decisions.json"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.write_text(json.dumps(prediction_session(_predictions())), encoding="utf-8")
    report = evaluate_case(
        video_id,
        annotations_path,
        predictions_path,
        time_tolerance_s=0.35,
        localization_tolerance_px=15.0,
        allow_unreviewed=allow_unreviewed,
        synthetic=synthetic,
    )
    return report, annotations_path, predictions_path


def test_evaluate_matching_phases_and_localization(tmp_path) -> None:
    report, _, _ = _write_case(tmp_path)
    matching = report["matching"]
    assert matching["matched"] == 2
    assert matching["missed"] == 1
    assert matching["false_positives"] == 3
    assert matching["duplicates"] == 1
    assert matching["precision"] == pytest.approx(round(2 / 6, 4))
    assert matching["recall"] == pytest.approx(round(2 / 3, 4))

    assert report["time_error_s"]["mean"] == pytest.approx(0.025)
    assert report["time_error_s"]["max"] == pytest.approx(0.03)
    assert report["frame_error"]["mean"] == pytest.approx(1.0)
    assert report["localization_px"]["count"] == 2
    assert report["localization_px"]["mean"] == pytest.approx(
        round((np.hypot(3, 5) + np.hypot(200, 200)) / 2, 4)
    )
    assert report["localization_px"]["within_tolerance"] == 1
    assert report["phase_agreement"]["comparable"] == 2
    assert report["phase_agreement"]["correct"] == 2
    assert report["phase_agreement"]["ratio"] == 1.0

    assert len(report["rolling"]["predictions_during_rolling"]) == 1
    assert report["rolling"]["predictions_during_rolling"][0]["event_id"] == 5
    assert report["rolling"]["predictions_during_stopped"] == []
    assert report["diagnostics"]["predictions_near_subsequent_bounces"] == 1

    assert report["labels"]["rolling_intervals"] == [
        {"start_frame": 200, "end_frame": 230, "start_s": 6.6667, "end_s": 7.6667}
    ]
    missed = report["matching"]["missed_events"]
    assert [row["truth_frame"] for row in missed] == [150]
    assert [row["event_id"] for row in report["matching"]["duplicate_events"]] == [6]

    events = {row["event_id"]: row for row in report["events"]}
    assert events[1]["time_error_s"] == pytest.approx(0.02)
    assert events[1]["truth_phase"] == "first_contact"
    assert events[1]["predicted_phase"] == "first_contact"


def test_evaluate_requires_reviewed_annotations(tmp_path) -> None:
    with pytest.raises(AnnotationError, match="not marked reviewed"):
        _write_case(tmp_path, reviewed=False)
    report, _, _ = _write_case(tmp_path, reviewed=False, allow_unreviewed=True)
    assert report["preliminary"] is True
    assert report["sources"]["ground_truth"].endswith("(NOT reviewed)")
    assert report["matching"]["matched"] == 2


def test_combine_and_markdown(tmp_path) -> None:
    first, _, _ = _write_case(tmp_path / "a", video_id="clip_a")
    second, _, _ = _write_case(tmp_path / "b", video_id="clip_b")
    combined = combine_reports([first, second])
    assert combined["counts"]["videos"] == 2
    assert combined["counts"]["first_contacts"] == 6
    assert combined["counts"]["predictions"] == 12
    assert combined["counts"]["matched"] == 4
    assert combined["counts"]["missed"] == 2
    assert combined["counts"]["predictions_during_rolling"] == 2
    assert combined["detection"]["precision"] == pytest.approx(round(4 / 12, 4))
    assert combined["phase_agreement"]["ratio"] == 1.0
    assert [row["video_id"] for row in combined["per_video"]] == ["clip_a", "clip_b"]

    text = to_markdown(first)
    assert "Annotation evaluation: clip_a" in text
    assert "manual annotations" in text
    assert "synthetic footage" in text
    assert "| precision |" in text
    combined_text = to_markdown(combined, combined=True)
    assert "Combined annotation evaluation" in combined_text
    assert "| clip_a |" in combined_text


def test_unreviewed_markdown_is_preliminary(tmp_path) -> None:
    report, _, _ = _write_case(tmp_path, reviewed=False, allow_unreviewed=True)
    text = to_markdown(report)
    assert "PRELIMINARY" in text


# ---------------------------------------------------------------------------
# Command line tools
# ---------------------------------------------------------------------------
def test_evaluate_cli_writes_reports(tmp_path) -> None:
    video_id = "clip"
    annotations_path = tmp_path / "annotations" / f"{video_id}.json"
    annotations_path.parent.mkdir()
    annotation_file(video_id, _truth_records()).save(annotations_path)
    predictions_path = tmp_path / "predictions" / video_id / "bounce_decisions.json"
    predictions_path.parent.mkdir(parents=True)
    predictions_path.write_text(json.dumps(prediction_session(_predictions())), encoding="utf-8")
    reports_dir = tmp_path / "reports"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "evaluate_annotations.py"),
            "--annotations-dir",
            str(annotations_path.parent),
            "--predictions-dir",
            str(tmp_path / "predictions"),
            "--reports-dir",
            str(reports_dir),
            "--synthetic",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((reports_dir / f"{video_id}.json").read_text(encoding="utf-8"))
    assert report["synthetic"] is True
    assert report["matching"]["matched"] == 2
    combined = json.loads((reports_dir / "combined.json").read_text(encoding="utf-8"))
    assert combined["counts"]["videos"] == 1
    assert "Combined annotation evaluation" in (reports_dir / "combined.md").read_text(encoding="utf-8")

    annotation_file(video_id, _truth_records(), reviewed=False).save(annotations_path)
    blocked = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "evaluate_annotations.py"),
            "--annotations-dir",
            str(annotations_path.parent),
            "--predictions-dir",
            str(tmp_path / "predictions"),
            "--reports-dir",
            str(reports_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert blocked.returncode == 2
    assert "not marked reviewed" in blocked.stdout

    allowed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "evaluate_annotations.py"),
            "--annotations-dir",
            str(annotations_path.parent),
            "--predictions-dir",
            str(tmp_path / "predictions"),
            "--reports-dir",
            str(reports_dir),
            "--allow-unreviewed",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert allowed.returncode == 0, allowed.stdout + allowed.stderr
    preliminary = json.loads((reports_dir / f"{video_id}.json").read_text(encoding="utf-8"))
    assert preliminary["preliminary"] is True


def test_annotation_validator_cli(tmp_path) -> None:
    path = tmp_path / "labels.json"
    annotation_file("clip", [record(4, "first_contact")]).save(path)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "annotate_video.py"),
            "--video",
            str(tmp_path / "unused.mp4"),
            "--annotations",
            str(path),
            "--validate",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[ok]" in result.stdout and "reviewed=True" in result.stdout

    broken = json.loads(path.read_text(encoding="utf-8"))
    broken["annotations"][0]["phase"] = "hovering"
    path.write_text(json.dumps(broken), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "annotate_video.py"),
            "--video",
            str(tmp_path / "unused.mp4"),
            "--annotations",
            str(path),
            "--validate",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert result.returncode == 2
    assert "[error]" in result.stdout


def _video(tmp_path: Path) -> Path:
    path = tmp_path / "clip.mp4"
    if not path.exists():
        make_video(path)
    return path
