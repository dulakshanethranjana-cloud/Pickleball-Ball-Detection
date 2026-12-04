"""Tests for the automatic two-camera single-line referee layer."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from pickleball_ai.automation.cameras import (
    CameraDevice,
    frames_look_identical,
    select_pair,
    wait_for_pair,
)
from pickleball_ai.automation.correspondence import fit_camera_correspondence, symmetries
from pickleball_ai.automation.line_calibration import (
    PaintLine,
    auto_calibrate_from_line,
    calibrate_from_paint_line,
    detect_paint_line,
    rotation_for_pitch,
)
from pickleball_ai.automation.line_detection import (
    select_joint_target_lines,
    select_target_line,
)
from pickleball_ai.automation.ruling import (
    IN,
    ON_LINE,
    OUT,
    UNCERTAIN,
    CameraRuling,
    classify_distance,
    fuse_camera_rulings,
    stereo_fused_ruling,
)
from pickleball_ai.automation.state import AppState, StateMachine
from pickleball_ai.automation.sync import (
    SyncMonitor,
    evaluate_sync,
    required_sync_tolerance_s,
    sync_gate,
)
from pickleball_ai.calibration.camera_calibration import CameraIntrinsics
from pickleball_ai.calibration.court_calibration import CourtCalibration
from pickleball_ai.geometry.court_geometry import CourtSpec
from pickleball_ai.processing.dual_camera_processor import CameraHealth

ROOT = Path(__file__).resolve().parents[2]
SINGLE_LINE = ROOT / "data" / "synthetic" / "single_line"


# -- state machine ---------------------------------------------------------
def test_state_machine_enforces_startup_order() -> None:
    machine = StateMachine(log=None)
    assert machine.current is AppState.WAITING_FOR_CAMERAS
    with pytest.raises(ValueError):
        machine.transition(AppState.RUNNING)
    chain = [
        AppState.CAMERA_DISCOVERY,
        AppState.CAMERA_INITIALIZATION,
        AppState.CAMERA_VALIDATION,
        AppState.SYNCHRONIZATION,
        AppState.AUTOMATIC_CALIBRATION,
        AppState.LINE_DETECTION,
        AppState.GEOMETRY_VALIDATION,
        AppState.READY,
        AppState.RUNNING,
    ]
    for state in chain:
        machine.transition(state)
    assert machine.current is AppState.RUNNING
    with pytest.raises(ValueError):
        machine.transition(AppState.READY)
    machine.fail("runtime problem")
    assert machine.current is AppState.ERROR
    assert machine.as_dict()["history"][-1]["state"] == "ERROR"


def test_recovering_can_return_to_validation() -> None:
    machine = StateMachine(log=None)
    machine.transition(AppState.CAMERA_DISCOVERY)
    machine.transition(AppState.CAMERA_INITIALIZATION)
    machine.transition(AppState.RECOVERING, "camera drop")
    machine.transition(AppState.CAMERA_INITIALIZATION, "reopen")
    machine.transition(AppState.CAMERA_VALIDATION)
    assert machine.current is AppState.CAMERA_VALIDATION


# -- camera discovery ------------------------------------------------------
def _devices() -> list[CameraDevice]:
    return [
        CameraDevice(0, 1920, 1080, "dshow"),
        CameraDevice(1, 1280, 720, "dshow"),
        CameraDevice(2, 640, 480, "dshow"),
    ]


def test_select_pair_prefers_resolution_and_keeps_indexes_distinct() -> None:
    pair = select_pair(_devices())
    assert pair is not None
    assert [device.index for device in pair] == [0, 1]
    forced = select_pair(_devices(), (1, 2))
    assert forced is not None and [device.index for device in forced] == [1, 2]
    assert select_pair(_devices(), (1, 1)) is None
    assert select_pair(_devices()[:1]) is None


def test_wait_for_pair_times_out_and_reports() -> None:
    messages: list[str] = []
    pair = wait_for_pair(
        probe=lambda: [(0, 1280, 720, "dshow")],
        timeout_s=0.05,
        poll_s=0.0,
        sleep=lambda _seconds: None,
        log=messages.append,
    )
    assert pair is None
    assert any("WAITING FOR TWO CAMERAS" in message for message in messages)


def test_frames_look_identical_detects_duplicate_view() -> None:
    base = np.tile(np.linspace(0, 255, 640, dtype=np.uint8), (360, 1))
    frame = cv2.merge([base, base, base])
    assert frames_look_identical(frame, frame.copy())
    inverted = cv2.bitwise_not(frame)
    assert not frames_look_identical(frame, inverted)


# -- sync ------------------------------------------------------------------
def test_sync_monitor_accepts_and_rejects() -> None:
    monitor = SyncMonitor(tolerance_s=0.30, min_pairs=5)
    for value in (0.01, 0.02, 0.0, 0.03, 0.01):
        monitor.observe(10.0, 10.0 + value)
    report = monitor.report()
    assert report.ok and report.pairs == 5

    bad = evaluate_sync([0.01] * 5 + [0.6] * 5, tolerance_s=0.30, min_pairs=5)
    assert not bad.ok
    assert bad.rejected == 5
    empty = evaluate_sync([], tolerance_s=0.30)
    assert not empty.ok


# -- ruling geometry -------------------------------------------------------
def test_classify_on_line_is_official_in() -> None:
    width = 2.0 / 12.0
    on_line = classify_distance(0.05, width, 0.02)
    assert on_line.label == ON_LINE
    assert on_line.official == "IN"
    assert classify_distance(2.0, width, 0.05).label == IN
    assert classify_distance(-2.0, width, 0.05).label == OUT


def test_near_line_within_uncertainty_is_uncertain() -> None:
    width = 2.0 / 12.0
    just_inside = 0.5 * width + 0.02
    assert classify_distance(just_inside, width, 0.20).label == UNCERTAIN
    just_outside = -(0.5 * width + 0.02)
    assert classify_distance(just_outside, width, 0.20).label == UNCERTAIN
    assert classify_distance(float("nan"), width, 0.20).label == UNCERTAIN


def _camera_ruling(cid: str, label: str, distance: float) -> CameraRuling:
    width = 2.0 / 12.0
    return CameraRuling(
        camera_id=cid,
        distance_ft=distance,
        uncertainty_ft=0.05,
        ruling=classify_distance(distance, width, 0.05),
        court_point=(0.0, 0.0),
    )


def test_fusion_agreement_and_disagreement() -> None:
    agree = fuse_camera_rulings(
        [_camera_ruling("camera1", IN, 1.0), _camera_ruling("camera2", IN, 1.1)]
    )
    assert agree.label == IN and not agree.single_camera
    single = fuse_camera_rulings([_camera_ruling("camera1", OUT, -2.0)])
    assert single.label == UNCERTAIN and single.official == UNCERTAIN
    assert single.single_camera
    assert single.diagnostic_label == OUT
    assert single.contact_ft == (0.0, 0.0)
    assert "two-camera evidence" in single.reason
    labels_differ = fuse_camera_rulings(
        [_camera_ruling("camera1", IN, 1.0), _camera_ruling("camera2", OUT, -1.0)]
    )
    assert labels_differ.label == UNCERTAIN
    mirrored = fuse_camera_rulings(
        [_camera_ruling("camera1", IN, 1.0), _camera_ruling("camera2", IN, 9.0)]
    )
    assert mirrored.label == UNCERTAIN
    assert "mirrored" in mirrored.reason or "coordinate" in mirrored.reason


# -- correspondence --------------------------------------------------------
def test_correspondence_recovers_rectangle_symmetry() -> None:
    court = CourtSpec()
    a = [(5.0, 2.0), (15.0, 0.5), (8.0, 1.0)]
    rotated = [(court.width_ft - x, court.length_ft - y) for x, y in a]
    fit = fit_camera_correspondence(a, rotated, court.width_ft, court.length_ft)
    assert fit.ok and fit.symmetry == "rotate 180"

    mirrored = [(x, court.length_ft - y) for x, y in a]
    fit = fit_camera_correspondence(a, mirrored, court.width_ft, court.length_ft)
    assert fit.ok and fit.symmetry == "mirror y"

    garbage = [(30.0, 30.0), (-20.0, 10.0), (5.0, 40.0)]
    rejected = fit_camera_correspondence(a, garbage, court.width_ft, court.length_ft)
    assert not rejected.ok


# -- target line -----------------------------------------------------------
def _read_frames(path: Path, count: int = 6) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    for _ in range(count):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


@pytest.mark.parametrize("camera", ["camera1", "camera2"])
def test_target_line_detected_on_synthetic_single_line(camera: str) -> None:
    calibration = CourtCalibration.load(SINGLE_LINE / f"calibration_{camera}.json")
    frames = _read_frames(SINGLE_LINE / f"{camera}.mp4")
    selection = select_target_line(calibration, frames)
    assert selection.target is not None, selection.reason
    assert selection.target.name == "baseline y=0"
    assert selection.target.support >= 0.5


def test_blank_frames_reject_target_line() -> None:
    calibration = CourtCalibration.load(SINGLE_LINE / "calibration_camera1.json")
    blank = np.zeros((540, 960, 3), dtype=np.uint8)
    selection = select_target_line(calibration, [blank])
    assert selection.target is None
    assert "support" in selection.reason
    assert select_target_line(calibration, []).target is None


# -- orchestration ---------------------------------------------------------
def test_app_parser_exposes_debug_flags() -> None:
    from pickleball_ai.automation.app import _build_parser

    parser = _build_parser(ROOT)
    args = parser.parse_args(["--video1", "a.mp4", "--video2", "b.mp4", "--headless"])
    assert args.headless is True
    assert args.video1 == "a.mp4"
    assert parser.parse_args([]).wait_seconds == 0.0
    assert parser.parse_args(["--list-cameras"]).list_cameras is True


def test_recorded_single_line_session_produces_gated_rulings(tmp_path: Path) -> None:
    output = tmp_path / "out"
    command = [
        sys.executable,
        str(ROOT / "main.py"),
        "--video1",
        str(SINGLE_LINE / "camera1.mp4"),
        "--video2",
        str(SINGLE_LINE / "camera2.mp4"),
        "--cal1",
        str(SINGLE_LINE / "calibration_camera1.json"),
        "--cal2",
        str(SINGLE_LINE / "calibration_camera2.json"),
        "--headless",
        "--max-seconds",
        "10",
        "--output-dir",
        str(output),
        "--quiet",
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    sessions = list(output.glob("single_line_*"))
    assert len(sessions) == 1
    report = json.loads((sessions[0] / "single_line_report.json").read_text(encoding="utf-8"))
    states = [entry["state"] for entry in report["state_machine"]["history"]]
    assert "RUNNING" in states
    assert report["sync"]["ok"] is True
    assert report["camera_health"]["camera1"]["lost"] is False
    assert report["camera_health"]["camera2"]["lost"] is False
    assert report["runtime"]["camera1"]["frames_read"] > 100
    assert report["cameras"]["camera1"]["target_line"]["name"] == "baseline y=0"
    assert report["cameras"]["camera2"]["target_line"]["name"] == "baseline y=0"
    assert report["decisions"], "expected at least one bounce ruling"
    for decision in report["decisions"]:
        ruling = decision["ruling"]
        assert ruling["official"] in {"IN", "OUT", "UNCERTAIN"}
        if ruling["label"] == "ON LINE":
            assert ruling["official"] == "IN"
        # Evidence invariant: an official call always rests on two cameras; a
        # one-camera observation is diagnostic only and never becomes official.
        if ruling["single_camera"]:
            assert ruling["official"] == "UNCERTAIN"
            assert ruling["diagnostic_label"]
            assert ruling["contact_ft"] is not None
        if ruling["official"] in {"IN", "OUT"}:
            assert not ruling["single_camera"]
            assert len(ruling["cameras"]) == 2
            assert len({camera["camera_id"] for camera in ruling["cameras"]}) == 2
            assert ruling["contact_ft"] is not None
    # The recorded synthetic contact is known; the single-camera diagnostics
    # must use the ballistic estimator, not the biased tracker contact.
    single_view = [
        decision["ruling"]
        for decision in report["decisions"]
        if decision["ruling"]["single_camera"]
    ]
    assert single_view, "expected a single-camera diagnostic in this recording"
    for ruling in single_view:
        assert any(
            camera["estimate"] == "monocular-ballistic" for camera in ruling["cameras"]
        )


# -- camera failure / recovery ---------------------------------------------
def test_camera_health_detects_stall_and_recovery() -> None:
    health = CameraHealth("camera2", stall_grace_s=2.0)
    assert health.update(0, 0.0) is False
    assert health.update(0, 1.0) is False
    assert health.update(0, 2.1) is True
    assert health.lost and not health.recovered
    assert health.to_dict()["reason"] == "no frames"
    assert health.update(0, 2.5) is False  # still lost, not a new transition
    assert health.update(7, 2.6) is False
    assert not health.lost and health.recovered


def _truncate_video(source: Path, target: Path, frames: int) -> None:
    capture = cv2.VideoCapture(str(source))
    ok, frame = capture.read()
    assert ok, f"could not read {source}"
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(
        str(target), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height)
    )
    written = 0
    while ok and written < frames:
        writer.write(frame)
        written += 1
        ok, frame = capture.read()
    writer.release()
    capture.release()
    assert written == frames


def test_mid_session_camera_loss_suspends_official_rulings(tmp_path: Path) -> None:
    short = tmp_path / "camera2_short.mp4"
    _truncate_video(SINGLE_LINE / "camera2.mp4", short, frames=70)
    output = tmp_path / "out"
    command = [
        sys.executable,
        str(ROOT / "main.py"),
        "--video1",
        str(SINGLE_LINE / "camera1.mp4"),
        "--video2",
        str(short),
        "--cal1",
        str(SINGLE_LINE / "calibration_camera1.json"),
        "--cal2",
        str(SINGLE_LINE / "calibration_camera2.json"),
        "--headless",
        "--max-seconds",
        "10",
        "--output-dir",
        str(output),
        "--quiet",
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    sessions = list(output.glob("single_line_*"))
    assert len(sessions) == 1
    report = json.loads((sessions[0] / "single_line_report.json").read_text(encoding="utf-8"))
    health = report["camera_health"]["camera2"]
    assert health["lost"] is True
    assert "source ended" in health["reason"]
    assert any("camera2 stopped producing frames" in item for item in report["limitations"])
    rulings = [decision["ruling"] for decision in report["decisions"]]
    assert rulings
    for ruling in rulings:
        # A lost camera never contributes to an official label.
        if ruling["single_camera"]:
            assert ruling["official"] == "UNCERTAIN"
            assert "camera2" not in {c["camera_id"] for c in ruling["cameras"]}
        if ruling["official"] in {"IN", "OUT"}:
            assert not ruling["single_camera"]
            assert len(ruling["cameras"]) == 2


# -- physically derived sync tolerance -------------------------------------def test_sync_tolerance_is_derived_from_ball_speed() -> None:
    width = 2.0 / 12.0
    required = required_sync_tolerance_s(60.0, 0.5 * width)
    assert required == pytest.approx(0.5 * width / 60.0)
    assert np.isnan(required_sync_tolerance_s(0.0, 0.1))
    assert sync_gate(0.001, 60.0, 0.5 * width)[0] is True
    assert sync_gate(0.05, 60.0, 0.5 * width)[0] is False
    report = evaluate_sync(
        [0.001, 0.002, 0.001, 0.002, 0.001],
        tolerance_s=0.30,
        min_pairs=3,
        ruling_tolerance_s=0.05,
    )
    assert report.ok and report.ruling_ok
    report = evaluate_sync(
        [0.04, 0.05, 0.06, 0.04, 0.05],
        tolerance_s=0.30,
        min_pairs=3,
        ruling_tolerance_s=0.005,
    )
    assert report.ok and not report.ruling_ok
    assert "derived ruling tolerance" in report.reason


# -- two-camera contact evidence -------------------------------------------
def _target(y: float = 0.0):
    from pickleball_ai.automation.line_detection import TargetLine

    return TargetLine(
        name="baseline y=0",
        axis="y",
        line_value_ft=y,
        inward_sign=1,
        length_ft=CourtSpec().width_ft,
        pixel_p0=(0.0, 0.0),
        pixel_p1=(1.0, 0.0),
        support=1.0,
        proximity=0.0,
    )


def _point_ruling(cid: str, point: tuple[float, float]) -> CameraRuling:
    width = 2.0 / 12.0
    distance = _target().distance_ft(point)
    return CameraRuling(
        camera_id=cid,
        distance_ft=distance,
        uncertainty_ft=0.1,
        ruling=classify_distance(distance, width, 0.1),
        court_point=point,
    )


def test_stereo_contact_removes_monocular_bias() -> None:
    width = 2.0 / 12.0
    items = [_point_ruling("camera1", (6.67, 2.73)), _point_ruling("camera2", (6.22, 2.73))]
    fused = stereo_fused_ruling((6.76, 2.235), _target(), 0.12, width, items, 0.2)
    assert fused is not None and fused.stereo
    assert fused.label == IN
    assert abs(fused.per_camera[0].distance_ft - 2.73) < 1e-6
    inconsistent = stereo_fused_ruling((6.76, 5.0), _target(), 0.12, width, items, 0.2)
    assert inconsistent is None


def test_stereo_contact_decides_on_line_near_boundary() -> None:
    width = 2.0 / 12.0
    items = [_point_ruling("camera1", (9.0, 0.79)), _point_ruling("camera2", (9.0, 0.81))]
    fused = stereo_fused_ruling((9.2, 0.06), _target(), 0.12, width, items, 0.2)
    assert fused is not None
    assert fused.label == ON_LINE and fused.official == IN
    outside = stereo_fused_ruling((9.2, -0.06), _target(), 0.12, width, items, 0.2)
    assert outside is not None and outside.label == ON_LINE


def test_near_boundary_band_is_explicit() -> None:
    width = 2.0 / 12.0
    half = 0.5 * width
    assert classify_distance(0.0, width, 0.2).label == ON_LINE
    assert classify_distance(half, width, 0.2).label == ON_LINE
    assert classify_distance(half + 0.01, width, 0.05).label == UNCERTAIN
    assert classify_distance(half + 0.30, width, 0.05).label == IN
    assert classify_distance(-(half + 0.30), width, 0.05).label == OUT
    assert classify_distance(-(half + 0.01), width, 0.05).label == UNCERTAIN


# -- monocular ballistic contact --------------------------------------------
def _bounce_samples(
    calibration: CourtCalibration,
    contact: tuple[float, float],
    contact_time: float,
    ball_radius_ft: float,
    jitter_px: float = 0.4,
    seed: int = 7,
    vy: float = -12.0,
) -> list:
    from pickleball_ai.datatypes import TrackSample

    rng = np.random.default_rng(seed)
    g = 32.174
    x_c, y_c = contact
    vx = 3.0
    vz_pre, vz_post = -8.0, 6.0
    intrinsics = calibration.intrinsics
    samples = []
    for index, dt in enumerate(np.arange(-0.15, 0.151, 1.0 / 30.0)):
        t = contact_time + dt
        vz = vz_pre if dt < 0 else vz_post
        point = np.array(
            [x_c + vx * dt, y_c + vy * dt, ball_radius_ft + vz * dt - 0.5 * g * dt * dt]
        )
        camera = calibration.rotation @ point + calibration.translation
        u = intrinsics.fx * camera[0] / camera[2] + intrinsics.cx
        v = intrinsics.fy * camera[1] / camera[2] + intrinsics.cy
        radius = intrinsics.fx * ball_radius_ft / camera[2]
        samples.append(
            TrackSample(
                track_id=1,
                frame_index=int(round(t * 30)),
                timestamp=float(t),
                cx=float(u + rng.normal(0.0, jitter_px)),
                cy=float(v + rng.normal(0.0, jitter_px)),
                radius_px=float(radius),
                conf=0.9,
            )
        )
    return samples


def _pitch_calibration() -> CourtCalibration:
    court = CourtSpec()
    intrinsics = CameraIntrinsics.from_fov(960, 540, 60.0)
    height = 6.0
    rotation = rotation_for_pitch(float(np.arctan2(height, 8.0)))
    translation = -rotation @ np.array([0.0, -8.0, height])
    return CourtCalibration.from_pose(
        intrinsics, rotation, translation, court, name="test", ball_radius_ft=0.2
    )


@pytest.mark.parametrize("contact_y", [1.5, 0.0, -0.8])
def test_monocular_ballistic_contact_recovers_known_contact(contact_y: float) -> None:
    from pickleball_ai.geometry.monocular_contact import monocular_contact

    calibration = _pitch_calibration()
    contact = (0.4, contact_y)
    samples = _bounce_samples(calibration, contact, 0.5, 0.2, vy=0.0)
    fit = monocular_contact(
        samples,
        calibration,
        contact_hint_time=0.52,
        hint_point=(0.4, contact_y + 0.8),
    )
    assert fit is not None
    assert fit.contact_time == pytest.approx(0.5, abs=0.010)
    assert abs(fit.contact.court_point[1] - contact_y) < 0.15
    assert abs(fit.contact.court_point[0] - contact[0]) < 0.05
    assert fit.contact.calibration_source == "monocular-ballistic"
    assert fit.rms_px < 4.0


def test_monocular_contact_refuses_without_visible_reversal() -> None:
    from pickleball_ai.geometry.monocular_contact import monocular_contact

    calibration = _pitch_calibration()
    # Perspective keeps the image path monotone for these motions: there is no
    # observable contact, so the estimator must refuse instead of guessing.
    for vy in (-12.0, 12.0):
        samples = _bounce_samples(calibration, (0.4, 0.0), 0.5, 0.2, vy=vy)
        assert monocular_contact(samples, calibration, contact_hint_time=0.52) is None


def test_monocular_contact_requires_samples_on_both_sides() -> None:
    from pickleball_ai.geometry.monocular_contact import monocular_contact

    calibration = _pitch_calibration()
    samples = _bounce_samples(calibration, (0.0, 0.0), 0.5, 0.2)
    early = [s for s in samples if s.timestamp <= 0.5]
    assert monocular_contact(early, calibration, contact_hint_time=0.52) is None
    assert monocular_contact([], calibration) is None
    homography_only = CourtCalibration(
        name="flat",
        court=calibration.court,
        corners_px=calibration.corners_px,
        homography_img_to_court=calibration.homography_img_to_court,
        homography_court_to_img=calibration.homography_court_to_img,
    )
    assert monocular_contact(samples, homography_only) is None


# -- two-view target line --------------------------------------------------
def test_joint_target_line_is_the_same_physical_line() -> None:
    court = CourtSpec()
    cal1 = CourtCalibration.load(SINGLE_LINE / "calibration_camera1.json")
    cal2 = CourtCalibration.load(SINGLE_LINE / "calibration_camera2.json")
    frames1 = _read_frames(SINGLE_LINE / "camera1.mp4", 3)
    frames2 = _read_frames(SINGLE_LINE / "camera2.mp4", 3)
    selection = select_joint_target_lines(cal1, frames1, cal2, frames2, court)
    assert selection.ok, selection.reason
    assert selection.target_a.name == "baseline y=0"
    assert selection.target_b.name == "baseline y=0"
    assert selection.symmetry == "identity"
    assert abs(selection.paint_offset_a_px) <= 1.0
    assert abs(selection.paint_offset_b_px) <= 1.0


def test_line_correspondence_symmetries_exclude_90_degree_rotation() -> None:
    court = CourtSpec()
    names = {name for name, _fn in symmetries(court.width_ft, court.length_ft)}
    assert names == {"identity", "mirror x", "mirror y", "rotate 180"}


# -- single-line self calibration ------------------------------------------
def test_single_line_calibration_recovers_known_pitch() -> None:
    court = CourtSpec()
    intrinsics = CameraIntrinsics.from_fov(960, 540, 60.0)
    beta_true = 0.35
    height = 6.0
    rotation = rotation_for_pitch(beta_true)
    translation = -rotation @ np.array([0.0, -6.0, height])

    def project(point):
        cam = rotation @ np.asarray(point, dtype=np.float64) + translation
        return (
            intrinsics.fx * cam[0] / cam[2] + intrinsics.cx,
            intrinsics.fy * cam[1] / cam[2] + intrinsics.cy,
        )

    width = court.line_width_ft
    top = project([0.0, 0.5 * width, 0.0])
    bottom = project([0.0, -0.5 * width, 0.0])
    paint = PaintLine(
        u0=0.5 * (top[0] + bottom[0]),
        v0=0.5 * (top[1] + bottom[1]),
        width_px=float(bottom[1] - top[1]),
        angle_deg=0.0,
        span_px=300.0,
        support=1.0,
    )
    attempt = calibrate_from_paint_line(paint, intrinsics, court, height)
    assert attempt.ok, attempt.reason
    assert attempt.pitch_deg == pytest.approx(np.degrees(beta_true), abs=0.5)
    got = np.asarray(attempt.calibration.court_to_pixel(0.0, 5.0))
    expected = np.asarray(project([0.0, 5.0, 0.0]))
    assert np.hypot(*(got - expected)) < 1.5
    assert attempt.calibration.source == "line-self"


def test_single_line_calibration_requires_surveyed_height() -> None:
    court = CourtSpec()
    intrinsics = CameraIntrinsics.from_fov(960, 540, 60.0)
    frames = _read_frames(SINGLE_LINE / "camera2.mp4", 1)
    attempt = auto_calibrate_from_line(frames[0], intrinsics, court, None, "camera2")
    assert not attempt.ok
    assert "surveyed camera height" in attempt.reason


def test_detect_paint_line_on_projected_strip() -> None:
    court = CourtSpec()
    intrinsics = CameraIntrinsics.from_fov(960, 540, 60.0)
    height = 5.0
    beta = float(np.arctan2(height, 6.0))
    rotation = rotation_for_pitch(beta)
    translation = -rotation @ np.array([0.0, -6.0, height])

    def project(point):
        cam = rotation @ np.asarray(point, dtype=np.float64) + translation
        return [
            intrinsics.fx * cam[0] / cam[2] + intrinsics.cx,
            intrinsics.fy * cam[1] / cam[2] + intrinsics.cy,
        ]

    width = court.line_width_ft
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    xs = [-4.0, 4.0, 4.0, -4.0]
    ys = [0.5 * width, 0.5 * width, -0.5 * width, -0.5 * width]
    quad = np.asarray([project([x, y, 0.0]) for x, y in zip(xs, ys)], dtype=np.int32)
    cv2.fillPoly(frame, [quad.reshape(-1, 1, 2)], (245, 245, 245))
    paint = detect_paint_line(frame)
    assert paint is not None
    assert abs(paint.angle_deg) < 2.0
    attempt = calibrate_from_paint_line(paint, intrinsics, court, height)
    assert attempt.ok, attempt.reason
    # Pixel quantization of a 2 in strip limits the recoverable pitch.
    assert attempt.pitch_deg == pytest.approx(np.degrees(beta), abs=2.0)
    assert attempt.scale_uncertainty_ft < 0.5
    got = np.asarray(attempt.calibration.court_to_pixel(0.0, 2.0))
    expected = np.asarray(project([0.0, 2.0, 0.0]))
    assert np.hypot(*(got - expected)) < 20.0
