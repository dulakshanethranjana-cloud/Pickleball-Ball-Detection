"""Offline pipeline tests (run: python -m unittest discover -s tests -v).

These tests do not need the trained YOLO weights or a physical camera: a
synthetic video with a moving orange ball is used together with a simple
colour-threshold "detector" that implements the same interface as
PickleballDetector.
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_live.app import LiveApp
from pickleball_live.camera import FrameGrabber
from pickleball_live.config import AppConfig, clamp_conf, parse_resolution
from pickleball_live.detector import AsyncDetector, Detection, DetectionResult
from pickleball_live.overlay import ControlState, draw_controls


def make_video(path: Path, frames: int = 90, width: int = 640, height: int = 480) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
    try:
        for i in range(frames):
            frame = np.full((height, width, 3), (30, 60, 30), dtype=np.uint8)
            cx = 80 + int((width - 160) * i / max(1, frames - 1))
            cy = height // 2 + int(60 * np.sin(i / 6.0))
            cv2.circle(frame, (cx, cy), 22, (40, 160, 240), -1, cv2.LINE_AA)
            cv2.putText(
                frame, str(i), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 1
            )
            writer.write(frame)
    finally:
        writer.release()


class ColourBallDetector:
    """Minimal stand-in for PickleballDetector used by the offline tests."""

    def __init__(self) -> None:
        self.names = {0: "pickleball"}
        self.classes = [0]
        self.conf = 0.35
        self.last_inference_ms = 0.0
        self.calls = 0

    @property
    def display_name(self) -> str:
        return "pickleball"

    def warmup(self) -> None:
        pass

    def detect(self, frame: np.ndarray, copy_frame: bool = True) -> DetectionResult:
        started = time.perf_counter()
        self.calls += 1
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (5, 120, 120), (30, 255, 255))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        if contours:
            contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(contour) > 200:
                x, y, w, h = cv2.boundingRect(contour)
                detections.append(
                    Detection(x, y, x + w, y + h, 0.91, 0, "pickleball")
                )
        elapsed = (time.perf_counter() - started) * 1000.0
        self.last_inference_ms = elapsed
        return DetectionResult(
            seq=0,
            detections=tuple(detections),
            inference_ms=elapsed,
            completed_at=time.monotonic(),
            frame_shape=frame.shape,
        )


class ConfigTests(unittest.TestCase):
    def test_parse_resolution(self) -> None:
        self.assertEqual(parse_resolution("1280x720"), (1280, 720))
        self.assertEqual(parse_resolution("640X480"), (640, 480))
        self.assertEqual(parse_resolution((800, 600)), (800, 600))
        with self.assertRaises(ValueError):
            parse_resolution("1920")

    def test_clamp_conf(self) -> None:
        self.assertEqual(clamp_conf(0.0), 0.05)
        self.assertEqual(clamp_conf(2.0), 0.95)
        self.assertEqual(clamp_conf(0.37), 0.37)


class GrabberTests(unittest.TestCase):
    def test_video_grabber_reaches_eof(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            make_video(path, frames=60)
            grabber = FrameGrabber(str(path), 640, 480, pace_fps=240.0)
            try:
                self.assertTrue(grabber.start(), grabber.error)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not grabber.eof:
                    time.sleep(0.02)
                self.assertTrue(grabber.eof)
                frame, seq, _ = grabber.read_latest()
                self.assertIsNotNone(frame)
                self.assertGreater(seq, 10)
            finally:
                grabber.stop()

    def test_invalid_camera_index_fails_cleanly(self) -> None:
        grabber = FrameGrabber(99, 320, 240, backend="dshow")
        started = time.monotonic()
        self.assertFalse(grabber.start())
        self.assertLess(time.monotonic() - started, 15.0)
        self.assertTrue(grabber.error)


class OverlayTests(unittest.TestCase):
    def test_controls_hit_rects_inside_frame(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        rects = draw_controls(
            frame, ControlState(running=False, camera_label="0", resolution=(640, 480), conf=0.35)
        )
        self.assertIn("toggle", rects)
        self.assertIn("exit", rects)
        for x1, y1, x2, y2 in rects.values():
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, 640)
            self.assertLessEqual(y2, 480)


class AsyncDetectorTests(unittest.TestCase):
    def test_single_pending_submission(self) -> None:
        async_detector = AsyncDetector(ColourBallDetector())  # type: ignore[arg-type]
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        try:
            self.assertTrue(async_detector.submit(1, frame))
            self.assertFalse(async_detector.submit(2, frame))
            deadline = time.monotonic() + 3.0
            result = None
            while time.monotonic() < deadline and result is None:
                result = async_detector.poll()
                time.sleep(0.01)
            self.assertIsNotNone(result)
            assert result is not None
            self.assertEqual(result.seq, 1)
        finally:
            async_detector.close()


class HeadlessAppTests(unittest.TestCase):
    def test_headless_run_writes_annotated_video(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video = tmp_path / "clip.mp4"
            out = tmp_path / "annotated.mp4"
            make_video(video, frames=150)
            config = AppConfig(
                model_path=tmp_path / "fake.pt",
                source=str(video),
                width=640,
                height=480,
                headless=True,
                max_frames=40,
                out_video=out,
                camera_fps=60,
                record_fps=30.0,
            )
            app = LiveApp(config, ColourBallDetector())  # type: ignore[arg-type]
            self.assertEqual(app.run(), 0)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 1000)
            self.assertGreaterEqual(app.processed_frames, 40)
            self.assertGreaterEqual(app.detected_frames, 30)

    def test_detection_status_strings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = AppConfig(
                model_path=Path(tmp) / "fake.pt",
                source=0,
                headless=True,
                width=640,
                height=480,
            )
            app = LiveApp(config, ColourBallDetector())  # type: ignore[arg-type]
            app.running = True
            app._last_raw = np.zeros((480, 640, 3), dtype=np.uint8)
            app._last_frame_seq = 6
            now = time.monotonic()
            detection = Detection(100, 100, 140, 140, 0.9, 0, "pickleball")
            app.latest_result = DetectionResult(
                seq=6,
                detections=(detection,),
                inference_ms=10.0,
                completed_at=now,
                frame_shape=(480, 640, 3),
            )
            self.assertEqual(app._status(now), ("PICKLEBALL DETECTED", "detected"))
            app._held = None
            app.latest_result = DetectionResult(
                seq=6,
                detections=(),
                inference_ms=10.0,
                completed_at=now,
                frame_shape=(480, 640, 3),
            )
            self.assertEqual(app._status(now), ("BALL NOT DETECTED", "empty"))
            stale = DetectionResult(
                seq=1,
                detections=(detection,),
                inference_ms=10.0,
                completed_at=now - 5.0,
                frame_shape=(480, 640, 3),
            )
            app.latest_result = stale
            app._held = None
            self.assertEqual(app._status(now), ("BALL NOT DETECTED", "empty"))

    def test_confidence_and_resolution_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = AppConfig(
                model_path=Path(tmp) / "fake.pt", source=0, width=640, height=480
            )
            app = LiveApp(config, ColourBallDetector())  # type: ignore[arg-type]
            app.change_confidence(10.0)
            self.assertEqual(app.conf, 0.95)
            app.change_confidence(-10.0)
            self.assertEqual(app.conf, 0.05)
            first = (app.width, app.height)
            app.cycle_resolution()
            self.assertNotEqual((app.width, app.height), first)
            self.assertGreaterEqual(app.width, 320)

    def test_headless_missing_source_exits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = AppConfig(
                model_path=Path(tmp) / "fake.pt",
                source=str(Path(tmp) / "missing.mp4"),
                width=320,
                height=240,
                headless=True,
            )
            # CLI rejects missing files; the app itself must still return promptly.
            app = LiveApp(config, ColourBallDetector())  # type: ignore[arg-type]
            started = time.monotonic()
            self.assertEqual(app.run(), 0)
            self.assertLess(time.monotonic() - started, 10.0)


if __name__ == "__main__":
    unittest.main()
