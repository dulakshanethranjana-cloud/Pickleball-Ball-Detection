"""YOLO inference wrapper plus a non-blocking background inference worker."""

from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


@dataclass(frozen=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    cls: int
    cls_name: str

    @property
    def center(self) -> tuple[int, int]:
        return (self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)


@dataclass(frozen=True)
class DetectionResult:
    seq: int
    detections: tuple[Detection, ...]
    inference_ms: float
    completed_at: float
    frame_shape: tuple[int, ...]

    @property
    def best(self) -> Detection | None:
        if not self.detections:
            return None
        return max(self.detections, key=lambda d: d.conf)


def resolve_device(device: str) -> str:
    value = (device or "auto").lower()
    if value == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    return device


class PickleballDetector:
    """Single-class (or pickleball-filtered) YOLO detector."""

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 512,
        conf: float = 0.35,
        iou: float = 0.45,
        device: str = "auto",
        max_det: int = 20,
    ) -> None:
        from ultralytics import YOLO  # imported lazily so unit tests can run without it

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model weights not found: {self.model_path}")
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.device = resolve_device(device)
        self.max_det = int(max_det)
        self.model = YOLO(str(self.model_path))
        self.names: dict[int, str] = {
            int(k): str(v) for k, v in (self.model.names or {}).items()
        }
        # Ultralytics can store a single-class model under a generic name ('item');
        # the deployment model is always the pickleball class.
        if len(self.names) == 1:
            (only_id, only_name), = self.names.items()
            lowered = only_name.lower()
            if "pickle" not in lowered and "ball" not in lowered:
                self.names[only_id] = "pickleball"
        self.classes = self._pickleball_classes()
        self.half = self.device.startswith("cuda")
        self._warmed = False
        self.last_inference_ms = 0.0

    def _pickleball_classes(self) -> list[int]:
        names = self.names
        pickle_ids = [i for i, n in names.items() if "pickle" in n.lower()]
        if pickle_ids:
            return pickle_ids
        ball_ids = [i for i, n in names.items() if "ball" in n.lower()]
        if ball_ids:
            return ball_ids
        return sorted(names)

    @property
    def display_name(self) -> str:
        if len(self.classes) == 1:
            return self.names.get(self.classes[0], "pickleball")
        return "pickleball"

    def warmup(self) -> None:
        if self._warmed:
            return
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.detect(dummy, copy_frame=False)
        self._warmed = True

    def detect(self, frame: np.ndarray, copy_frame: bool = True) -> DetectionResult:
        started = time.perf_counter()
        options = dict(
            source=frame if not copy_frame else frame.copy(),
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            classes=self.classes,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
            augment=False,
        )
        if self.half:
            options["half"] = True
        results = self.model.predict(**options)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.last_inference_ms = elapsed_ms
        detections: list[Detection] = []
        shape = tuple(frame.shape)
        if results:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                h, w = frame.shape[:2]
                for (x1, y1, x2, y2), score, cls in zip(xyxy, confs, clss):
                    bx1 = int(max(0, min(w - 1, round(float(x1)))))
                    by1 = int(max(0, min(h - 1, round(float(y1)))))
                    bx2 = int(max(0, min(w - 1, round(float(x2)))))
                    by2 = int(max(0, min(h - 1, round(float(y2)))))
                    if bx2 <= bx1 or by2 <= by1:
                        continue
                    detections.append(
                        Detection(
                            x1=bx1,
                            y1=by1,
                            x2=bx2,
                            y2=by2,
                            conf=float(score),
                            cls=int(cls),
                            cls_name=self.names.get(int(cls), "pickleball"),
                        )
                    )
        detections.sort(key=lambda d: d.conf, reverse=True)
        return DetectionResult(
            seq=0,
            detections=tuple(detections),
            inference_ms=elapsed_ms,
            completed_at=time.monotonic(),
            frame_shape=shape,
        )


class AsyncDetector:
    """Runs inference on the newest frame without ever blocking the UI loop."""

    def __init__(self, detector: PickleballDetector) -> None:
        self.detector = detector
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        self._lock = threading.Lock()
        self._pending = False
        self._latest: DetectionResult | None = None
        self._last_seen_seq = -1
        self._completed_times: deque[float] = deque(maxlen=240)
        self._inference_ms: deque[float] = deque(maxlen=30)
        self._closed = False

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._pending

    def submit(self, seq: int, frame: np.ndarray) -> bool:
        """Queue ``frame`` for inference if the worker is idle."""
        if self._closed or frame is None:
            return False
        with self._lock:
            if self._pending:
                return False
            self._pending = True
            self._executor.submit(self._run, seq, frame.copy())
        return True

    def _run(self, seq: int, frame: np.ndarray) -> None:
        try:
            result = self.detector.detect(frame, copy_frame=False)
            result = DetectionResult(
                seq=seq,
                detections=result.detections,
                inference_ms=result.inference_ms,
                completed_at=result.completed_at,
                frame_shape=result.frame_shape,
            )
            now = time.monotonic()
            with self._lock:
                self._latest = result
                self._completed_times.append(now)
                self._inference_ms.append(result.inference_ms)
        except Exception as exc:  # keep the UI alive if one frame fails
            with self._lock:
                self._error = f"inference error: {exc}"
        finally:
            with self._lock:
                self._pending = False

    def poll(self) -> DetectionResult | None:
        with self._lock:
            if self._latest is None or self._latest.seq == self._last_seen_seq:
                return None
            self._last_seen_seq = self._latest.seq
            return self._latest

    def latest(self) -> DetectionResult | None:
        with self._lock:
            return self._latest

    @property
    def error(self) -> str:
        with self._lock:
            return getattr(self, "_error", "")

    @property
    def processed_fps(self) -> float:
        with self._lock:
            times = list(self._completed_times)
        if len(times) < 2:
            return 0.0
        cutoff = times[-1] - 1.0
        recent = [t for t in times if t >= cutoff]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        return (len(recent) - 1) / span if span > 0 else 0.0

    @property
    def avg_inference_ms(self) -> float:
        with self._lock:
            values = list(self._inference_ms)
        return sum(values) / len(values) if values else self.detector.last_inference_ms

    def reset(self) -> None:
        with self._lock:
            self._latest = None
            self._last_seen_seq = -1
            self._completed_times.clear()
            self._inference_ms.clear()

    def close(self) -> None:
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)
