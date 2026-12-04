"""Wrapper around the existing trained YOLO pickleball model."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ..datatypes import BallDetection


def resolve_device(device: str) -> str:
    value = (device or "auto").lower()
    if value == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    return value


def describe_device(device: str) -> str:
    """Human-readable report of the device actually used for inference."""
    resolved = resolve_device(device)
    if resolved.startswith("cuda"):
        try:
            index = int(resolved.split(":")[-1]) if ":" in resolved else 0
            name = torch.cuda.get_device_name(index)
        except Exception:  # pragma: no cover - driver dependent
            name = "CUDA device"
        detail = f"{name}, CUDA {torch.version.cuda}"
    elif resolved == "mps":
        detail = "Apple Metal (MPS)"
    else:
        reason = "CUDA unavailable" if not torch.cuda.is_available() else "requested CPU"
        detail = f"{reason}; torch threads={torch.get_num_threads()}"
    return f"{device or 'auto'} -> {resolved} [{detail}]"


def _ball_class_ids(names: dict[int, str]) -> list[int]:
    pickle_ids = [i for i, n in names.items() if "pickle" in str(n).lower()]
    if pickle_ids:
        return pickle_ids
    ball_ids = [i for i, n in names.items() if "ball" in str(n).lower()]
    if ball_ids:
        return ball_ids
    return sorted(names)


class BallDetector:
    """Single-class YOLO detector backed by the project's trained weights.

    Inference is serialised with a lock so one instance can safely be shared
    between the two camera pipelines if memory is tight.  Give each pipeline
    its own instance for parallel CPU inference when memory allows.
    """

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 512,
        conf: float = 0.35,
        iou: float = 0.45,
        device: str = "auto",
        max_det: int = 20,
        recovery_conf: float = 0.0,
    ) -> None:
        from ultralytics import YOLO

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO weights not found: {self.model_path}")
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.recovery_conf = max(0.0, float(recovery_conf))
        self.iou = float(iou)
        self.device = resolve_device(device)
        self.max_det = int(max_det)
        self.half = self.device.startswith("cuda")
        self._lock = threading.Lock()
        self.model = YOLO(str(self.model_path))
        self.names: dict[int, str] = {
            int(k): str(v) for k, v in (self.model.names or {}).items()
        }
        self.classes = _ball_class_ids(self.names)
        self._warmed = False
        self.last_inference_ms = 0.0

    @property
    def description(self) -> str:
        if len(self.classes) == 1:
            return self.names.get(self.classes[0], "pickleball")
        return "pickleball"

    def warmup(self) -> None:
        if self._warmed:
            return
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.detect(dummy)
        self._warmed = True

    def detect(self, frame: np.ndarray) -> list[BallDetection]:
        if frame is None or frame.size == 0:
            return []
        started = time.perf_counter()
        inference_conf = (
            min(self.conf, self.recovery_conf)
            if 0.0 < self.recovery_conf < self.conf
            else self.conf
        )
        options = dict(
            source=frame,
            imgsz=self.imgsz,
            conf=inference_conf,
            iou=self.iou,
            classes=self.classes,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
            augment=False,
        )
        if self.half:
            options["half"] = True
        with self._lock:
            results = self.model.predict(**options)
        self.last_inference_ms = (time.perf_counter() - started) * 1000.0
        detections: list[BallDetection] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        h, w = frame.shape[:2]
        for (x1, y1, x2, y2), score in zip(xyxy, confs):
            bx1 = float(max(0.0, min(w - 1.0, x1)))
            by1 = float(max(0.0, min(h - 1.0, y1)))
            bx2 = float(max(0.0, min(w - 1.0, x2)))
            by2 = float(max(0.0, min(h - 1.0, y2)))
            if bx2 - bx1 < 2.0 or by2 - by1 < 2.0:
                continue
            detections.append(
                BallDetection(
                    x1=bx1,
                    y1=by1,
                    x2=bx2,
                    y2=by2,
                    conf=float(score),
                    cls_name=self.description,
                    recovery_only=bool(score < self.conf - 1e-9),
                )
            )
        detections.sort(key=lambda d: d.conf, reverse=True)
        return detections

    def set_confidence(self, conf: float) -> None:
        self.conf = float(conf)


class ColourThresholdBallDetector:
    """HSV colour detector used only for synthetic tests / offline demos.

    It implements the same ``detect`` interface as :class:`BallDetector` and is
    never selected by the production configuration.  The synthetic renderer
    paints the ball in a saturated yellow so this detector can stand in for
    YOLO in deterministic end-to-end tests.
    """

    def __init__(self, hsv_low=(20, 120, 120), hsv_high=(40, 255, 255), min_area: int = 20) -> None:
        self.hsv_low = np.array(hsv_low, dtype=np.uint8)
        self.hsv_high = np.array(hsv_high, dtype=np.uint8)
        self.min_area = int(min_area)
        self.last_inference_ms = 0.0
        self.names = {0: "pickleball"}
        self.classes = [0]

    def warmup(self) -> None:
        return None

    def detect(self, frame: np.ndarray) -> list[BallDetection]:
        import cv2

        if frame is None or frame.size == 0:
            return []
        started = time.perf_counter()
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_low, self.hsv_high)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[BallDetection] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < 2 or h < 2:
                continue
            detections.append(
                BallDetection(
                    float(x),
                    float(y),
                    float(x + w),
                    float(y + h),
                    conf=0.99,
                    cls_name="pickleball",
                )
            )
        detections.sort(key=lambda d: d.conf, reverse=True)
        self.last_inference_ms = (time.perf_counter() - started) * 1000.0
        return detections
