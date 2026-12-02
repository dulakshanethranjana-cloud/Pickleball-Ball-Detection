"""YOLO segmentation wrapper for the five pickleball court-line classes.

The model is intentionally separate from the trained pickleball detector: court
lines change far less often than the ball, so this module is built to be called
rarely (at calibration time or every N frames) and its output cached.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..detection.ball_detector import resolve_device

COURT_LINE_CLASSES: tuple[str, ...] = (
    "baseline",
    "sideline",
    "kitchen_line",
    "centerline",
    "other_court_line",
)
OUTER_CLASSES = (0, 1)
INTERNAL_CLASSES = (2, 3)
_CLASS_ALIASES = {
    "baseline": 0,
    "base_line": 0,
    "back_line": 0,
    "sideline": 1,
    "side_line": 1,
    "kitchen": 2,
    "kitchen_line": 2,
    "nvz": 2,
    "non_volley_line": 2,
    "centerline": 3,
    "center_line": 3,
    "other": 4,
    "other_court_line": 4,
    "court_line": 4,
}


def canonical_class_id(name: str, raw_id: int) -> int:
    key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    if key in _CLASS_ALIASES:
        return _CLASS_ALIASES[key]
    if 0 <= int(raw_id) < len(COURT_LINE_CLASSES):
        return int(raw_id)
    return 4


@dataclass
class LinePrediction:
    class_id: int
    class_name: str
    confidence: float
    polygon: Optional[np.ndarray]  # (N, 2) pixels, from masks.xy
    area_px: float
    bbox: tuple[float, float, float, float]

    def as_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "class": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "area_px": int(self.area_px),
            "bbox": [round(float(v), 1) for v in self.bbox],
        }


@dataclass
class CourtLineSegmentation:
    lines: list[LinePrediction] = field(default_factory=list)
    class_masks: dict[int, np.ndarray] = field(default_factory=dict)
    image_shape: tuple[int, int] = (0, 0)
    inference_ms: float = 0.0
    model_path: str = ""
    imgsz: int = 0

    def by_class(self, class_id: int) -> list[LinePrediction]:
        return [line for line in self.lines if line.class_id == class_id]

    def counts(self) -> dict[str, int]:
        counts = {name: 0 for name in COURT_LINE_CLASSES}
        for line in self.lines:
            counts[line.class_name] += 1
        return counts

    @property
    def empty(self) -> bool:
        return not self.lines

    def as_dict(self) -> dict:
        return {
            "model": self.model_path,
            "imgsz": self.imgsz,
            "inference_ms": round(self.inference_ms, 2),
            "detections": len(self.lines),
            "counts": self.counts(),
            "lines": [line.as_dict() for line in self.lines],
        }


class CourtLineSegmenter:
    """Runs a YOLOv8/YOLO11 instance-segmentation model on one frame."""

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.7,
        device: str = "auto",
        max_det: int = 40,
        retina_masks: bool = True,
        mask_alpha: int = 255,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "ultralytics is required for court-line segmentation; "
                "install it with 'pip install ultralytics'"
            ) from exc

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"court-line weights not found: {self.model_path}")
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.device = resolve_device(device)
        self.max_det = int(max_det)
        self.retina_masks = bool(retina_masks)
        self.mask_alpha = int(max(1, min(255, mask_alpha)))
        self.half = self.device.startswith("cuda")
        self._lock = threading.Lock()
        self.model = YOLO(str(self.model_path))
        raw_names = {int(k): str(v) for k, v in (self.model.names or {}).items()}
        self.class_map = {
            raw_id: canonical_class_id(name, raw_id) for raw_id, name in raw_names.items()
        }
        self.names = {cid: COURT_LINE_CLASSES[cid] for cid in set(self.class_map.values())}
        self.classes = sorted(self.names)
        self._warmed = False
        self.last_inference_ms = 0.0

    def warmup(self) -> None:
        if self._warmed:
            return
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.predict(dummy)
        self._warmed = True

    def predict(
        self,
        frame: np.ndarray,
        conf: Optional[float] = None,
        imgsz: Optional[int] = None,
    ) -> CourtLineSegmentation:
        if frame is None or frame.size == 0:
            return CourtLineSegmentation(model_path=str(self.model_path))
        started = time.perf_counter()
        height, width = frame.shape[:2]
        options = dict(
            source=frame,
            imgsz=int(imgsz or self.imgsz),
            conf=float(self.conf if conf is None else conf),
            iou=self.iou,
            max_det=self.max_det,
            device=self.device,
            retina_masks=self.retina_masks,
            verbose=False,
            augment=False,
        )
        if self.half:
            options["half"] = True
        with self._lock:
            results = self.model.predict(**options)
        elapsed = (time.perf_counter() - started) * 1000.0
        self.last_inference_ms = elapsed

        segmentation = CourtLineSegmentation(
            image_shape=(height, width),
            inference_ms=elapsed,
            model_path=str(self.model_path),
            imgsz=int(options["imgsz"]),
        )
        if not results:
            return segmentation
        result = results[0]
        masks = getattr(result, "masks", None)
        boxes = getattr(result, "boxes", None)
        if masks is None or boxes is None or len(boxes) == 0:
            return segmentation

        try:
            polygons = masks.xy if masks.xy is not None else []
        except Exception:  # pragma: no cover - defensive for odd ultralytics versions
            polygons = []
        mask_data = masks.data
        if mask_data is not None:
            mask_data = mask_data.cpu().numpy()
        else:  # pragma: no cover - masks without data should not happen
            mask_data = np.zeros((0, 1, 1), dtype=np.float32)
        classes = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()

        for index, (raw_id, score, box) in enumerate(zip(classes, confidences, xyxy)):
            class_id = self.class_map.get(int(raw_id), canonical_class_id(str(raw_id), int(raw_id)))
            polygon = None
            if index < len(polygons):
                candidate = np.asarray(polygons[index], dtype=np.float64).reshape(-1, 2)
                if len(candidate) >= 3:
                    polygon = candidate
            mask = None
            if index < len(mask_data):
                mask = mask_data[index]
                if mask.shape[:2] != (height, width):
                    mask = cv2.resize(
                        mask.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST
                    )
                mask = (mask > 0.5).astype(np.uint8) * self.mask_alpha
                existing = segmentation.class_masks.get(class_id)
                if existing is None:
                    segmentation.class_masks[class_id] = mask
                else:
                    segmentation.class_masks[class_id] = np.maximum(existing, mask)
                area_px = float(np.count_nonzero(mask))
            else:
                area_px = 0.0
            x1, y1, x2, y2 = [float(v) for v in box]
            segmentation.lines.append(
                LinePrediction(
                    class_id=class_id,
                    class_name=COURT_LINE_CLASSES[class_id],
                    confidence=float(score),
                    polygon=polygon,
                    area_px=area_px,
                    bbox=(
                        max(0.0, x1),
                        max(0.0, y1),
                        min(float(width - 1), x2),
                        min(float(height - 1), y2),
                    ),
                )
            )
        segmentation.lines.sort(key=lambda item: (item.class_id, -item.confidence))
        return segmentation

    def set_confidence(self, conf: float) -> None:
        self.conf = float(conf)

    def draw(
        self,
        frame: np.ndarray,
        segmentation: CourtLineSegmentation,
        alpha: float = 0.45,
    ) -> np.ndarray:
        return draw_segmentation(frame, segmentation, alpha=alpha)


def _class_color(class_id: int) -> tuple[int, int, int]:
    return {
        0: (0, 0, 255),
        1: (0, 200, 0),
        2: (255, 128, 0),
        3: (0, 255, 255),
        4: (255, 0, 255),
    }.get(class_id, (255, 255, 255))


def draw_segmentation(
    frame: np.ndarray,
    segmentation: CourtLineSegmentation,
    alpha: float = 0.45,
) -> np.ndarray:
    canvas = frame.copy()
    overlay = frame.copy()
    for class_id, mask in segmentation.class_masks.items():
        color = _class_color(class_id)
        overlay[mask > 0] = color
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, 2)
    canvas = cv2.addWeighted(overlay, float(alpha), canvas, 1.0 - float(alpha), 0)
    y = 22
    for class_id, name in enumerate(COURT_LINE_CLASSES):
        if class_id in segmentation.class_masks:
            cv2.putText(
                canvas,
                name,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                _class_color(class_id),
                2,
                cv2.LINE_AA,
            )
            y += 22
    return canvas
