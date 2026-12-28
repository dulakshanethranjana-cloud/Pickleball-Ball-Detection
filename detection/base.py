"""Detection data types and the shared Ultralytics detector adapter.

Both existing trained ball-detection models are Ultralytics detection
checkpoints, so the loading/inference code is shared and the two model files
(detector_1.py = YOLOv8n-ball, detector_2.py = YOLO11n-ball) only declare their
own identity. Weights are never modified or re-exported.
"""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from hardware import is_cuda_device, ultralytics_device_arg

os.environ.setdefault("YOLO_VERBOSE", "False")


class DetectorError(RuntimeError):
    """Raised when a detector cannot be loaded or run."""


@dataclass
class Detection:
    cx: float
    cy: float
    w: float
    h: float
    score: float
    class_name: str = "ball"

    @property
    def x1(self) -> float:
        return self.cx - self.w / 2.0

    @property
    def y1(self) -> float:
        return self.cy - self.h / 2.0

    @property
    def x2(self) -> float:
        return self.cx + self.w / 2.0

    @property
    def y2(self) -> float:
        return self.cy + self.h / 2.0

    @property
    def size(self) -> float:
        return max(self.w, self.h, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DetectorBase:
    model_id: str = "base"
    display_name: str = "base"
    architecture: str = ""
    # Measured, evidence-backed caveats about this model on this project's footage.
    # Surfaced in info() and printed at pipeline init so a run is never mistaken for
    # a capability measurement it is not. Empty string = no known limitation.
    known_limitation: str = ""
    # What the checkpoint actually is (provenance label), e.g. a smoke artifact.
    checkpoint_kind: str = ""

    def __init__(self, checkpoint: str | Path, *, imgsz: int = 640, conf: float = 0.25,
                 iou: float = 0.45, max_detections: int = 5, device: str = "cpu",
                 class_names: tuple[str, ...] = ("ball",), expected_sha256: str | None = None):
        self.checkpoint = Path(checkpoint)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.max_detections = int(max_detections)
        self.device = device
        # device selection bookkeeping (filled by detection_manager.build_detector)
        self.device_requested: str | None = None
        self.device_fallback = False
        self.device_reason = ""
        self.device_selection: dict[str, Any] = {}
        self.class_names = tuple(class_names)
        self.expected_sha256 = expected_sha256
        self._model = None
        self.load_seconds = 0.0
        self.load_sha256 = ""
        self.last_inference_ms = 0.0
        self.inference_calls = 0
        self.inference_failures = 0

    # -- model identity ------------------------------------------------------
    def file_sha256(self) -> str:
        h = hashlib.sha256()
        with self.checkpoint.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def load(self) -> "DetectorBase":
        if not self.checkpoint.is_file():
            raise DetectorError(
                f"[{self.model_id}] checkpoint not found: {self.checkpoint}. "
                "Restore the original trained weights file listed in "
                "models/ball_detection/WEIGHTS_MANIFEST.json."
            )
        self.load_sha256 = self.file_sha256()
        if self.expected_sha256 and self.load_sha256 != self.expected_sha256:
            raise DetectorError(
                f"[{self.model_id}] weight integrity check failed for {self.checkpoint.name}: "
                f"sha256 {self.load_sha256} != expected {self.expected_sha256}. "
                "The original trained weights must not be modified."
            )
        try:
            from ultralytics import YOLO  # imported lazily: heavy dependency
        except Exception as exc:  # pragma: no cover - environment dependent
            raise DetectorError(
                f"[{self.model_id}] dependency missing: ultralytics is required to load "
                f"{self.checkpoint.name} ({type(exc).__name__}: {exc}). Run: pip install ultralytics"
            ) from exc
        t0 = time.perf_counter()
        temp_dir = None
        try:
            load_path = self.checkpoint
            if self.checkpoint.suffix.lower() != ".pt":
                # `best.zip` is a PyTorch zip-serialised checkpoint; Ultralytics dispatches on
                # the file suffix, so load an unmodified temporary copy that carries `.pt`.
                import shutil
                import tempfile
                temp_dir = tempfile.mkdtemp(prefix="pickleball_ckpt_")
                load_path = Path(temp_dir) / (self.checkpoint.name + ".pt")
                shutil.copyfile(self.checkpoint, load_path)
            try:
                self._model = YOLO(str(load_path), task="detect")
            finally:
                if temp_dir is not None:
                    import shutil
                    shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception as exc:
            raise DetectorError(
                f"[{self.model_id}] failed to load checkpoint {self.checkpoint}: {exc}"
            ) from exc
        self.load_seconds = time.perf_counter() - t0
        return self

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def names(self) -> dict[int, str]:
        if self._model is None:
            return {}
        return dict(getattr(self._model, "names", {}) or {})

    def parameter_count(self) -> int:
        if self._model is None:
            return 0
        try:
            return int(sum(p.numel() for p in self._model.model.parameters()))
        except Exception:
            return 0

    def info(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "display_name": self.display_name,
            "architecture": self.architecture,
            "checkpoint": str(self.checkpoint),
            "sha256": self.load_sha256 or None,
            "expected_sha256": self.expected_sha256,
            "names": self.names(),
            "parameters": self.parameter_count(),
            "class_names_filter": list(self.class_names),
            "imgsz": self.imgsz,
            "conf": self.conf,
            "iou": self.iou,
            "max_detections": self.max_detections,
            "device": self.device,
            "device_requested": self.device_requested,
            "device_fallback": bool(self.device_fallback),
            "device_reason": self.device_reason,
            "load_seconds": round(self.load_seconds, 3),
            "ultralytics_version": self._ultralytics_version(),
            # uniform across every registered detector so reports can compare them directly
            "output_kind": "bbox",
            "frame_stack": 1,
            "input_size": [int(self.imgsz), int(self.imgsz)],
            "box_source": "network",
            "licence": getattr(self, "licence", None),
            "known_limitation": self.known_limitation,
            "checkpoint_kind": self.checkpoint_kind,
        }

    @staticmethod
    def _ultralytics_version() -> str | None:
        try:
            import ultralytics
            return getattr(ultralytics, "__version__", None)
        except Exception:
            return None

    # -- inference -----------------------------------------------------------
    def _cuda_active(self) -> bool:
        return is_cuda_device(self.device)

    def _fallback_to_cpu(self, exc: BaseException) -> bool:
        """Switch this detector to CPU after a CUDA error. Returns True if it switched.

        Called at most once per detector: after the switch `_cuda_active()` is False,
        so a second failure is handled by the normal per-frame error path.
        """
        if not self._cuda_active():
            return False
        reason = f"{type(exc).__name__}: {exc}"
        self.device = "cpu"
        self.device_fallback = True
        self.device_reason = f"CUDA error at inference ({reason}) -> switched to CPU"
        for attr in ("_net", "_model"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.to("cpu")
                except Exception:  # noqa: BLE001 - best effort; predict(device='cpu') will also retry
                    pass
        try:
            print(f"[warn] [{self.model_id}] CUDA failed ({reason[:160]}); falling back to CPU")
        except Exception:  # noqa: BLE001 - printing must never break detection
            pass
        return True

    def _run_predict(self, frame):
        return self._model.predict(
            source=frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
            max_det=self.max_detections, device=ultralytics_device_arg(self.device),
            verbose=False,
        )

    def detect(self, frame, camera_id: str | None = None) -> list[Detection]:
        """Run detection on one BGR frame. Never raises for a single bad frame.

        `camera_id` is unused by the stateless Ultralytics adapters but is part of the
        shared contract so temporal models (TrackNet/WASB) can reset their frame stack
        when the pipeline switches between the two camera feeds.
        """
        if self._model is None:
            raise DetectorError(f"[{self.model_id}] model is not loaded")
        if frame is None or getattr(frame, "size", 0) == 0:
            return []
        t0 = time.perf_counter()
        try:
            results = self._run_predict(frame)
        except Exception as exc:  # noqa: BLE001
            if not self._fallback_to_cpu(exc):
                self.inference_failures += 1
                self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
                return []
            try:
                results = self._run_predict(frame)
            except Exception:  # noqa: BLE001
                self.inference_failures += 1
                self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
                return []
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        self.inference_calls += 1
        return self._parse(results)

    def _parse(self, results) -> list[Detection]:
        out: list[Detection] = []
        if not results:
            return out
        names = self.names()
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), score, cls_idx in zip(xyxy, confs, classes):
            cname = str(names.get(int(cls_idx), cls_idx))
            if self.class_names and cname not in self.class_names:
                continue
            w = float(x2 - x1)
            h = float(y2 - y1)
            if w <= 0 or h <= 0:
                continue
            out.append(Detection(cx=float((x1 + x2) / 2.0), cy=float((y1 + y2) / 2.0),
                                 w=w, h=h, score=float(score), class_name=cname))
        out.sort(key=lambda d: d.score, reverse=True)
        return out[: self.max_detections]

    def warmup(self) -> None:
        import numpy as np
        self.detect(np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8))

    def unload(self) -> None:
        """Drop the model reference so it can be garbage-collected."""
        self._model = None
