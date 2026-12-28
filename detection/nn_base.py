"""Shared adapter base for the non-Ultralytics ball detectors.

TrackNetV3, TrackNetV4, WASB-SBDT and DEIMv2 are not Ultralytics checkpoints, so
they cannot use `DetectorBase.load()`/`detect()`. This module keeps the exact
public contract the pipeline relies on (`info()`, `warmup()`, `detect(frame)`,
`unload()`, timing counters) while leaving the architecture code of each model
untouched: the official implementations are vendored under
`models/ball_detection/<Model>/third_party/` and loaded from there.

Two facts every subclass must respect:
  * centre-only heatmap models (TrackNet/WASB) localise a point, not a box. The
    bounding box handed to the trackers is SYNTHESISED from `heatmap_box_frac`
    (a fixed fraction of the frame width) and is reported as such in `info()`.
  * temporal models keep a frame stack PER CAMERA. One detector instance is shared
    by both cameras, so each camera id gets its own window; frames from two
    different views are never stacked together, and neither view loses its motion
    history to the other view's frames.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .base import Detection, DetectorBase, DetectorError


def peak_from_heatmap(heatmap: np.ndarray) -> tuple[int, int, float]:
    """Return (x, y, value) of the argmax of a 2-D heatmap."""
    hm = np.asarray(heatmap)
    if hm.ndim == 3:
        hm = hm.max(axis=0)
    flat = int(np.argmax(hm))
    y, x = divmod(flat, hm.shape[1])
    return x, y, float(hm[y, x])


def load_vendored_module(path: Path, module_name: str):
    """Import a Python module from a vendored third-party file (official code, unmodified)."""
    src = Path(path)
    if not src.is_file():
        raise DetectorError(
            f"official model source not found: {src}. Restore the vendored third_party "
            "directory of this model (see models/ball_detection/WEIGHTS_MANIFEST.json)."
        )
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, str(src))
    if spec is None or spec.loader is None:
        raise DetectorError(f"cannot import module from {src}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise DetectorError(f"failed to import official model source {src}: {exc}") from exc
    return mod


def model_root_for(checkpoint: str | Path) -> Path:
    """`.../<Model>/checkpoints/best.pt` -> `.../<Model>` (weights stay next to their code)."""
    p = Path(checkpoint).resolve()
    for parent in p.parents:
        if (parent / "third_party").is_dir() or (parent / "model").is_dir():
            return parent
    return p.parent


class NeuralDetectorBase(DetectorBase):
    """Contract-compatible base for torch/cv2 detectors that are not Ultralytics models."""

    output_kind: str = "bbox"          # "bbox" | "heatmap"
    frame_stack: int = 1
    input_size: tuple[int, int] = (640, 640)   # (width, height) the network consumes
    heatmap_box_frac: float = 0.01    # synthesised box side = frac * frame width (centre-only models)
    max_camera_keys: int = 8          # bounded per-camera state; the pipeline uses two

    def __init__(self, checkpoint: str | Path, *, threshold: float = 0.5, threads: int | None = None,
                 heatmap_box_frac: float | None = None, **kwargs: Any):
        super().__init__(checkpoint, **kwargs)
        self.threshold = float(threshold)
        self.threads = int(threads) if threads else None
        if heatmap_box_frac is not None:
            self.heatmap_box_frac = float(heatmap_box_frac)
        self._net = None
        self._stacks: dict[str, list[np.ndarray]] = {}
        self.provenance = "unknown"
        self.trained_on = "unknown"
        self.licence = "unknown"

    # -- lifecycle -----------------------------------------------------------
    def _verify_checkpoint(self) -> Path:
        if not self.checkpoint.is_file():
            raise DetectorError(
                f"[{self.model_id}] checkpoint not found: {self.checkpoint}. "
                "Restore the original weights listed in models/ball_detection/WEIGHTS_MANIFEST.json."
            )
        self.load_sha256 = self.file_sha256()
        if self.expected_sha256 and self.load_sha256 != self.expected_sha256:
            raise DetectorError(
                f"[{self.model_id}] weight integrity check failed for {self.checkpoint.name}: "
                f"sha256 {self.load_sha256} != expected {self.expected_sha256}. "
                "The original trained weights must not be modified."
            )
        return self.checkpoint

    def _build_net(self) -> Any:
        """Subclass hook: construct + load the official network from the checkpoint."""
        raise NotImplementedError

    def load(self) -> "NeuralDetectorBase":
        self._verify_checkpoint()
        if self.threads:
            try:
                import torch
                torch.set_num_threads(self.threads)
            except Exception:  # noqa: BLE001 - torch absent is reported by _build_net
                pass
        t0 = time.perf_counter()
        try:
            self._net = self._build_net()
        except DetectorError:
            raise
        except Exception as exc:
            raise DetectorError(f"[{self.model_id}] could not initialise detector: {exc}") from exc
        self.load_seconds = time.perf_counter() - t0
        self.reset_temporal()
        return self

    @staticmethod
    def _ultralytics_version() -> str | None:
        return None      # TrackNet/WASB/DEIMv2 detectors do not use Ultralytics

    @property
    def loaded(self) -> bool:
        return self._net is not None

    def parameter_count(self) -> int:
        if self._net is None:
            return 0
        try:
            return int(sum(p.numel() for p in self._net.parameters()))
        except Exception:  # noqa: BLE001
            return 0

    def info(self) -> dict[str, Any]:
        info = super().info()
        info.update({
            "output_kind": self.output_kind,
            "frame_stack": self.frame_stack,
            "input_size": [int(self.input_size[0]), int(self.input_size[1])],
            "threshold": self.threshold,
            "box_source": ("network" if self.output_kind == "bbox" else
                           f"synthesised ({self.heatmap_box_frac:.3f} x frame width; the model "
                           "localises a centre only)"),
            "parameters": self.parameter_count(),
            "provenance": self.provenance,
            "trained_on": self.trained_on,
            "licence": self.licence,
            "names": {},
        })
        return info

    # -- inference -----------------------------------------------------------
    def reset_temporal(self) -> None:
        """Drop every per-camera frame window (scene change, camera loss, end of warm-up)."""
        self._stacks.clear()

    def _temporal_stack(self, frame: np.ndarray, camera_id: str | None = None) -> list[np.ndarray]:
        n = max(1, int(self.frame_stack))
        key = camera_id or "__default__"
        stack = self._stacks.get(key)
        if stack is None:
            while len(self._stacks) >= self.max_camera_keys:
                self._stacks.pop(next(iter(self._stacks)))
            stack = self._stacks[key] = []
        stack.append(frame)
        while len(stack) < n:
            stack.insert(0, frame)
        del stack[:-n]
        return list(stack)

    def detect(self, frame, camera_id: str | None = None) -> list[Detection]:
        """Run detection on one BGR frame. Never raises for a single bad frame."""
        if self._net is None:
            raise DetectorError(f"[{self.model_id}] model is not loaded")
        if frame is None or getattr(frame, "size", 0) == 0:
            return []
        t0 = time.perf_counter()
        stack = self._temporal_stack(frame, camera_id)
        try:
            raw = self._infer(stack, camera_id)
        except Exception as exc:  # noqa: BLE001
            if not self._fallback_to_cpu(exc):
                self.inference_failures += 1
                self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
                return []
            # same frame window (do not advance the temporal stack twice); net was moved to CPU
            try:
                raw = self._infer(stack, camera_id)
            except Exception:  # noqa: BLE001
                self.inference_failures += 1
                self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
                return []
        try:
            dets = self._to_detections(raw, (int(frame.shape[0]), int(frame.shape[1])))
        except Exception:  # noqa: BLE001
            self.inference_failures += 1
            self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
            return []
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        self.inference_calls += 1
        return dets[: self.max_detections]

    def _infer(self, stack: list[np.ndarray], camera_id: str | None = None) -> Any:
        raise NotImplementedError

    def _to_detections(self, raw: Any, frame_shape: tuple[int, int]) -> list[Detection]:
        raise NotImplementedError

    def warmup(self) -> None:
        if self._net is None:
            return
        w, h = int(self.input_size[0]), int(self.input_size[1])
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        self.detect(dummy, camera_id="warmup")
        self.reset_temporal()

    def unload(self) -> None:
        self._net = None
        self._stacks.clear()

    # -- helpers for heatmap models -----------------------------------------
    def _peak_detection(self, heatmap: np.ndarray, frame_shape: tuple[int, int]) -> list[Detection]:
        """Turn the current-frame heatmap into one Detection (or nothing below threshold)."""
        h, w = frame_shape
        px, py, score = peak_from_heatmap(heatmap)
        if score < self.threshold:
            return []
        sx, sy = self._heatmap_to_source(px, py, (w, h))
        box = float(max(6.0, self.heatmap_box_frac * w))
        return [Detection(cx=float(sx), cy=float(sy), w=box, h=box, score=float(score), class_name="ball")]

    def _heatmap_to_source(self, px: float, py: float, source_wh: tuple[int, int]) -> tuple[float, float]:
        """Map network-space peak to source pixels (direct resize; subclasses refine if needed)."""
        w, h = source_wh
        iw, ih = self.input_size
        return float(np.clip(px * (w / iw), 0, w - 1)), float(np.clip(py * (h / ih), 0, h - 1))