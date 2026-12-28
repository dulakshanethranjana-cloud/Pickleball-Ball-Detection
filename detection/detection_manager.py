"""Central model registry and config-driven detector construction.

The application never hardcodes which model file to load: the config selects a
model id and the manager verifies the file, its integrity (SHA-256) and its
dependencies before loading. One detector instance is shared by both camera feeds
so the model is held in memory once; temporal models are told which camera a
frame came from and reset their frame stack when it changes.

Registered ball detection models (the five required by the project, plus the two
original Ultralytics checkpoints kept as optional baselines):

    tracknetv3     TrackNetV3   heatmap, 8-frame stack   (pickleball fine-tune + official badminton)
    tracknetv4     TrackNetV4   heatmap, 3-frame stack   (NO published weights -> unavailable)
    yolo26n        YOLO26n      bbox, Ultralytics        (pickleball fine-tune + official COCO)
    wasb_sbdt      WASB-SBDT    heatmap, 3-frame stack   (5 official sport weights, none pickleball)
    deimv2         DEIMv2       bbox, official engine    (official COCO ATTO weights, non-commercial)
    yolov8n_ball   YOLOv8n-ball bbox, Ultralytics        (optional baseline, original best.zip)
    yolo11n_ball   YOLO11n-ball bbox, Ultralytics        (optional baseline, pickleball_ball_best.pt)
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from hardware import CPU_DEVICE, apply_cpu_threads, resolve_device

from .base import DetectorBase, DetectorError
from . import (detector_1, detector_2, detector_deimv2, detector_tracknetv3,
               detector_tracknetv4, detector_wasb_sbdt, detector_yolo26n)

# config keys consumed by every detector; anything else is passed through to the
# model-specific constructor (threshold, threads, heatmap_box_frac, model_type, ...)
COMMON_KEYS = ("checkpoint", "expected_sha256", "imgsz", "conf_threshold", "iou_threshold",
               "max_detections", "device", "classes", "cpu_threads")

REGISTRY: dict[str, dict[str, Any]] = {
    detector_tracknetv3.MODEL_ID: {
        "model_id": detector_tracknetv3.MODEL_ID,
        "display_name": detector_tracknetv3.DISPLAY_NAME,
        "short_name": detector_tracknetv3.SHORT_NAME,
        "original_filename": detector_tracknetv3.ORIGINAL_FILENAME,
        "checkpoint_rel": detector_tracknetv3.CHECKPOINT_REL,
        "architecture": detector_tracknetv3.ARCHITECTURE,
        "sha256": detector_tracknetv3.SHA256,
        "class": detector_tracknetv3.TrackNetV3Detector,
        "output_kind": detector_tracknetv3.TrackNetV3Detector.output_kind,
        "licence": detector_tracknetv3.LICENCE,
        "weights_available": True,
        "alternatives": {"official_badminton": "models/ball_detection/TrackNetV3/pretrained/TrackNet_best.pt"},
    },
    detector_tracknetv4.MODEL_ID: {
        "model_id": detector_tracknetv4.MODEL_ID,
        "display_name": detector_tracknetv4.DISPLAY_NAME,
        "short_name": detector_tracknetv4.SHORT_NAME,
        "original_filename": detector_tracknetv4.ORIGINAL_FILENAME,
        "checkpoint_rel": detector_tracknetv4.CHECKPOINT_REL,
        "architecture": detector_tracknetv4.ARCHITECTURE,
        "sha256": detector_tracknetv4.SHA256,
        "class": detector_tracknetv4.TrackNetV4Detector,
        "output_kind": detector_tracknetv4.TrackNetV4Detector.output_kind,
        "licence": detector_tracknetv4.LICENCE,
        # The official repository publishes no checkpoint. The file below is this
        # project's own 1-epoch/8-sample CPU smoke test: it loads strictly into the
        # PyTorch port and runs, but its output is input-independent, so it cannot
        # localise a ball. Available != functional; see known_limitation.
        "weights_available": True,
        "checkpoint_kind": detector_tracknetv4.CHECKPOINT_KIND,
        "known_limitation": detector_tracknetv4.KNOWN_LIMITATION,
        "alternatives": {},
    },
    detector_yolo26n.MODEL_ID: {
        "model_id": detector_yolo26n.MODEL_ID,
        "display_name": detector_yolo26n.DISPLAY_NAME,
        "short_name": detector_yolo26n.SHORT_NAME,
        "original_filename": detector_yolo26n.ORIGINAL_FILENAME,
        "checkpoint_rel": detector_yolo26n.CHECKPOINT_REL,
        "architecture": detector_yolo26n.ARCHITECTURE,
        "sha256": detector_yolo26n.SHA256,
        "class": detector_yolo26n.YOLO26nDetector,
        "output_kind": "bbox",
        "licence": detector_yolo26n.LICENCE,
        "weights_available": True,
        "alternatives": {"coco_pretrained": detector_yolo26n.PRETRAINED_REL},
    },
    detector_wasb_sbdt.MODEL_ID: {
        "model_id": detector_wasb_sbdt.MODEL_ID,
        "display_name": detector_wasb_sbdt.DISPLAY_NAME,
        "short_name": detector_wasb_sbdt.SHORT_NAME,
        "original_filename": detector_wasb_sbdt.ORIGINAL_FILENAME,
        "checkpoint_rel": detector_wasb_sbdt.CHECKPOINT_REL,
        "architecture": detector_wasb_sbdt.ARCHITECTURE,
        "sha256": detector_wasb_sbdt.SHA256,
        "class": detector_wasb_sbdt.WasbSbdtDetector,
        "output_kind": detector_wasb_sbdt.WasbSbdtDetector.output_kind,
        "licence": detector_wasb_sbdt.LICENCE,
        "weights_available": True,
        "alternatives": {s: f"models/ball_detection/WASB_SBDT/pretrained/wasb_{s}_best.pth.tar"
                         for s in detector_wasb_sbdt.SPORTS},
    },
    detector_deimv2.MODEL_ID: {
        "model_id": detector_deimv2.MODEL_ID,
        "display_name": detector_deimv2.DISPLAY_NAME,
        "short_name": detector_deimv2.SHORT_NAME,
        "original_filename": detector_deimv2.ORIGINAL_FILENAME,
        "checkpoint_rel": detector_deimv2.CHECKPOINT_REL,
        "architecture": detector_deimv2.ARCHITECTURE,
        "sha256": detector_deimv2.SHA256,
        "class": detector_deimv2.DEIMv2Detector,
        "output_kind": "bbox",
        "licence": detector_deimv2.LICENCE,
        "weights_available": True,
        "known_limitation": detector_deimv2.DEIMv2Detector.known_limitation,
        "alternatives": {"torch_init": "models/ball_detection/DEIMv2/training/pretrained_init/"
                                       "DEIMv2_HGNetv2_ATTO_COCO_torch.pth"},
    },
    detector_1.MODEL_ID: {
        "model_id": detector_1.MODEL_ID,
        "display_name": detector_1.DISPLAY_NAME,
        "short_name": detector_1.SHORT_NAME,
        "original_filename": detector_1.ORIGINAL_FILENAME,
        "checkpoint_rel": detector_1.CHECKPOINT_REL,
        "architecture": detector_1.ARCHITECTURE,
        "sha256": detector_1.SHA256,
        "class": detector_1.YOLOv8nBallDetector,
        "output_kind": "bbox",
        "licence": "Ultralytics YOLOv8n weights (AGPL-3.0); training data per source dataset",
        "weights_available": True,
        "alternatives": {},
        "role": "optional baseline",
    },
    detector_2.MODEL_ID: {
        "model_id": detector_2.MODEL_ID,
        "display_name": detector_2.DISPLAY_NAME,
        "short_name": detector_2.SHORT_NAME,
        "original_filename": detector_2.ORIGINAL_FILENAME,
        "checkpoint_rel": detector_2.CHECKPOINT_REL,
        "architecture": detector_2.ARCHITECTURE,
        "sha256": detector_2.SHA256,
        "class": detector_2.YOLO11nBallDetector,
        "output_kind": "bbox",
        "licence": "Ultralytics YOLO11n weights (AGPL-3.0); training data per source dataset",
        "weights_available": True,
        "alternatives": {},
        "role": "optional baseline",
    },
}


def available_models() -> dict[str, dict[str, Any]]:
    return {k: {kk: vv for kk, vv in v.items() if kk != "class"} for k, v in REGISTRY.items()}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_weights(project_root: Path) -> list[dict[str, Any]]:
    """Return availability + integrity status for every registered model."""
    report = []
    for mid, spec in REGISTRY.items():
        path = Path(project_root) / spec["checkpoint_rel"]
        entry: dict[str, Any] = {"model_id": mid, "display_name": spec["display_name"],
                                 "checkpoint": str(path), "exists": path.is_file(),
                                 "weights_available": bool(spec.get("weights_available", True)),
                                 "licence": spec.get("licence", "unknown"),
                                 "output_kind": spec.get("output_kind", "bbox"),
                                 "checkpoint_kind": spec.get("checkpoint_kind", ""),
                                 "known_limitation": spec.get("known_limitation", "")}
        if not entry["weights_available"]:
            entry["sha256_ok"] = None          # nothing to hash: no weights are published
            entry["missing_files"] = list(spec.get("missing_files", []))
            report.append(entry)
            continue
        if path.is_file():
            sha = _sha256_file(path)
            entry.update({"bytes": path.stat().st_size, "sha256": sha,
                          "sha256_ok": (not spec["sha256"]) or sha == spec["sha256"]})
        else:
            entry["sha256_ok"] = False
        report.append(entry)
    return report


def build_detector(config: dict, project_root: Path) -> DetectorBase:
    """Instantiate and load the detector selected in `config['detection']`."""
    det_cfg = dict(config.get("detection") or {})
    model_id = det_cfg.get("model", detector_1.MODEL_ID)
    if model_id not in REGISTRY:
        raise DetectorError(
            f"unknown detection model id {model_id!r}; registered models: {sorted(REGISTRY)}"
        )
    spec = REGISTRY[model_id]
    merged = {k: v for k, v in det_cfg.items() if k not in ("model", "models")}
    merged.update((det_cfg.get("models") or {}).get(model_id) or {})

    checkpoint = merged.get("checkpoint") or spec["checkpoint_rel"]
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path(project_root) / checkpoint_path
    if not spec.get("weights_available", True) and not checkpoint_path.is_file():
        raise DetectorError(
            f"[{model_id}] no weights available: " + "\n  ".join(spec.get("missing_files", []))
            + f"\nSet detection.models.{model_id}.checkpoint to a trained checkpoint to run this model."
        )
    expected_sha = merged.get("expected_sha256", spec["sha256"]) or None

    # Automatic execution-device selection: "auto" -> CUDA when a working GPU is
    # detected, otherwise CPU. A requested CUDA device that is unavailable falls
    # back to CPU (never an error, never a hard GPU requirement).
    selection = resolve_device(merged.get("device", "auto"))
    if selection["accelerator"] == "cpu":
        apply_cpu_threads(merged.get("cpu_threads", 0))

    classes = merged.get("classes")
    class_names = tuple(classes) if isinstance(classes, (list, tuple)) else ("ball",)
    kwargs: dict[str, Any] = {
        "imgsz": int(merged.get("imgsz", 640)),
        "conf": float(merged.get("conf_threshold", 0.25)),
        "iou": float(merged.get("iou_threshold", 0.45)),
        "max_detections": int(merged.get("max_detections", 5)),
        "device": selection["device"],
        "class_names": class_names,
        "expected_sha256": expected_sha,
    }
    for key, value in merged.items():
        if key not in COMMON_KEYS:
            kwargs[key] = value
    def _build(device: str, selection_info: dict):
        kw = dict(kwargs)
        kw["device"] = device
        det = spec["class"](checkpoint_path, **kw)
        det.device_requested = selection_info["requested"]
        det.device_fallback = bool(selection_info["fallback"])
        det.device_reason = selection_info["reason"]
        det.device_selection = selection_info
        return det

    try:
        detector = _build(selection["device"], selection)
        try:
            detector.load()
        except Exception as load_exc:  # noqa: BLE001
            # A GPU can pass the startup probe and still fail while loading (OOM on a
            # large checkpoint, unsupported op, driver reset). Retry the load on CPU so
            # a GPU problem is never fatal when a CPU path exists.
            if selection["accelerator"] != "cuda":
                raise
            reason = f"{type(load_exc).__name__}: {load_exc}"
            cpu_selection = dict(
                selection, device=CPU_DEVICE, accelerator="cpu", fallback=True,
                reason=(f"requested {selection['requested']} but CUDA initialisation "
                        f"failed ({reason[:160]}) -> falling back to CPU"),
            )
            try:
                print(f"[warn] [{model_id}] CUDA load failed ({reason[:160]}); falling back to CPU")
            except Exception:  # noqa: BLE001 - printing must never break startup
                pass
            apply_cpu_threads(merged.get("cpu_threads", 0))
            detector = _build(CPU_DEVICE, cpu_selection)
            detector.load()
    except DetectorError:
        raise
    except TypeError as exc:
        raise DetectorError(f"[{model_id}] unsupported detection config keys for this model: {exc}") from exc
    except Exception as exc:
        raise DetectorError(f"[{model_id}] could not initialise detector: {exc}") from exc
    return detector