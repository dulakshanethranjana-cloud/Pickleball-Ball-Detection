"""Layered YAML configuration loader with `extends:` inheritance and deep merge."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_raw(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config {path} must contain a YAML mapping")
    return data


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, resolving `extends:` chains relative to the file."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    raw = _load_raw(path)
    parent = raw.pop("extends", None)
    if parent:
        parents = parent if isinstance(parent, list) else [parent]
        merged: dict = {}
        for p in parents:
            parent_path = (path.parent / str(p)).resolve()
            merged = deep_merge(merged, load_config(parent_path))
        cfg = deep_merge(merged, raw)
    else:
        cfg = raw
    cfg["_config_path"] = str(path)
    return cfg


def config_to_dict(config: dict) -> dict:
    """Strip internal keys for serialisation."""
    return {k: v for k, v in config.items() if not str(k).startswith("_")}


def validate_config(config: dict) -> list[str]:
    issues: list[str] = []
    from detection.detection_manager import REGISTRY
    det = config.get("detection") or {}
    model = det.get("model")
    if model not in REGISTRY:
        issues.append(f"detection.model {model!r} is not one of {sorted(REGISTRY)}")
    else:
        spec = REGISTRY[model]
        if not spec.get("weights_available", True):
            missing = "; ".join(spec.get("missing_files", [])) or "no published checkpoint"
            issues.append(f"detection.model {model!r} has no weights available ({missing}); "
                          "see RESOURCE_INVENTORY.md and models/ball_detection/WEIGHTS_MANIFEST.json")
        override = (det.get("models") or {}).get(model) or {}
        ck = override.get("checkpoint")
        if ck and not Path(ck).exists():
            issues.append(f"detection.models.{model}.checkpoint {ck!r} does not exist")
    trk = config.get("tracking") or {}
    if trk.get("method") not in ("ocsort", "bytetrack", "ukf", "monotrack", "synthnet"):
        issues.append(f"tracking.method {trk.get('method')!r} is not a known method")
    if str(trk.get("motion_filter", "none")).lower() not in ("none", "ukf"):
        issues.append(f"tracking.motion_filter {trk.get('motion_filter')!r} must be none or ukf")
    cam = config.get("camera") or {}
    if str(cam.get("mode", "auto")).lower() not in ("auto", "explicit", "files"):
        issues.append(f"camera.mode {cam.get('mode')!r} must be auto | explicit | files")
    phone = cam.get("phone") or {}
    if phone:
        if not isinstance(phone, dict):
            issues.append("camera.phone must be a mapping")
        else:
            for key in ("hosts", "ports", "streams"):
                val = phone.get(key, [])
                if val is not None and not isinstance(val, list):
                    issues.append(f"camera.phone.{key} must be a list")
            for url in phone.get("streams") or []:
                if not isinstance(url, str) or not url.startswith(("http://", "https://", "rtsp://")):
                    issues.append(f"camera.phone.streams entry {url!r} must be an http:// or rtsp:// URL")
    cal = config.get("calibration") or {}
    if str(cal.get("mode", "file")).lower() not in ("file", "court_homography", "none"):
        issues.append(f"calibration.mode {cal.get('mode')!r} must be file | court_homography | none")
    return issues
