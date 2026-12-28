"""Tracking method registry.

Two kinds of methods exist and they are intentionally NOT forced into the same
interface:

* ``tracker`` methods (OC-SORT, ByteTrack, UKF tracker): per-camera detection
  to track association implementing ``TrackerBase.update(detections, t)``.
* ``trajectory_module`` methods (MonoTrack, SynthNet): original research
  pipelines whose architecture differs (court+pose+hit events / GRU+FC 3D
  networks). They are exposed through availability adapters; they currently
  report UNAVAILABLE because no pretrained weights exist (see their READMEs).

``build_tracker(method)`` returns a ready per-camera tracker for ``tracker``
methods and raises ``TrackerUnavailableError`` with a truthful explanation for
unavailable modules.
"""
from __future__ import annotations

from tracking.base import Track, TrackerBase, TrackerUnavailableError, select_primary
from tracking.bytetrack import ByteTrackTracker
from tracking.ocsort import OCSORTTracker
from tracking.ukf import MotionEstimate, UKFMotionFilter, UKFTracker
from tracking.monotrack import MonoTrackAdapter, MONOTRACK_AVAILABILITY
from tracking.synthnet import SynthNetAdapter, SYNTHNET_AVAILABILITY

TRACKER_REGISTRY: dict[str, type[TrackerBase]] = {
    "ocsort": OCSORTTracker,
    "bytetrack": ByteTrackTracker,
    "ukf": UKFTracker,
}
TRAJECTORY_MODULE_REGISTRY: dict[str, type] = {
    "monotrack": MonoTrackAdapter,
    "synthnet": SynthNetAdapter,
}
ALL_METHODS = ("ocsort", "bytetrack", "ukf", "monotrack", "synthnet")


def tracker_params(method: str, config: dict | None) -> dict:
    cfg = (config or {}).get("tracking", {}) or {}
    params = dict(cfg.get(method, {}) or {})
    params.pop("enabled", None)
    return params


def build_tracker(method: str, config: dict | None = None) -> TrackerBase:
    method = str(method).lower()
    if method in TRACKER_REGISTRY:
        return TRACKER_REGISTRY[method](tracker_params(method, config))
    if method in TRAJECTORY_MODULE_REGISTRY:
        mod = TRAJECTORY_MODULE_REGISTRY[method]
        params = tracker_params(method, config)
        root = (config or {}).get("_project_root")
        adapter = mod(params, root)
        adapter.initialize()
        raise TrackerUnavailableError(f"{method} is not available")
    raise ValueError(f"Unknown tracking method: {method!r} (known: {', '.join(ALL_METHODS)})")


def build_motion_filter(config: dict | None) -> UKFMotionFilter | None:
    cfg = (config or {}).get("tracking", {}) or {}
    mode = str(cfg.get("motion_filter", "none")).lower()
    if mode in ("ukf", "ukf_motion"):
        return UKFMotionFilter(tracker_params("ukf", config))
    return None


def describe_method(method: str, config: dict | None = None, project_root=None) -> dict:
    method = str(method).lower()
    if method in TRACKER_REGISTRY:
        t = build_tracker(method, config)
        d = t.info()
        d["available"] = True
        return d
    if method in TRAJECTORY_MODULE_REGISTRY:
        mod = TRAJECTORY_MODULE_REGISTRY[method]
        return mod(tracker_params(method, config), project_root or (config or {}).get("_project_root")).availability()
    return {"method": method, "available": False, "reason": "unknown method"}


def method_table(project_root=None) -> list[dict]:
    rows = []
    for m in ALL_METHODS:
        if m == "ocsort":
            d = {"method": m, "kind": "tracker", "display_name": "OC-SORT (ball-tuned)",
                 "available": True, "summary": "Observation-centric SORT: OCM + ORU + OCR with centre-distance gating"}
        elif m == "bytetrack":
            d = {"method": m, "kind": "tracker", "display_name": "ByteTrack (ball-tuned)",
                 "available": True, "summary": "High/low confidence two-stage association with lost-track buffer"}
        elif m == "ukf":
            d = {"method": m, "kind": "tracker", "display_name": "Physics UKF",
                 "available": True, "summary": "Unscented Kalman filter tracker with drag model and chi-square gating"}
        else:
            d = describe_method(m, {}, project_root)
            d["display_name"] = "MonoTrack" if m == "monotrack" else "SynthNet"
            d["summary"] = d.get("reason", "")
        rows.append(d)
    return rows


__all__ = [
    "Track", "TrackerBase", "TrackerUnavailableError", "select_primary",
    "OCSORTTracker", "ByteTrackTracker", "UKFTracker", "UKFMotionFilter", "MotionEstimate",
    "MonoTrackAdapter", "SynthNetAdapter", "MONOTRACK_AVAILABILITY", "SYNTHNET_AVAILABILITY",
    "TRACKER_REGISTRY", "TRAJECTORY_MODULE_REGISTRY", "ALL_METHODS",
    "tracker_params", "build_tracker", "build_motion_filter", "describe_method", "method_table",
]
