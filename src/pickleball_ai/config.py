"""Configuration loading for the two-camera pickleball AI system."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional, Union

import yaml

from .camera.camera_manager import CameraSpec
from .decision.landing_decision import DecisionParams
from .evidence.bounce_replay import EvidenceParams
from .geometry.court_geometry import CourtSpec
from .tracking.bounce_detector import BounceParams


@dataclass
class ModelConfig:
    path: str = "models/pickleball_yolov8n.pt"
    imgsz: int = 512
    conf: float = 0.35
    # Weak-detection floor.  Boxes in [recovery_conf, conf) may only extend an
    # already-confirmed track; they never create a new track.
    recovery_conf: float = 0.10
    iou: float = 0.45
    device: str = "auto"
    max_det: int = 20


@dataclass
class CameraConfig:
    source: Union[int, str] = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    backend: str = "auto"
    loop: bool = False
    calibration: Optional[str] = None
    intrinsics: Optional[str] = None
    time_offset_s: float = 0.0
    # Surveyed height of a fixed mount above the court.  With intrinsics and
    # the painted target line this lets the app calibrate itself from the one
    # line it judges; without it (and without four visible corners) the metric
    # scale is underdetermined.
    mount_height_ft: Optional[float] = None


@dataclass
class CourtConfig:
    length_ft: float = 44.0
    width_ft: float = 20.0
    line_width_ft: float = 2.0 / 12.0
    ball_radius_ft: float = 0.12
    auto_detect: bool = True
    auto_detect_every: int = 3
    auto_min_score: float = 0.45
    auto_required_hits: int = 4
    max_off_court_ft: float = 20.0

    def court_spec(self) -> CourtSpec:
        return CourtSpec(
            length_ft=self.length_ft,
            width_ft=self.width_ft,
            line_width_ft=self.line_width_ft,
        )


@dataclass
class CourtSegmentationConfig:
    enabled: bool = False
    path: str = "models/court_lines_best.pt"
    imgsz: int = 640
    conf: float = 0.25
    iou: float = 0.7
    device: str = "auto"
    max_det: int = 40
    every_n_frames: int = 30
    min_interval_s: float = 2.0
    required_hits: int = 2
    max_corner_jitter_px: float = 20.0
    min_line_confidence: float = 0.35
    max_alignment_fraction: float = 0.025
    max_internal_error_ft: float = 1.0
    require_internal: bool = True

    def segmenter_path(self, root: Path) -> Path:
        path = Path(self.path)
        return path if path.is_absolute() else (root / path).resolve()


@dataclass
class TrackingConfig:
    min_hits: int = 2
    max_coast: int = 8
    gate_px: float = 80.0
    gate_radius_factor: float = 5.0
    max_speed_px_s: float = 5000.0
    meas_var: float = 4.0
    accel_var: float = 500.0
    recovery_gate_px: float = 90.0


@dataclass
class BounceConfig:
    peak_window: int = 3
    slope_window: int = 4
    lookahead: int = 2
    min_pre_speed_px_s: float = 25.0
    min_post_speed_px_s: float = 35.0
    min_vertical_travel_px: float = 7.0
    min_interval_s: float = 0.30
    max_fit_residual_px: float = 10.0
    max_energy_ratio: float = 5.0
    history: int = 40
    max_sample_gap_s: float = 0.15
    max_vertex_offset_s: float = 0.12
    max_bridge_gap_s: float = 0.25
    bridge_vertex_margin_px: float = 1.0
    travel_radius_factor: float = 0.6
    min_travel_floor_px: float = 3.0
    max_rejection_log: int = 200

    def to_params(self) -> BounceParams:
        return BounceParams(**_filter(BounceParams, self))


@dataclass
class DecisionConfig:
    min_detection_conf: float = 0.25
    min_support: int = 5
    support_full: int = 7
    fit_residual_scale_px: float = 4.0
    min_evidence_score: float = 0.35
    max_uncertainty_ft: float = 1.5
    max_inconsistency_ft: float = 4.0
    agreement_scale_ft: float = 1.5
    max_sync_gap_s: float = 0.30
    max_pair_distance_ft: float = 6.0
    pair_wait_s: float = 0.75
    pixel_sigma_px: float = 2.0

    def to_params(self) -> DecisionParams:
        return DecisionParams(**_filter(DecisionParams, self))


@dataclass
class EvidenceConfig:
    enabled: bool = True
    output_dir: str = "output"
    record_seconds: float = 8.0
    record_max_frames: int = 240
    replay_before_s: float = 1.5
    replay_after_s: float = 1.5
    slowmo_factor: float = 3.0
    max_frames: int = 300
    jpeg_quality: int = 80
    max_width: int = 0

    def to_params(self, output_dir: Optional[Path] = None) -> EvidenceParams:
        return EvidenceParams(
            enabled=self.enabled,
            output_dir=str(output_dir or self.output_dir),
            replay_before_s=self.replay_before_s,
            replay_after_s=self.replay_after_s,
            slowmo_factor=self.slowmo_factor,
            max_frames=self.max_frames,
            jpeg_quality=self.jpeg_quality,
            max_width=self.max_width,
        )


@dataclass
class ProcessingConfig:
    threaded: Optional[bool] = None  # None = auto (live -> threaded, files -> sync)
    process_stride: int = 1
    max_process_fps: float = 0.0
    max_frames: int = 0
    sync_tolerance_s: float = 0.05
    quiet: bool = False


@dataclass
class SystemConfig:
    project_root: Path = field(default_factory=lambda: Path.cwd())
    config_path: Optional[Path] = None
    model: ModelConfig = field(default_factory=ModelConfig)
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    court: CourtConfig = field(default_factory=CourtConfig)
    court_segmentation: CourtSegmentationConfig = field(default_factory=CourtSegmentationConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    bounce: BounceConfig = field(default_factory=BounceConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.cameras:
            self.cameras = {"camera1": CameraConfig(0), "camera2": CameraConfig(1)}
        if set(self.cameras) != {"camera1", "camera2"}:
            raise ValueError("configuration must define exactly camera1 and camera2")

    # -- path helpers ------------------------------------------------------
    def resolve(self, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (self.project_root / path).resolve()

    @property
    def model_path(self) -> Path:
        return self.resolve(self.model.path)

    @property
    def output_dir(self) -> Path:
        return self.resolve(self.evidence.output_dir)

    def calibration_path(self, camera_id: str) -> Optional[Path]:
        value = self.cameras[camera_id].calibration
        return None if not value else self.resolve(value)

    def intrinsics_path(self, camera_id: str) -> Optional[Path]:
        value = self.cameras[camera_id].intrinsics
        return None if not value else self.resolve(value)

    # -- conversions -------------------------------------------------------
    def court_spec(self) -> CourtSpec:
        return self.court.court_spec()

    def camera_specs(self) -> list[CameraSpec]:
        specs: list[CameraSpec] = []
        for camera_id in ("camera1", "camera2"):
            cfg = self.cameras[camera_id]
            specs.append(
                CameraSpec(
                    camera_id=camera_id,
                    source=cfg.source,
                    width=cfg.width,
                    height=cfg.height,
                    fps=cfg.fps,
                    backend=cfg.backend,
                    loop=cfg.loop,
                    time_offset_s=cfg.time_offset_s,
                )
            )
        return specs

    def use_threads(self) -> bool:
        if self.processing.threaded is not None:
            return bool(self.processing.threaded)
        return any(spec.is_live for spec in self.camera_specs())

    def describe(self) -> dict:
        return {
            "project_root": str(self.project_root),
            "model": {
                "path": str(self.model_path),
                "imgsz": self.model.imgsz,
                "conf": self.model.conf,
                "device": self.model.device,
            },
            "cameras": {
                cid: {
                    "source": cfg.source,
                    "calibration": None if not cfg.calibration else str(self.calibration_path(cid)),
                    "intrinsics": None if not cfg.intrinsics else str(self.intrinsics_path(cid)),
                }
                for cid, cfg in self.cameras.items()
            },
            "court": {
                "length_ft": self.court.length_ft,
                "width_ft": self.court.width_ft,
                "line_width_ft": self.court.line_width_ft,
            },
            "court_segmentation": {
                "enabled": self.court_segmentation.enabled,
                "path": str(self.court_segmentation.segmenter_path(self.project_root)),
            },
            "threaded": self.use_threads(),
        }


def _filter(cls: type, source: Any) -> dict:
    names = {f.name for f in fields(cls)}
    return {name: getattr(source, name) for name in names if hasattr(source, name)}


def _section(data: dict, key: str) -> dict:
    value = data.get(key, {})
    return value if isinstance(value, dict) else {}


def _build(dataclass_type: type, data: dict):
    allowed = {f.name for f in fields(dataclass_type)}
    return dataclass_type(**{k: v for k, v in data.items() if k in allowed})


def load_config(path: str | Path, project_root: Optional[Path] = None) -> SystemConfig:
    config_path = Path(path).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("settings file must contain a YAML mapping")

    if project_root is None:
        parent = config_path.parent
        project_root = parent.parent if parent.name.lower() == "config" else Path.cwd()
    project_root = Path(project_root).resolve()

    model = _build(ModelConfig, _section(raw, "model"))
    court = _build(CourtConfig, _section(raw, "court"))
    court_segmentation = _build(CourtSegmentationConfig, _section(raw, "court_segmentation"))
    tracking = _build(TrackingConfig, _section(raw, "tracking"))
    bounce = _build(BounceConfig, _section(raw, "bounce"))
    decision = _build(DecisionConfig, _section(raw, "decision"))
    evidence = _build(EvidenceConfig, _section(raw, "evidence"))
    processing = _build(ProcessingConfig, _section(raw, "processing"))

    cameras_raw = _section(raw, "cameras")
    cameras: dict[str, CameraConfig] = {}
    for camera_id in ("camera1", "camera2"):
        cameras[camera_id] = _build(CameraConfig, cameras_raw.get(camera_id, {}))
    if not cameras_raw:
        cameras = {
            "camera1": CameraConfig(source=0),
            "camera2": CameraConfig(source=1),
        }

    extra = {k: v for k, v in raw.items() if k not in {
        "model", "court", "court_segmentation", "tracking", "bounce",
        "decision", "evidence", "processing", "cameras"
    }}
    return SystemConfig(
        project_root=project_root,
        config_path=config_path,
        model=model,
        cameras=cameras,
        court=court,
        court_segmentation=court_segmentation,
        tracking=tracking,
        bounce=bounce,
        decision=decision,
        evidence=evidence,
        processing=processing,
        extra=extra if isinstance(extra, dict) else {},
    )


def default_config(project_root: Optional[Path] = None) -> SystemConfig:
    root = Path(project_root or Path.cwd()).resolve()
    return SystemConfig(project_root=root)
