"""End-to-end pipeline: cameras -> detection -> tracking -> 2D trails ->
stereo triangulation -> 3D trajectory (UKF + physics forecast) -> dashboard -> results.

One detector instance is shared by both camera feeds; every camera gets its own
tracker instance, trail and (optional) UKF motion filter.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from calibration.auto_calibration import load_or_build_calibration
from calibration.court_model import CourtModel
from camera import CameraManager, CameraUnavailableError
from detection import DetectorError, build_detector
from tracking import (TrackerBase, TrackerUnavailableError, UKFMotionFilter, build_motion_filter,
                      build_tracker, select_primary)
from trajectory import Trajectory2D, Trajectory3DEstimator, Triangulator
from visualization import Dashboard, DashboardState, LiveDisplay, draw_overlay, put_text

try:
    import psutil  # optional; CPU/RAM metrics degrade gracefully without it
except Exception:  # pragma: no cover
    psutil = None


class PipelineError(RuntimeError):
    pass


@dataclass
class _CamRuntime:
    cam_id: str
    tracker: TrackerBase
    trail: Trajectory2D
    motion_filter: UKFMotionFilter | None = None
    last_motion: Any = None
    tracked_frames: int = 0
    coasted_frames: int = 0
    frames_with_primary: int = 0


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


class PickleballPipeline:
    def __init__(self, config: dict, project_root: str | Path) -> None:
        self.config = dict(config)
        self.project_root = Path(project_root)
        self.court = CourtModel.from_dict(self.config.get("court"))
        self.det_cfg = dict(self.config.get("detection") or {})
        self.trk_cfg = dict(self.config.get("tracking") or {})
        self.traj_cfg = dict(self.config.get("trajectory") or {})
        self.sync_cfg = dict(self.config.get("sync") or {})
        self.display_cfg = dict(self.config.get("display") or {})
        self.output_cfg = dict(self.config.get("output") or {})
        self.runtime_cfg = dict(self.config.get("runtime") or {})
        self.method = str(self.trk_cfg.get("method", "ocsort")).lower()
        self.motion_filter_name = str(self.trk_cfg.get("motion_filter", "none")).lower()
        self.sync_tol_s = float(self.sync_cfg.get("tolerance_ms", 50.0)) / 1000.0
        self.session_name = str(self.output_cfg.get("session_name") or self._default_session_name())
        self.detector = None
        self.stereo = None
        self.calibration_report: dict = {}
        self.triangulator: Triangulator | None = None
        self.estimator: Trajectory3DEstimator | None = None
        self._calibration_pending = False
        self.cam_mgr: CameraManager | None = None
        self._calibrated = False

    # ------------------------------------------------------------------ naming
    def _default_session_name(self) -> str:
        model = str(self.det_cfg.get("model", "yolov8n_ball"))
        short = {"yolov8n_ball": "YOLOv8n_ball", "yolo11n_ball": "YOLO11n_ball"}.get(model, model)
        name = f"{short}_{self.method.upper()}"
        if self.motion_filter_name not in ("none", ""):
            name += "_UKFMOTION"
        return name

    # ------------------------------------------------------------------ setup
    def prepare(self, warmup: bool = True) -> dict:
        """Load weights, build detector, trackers and (file-based) calibration."""
        # Tracker availability must be checked before anything heavy runs.
        self.config["_project_root"] = str(self.project_root)
        try:
            probe = build_tracker(self.method, self.config)
        except TrackerUnavailableError:
            raise
        self.detector = build_detector(self.config, self.project_root)  # raises DetectorError
        self.detector_info = self.detector.info()
        self.tracker_info = probe.info()
        self.motion_filter_info = self.motion_filter_name
        if warmup:
            self.detector.warmup()
        # refresh after warm-up: a CUDA error during warm-up may have switched to CPU
        self.detector_info = self.detector.info()
        cal_mode = str((self.config.get("calibration") or {}).get("mode", "file")).lower()
        cc = (self.config.get("calibration") or {}).get("court") or {}
        self._init_calibration(None)
        self._calibration_pending = (cal_mode == "court_homography" and bool(cc.get("auto_detect", False))
                                     and self.stereo is None)
        return self.describe()

    def describe(self) -> dict:
        return {
            "session_name": self.session_name,
            "combo_name": self.config.get("name"),
            "model": getattr(self, "detector_info", None) or {"model_id": self.det_cfg.get("model")},
            "tracker": getattr(self, "tracker_info", {"name": self.method}),
            "motion_filter": self.motion_filter_name,
            "calibration": self.calibration_report,
            "execution": self._execution_info(),
        }

    def _execution_info(self) -> dict:
        """Execution-device record for startup logs and summary.json (CPU/CUDA + fallback)."""
        det = getattr(self, "detector", None)
        info = getattr(self, "detector_info", None) or {}
        sel = getattr(det, "device_selection", None) or {}
        hw = sel.get("hardware") or {}
        device = info.get("device") or sel.get("device") or "cpu"
        return {
            "device": device,
            "accelerator": "cuda" if str(device).strip().lower().startswith("cuda") else "cpu",
            "device_requested": info.get("device_requested") or sel.get("requested") or "auto",
            "fallback": bool(info.get("device_fallback", sel.get("fallback", False))),
            "reason": info.get("device_reason") or sel.get("reason") or "",
            "cuda_available": bool(sel.get("cuda_available",
                                           (hw.get("cuda") or {}).get("available", False))),
            "hardware": hw,
        }

    def _init_calibration(self, sample_frames: dict | None) -> None:
        if self._calibrated and sample_frames is None:
            return
        stereo, report = load_or_build_calibration(self.config, self.project_root, sample_frames)
        self.calibration_report = report
        if stereo is None:
            return
        tri_cfg = dict(self.traj_cfg.get("triangulation") or {})
        self.stereo = stereo
        self.triangulator = Triangulator(
            stereo,
            max_reproj_px=float(tri_cfg.get("max_reproj_px", 8.0)),
            max_epipolar_px=float(tri_cfg.get("max_epipolar_px", 6.0)),
            min_depth_m=float(tri_cfg.get("min_depth_m", 0.3)),
            max_depth_m=float(tri_cfg.get("max_depth_m", 45.0)),
        )
        self.estimator = Trajectory3DEstimator(self.traj_cfg, court=self.court)
        self._calibrated = True
        self._calibration_pending = False

    # ------------------------------------------------------------------ helpers
    def _make_output_dirs(self) -> dict[str, Path]:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = Path(self.output_cfg.get("output_dir", "results"))
        if not base.is_absolute():
            base = self.project_root / base
        run_dir = f"{self.session_name}_{ts}"
        dirs = {
            "tracking": base / "tracking_data" / run_dir,
            "results": base / "test_results" / run_dir,
            "videos": base / "recorded_videos",
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        return dirs

    @staticmethod
    def _tracking_confidence(p1, p2) -> float:
        c1 = float(p1.confidence) if p1 is not None else None
        c2 = float(p2.confidence) if p2 is not None else None
        if c1 is not None and c2 is not None:
            return min(c1, c2)
        if c1 is not None:
            return 0.5 * c1
        if c2 is not None:
            return 0.5 * c2
        return 0.0

    @staticmethod
    def _kinematic_forecast_2d(track, horizon_s: float = 0.3, step_s: float = 0.05, shape=None) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        if track is None or track.speed < 5.0:
            return pts
        h, w = (shape[0], shape[1]) if shape is not None else (10 ** 6, 10 ** 6)
        n = int(round(horizon_s / step_s))
        for k in range(1, n + 1):
            tau = k * step_s
            x = track.cx + track.vx * tau
            y = track.cy + track.vy * tau
            if -0.2 * w <= x <= 1.2 * w and -0.2 * h <= y <= 1.2 * h:
                pts.append((x, y))
            else:
                break
        return pts

    def _project_forecast(self, predicted, cam_idx: int, shape) -> list[tuple[float, float]]:
        if self.stereo is None or not predicted:
            return []
        X = np.array([[p.x, p.y, p.z] for p in predicted], dtype=np.float64)
        depths = self.stereo.depth(cam_idx, X)
        uv = self.stereo.project(cam_idx, X)
        out: list[tuple[float, float]] = []
        h, w = shape[:2]
        for (u, v), d in zip(uv, depths):
            if d > 0.3 and -0.1 * w <= u <= 1.1 * w and -0.1 * h <= v <= 1.1 * h:
                out.append((float(u), float(v)))
        return out

    # ------------------------------------------------------------------ run
    def run(self, *, display: bool | None = None, max_frames: int | None = None,
            duration_s: float | None = None, stop_event=None, quiet: bool = False) -> dict:
        if self.detector is None:
            self.prepare()
        assert self.detector is not None
        cfg_max = int(self.runtime_cfg.get("max_frames", 0) or 0)
        eff_max = max_frames if max_frames is not None else (cfg_max if cfg_max > 0 else None)
        cfg_dur = float(self.runtime_cfg.get("duration_s", 0) or 0)
        eff_dur = duration_s if duration_s is not None else (cfg_dur if cfg_dur > 0 else None)
        show = bool(self.display_cfg.get("show", True)) if display is None else bool(display)
        save_results = bool(self.output_cfg.get("save_results", True))
        save_jsonl = save_results and bool(self.output_cfg.get("save_tracking_jsonl", True))
        save_summary = save_results and bool(self.output_cfg.get("save_summary", True))
        save_frames = save_results and bool(self.output_cfg.get("save_dashboard_frames", False))
        save_video = save_results and bool(self.output_cfg.get("save_dashboard_video", False))
        dash_every = max(1, int(self.output_cfg.get("dashboard_every_n", 30)))

        dirs = self._make_output_dirs() if save_results else None
        out_paths: dict[str, str] = {}

        traj2d_cfg = dict(self.traj_cfg.get("trail2d") or {})
        cams: dict[str, _CamRuntime] = {}
        for cid in ("camera1", "camera2"):
            cams[cid] = _CamRuntime(
                cam_id=cid, tracker=build_tracker(self.method, self.config),
                trail=Trajectory2D(cid, max_points=int(traj2d_cfg.get("max_points", 180)),
                                   max_age_s=float(traj2d_cfg.get("max_age_s", 4.0))),
                motion_filter=build_motion_filter(self.config))

        cam_cfg = dict(self.config.get("camera") or {})
        cam_cfg["sync"] = self.sync_cfg
        self.cam_mgr = CameraManager(cam_cfg, self.project_root)
        started = datetime.now()
        t_wall0 = time.perf_counter()
        start_label = "LIVE CAMERAS" if cam_cfg.get("mode") in ("auto", "explicit") else "RECORDED VIDEO"

        live = LiveDisplay(str(self.display_cfg.get("window_name", "Pickleball AI - Live Dashboard")), enabled=show)
        cap_w = int(self.display_cfg.get("dashboard_width", 1600))
        cap_h = int(self.display_cfg.get("dashboard_height", 900))
        dashboard = Dashboard(model_name=self.detector.display_name, tracker_name=self.tracker_info.get("name", self.method),
                              motion_filter=self.motion_filter_name, source_label=start_label,
                              stereo=self.stereo, court=self.court, width=cap_w, height=cap_h)

        jsonl_fh = None
        video_writer = None
        frames_processed = 0
        process = psutil.Process() if psutil is not None else None
        if psutil is not None:
            psutil.cpu_percent(interval=None)
        frame_times: deque[float] = deque(maxlen=400)
        detect_times: deque[float] = deque(maxlen=400)
        track_times: deque[float] = deque(maxlen=400)
        tri_times: deque[float] = deque(maxlen=400)
        cpu_samples: list[float] = []
        rss_samples: list[float] = []
        fps_window: deque[float] = deque(maxlen=30)
        sync_dts: deque[float] = deque(maxlen=400)
        stats3d = {"tri_attempted": 0, "tri_ok": 0, "reproj_sum": 0.0, "epi_sum": 0.0, "tri_conf_sum": 0.0,
                   "measured_updates": 0, "coasted_updates": 0, "estimated_points": 0, "predicted_points": 0,
                   "recon_conf_sum": 0.0, "recon_conf_n": 0}
        last_canvas = None
        last_dashboard_final: str | None = None
        messages: list[str] = []

        try:
            self.cam_mgr.open()
            cam_status = self.cam_mgr.status()
            src_info = dict(self.cam_mgr.source_info)
            mono = bool(self.cam_mgr.monocular)
            if save_jsonl and dirs is not None:
                jpath = dirs["tracking"] / "frames.jsonl"
                jsonl_fh = jpath.open("w", encoding="utf-8")
                out_paths["tracking_jsonl"] = str(jpath)
            if not quiet:
                print(f"[init] model={self.detector.display_name}  tracker={self.tracker_info.get('name', self.method)}"
                      f"  motion_filter={self.motion_filter_name}  session={self.session_name}")
                print(f"[init] device={self.detector.device}  requested={self.detector.device_requested or 'auto'}"
                      f"  fallback={bool(self.detector.device_fallback)}")
                print(f"[init] cameras mode={cam_cfg.get('mode')}  monocular={mono}  3D={'stereo ready' if self.stereo else 'unavailable'}")
                for cam_line in self.cam_mgr.describe_assignment():
                    print(f"[init] {cam_line}")
                limitation = getattr(self.detector, "known_limitation", "")
                if limitation:
                    print(f"[init] LIMITATION ({self.detector.display_name}): {limitation}")
            if not self.stereo and self.calibration_report.get("warnings"):
                messages.append("calibration: " + str(self.calibration_report.get("message", "not configured")))

            for pair in self.cam_mgr.iter_pairs(stop_event=stop_event, max_frames=eff_max, duration_s=eff_dur):
                frame_start = time.perf_counter()
                if self._calibration_pending and frames_processed == 0:
                    self._init_calibration({"camera1": pair.frame1, "camera2": pair.frame2})
                    dashboard.stereo = self.stereo
                f1, f2 = pair.frame1, pair.frame2

                # ---- detection (shared detector instance) ----
                td0 = time.perf_counter()
                d1 = self.detector.detect(f1, camera_id="camera1")
                d2 = self.detector.detect(f2, camera_id="camera2") if f2 is not None else []
                detect_ms = (time.perf_counter() - td0) * 1000.0

                # ---- tracking (one tracker per camera) ----
                tt0 = time.perf_counter()
                tracks1 = cams["camera1"].tracker.update(d1, pair.t)
                tracks2 = cams["camera2"].tracker.update(d2, pair.t) if f2 is not None else []
                track_ms = (time.perf_counter() - tt0) * 1000.0

                prim1 = select_primary(tracks1)
                prim2 = select_primary(tracks2) if f2 is not None else None
                primaries = {"camera1": prim1, "camera2": prim2}

                # ---- 2D trails + optional UKF motion filter ----
                for cid, prim in primaries.items():
                    st = cams[cid]
                    if prim is not None:
                        st.trail.add_track(prim, pair.t)
                        st.frames_with_primary += 1
                        if prim.state == "tracked":
                            st.tracked_frames += 1
                        else:
                            st.coasted_frames += 1
                    if st.motion_filter is not None:
                        est = st.motion_filter.update(prim, pair.t)
                        st.last_motion = est
                        if est is not None and (prim is None or prim.state != "tracked"):
                            st.trail.add_estimated(est.cx, est.cy, pair.t, est.confidence)
                    else:
                        st.last_motion = None

                # ---- triangulation + 3D estimation ----
                tri = None
                tri_ms = 0.0
                if self.triangulator is not None and f2 is not None:
                    def cam_point(cid: str):
                        st = cams[cid]
                        prim = primaries[cid]
                        if st.motion_filter is not None:
                            est = st.last_motion
                            if est is not None and est.state == "filtered":
                                return est.cx, est.cy
                            return None
                        if prim is not None and prim.state == "tracked":
                            return prim.cx, prim.cy
                        return None
                    pt1, pt2 = cam_point("camera1"), cam_point("camera2")
                    if pt1 is not None and pt2 is not None:
                        t0 = time.perf_counter()
                        tri = self.triangulator.triangulate(pt1, pt2, sync_dt_s=pair.dt_s, sync_tol_s=self.sync_tol_s)
                        tri_ms += (time.perf_counter() - t0) * 1000.0
                        stats3d["tri_attempted"] += 1
                        if tri.ok:
                            stats3d["tri_ok"] += 1
                            stats3d["reproj_sum"] += tri.reproj_error_px
                            stats3d["epi_sum"] += tri.epipolar_error_px
                            stats3d["tri_conf_sum"] += tri.confidence
                wu = None
                if self.estimator is not None:
                    t0 = time.perf_counter()
                    tc = self._tracking_confidence(prim1, prim2)
                    estimated_input = self.motion_filter_name not in ("none", "") and tri is not None and tri.ok
                    wu = self.estimator.update(pair.t, tri, tracking_confidence=tc, sync_dt_s=pair.dt_s,
                                               sync_tol_s=self.sync_tol_s, estimated_input=estimated_input)
                    tri_ms += (time.perf_counter() - t0) * 1000.0
                    if wu.accepted and wu.measured is not None:
                        stats3d["measured_updates"] += 1
                    elif wu.estimate is not None:
                        stats3d["coasted_updates"] += 1
                    if wu.estimate is not None:
                        stats3d["estimated_points"] += 1
                        stats3d["recon_conf_sum"] += wu.reconstruction_confidence
                        stats3d["recon_conf_n"] += 1
                    stats3d["predicted_points"] += len(wu.predicted)

                # ---- predicted 2D overlays ----
                pred2d_1: list[tuple[float, float]] = []
                pred2d_2: list[tuple[float, float]] = []
                if wu is not None and wu.predicted and self.stereo is not None:
                    pred2d_1 = self._project_forecast(wu.predicted, 1, f1.shape)
                    if f2 is not None:
                        pred2d_2 = self._project_forecast(wu.predicted, 2, f2.shape)
                else:
                    pred2d_1 = self._kinematic_forecast_2d(prim1, shape=f1.shape)
                    pred2d_2 = self._kinematic_forecast_2d(prim2, shape=f2.shape) if f2 is not None else []

                # ---- annotated camera frames ----
                def annotate(frame, tracks, prim, cid, pred2d):
                    if frame is None:
                        return None
                    vis = frame.copy()
                    st = cams[cid]
                    scale = max(1.0, frame.shape[1] / 960.0)
                    sub = f"tracks {len(tracks)}  tracker {self.tracker_info.get('name', self.method)}" + \
                          ("  +ukf-motion" if st.motion_filter is not None else "")
                    draw_overlay(vis, tracks, prim, measured_trail=st.trail.measured_points(),
                                 estimated_trail=st.trail.estimated_points(), predicted_pts=pred2d,
                                 label="", sublabel=sub, scale=scale)
                    return vis
                vis1 = annotate(f1, tracks1, prim1, "camera1", pred2d_1)
                vis2 = annotate(f2, tracks2, prim2, "camera2", pred2d_2) if f2 is not None else None

                # ---- sync stats ----
                sync_dts.append(pair.dt_s)
                sync = self.cam_mgr.sync.stats()
                ok_ratio = sum(1 for dt in sync_dts if dt <= self.sync_tol_s) / max(len(sync_dts), 1)
                status_cam2 = "N/A" if f2 is None else ("OK" if self.cam_mgr.mode == "files" or
                                                         not self.cam_mgr.live["camera2"].ended else "ERROR")
                status_sync = "OK" if ok_ratio >= 0.9 else "WARN"
                status_cal = "OK" if self.stereo is not None else ("N/A" if str((self.config.get("calibration") or {}).get("mode", "file")).lower() == "none" else "WARN")

                # ---- timing / resources ----
                frame_ms = (time.perf_counter() - frame_start) * 1000.0
                frame_times.append(frame_ms)
                detect_times.append(detect_ms)
                track_times.append(track_ms)
                tri_times.append(tri_ms)
                now = time.perf_counter()
                fps_window.append(now)
                fps = 0.0
                if len(fps_window) >= 2:
                    span = fps_window[-1] - fps_window[0]
                    fps = (len(fps_window) - 1) / span if span > 1e-6 else 0.0
                if psutil is not None:
                    cpu_samples.append(float(psutil.cpu_percent(interval=None)))
                    rss_samples.append(float(process.memory_info().rss) / 1e6 if process is not None else 0.0)
                stats = {
                    "fps": fps, "frame_ms": frame_ms, "detect_ms": detect_ms, "track_ms": track_ms,
                    "tri_ms": tri_ms,
                    "cpu_percent": cpu_samples[-1] if cpu_samples else 0.0,
                    "rss_mb": rss_samples[-1] if rss_samples else 0.0,
                    "dropped_pairs": int(sync.get("unmatched_camera1", 0)) + int(sync.get("unmatched_camera2", 0)),
                }
                cam_desc = self._camera_descriptions(f1, f2, src_info)
                cam_short = {k: v.split("  (")[0] for k, v in cam_desc.items()}
                dstate = DashboardState(
                    frame_index=pair.index, timestamp=pair.t, frames=(vis1, vis2),
                    tracks=(tracks1, tracks2), primaries=(prim1, prim2),
                    n_detections=(len(d1), len(d2)), world_update=wu,
                    world_history_measured=list(self.estimator.measured_history) if self.estimator else [],
                    world_history_estimated=list(self.estimator.history) if self.estimator else [],
                    stats=stats, cameras=cam_short,
                    sync={"paired": frames_processed + 1, "dt_ms": pair.dt_s * 1000.0, "sync_ok_ratio": ok_ratio,
                          "dropped_pairs": stats["dropped_pairs"],
                          "status_camera1": "OK", "status_camera2": status_cam2, "status_sync": status_sync,
                          "status_detector": "OK", "status_tracker": "OK", "status_calibration": status_cal,
                          "status_cameras": "OK", "status_calibration_short": status_cal},
                    calibration_note=str(self.calibration_report.get("message", "")),
                    messages=messages)

                canvas = None
                if show or save_frames or save_video:
                    canvas = dashboard.render(dstate)
                    last_canvas = canvas
                if show:
                    key = live.show(canvas)
                    if key == ord("q"):
                        break
                if save_frames and canvas is not None and dirs is not None and (pair.index % dash_every == 0):
                    fp = dirs["results"] / "dashboard" / f"frame_{pair.index:05d}.png"
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(fp), canvas)
                if save_video and canvas is not None and dirs is not None:
                    if video_writer is None:
                        vpath = dirs["videos"] / f"{self.session_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        video_writer = cv2.VideoWriter(str(vpath), fourcc, float(self.output_cfg.get("dashboard_video_fps", 15)), (cap_w, cap_h))
                        out_paths["dashboard_video"] = str(vpath)
                    video_writer.write(canvas)

                # ---- per-frame record ----
                if jsonl_fh is not None:
                    rec = {
                        "frame": pair.index, "t": round(pair.t, 5), "dt_ms": round(pair.dt_s * 1000.0, 3),
                        "detections": {"camera1": [d.to_dict() for d in d1], "camera2": [d.to_dict() for d in d2]},
                        "primary": {"camera1": prim1.to_dict() if prim1 else None,
                                    "camera2": prim2.to_dict() if prim2 else None},
                        "motion2d": {cid: (cams[cid].last_motion.to_dict() if cams[cid].last_motion else None)
                                     for cid in ("camera1", "camera2")},
                        "triangulation": tri.to_dict() if tri is not None else None,
                        "world": wu.to_dict() if wu is not None else None,
                        "timing_ms": {"frame": round(frame_ms, 2), "detect": round(detect_ms, 2),
                                      "track": round(track_ms, 2), "tri_3d": round(tri_ms, 2)},
                        "fps": round(fps, 2),
                    }
                    jsonl_fh.write(json.dumps(_jsonable(rec)) + "\n")
                frames_processed += 1
                if not quiet and self.runtime_cfg.get("progress_every", 0):
                    pe = int(self.runtime_cfg.get("progress_every", 0))
                    if pe > 0 and frames_processed % pe == 0:
                        print(f"[run] frame {pair.index}  fps {fps:5.1f}  track1={getattr(prim1, 'state', '-')}  "
                              f"track2={getattr(prim2, 'state', '-')}  3D={'ok' if tri and tri.ok else '-'}")

            # ---- final canvas (always saved when results are enabled) ----
            if frames_processed > 0 and dirs is not None:
                # Render once with the last state so a visual record exists even headless.
                if last_canvas is None:
                    last_canvas = dashboard.render(dstate)  # noqa: F821 - loop ran at least once
                fp = dirs["results"] / "dashboard_final.png"
                cv2.imwrite(str(fp), last_canvas)
                out_paths["dashboard_final_png"] = str(fp)
        finally:
            if jsonl_fh is not None:
                jsonl_fh.close()
            if video_writer is not None:
                video_writer.release()
            live.close()
            if self.cam_mgr is not None:
                cam_status = self.cam_mgr.status()
                src_info = dict(self.cam_mgr.source_info)
                self.cam_mgr.close()
            try:
                # capture the final execution device (runtime CUDA fallback included)
                self.detector_info = self.detector.info()
            except Exception:  # noqa: BLE001
                pass
            self.detector.unload()

        finished = datetime.now()
        wall_s = time.perf_counter() - t_wall0
        summary = self._build_summary(
            started=started, finished=finished, wall_s=wall_s, frames_processed=frames_processed,
            cams=cams, stats3d=stats3d, frame_times=frame_times, detect_times=detect_times,
            track_times=track_times, tri_times=tri_times, cpu_samples=cpu_samples, rss_samples=rss_samples,
            cam_status=cam_status, src_info=src_info, sync_dts=sync_dts, out_paths=out_paths, mono=mono)
        if save_summary and dirs is not None:
            spath = dirs["results"] / "summary.json"
            with spath.open("w", encoding="utf-8") as fh:
                json.dump(_jsonable(summary), fh, indent=2)
            out_paths["summary_json"] = str(spath)
            summary["outputs"] = out_paths
        return summary

    # ------------------------------------------------------------------ descriptions
    def _camera_descriptions(self, f1, f2, src_info: dict) -> dict[str, str]:
        mode = src_info.get("mode")
        out = {}
        if mode == "files":
            files = src_info.get("files") or {}
            for cid, frame in (("camera1", f1), ("camera2", f2)):
                p = files.get(cid)
                if p:
                    name = Path(str(p)).name
                    out[cid] = f"{name}  ({frame.shape[1]}x{frame.shape[0]})" if frame is not None else name
                else:
                    out[cid] = "not provided (monocular)"
            return out
        sources = src_info.get("sources") or {}
        for cid, frame in (("camera1", f1), ("camera2", f2)):
            s = sources.get(cid) or {}
            role = s.get("role") or ("Camera 1" if cid == "camera1" else "Camera 2")
            src = s.get("url") if s.get("url") else f"index {s.get('index')}"
            conn = s.get("connection") or s.get("transport") or "unknown"
            desc = f"{role}  {s.get('name') or 'camera'}  [{src}, {conn}]"
            if frame is not None:
                desc += f"  ({frame.shape[1]}x{frame.shape[0]})"
            out[cid] = desc
        return out

    # ------------------------------------------------------------------ summary
    def _build_summary(self, *, started, finished, wall_s, frames_processed, cams, stats3d,
                       frame_times, detect_times, track_times, tri_times, cpu_samples, rss_samples,
                       cam_status, src_info, sync_dts, out_paths, mono) -> dict:
        def mean(xs):
            return float(sum(xs) / len(xs)) if xs else 0.0

        def pct(xs, q):
            if not xs:
                return 0.0
            s = sorted(xs)
            k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
            return float(s[k])

        n = frames_processed
        tracker_frames = {cid: {"tracked": cams[cid].tracked_frames, "coasted": cams[cid].coasted_frames,
                                "frames_with_primary": cams[cid].frames_with_primary} for cid in cams}
        fps_list = [1000.0 / t for t in frame_times if t > 0]
        tri_ok = stats3d["tri_ok"]
        summary = {
            "session": self.session_name,
            "combo_name": self.config.get("name"),
            "config_path": self.config.get("_config_path"),
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": finished.isoformat(timespec="seconds"),
            "runtime_s": round(wall_s, 2),
            "detection_model": getattr(self, "detector_info", None),
            "execution": self._execution_info(),
            "tracker": getattr(self, "tracker_info", None),
            "motion_filter": self.motion_filter_name,
            "calibration": self.calibration_report,
            "cameras": {"mode": src_info.get("mode"), "monocular": mono, "sources": src_info,
                        "selection": src_info.get("selection"),
                        "laptop_webcam_excluded": True,
                        "status": cam_status},
            "frames_processed": n,
            "tracker_frames": tracker_frames,
            "trajectory_2d": {"camera1_samples": len(cams["camera1"].trail.samples),
                              "camera2_samples": len(cams["camera2"].trail.samples)},
            "triangulation": {
                "attempted": stats3d["tri_attempted"], "ok": tri_ok,
                "ok_ratio": round(tri_ok / stats3d["tri_attempted"], 4) if stats3d["tri_attempted"] else 0.0,
                "mean_reproj_px": round(stats3d["reproj_sum"] / tri_ok, 3) if tri_ok else None,
                "mean_epipolar_px": round(stats3d["epi_sum"] / tri_ok, 3) if tri_ok else None,
                "mean_confidence": round(stats3d["tri_conf_sum"] / tri_ok, 4) if tri_ok else None,
            },
            "world_3d": {
                "measured_updates": stats3d["measured_updates"],
                "coasted_updates": stats3d["coasted_updates"],
                "estimate_points": stats3d["estimated_points"],
                "predicted_points": stats3d["predicted_points"],
                "mean_reconstruction_confidence": round(stats3d["recon_conf_sum"] / stats3d["recon_conf_n"], 4)
                if stats3d["recon_conf_n"] else None,
                "available": self.estimator is not None,
            },
            "sync": {"tolerance_ms": self.sync_tol_s * 1000.0,
                     "mean_dt_ms": round(mean(list(sync_dts)) * 1000.0, 3),
                     "max_dt_ms": round(max(sync_dts) * 1000.0, 3) if sync_dts else 0.0,
                     "pairs_within_tolerance_ratio": round(sum(1 for d in sync_dts if d <= self.sync_tol_s) / max(len(sync_dts), 1), 4),
                     "unmatched": int(cam_status.get("sync", {}).get("unmatched_camera1", 0)) +
                                  int(cam_status.get("sync", {}).get("unmatched_camera2", 0))},
            "performance": {
                "fps_mean": round(mean(fps_list), 2), "fps_median": round(pct(fps_list, 0.5), 2),
                "frame_ms_mean": round(mean(list(frame_times)), 2), "frame_ms_p95": round(pct(list(frame_times), 0.95), 2),
                "detect_ms_mean": round(mean(list(detect_times)), 2),
                "track_ms_mean": round(mean(list(track_times)), 3),
                "tri_3d_ms_mean": round(mean(list(tri_times)), 3),
                "cpu_percent_mean": round(mean(cpu_samples), 1),
                "rss_mb_max": round(max(rss_samples), 1) if rss_samples else 0.0,
            },
            "outputs": out_paths,
            "calibration_warnings": list(self.calibration_report.get("warnings", [])),
            "environment": {
                "python": sys.version.split()[0], "platform": platform.platform(),
                "cpu_count": __import__("os").cpu_count(),
                "packages": _package_versions(),
            },
        }
        return summary


def _package_versions() -> dict:
    out = {}
    for name in ("numpy", "cv2", "torch", "ultralytics", "scipy", "yaml", "psutil"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            out[name] = None
    return out
