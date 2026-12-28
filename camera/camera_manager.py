"""Dual-camera lifecycle management: auto-detection, opening, threading, pairing.

Modes (config section `camera`, passed to this class as a flat dict; `camera.mode`):
  * auto      - probe DirectShow indexes, pick two usable cameras (GoPro first);
  * explicit  - use `camera.explicit.camera1/camera2` sources (indexes);
  * files     - iterate one or two recorded video files in lockstep (monocular
                when only camera1 is given); used for recorded/synthetic tests.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from .camera_detection import (BACKENDS, CameraDevice, CameraUnavailableError, go_pro_transport_status,
                               probe_cameras, select_two_cameras)
from .camera_sync import FramePair, FrameSynchronizer

CAMERA_IDS = ("camera1", "camera2")


class LiveCamera:
    """One live capture device read by a background thread.

    A USB camera can stop delivering frames without closing (unplug, driver reset,
    a GoPro leaving USB Webcam mode). Instead of ending the run, the thread reopens
    the device a bounded number of times and reports every attempt in `stats()`.
    """

    def __init__(self, cam_id: str, source: int, width: int = 1280, height: int = 720, fps: int = 30,
                 backend: str = "dshow", *, max_reconnects: int = 3, reconnect_after: int = 60,
                 reconnect_cooldown_s: float = 0.5) -> None:
        self.cam_id = cam_id
        self.source = int(source)
        self.req_width = int(width)
        self.req_height = int(height)
        self.req_fps = int(fps)
        self.backend = backend
        self.max_reconnects = int(max_reconnects)
        self.reconnect_after = int(reconnect_after)
        self.reconnect_cooldown_s = float(reconnect_cooldown_s)
        self.cap: cv2.VideoCapture | None = None
        self.thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        # Keep only the newest frames: detection is slower than the camera, and an
        # unbounded backlog would grow memory and add latency to the live view.
        self._max_backlog = 3
        self._frames: deque[tuple[float, np.ndarray]] = deque(maxlen=self._max_backlog)
        self.dropped_stale = 0
        self.frames_read = 0
        self.read_failures = 0
        self.consecutive_failures = 0
        self.reconnects = 0            # successful reopens
        self.reconnect_attempts = 0    # reopen attempts made
        self.reconnect_failures = 0    # attempts that failed
        self.reconnecting = False      # True while a reopen is in progress
        self.ended = False
        self.error = ""
        self.width = 0
        self.height = 0
        self.actual_fps = 0.0
        self._first_frame_ts: float | None = None

    def open(self) -> "LiveCamera":
        api = BACKENDS.get(self.backend, cv2.CAP_DSHOW)
        cap = cv2.VideoCapture(self.source, api)
        if not cap.isOpened():
            cap.release()
            raise CameraUnavailableError(
                f"{self.cam_id}: could not open camera index {self.source} (backend {self.backend}). "
                "Check that the camera is connected, in USB Webcam mode for GoPro, and not in use elsewhere."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
        if self.req_fps:
            cap.set(cv2.CAP_PROP_FPS, self.req_fps)
        deadline = time.perf_counter() + 5.0
        frame = None
        while time.perf_counter() < deadline:
            ok, f = cap.read()
            if ok and f is not None and f.size:
                frame = f
                break
            time.sleep(0.05)
        if frame is None:
            cap.release()
            raise CameraUnavailableError(
                f"{self.cam_id}: camera index {self.source} opened but produced no frame within 5 s. "
                "A virtual camera without an active feed or a busy device behaves like this."
            )
        self.cap = cap
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or frame.shape[1])
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or frame.shape[0])
        self.actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        with self._lock:
            self._frames.append((time.perf_counter(), frame))
            self.frames_read += 1
            self._first_frame_ts = self._frames[0][0]
        return self

    def start(self) -> None:
        if self.cap is None:
            raise CameraUnavailableError(f"{self.cam_id}: open() must be called first")
        self.thread = threading.Thread(target=self._loop, name=f"cam-{self.cam_id}", daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        assert self.cap is not None
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if ok and frame is not None and frame.size:
                ts = time.perf_counter()
                with self._lock:
                    if len(self._frames) >= self._max_backlog:
                        self.dropped_stale += 1
                    self._frames.append((ts, frame))
                    self.frames_read += 1
                self.consecutive_failures = 0
            else:
                self.read_failures += 1
                self.consecutive_failures += 1
                if self.consecutive_failures >= self.reconnect_after:
                    if self._try_reconnect():
                        continue
                    self.ended = True
                    self.error = (f"camera stopped delivering frames and reconnect failed "
                                  f"({self.reconnect_attempts} attempt(s))")
                    break
                time.sleep(0.01)

    def _try_reconnect(self) -> bool:
        """Reopen the device after a sustained stream loss. Bounded by `max_reconnects`."""
        if self._stop.is_set() or self.reconnect_attempts >= self.max_reconnects:
            return False
        self.reconnect_attempts += 1
        self.reconnecting = True
        stale, self.cap = self.cap, None
        if stale is not None:
            try:
                stale.release()
            except Exception:  # noqa: BLE001 - a dead device may raise on release
                pass
        self.consecutive_failures = 0
        time.sleep(self.reconnect_cooldown_s)
        try:
            self.open()
        except Exception as exc:  # noqa: BLE001 - reported through stats(), never fatal
            self.reconnect_failures += 1
            self.error = f"reconnect {self.reconnect_attempts}/{self.max_reconnects} failed: {exc}"
            return False
        finally:
            self.reconnecting = False
        self.reconnects += 1
        self.error = ""
        return True

    def pop_frames(self) -> list[tuple[float, np.ndarray]]:
        with self._lock:
            out = list(self._frames)
            self._frames.clear()
        return out

    def stop(self) -> None:
        self._stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def stats(self) -> dict[str, Any]:
        return {"cam_id": self.cam_id, "source": self.source, "backend": self.backend,
                "requested": [self.req_width, self.req_height, self.req_fps],
                "actual": [self.width, self.height, round(self.actual_fps, 1)],
                "frames_read": self.frames_read, "read_failures": self.read_failures,
                "dropped_stale": self.dropped_stale,
                "reconnect": {"max_attempts": self.max_reconnects,
                              "attempts": self.reconnect_attempts, "succeeded": self.reconnects,
                              "failed": self.reconnect_failures, "in_progress": self.reconnecting},
                "ended": self.ended, "error": self.error}


class CameraManager:
    """Provides paired frames from two cameras (live) or two files (recorded)."""

    def __init__(self, cfg: dict, project_root: Path | str) -> None:
        self.cfg = dict(cfg or {})
        self.project_root = Path(project_root)
        self.mode = str(self.cfg.get("mode", "auto")).lower()
        sync_cfg = self.cfg.get("sync") or {}
        self.sync = FrameSynchronizer(tolerance_s=float(sync_cfg.get("tolerance_ms", 50)) / 1000.0,
                                      buffer_size=int(sync_cfg.get("buffer_size", 300)))
        self.live: dict[str, LiveCamera] = {}
        self.caps: dict[str, cv2.VideoCapture | None] = {}
        self.opened = False
        self.devices: list[CameraDevice] = []
        self.source_info: dict[str, Any] = {}
        self.file_fps = {"camera1": 30.0, "camera2": 30.0}
        self.file_frames = {"camera1": 0, "camera2": 0}
        self.offset_s = {"camera1": 0.0, "camera2": 0.0}
        self.monocular = False
        rec = self.cfg.get("reconnect") or {}
        self.reconnect_cfg = {"max_reconnects": int(rec.get("max_attempts", 3)),
                              "reconnect_after": int(rec.get("after_consecutive_failures", 60)),
                              "reconnect_cooldown_s": float(rec.get("cooldown_s", 0.5))}

    # ------------------------------------------------------------------ open
    def open(self) -> "CameraManager":
        self.source_info = {"mode": self.mode, "gopro_transport": go_pro_transport_status()}
        if self.mode == "files":
            self._open_files()
        elif self.mode in ("auto", "explicit"):
            self._open_live()
        else:
            raise CameraUnavailableError(f"unknown cameras.mode {self.mode!r}; use auto | explicit | files")
        self.opened = True
        return self

    def _open_live(self) -> None:
        if self.mode == "auto":
            auto = self.cfg.get("auto") or {}
            self.devices = probe_cameras(max_index=int(auto.get("probe_max_index", 8)),
                                         backend=str(auto.get("backend", "dshow")))
            self.source_info["probed"] = [d.to_dict() for d in self.devices]
            try:
                dev1, dev2 = select_two_cameras(self.devices, prefer_tokens=auto.get("prefer_tokens", ["gopro"]))
            except CameraUnavailableError as exc:
                self.source_info["error"] = str(exc)
                raise
            width, height, fps = int(auto.get("width", 1280)), int(auto.get("height", 720)), int(auto.get("fps", 30))
            backend = str(auto.get("backend", "dshow"))
            specs = {"camera1": (dev1.index, dev1.name, dev1.kind, width, height, fps, backend),
                     "camera2": (dev2.index, dev2.name, dev2.kind, width, height, fps, backend)}
        else:
            explicit = self.cfg.get("explicit") or {}
            specs = {}
            for cid in CAMERA_IDS:
                c = explicit.get(cid) or {}
                if c.get("source") is None:
                    raise CameraUnavailableError(
                        f"cameras.explicit.{cid}.source is not set; set it to a camera index or use cameras.mode: auto")
                specs[cid] = (int(c["source"]), c.get("name"), "explicit",
                              int(c.get("width", 1280)), int(c.get("height", 720)),
                              int(c.get("fps", 30)), str(c.get("backend", "dshow")))
        try:
            for cid, (src, name, kind, w, h, fps, backend) in specs.items():
                cam = LiveCamera(cid, src, w, h, fps, backend, **self.reconnect_cfg).open()
                self.live[cid] = cam
                cam.start()
            self.source_info["sources"] = {cid: {"index": s[0], "name": s[1], "kind": s[2]} for cid, s in specs.items()}
        except Exception:
            self.close()
            raise

    def _resolve(self, p: str | None) -> Path | None:
        if not p:
            return None
        path = Path(p)
        if not path.is_absolute():
            path = self.project_root / path
        return path

    def _open_files(self) -> None:
        files = self.cfg.get("files") or {}
        p1 = self._resolve(files.get("camera1"))
        p2 = self._resolve(files.get("camera2"))
        if p1 is None:
            raise CameraUnavailableError("cameras.files.camera1 must point to a video file")
        for cid, p in (("camera1", p1), ("camera2", p2)):
            if p is None:
                self.caps[cid] = None
                continue
            if not p.is_file():
                raise CameraUnavailableError(f"cameras.files.{cid}: video file not found: {p}")
            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                raise CameraUnavailableError(f"cameras.files.{cid}: cannot decode video: {p}")
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
            self.file_fps[cid] = fps
            self.file_frames[cid] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self.offset_s[cid] = float(files.get(f"{cid}_timestamp_offset_ms", 0.0)) / 1000.0
            self.caps[cid] = cap
        self.monocular = p2 is None
        self.source_info["files"] = {cid: (str(self._resolve((files.get(cid)))) if files.get(cid) else None)
                                     for cid in CAMERA_IDS}
        self.source_info["fps"] = dict(self.file_fps)
        self.source_info["frames"] = dict(self.file_frames)
        self.source_info["monocular"] = self.monocular

    # --------------------------------------------------------------- reading
    def iter_pairs(self, stop_event: threading.Event | None = None, max_frames: int | None = None,
                   duration_s: float | None = None) -> Iterator[FramePair]:
        if not self.opened:
            self.open()
        if self.mode == "files":
            yield from self._iter_file_pairs(stop_event, max_frames, duration_s)
        else:
            yield from self._iter_live_pairs(stop_event, max_frames, duration_s)

    def _iter_file_pairs(self, stop_event, max_frames, duration_s) -> Iterator[FramePair]:
        c1, c2 = self.caps["camera1"], self.caps.get("camera2")
        assert c1 is not None
        fps1 = self.file_fps["camera1"]
        fps2 = self.file_fps["camera2"]
        idx = 0
        t_start = None
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if max_frames is not None and idx >= max_frames:
                break
            ok1, f1 = c1.read()
            if not ok1 or f1 is None:
                break
            f2 = None
            if c2 is not None:
                ok2, f2 = c2.read()
                if not ok2:
                    f2 = None
            t1 = idx / fps1 + self.offset_s["camera1"]
            t2 = idx / fps2 + self.offset_s["camera2"]
            t = max(t1, t2)
            dt = abs(t1 - t2)
            if t_start is None:
                t_start = t
            if duration_s is not None and (t - t_start) > duration_s:
                break
            yield FramePair(t=t, frame1=f1, frame2=f2, dt_s=dt, index=idx, cam1_stamp=t1, cam2_stamp=t2)
            idx += 1

    def _iter_live_pairs(self, stop_event, max_frames, duration_s) -> Iterator[FramePair]:
        cams = [self.live["camera1"], self.live["camera2"]]
        idx = 0
        t_start = None
        last_progress = time.perf_counter()
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if max_frames is not None and idx >= max_frames:
                break
            got_any = False
            for cam in cams:
                for ts, frame in cam.pop_frames():
                    got_any = True
                    last_progress = time.perf_counter()
                    cid = cam.cam_id
                    for (ts1, f1, ts2, f2, dt) in self.sync.push(cid, ts, frame):
                        t = 0.5 * (ts1 + ts2)
                        if t_start is None:
                            t_start = t
                        if duration_s is not None and (t - t_start) > duration_s:
                            return
                        yield FramePair(t=t, frame1=f1, frame2=f2, dt_s=dt, index=idx, cam1_stamp=ts1, cam2_stamp=ts2)
                        idx += 1
                        if max_frames is not None and idx >= max_frames:
                            return
            if not got_any:
                if all(c.ended for c in cams):
                    break
                # A camera that is reconnecting may legitimately be silent for the
                # whole reopen (cooldown + up to 5 s to prime a frame).
                stall_limit = 30.0 if any(c.reconnecting for c in cams) else 10.0
                if time.perf_counter() - last_progress > stall_limit:
                    errs = "; ".join(f"{c.cam_id}: {c.error or 'no frames'}"
                                     f" (reconnects {c.reconnect_attempts}/{c.max_reconnects})" for c in cams)
                    raise CameraUnavailableError(
                        f"no synchronized frames received for {stall_limit:.0f} s ({errs})")
                time.sleep(0.002)

    # ----------------------------------------------------------------- close
    def close(self) -> None:
        for cam in self.live.values():
            try:
                cam.stop()
            except Exception:
                pass
        self.live.clear()
        for cap in self.caps.values():
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
        self.caps.clear()
        self.opened = False

    def status(self) -> dict[str, Any]:
        st: dict[str, Any] = {"mode": self.mode, "monocular": self.monocular, "opened": self.opened,
                              "sync": self.sync.stats()}
        if self.live:
            st["cameras"] = {cid: cam.stats() for cid, cam in self.live.items()}
        if self.caps:
            st["files"] = {"fps": self.file_fps, "frames": self.file_frames}
        return st

    def __enter__(self) -> "CameraManager":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()
