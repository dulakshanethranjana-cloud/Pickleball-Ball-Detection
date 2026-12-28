"""Composite live dashboard rendered with OpenCV (no extra UI dependencies).

Canvas (default 1600x900):
  header
  +-------------------------------+  +------------------------------------------+
  | CAMERA 1 feed (annotated)     |  |  3D TRAJECTORY (world frame, metres)     |
  +-------------------------------+  +------------------------------------------+
  | CAMERA 2 feed (annotated)     |  +------------------+  +--------------------+
  +-------------------------------+  | TOP-DOWN COURT   |  | METRICS / STATUS   |
                                     +------------------+  +--------------------+
                                     | LEGEND / SYNC / MESSAGES                 |
                                     +------------------------------------------+

Every colour is used consistently (see trajectory_display):
  cyan = MEASURED, amber = ESTIMATED, magenta dashed = PREDICTED.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from calibration.court_model import CourtModel
from calibration.stereo_calibration import extrinsics_from_look_at
from trajectory.trajectory_3d import WorldUpdate
from visualization.trajectory_display import (BAD, COASTED_COLOR, ESTIMATED, GOOD, MEASURED, MUTED,
                                               PREDICTED, TRACKED_COLOR, WARN, WHITE, draw_dashed_line,
                                               draw_dashed_polyline, put_text)

BG = (22, 22, 26)
PANEL = (33, 33, 40)
PANEL_BORDER = (66, 66, 78)
HEADER_BG = (40, 42, 52)
STATUS_COLORS = {"OK": GOOD, "WARN": WARN, "ERROR": BAD, "N/A": MUTED, "OFF": MUTED}


@dataclass
class DashboardState:
    frame_index: int = 0
    timestamp: float = 0.0
    frames: tuple = (None, None)                 # annotated BGR frames
    tracks: tuple = ([], [])
    primaries: tuple = (None, None)
    n_detections: tuple = (0, 0)
    world_update: WorldUpdate | None = None
    world_history_measured: list = field(default_factory=list)
    world_history_estimated: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    cameras: dict = field(default_factory=dict)
    sync: dict = field(default_factory=dict)
    calibration_note: str = ""
    messages: list = field(default_factory=list)


class Dashboard:
    WIDTH = 1600
    HEIGHT = 900

    def __init__(self, *, model_name: str, tracker_name: str, motion_filter: str = "none",
                 source_label: str = "LIVE CAMERAS", stereo=None, court: CourtModel | None = None,
                 width: int = 1600, height: int = 900) -> None:
        self.model_name = model_name
        self.tracker_name = tracker_name
        self.motion_filter = motion_filter
        self.source_label = source_label
        self.stereo = stereo
        self.court = court or CourtModel()
        self.width = int(width)
        self.height = int(height)
        # Panel rectangles (x0, y0, w, h)
        self.rect_header = (0, 0, self.width, 48)
        left_w = 772
        self.rect_cam1 = (10, 58, left_w, 408)
        self.rect_cam2 = (10, 476, left_w, 408)
        self.rect_3d = (792, 58, 798, 396)
        self.rect_top = (792, 464, 396, 320)
        self.rect_metrics = (1198, 464, 392, 320)
        self.rect_footer = (792, 794, 798, 90)
        self._init_3d_view()

    # ------------------------------------------------------------------ 3D virtual camera
    def _init_3d_view(self) -> None:
        x0, y0, w, h = self.rect_3d
        self._v_eye = np.array([-11.0, -20.0, 12.5])
        R, t = extrinsics_from_look_at(self._v_eye, np.array([0.0, 1.2, 0.2]))
        f = (w / 2.0) / math.tan(math.radians(25.0))
        self._v_R, self._v_t, self._v_f, self._v_cx, self._v_cy = R, t, f, w / 2.0, h / 2.0

        corners = np.array(self.court.corners(), dtype=np.float64)
        corners = np.vstack([corners, corners + np.array([0.0, 0.0, 3.0])])
        uv = self._proj_virtual(corners)
        self._uv_min = uv.min(axis=0)
        self._uv_max = uv.max(axis=0)
        pad = 26.0
        self._s3 = min((w - 2 * pad) / max(self._uv_max[0] - self._uv_min[0], 1e-6),
                       (h - 2 * pad - 16) / max(self._uv_max[1] - self._uv_min[1], 1e-6))
        self._u0 = 0.5 * (self._uv_min[0] + self._uv_max[0])
        self._v0 = 0.5 * (self._uv_min[1] + self._uv_max[1])

    def _proj_virtual(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        Xc = X @ self._v_R.T + self._v_t
        z = np.where(np.abs(Xc[:, 2]) < 1e-6, 1e-6, Xc[:, 2])
        u = self._v_f * Xc[:, 0] / z + self._v_cx
        v = self._v_f * Xc[:, 1] / z + self._v_cy
        return np.stack([u, v], axis=1)

    def _p3(self, X) -> tuple[int, int]:
        uv = self._proj_virtual(np.asarray(X, dtype=np.float64).reshape(-1, 3))[0]
        x0, y0, w, h = self.rect_3d
        px = x0 + w / 2.0 + (uv[0] - self._u0) * self._s3
        py = y0 + h / 2.0 + 8 + (uv[1] - self._v0) * self._s3
        return int(round(px)), int(round(py))

    # ------------------------------------------------------------------ primitives
    @staticmethod
    def _panel(img: np.ndarray, rect, title: str = "", border=PANEL_BORDER) -> None:
        x0, y0, w, h = rect
        cv2.rectangle(img, (x0, y0), (x0 + w - 1, y0 + h - 1), PANEL, -1)
        cv2.rectangle(img, (x0, y0), (x0 + w - 1, y0 + h - 1), border, 1)
        if title:
            cv2.rectangle(img, (x0 + 1, y0 + 1), (x0 + w - 2, y0 + 24), (45, 45, 54), -1)
            put_text(img, title, (x0 + 8, y0 + 18), 0.48, WHITE, 1, shadow=False)

    @staticmethod
    def _chip(img: np.ndarray, text: str, x_right: int, y: int, status: str = "OK", scale: float = 0.42) -> int:
        color = STATUS_COLORS.get(status, MUTED)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x0 = x_right - tw - 14
        cv2.rectangle(img, (x0, y - th - 6), (x_right, y + 5), color, -1)
        put_text(img, text, (x0 + 7, y), scale, (16, 16, 16), 1, shadow=False)
        return x0

    @staticmethod
    def _bar(img: np.ndarray, x: int, y: int, w: int, h: int, value: float, color) -> None:
        value = max(0.0, min(1.0, float(value)))
        cv2.rectangle(img, (x, y), (x + w, y + h), (55, 55, 65), -1)
        cv2.rectangle(img, (x, y), (x + int(w * value), y + h), color, -1)

    # ------------------------------------------------------------------ camera panels
    def _camera_panel(self, img: np.ndarray, rect, frame, cam_key: str, cam_title: str, state: DashboardState,
                      cam_index: int) -> None:
        x0, y0, w, h = rect
        status = state.sync.get(f"status_{cam_key}", "OK")
        primary = state.primaries[cam_index]
        border = PANEL_BORDER if status == "OK" else STATUS_COLORS.get(status, PANEL_BORDER)
        self._panel(img, rect, cam_title, border)
        area_y = y0 + 26
        area_h = h - 27
        if frame is None:
            put_text(img, f"{cam_title}: NO VIDEO SIGNAL", (x0 + 20, area_y + area_h // 2 - 8), 0.62, BAD, 2)
            put_text(img, state.sync.get(f"detail_{cam_key}", "camera not available"), (x0 + 20, area_y + area_h // 2 + 18), 0.44, MUTED, 1)
            return
        fh, fw = frame.shape[:2]
        scale = min(w / fw, area_h / fh)
        nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(frame, (nw, nh), interpolation=interp)
        ox = x0 + (w - nw) // 2
        oy = area_y + (area_h - nh) // 2
        img[oy:oy + nh, ox:ox + nw] = resized
        # status chips in the panel header
        n_det = state.n_detections[cam_index]
        chip_text = "NO BALL" if primary is None else ("TRACKED" if primary.state == "tracked" else "COASTED")
        chip_status = ("OK" if primary.state == "tracked" else "WARN") if primary is not None else "N/A"
        cx = self._chip(img, f"{chip_text}", x0 + w - 6, y0 + 18, chip_status)
        cx = self._chip(img, f"dets {n_det}", cx - 6, y0 + 18, "OK" if n_det else "N/A")
        if primary is not None:
            put_text(img, f"ID {primary.track_id}", (cx - 70, y0 + 18), 0.46, WHITE, 1, shadow=False)

    # ------------------------------------------------------------------ 3D panel
    def _panel3d(self, img: np.ndarray, state: DashboardState) -> None:
        self._panel(img, self.rect_3d, "3D TRAJECTORY  (world frame, metres: +X across, +Y down-court, +Z up)")
        c = self.court
        # painted court lines on the floor
        for seg in c.line_segments():
            p1, p2 = np.array(seg["p1"]), np.array(seg["p2"])
            if seg["kind"] == "line":
                cv2.line(img, self._p3(p1), self._p3(p2), (140, 145, 160), 1, cv2.LINE_AA)
            else:  # net top
                draw_dashed_line(img, self._p3(p1), self._p3(p2), (215, 215, 225), 1, 6, 4)
        for post in c.net_posts():
            cv2.line(img, self._p3(post), self._p3((post[0], post[1], c.net_height_post_m)), (170, 175, 190), 1, cv2.LINE_AA)
        # world axes at origin
        o = self._p3((0, 0, 0))
        cv2.arrowedLine(img, o, self._p3((1.0, 0, 0)), (90, 160, 255), 1, cv2.LINE_AA, tipLength=0.25)
        cv2.arrowedLine(img, o, self._p3((0, 1.0, 0)), (110, 230, 110), 1, cv2.LINE_AA, tipLength=0.25)
        cv2.arrowedLine(img, o, self._p3((0, 0, 1.0)), (255, 140, 110), 1, cv2.LINE_AA, tipLength=0.25)
        put_text(img, "X", (self._p3((1.1, 0, 0))[0] + 2, self._p3((1.1, 0, 0))[1]), 0.36, (90, 160, 255), 1)
        put_text(img, "Y", (self._p3((0, 1.15, 0))[0] + 2, self._p3((0, 1.15, 0))[1]), 0.36, (110, 230, 110), 1)
        put_text(img, "Z", (self._p3((0, 0, 1.15))[0] + 2, self._p3((0, 0, 1.15))[1]), 0.36, (255, 140, 110), 1)

        if not state.world_history_estimated and state.world_update is None:
            put_text(img, "3D RECONSTRUCTION UNAVAILABLE", (self.rect_3d[0] + 70, self.rect_3d[1] + 200), 0.62, WARN, 2)
            put_text(img, "stereo calibration missing or no matched ball in both cameras",
                     (self.rect_3d[0] + 70, self.rect_3d[1] + 228), 0.44, MUTED, 1)
            self._legend3d(img)
            return

        # history: estimated polyline + measured markers
        est = state.world_history_estimated[-600:]
        if len(est) >= 2:
            pts = [self._p3((p.x, p.y, p.z)) for p in est]
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(img, a, b, ESTIMATED, 2, cv2.LINE_AA)
        for p in state.world_history_measured[-200:][::2]:
            cv2.circle(img, self._p3((p.x, p.y, p.z)), 2, MEASURED, -1, cv2.LINE_AA)
        wu = state.world_update
        if wu is not None and wu.predicted:
            pts = [self._p3((p.x, p.y, p.z)) for p in wu.predicted]
            if wu.estimate is not None:
                pts = [self._p3((wu.estimate.x, wu.estimate.y, wu.estimate.z))] + pts
            draw_dashed_polyline(img, pts, PREDICTED, 2, 8, 5)
            for pt in pts[1::2]:
                cv2.circle(img, pt, 2, PREDICTED, -1, cv2.LINE_AA)
        if est:
            cur = est[-1]
            floor = self._p3((cur.x, cur.y, 0.0))
            ball = self._p3((cur.x, cur.y, cur.z))
            draw_dashed_line(img, floor, ball, (120, 120, 130), 1, 4, 4)
            cv2.circle(img, floor, 4, (90, 90, 100), -1, cv2.LINE_AA)
            accepted = bool(wu is not None and wu.accepted and wu.measured is not None
                            and wu.measured.state == "measured")
            color = MEASURED if accepted else (ESTIMATED if cur.state == "estimated" else PREDICTED)
            cv2.circle(img, ball, 7, color, -1, cv2.LINE_AA)
            cv2.circle(img, ball, 9, (10, 10, 10), 1, cv2.LINE_AA)
            tag = "MEASURED" if accepted else ("ESTIMATED" if cur.state == "estimated" else "PREDICTED")
            put_text(img, f"{tag}  ({cur.x:.2f}, {cur.y:.2f}, {cur.z:.2f})", (ball[0] + 12, ball[1] - 8), 0.44, color, 1)
        self._legend3d(img)

    def _legend3d(self, img: np.ndarray) -> None:
        x0, y0, w, h = self.rect_3d
        y = y0 + h - 14
        items = [("MEASURED", MEASURED, False), ("ESTIMATED", ESTIMATED, False), ("PREDICTED", PREDICTED, True)]
        x = x0 + w - 360
        for name, color, dashed in items:
            if dashed:
                draw_dashed_line(img, (x, y - 4), (x + 30, y - 4), color, 2, 6, 4)
            else:
                cv2.line(img, (x, y - 4), (x + 30, y - 4), color, 3, cv2.LINE_AA)
            put_text(img, name, (x + 36, y), 0.4, WHITE, 1)
            x += 122

    # ------------------------------------------------------------------ top-down panel
    def _panel_topdown(self, img: np.ndarray, state: DashboardState) -> None:
        self._panel(img, self.rect_top, "TOP-DOWN COURT  (metres)")
        x0, y0, w, h = self.rect_top
        c = self.court
        xs = [-c.half_width - 1.2, c.half_width + 1.2]
        ys = [-c.half_length - 1.5, c.half_length + 1.5]
        cams = []
        if self.stereo is not None:
            for idx in (1, 2):
                ctr = self.stereo.camera_center(idx)
                cams.append(ctr)
                xs.extend([ctr[0] - 0.6, ctr[0] + 0.6])
                ys.extend([ctr[1] - 0.6, ctr[1] + 0.6])
        xs[0] = min(xs[0], -5.0); xs[1] = max(xs[1], 5.0)
        ys[0] = min(ys[0], -9.0); ys[1] = max(ys[1], 9.0)
        ax0, ay0, aw, ah = x0 + 12, y0 + 34, w - 24, h - 46
        s = min(aw / (xs[1] - xs[0]), ah / (ys[1] - ys[0]))
        cx = ax0 + aw / 2.0
        cy = ay0 + ah / 2.0
        mx = 0.5 * (xs[0] + xs[1])
        my = 0.5 * (ys[0] + ys[1])

        def tp(x: float, y: float) -> tuple[int, int]:
            return int(round(cx + (x - mx) * s)), int(round(cy - (y - my) * s))

        # court surface
        hw, hl, k = c.half_width, c.half_length, c.kitchen_half_length_m
        poly = np.array([tp(-hw, -hl), tp(hw, -hl), tp(hw, hl), tp(-hw, hl)], dtype=np.int32)
        cv2.fillPoly(img, [poly], (38, 66, 58), cv2.LINE_AA)
        for seg in c.line_segments():
            if seg["kind"] == "line":
                cv2.line(img, tp(seg["p1"][0], seg["p1"][1]), tp(seg["p2"][0], seg["p2"][1]), (205, 205, 210), 1, cv2.LINE_AA)
        # net
        cv2.line(img, tp(-hw, 0), tp(hw, 0), (150, 120, 230), 2, cv2.LINE_AA)
        put_text(img, "NET", (tp(hw, 0)[0] + 2, tp(hw, 0)[1] + 4), 0.34, (170, 150, 235), 1)
        put_text(img, "FAR", (x0 + w - 42, y0 + 40), 0.36, MUTED, 1)
        put_text(img, "NEAR", (x0 + w - 48, y0 + h - 8), 0.36, MUTED, 1)

        # trajectories
        est = state.world_history_estimated[-600:]
        if len(est) >= 2:
            pts = [tp(p.x, p.y) for p in est]
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(img, a, b, ESTIMATED, 2, cv2.LINE_AA)
        for p in state.world_history_measured[-200:]:
            cv2.circle(img, tp(p.x, p.y), 2, MEASURED, -1, cv2.LINE_AA)
        wu = state.world_update
        if wu is not None and wu.predicted:
            pts = [tp(p.x, p.y) for p in wu.predicted]
            if wu.estimate is not None:
                pts = [tp(wu.estimate.x, wu.estimate.y)] + pts
            draw_dashed_polyline(img, pts, PREDICTED, 2, 6, 4)
        if est:
            cur = est[-1]
            pt = tp(cur.x, cur.y)
            accepted = bool(wu is not None and wu.accepted and wu.measured is not None
                            and wu.measured.state == "measured")
            color = MEASURED if accepted else (ESTIMATED if cur.state == "estimated" else PREDICTED)
            cv2.circle(img, pt, 5, color, -1, cv2.LINE_AA)
            cv2.circle(img, pt, 7, (10, 10, 10), 1, cv2.LINE_AA)
        # camera positions
        for i, ctr in enumerate(cams):
            p = tp(float(ctr[0]), float(ctr[1]))
            if x0 <= p[0] <= x0 + w and y0 <= p[1] <= y0 + h:
                cv2.drawMarker(img, p, (90, 200, 255), cv2.MARKER_TRIANGLE_UP, 10, 2)
                put_text(img, f"C{i + 1}", (p[0] + 6, p[1] + 4), 0.36, (90, 200, 255), 1)

    # ------------------------------------------------------------------ metrics panel
    def _panel_metrics(self, img: np.ndarray, state: DashboardState) -> None:
        self._panel(img, self.rect_metrics, "METRICS / STATUS")
        x0, y0, w, h = self.rect_metrics
        x = x0 + 10
        y = y0 + 42
        st = state.stats or {}
        put_text(img, "PERFORMANCE", (x, y), 0.44, (120, 190, 255), 1, shadow=False)
        y += 17
        put_text(img, f"FPS {st.get('fps', 0.0):5.1f}   frame {st.get('frame_ms', 0.0):5.1f} ms", (x, y), 0.42, WHITE); y += 15
        put_text(img, f"detect {st.get('detect_ms', 0.0):5.1f}  track {st.get('track_ms', 0.0):4.1f}  3D {st.get('tri_ms', 0.0):4.1f} ms", (x, y), 0.42, WHITE); y += 15
        put_text(img, f"CPU {st.get('cpu_percent', 0.0):5.1f}%   RAM {st.get('rss_mb', 0.0):6.0f} MB   drop {st.get('dropped_pairs', 0)}", (x, y), 0.42, WHITE); y += 19

        put_text(img, f"TRACKING [{self.tracker_name}" + (f" + UKF motion]" if self.motion_filter != "none" else "]"), (x, y), 0.44, (120, 190, 255), 1, shadow=False)
        y += 17
        for i, name in enumerate(("CAM1", "CAM2")):
            tr = state.primaries[i]
            if tr is None:
                put_text(img, f"{name}  no track", (x, y), 0.42, MUTED); y += 15
            else:
                col = TRACKED_COLOR if tr.state == "tracked" else COASTED_COLOR
                s_txt = "TRACKED " if tr.state == "tracked" else "COASTED "
                put_text(img, f"{name}  ID {tr.track_id}  {s_txt} score {tr.score:.2f} conf {tr.confidence:.2f}", (x, y), 0.42, col)
                y += 15
        sync = state.sync or {}
        put_text(img, f"SYNC  paired {sync.get('paired', 0)}  dt {sync.get('dt_ms', 0.0):4.1f} ms  ok {sync.get('sync_ok_ratio', 0.0) * 100:3.0f}%", (x, y), 0.42, WHITE); y += 19

        put_text(img, "3D RECONSTRUCTION", (x, y), 0.44, (120, 190, 255), 1, shadow=False)
        y += 17
        wu = state.world_update
        est = state.world_history_estimated[-1] if state.world_history_estimated else None
        if est is None:
            put_text(img, "no 3D estimate", (x, y), 0.42, MUTED); y += 15
            put_text(img, state.calibration_note or "calibration unavailable", (x, y), 0.38, MUTED); y += 15
        else:
            if wu is not None and wu.accepted and wu.measured is not None and wu.measured.state == "measured":
                tag, tag_col = "MEASURED", MEASURED
            elif est.state == "estimated":
                tag, tag_col = "ESTIMATED (filtered)", ESTIMATED
            else:
                tag, tag_col = "PREDICTED (coasting)", PREDICTED
            put_text(img, f"state: {tag}", (x, y), 0.42, tag_col); y += 16
            put_text(img, f"X {est.x:+7.3f}  Y {est.y:+7.3f}  Z {est.z:+6.3f} m", (x, y), 0.44, WHITE); y += 16
            speed = math.sqrt(est.vx ** 2 + est.vy ** 2 + est.vz ** 2)
            put_text(img, f"speed {speed:5.2f} m/s   v=({est.vx:+.2f}, {est.vy:+.2f}, {est.vz:+.2f})", (x, y), 0.42, WHITE); y += 16
            rc = wu.reconstruction_confidence if wu is not None else est.confidence
            put_text(img, f"recon conf {rc:.2f}", (x, y), 0.42, WHITE)
            self._bar(img, x + 118, y - 10, w - 140, 10, rc, tag_col)
            y += 17
            reproj = wu.measured.reproj_error_px if (wu is not None and wu.measured is not None) else None
            msg = (f"reproj {reproj:.2f} px" if reproj is not None else "reproj n/a") + \
                  (f"  sync dt {sync.get('dt_ms', 0.0):.1f} ms")
            put_text(img, msg, (x, y), 0.42, WHITE); y += 15
            if wu is not None and wu.message:
                put_text(img, wu.message[:52], (x, y), 0.38, MUTED); y += 15

    # ------------------------------------------------------------------ header / footer
    def _header(self, img: np.ndarray, state: DashboardState) -> None:
        x0, y0, w, h = self.rect_header
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), HEADER_BG, -1)
        put_text(img, "PICKLEBALL AI  |  DUAL-CAMERA 3D BALL TRACKING", (14, 22), 0.62, WHITE, 2, shadow=False)
        put_text(img, f"model: {self.model_name}   tracker: {self.tracker_name}" +
                 (f" + ukf-motion" if self.motion_filter != "none" else ""), (14, 41), 0.44, MUTED, 1, shadow=False)
        right = f"{self.source_label}   frame {state.frame_index}   t={state.timestamp:6.2f}s"
        (tw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        put_text(img, right, (w - tw - 14, 30), 0.48, WHITE, 1, shadow=False)

    def _footer(self, img: np.ndarray, state: DashboardState) -> None:
        self._panel(img, self.rect_footer)
        x0, y0, w, h = self.rect_footer
        x = x0 + 10
        y = y0 + 20
        legend = [("MEASURED (detection / triangulated)", MEASURED, False),
                  ("ESTIMATED (filtered / coasted)", ESTIMATED, False),
                  ("PREDICTED (forecast)", PREDICTED, True)]
        for name, color, dashed in legend:
            if dashed:
                draw_dashed_line(img, (x, y - 4), (x + 26, y - 4), color, 2, 6, 4)
            else:
                cv2.line(img, (x, y - 4), (x + 26, y - 4), color, 3, cv2.LINE_AA)
            put_text(img, name, (x + 32, y), 0.4, WHITE, 1, shadow=False)
            x += 32 + 8 * len(name) + 22
        y += 22
        x = x0 + 10
        for key, label in (("camera1", "CAM1"), ("camera2", "CAM2"), ("sync", "SYNC"), ("detector", "DETECTOR"),
                           ("tracker", "TRACKER"), ("calibration", "CALIB")):
            status = state.sync.get(f"status_{key}", "N/A")
            x = self._chip(img, f"{label} {status}", x + 84, y, status)
            x += 8
        y += 22
        msg = " | ".join(state.messages[-2:]) if state.messages else "press q or ESC in the window to stop"
        put_text(img, msg[:118], (x0 + 10, y), 0.4, MUTED, 1, shadow=False)

    # ------------------------------------------------------------------ public
    def render(self, state: DashboardState) -> np.ndarray:
        img = np.full((self.height, self.width, 3), BG, dtype=np.uint8)
        self._header(img, state)
        cam_info = state.cameras or {}
        self._camera_panel(img, self.rect_cam1, state.frames[0], "camera1",
                           f"CAMERA 1  -  {cam_info.get('camera1', 'source unknown')}", state, 0)
        self._camera_panel(img, self.rect_cam2, state.frames[1], "camera2",
                           f"CAMERA 2  -  {cam_info.get('camera2', 'source unknown')}", state, 1)
        self._panel3d(img, state)
        self._panel_topdown(img, state)
        self._panel_metrics(img, state)
        self._footer(img, state)
        return img
