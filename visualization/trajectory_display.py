"""2D overlay drawing: tracks, trails, predicted paths, labels.

Colour convention used across the whole dashboard:
  MEASURED  = cyan      (a real detection / triangulated observation)
  ESTIMATED = amber     (smoothed/filtered estimate or coasted prediction)
  PREDICTED = magenta   (future forecast - dashed)
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from tracking.base import Track

MEASURED = (255, 230, 0)     # BGR cyan
ESTIMATED = (0, 200, 255)    # BGR amber
PREDICTED = (255, 0, 230)    # BGR magenta
TRACKED_COLOR = (80, 230, 80)
COASTED_COLOR = (0, 190, 255)
OTHER_TRACK = (170, 170, 170)
WHITE = (240, 240, 240)
MUTED = (150, 150, 150)
GOOD = (90, 220, 90)
WARN = (0, 190, 255)
BAD = (70, 70, 240)


def put_text(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.5,
             color=WHITE, thickness: int = 1, shadow: bool = True) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    if shadow:
        cv2.putText(img, text, (org[0] + 1, org[1] + 1), font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, color, thickness, cv2.LINE_AA)


def draw_dashed_line(img: np.ndarray, p1, p2, color, thickness: int = 2, dash: float = 8.0, gap: float = 5.0) -> None:
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    length = math.hypot(x2 - x1, y2 - y1)
    if length < 1e-3:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    pos = 0.0
    while pos < length:
        e = min(pos + dash, length)
        cv2.line(img, (int(round(x1 + ux * pos)), int(round(y1 + uy * pos))),
                 (int(round(x1 + ux * e)), int(round(y1 + uy * e))), color, thickness, cv2.LINE_AA)
        pos = e + gap


def draw_dashed_polyline(img: np.ndarray, pts, color, thickness: int = 2, dash: float = 8.0, gap: float = 5.0) -> None:
    pts = [(float(p[0]), float(p[1])) for p in pts]
    for a, b in zip(pts[:-1], pts[1:]):
        draw_dashed_line(img, a, b, color, thickness, dash, gap)


def draw_trail(img: np.ndarray, measured_pts, estimated_pts, predicted_pts=None, *, scale: float = 1.0) -> None:
    ms = [(float(p[0]), float(p[1])) for p in measured_pts]
    es = [(float(p[0]), float(p[1])) for p in estimated_pts]
    if len(es) >= 2:
        for a, b in zip(es[:-1], es[1:]):
            cv2.line(img, _pt(a), _pt(b), ESTIMATED, max(1, int(2 * scale)), cv2.LINE_AA)
    if len(ms) >= 2:
        for a, b in zip(ms[:-1], ms[1:]):
            cv2.line(img, _pt(a), _pt(b), MEASURED, max(2, int(2 * scale)), cv2.LINE_AA)
    for i, p in enumerate(ms):
        if i % 3 == 0:
            cv2.circle(img, _pt(p), max(1, int(1.5 * scale)), MEASURED, -1, cv2.LINE_AA)
    if predicted_pts:
        draw_dashed_polyline(img, predicted_pts, PREDICTED, max(1, int(2 * scale)), 7 * scale, 5 * scale)
        for p in list(predicted_pts)[::2]:
            cv2.circle(img, _pt(p), max(2, int(2.5 * scale)), PREDICTED, -1, cv2.LINE_AA)


def _pt(p) -> tuple[int, int]:
    return int(round(float(p[0]))), int(round(float(p[1])))


def draw_direction_arrow(img: np.ndarray, cx: float, cy: float, vx: float, vy: float, color, scale: float = 1.0,
                         min_speed: float = 5.0, max_len: float = 90.0) -> None:
    speed = math.hypot(vx, vy)
    if speed < min_speed:
        return
    length = min(max_len * scale, 10.0 * scale + 0.10 * speed * scale)
    ex, ey = cx + vx / speed * length, cy + vy / speed * length
    cv2.arrowedLine(img, _pt((cx, cy)), _pt((ex, ey)), color, max(1, int(2 * scale)), cv2.LINE_AA, tipLength=0.3)


def draw_track(img: np.ndarray, tr: Track, *, primary: bool = False, scale: float = 1.0) -> None:
    color = (TRACKED_COLOR if tr.state == "tracked" else COASTED_COLOR) if primary else OTHER_TRACK
    x1, y1 = _pt((tr.cx - tr.w / 2, tr.cy - tr.h / 2))
    x2, y2 = _pt((tr.cx + tr.w / 2, tr.cy + tr.h / 2))
    thick = max(1, int((2 if primary else 1) * scale))
    if primary and tr.state == "coasted":
        draw_dashed_polyline(img, [(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)], color, thick, 5 * scale, 3 * scale)
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
    # centre cross
    c = _pt((tr.cx, tr.cy))
    r = max(2, int(3 * scale))
    cv2.line(img, (c[0] - r, c[1]), (c[0] + r, c[1]), color, thick, cv2.LINE_AA)
    cv2.line(img, (c[0], c[1] - r), (c[0], c[1] + r), color, thick, cv2.LINE_AA)
    if primary:
        draw_direction_arrow(img, tr.cx, tr.cy, tr.vx, tr.vy, color, scale)
        put_text(img, f"ID {tr.track_id}  {'TRACKED' if tr.state == 'tracked' else 'COASTED (predicted)'}",
                 (x1, max(14, y1 - 6)), 0.48 * scale, color, 1)
        if tr.state == "tracked":
            put_text(img, f"score {tr.score:.2f}  conf {tr.confidence:.2f}",
                     (x1, min(img.shape[0] - 6, y2 + 16)), 0.42 * scale, color, 1)
    else:
        put_text(img, f"ID {tr.track_id}", (x1, max(12, y1 - 4)), 0.38 * scale, color, 1)


def draw_overlay(img: np.ndarray, tracks: list[Track], primary: Track | None, *,
                 measured_trail=None, estimated_trail=None, predicted_pts=None,
                 label: str = "", sublabel: str = "", scale: float = 1.0) -> np.ndarray:
    """Draw the full per-camera overlay in place and return the frame."""
    if measured_trail or estimated_trail or predicted_pts:
        draw_trail(img, measured_trail or [], estimated_trail or [], predicted_pts, scale=scale)
    for tr in tracks:
        if primary is not None and tr.track_id == primary.track_id:
            continue
        draw_track(img, tr, primary=False, scale=scale)
    if primary is not None:
        draw_track(img, primary, primary=True, scale=scale)
    if label:
        w = img.shape[1]
        put_text(img, label, (int(8 * scale), int(20 * scale)), 0.58 * scale, WHITE, 2)
    if sublabel:
        put_text(img, sublabel, (int(8 * scale), img.shape[0] - int(14 * scale)), 0.46 * scale, MUTED, 1)
    return img
