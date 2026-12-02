"""Drawing helpers for the live detection window."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np

from .detector import Detection

# BGR colours chosen for contrast against pickleball courts and indoor scenes.
GREEN = (0, 230, 118)
GREEN_DARK = (0, 120, 60)
RED = (60, 60, 255)
ORANGE = (0, 165, 255)
GRAY = (170, 170, 170)
WHITE = (245, 245, 245)
BLACK = (10, 10, 10)

STATUS_COLORS = {
    "detected": GREEN,
    "empty": RED,
    "stopped": GRAY,
    "error": ORANGE,
}

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX


@dataclass
class HudInfo:
    status: str
    status_kind: str
    resolution: tuple[int, int]
    capture_fps: float
    display_fps: float
    processed_fps: float
    inference_ms: float
    camera_label: str
    model_label: str
    conf: float
    n_detections: int


@dataclass
class ControlState:
    running: bool
    camera_label: str
    resolution: tuple[int, int]
    conf: float


def _scale_for(frame: np.ndarray) -> float:
    width = frame.shape[1]
    return float(np.clip(width / 1000.0, 0.55, 1.7))


def _put_text(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
    font: int = FONT,
    background: tuple[int, int, int] | None = None,
    pad: int = 4,
) -> tuple[int, int]:
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    if background is not None:
        x1 = max(0, x - pad)
        y1 = max(0, y - th - pad)
        x2 = min(frame.shape[1] - 1, x + tw + pad)
        y2 = min(frame.shape[0] - 1, y + baseline + pad)
        cv2.rectangle(frame, (x1, y1), (x2, y2), background, -1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return tw, th + baseline


def _panel(
    frame: np.ndarray,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    alpha: float = 0.62,
    color: tuple[int, int, int] = BLACK,
) -> None:
    h, w = frame.shape[:2]
    x1, y1 = max(0, top_left[0]), max(0, top_left[1])
    x2, y2 = min(w - 1, bottom_right[0]), min(h - 1, bottom_right[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = roi.copy()
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)


def draw_detections(frame: np.ndarray, detections: Iterable[Detection]) -> None:
    scale = _scale_for(frame)
    thickness = max(2, int(round(3 * scale)))
    font_scale = 0.6 * scale
    font_thickness = max(1, int(round(2 * scale)))

    for det in detections:
        x1, y1, x2, y2 = det.x1, det.y1, det.x2, det.y2
        cv2.rectangle(
            frame,
            (x1 - thickness, y1 - thickness),
            (x2 + thickness, y2 + thickness),
            BLACK,
            thickness + 2,
            cv2.LINE_AA,
        )
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, thickness, cv2.LINE_AA)

        label = f"{det.cls_name.upper()} {det.conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, FONT_BOLD, font_scale, font_thickness)
        label_w = tw + 12
        label_h = th + baseline + 10
        lx = x1
        ly = y1 - label_h - 6
        if ly < 0:
            ly = min(frame.shape[0] - label_h - 1, y2 + 6)
        lx = max(0, min(frame.shape[1] - label_w - 1, lx))
        cv2.rectangle(frame, (lx, ly), (lx + label_w, ly + label_h), GREEN, -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            label,
            (lx + 6, ly + th + 5),
            FONT_BOLD,
            font_scale,
            BLACK,
            font_thickness,
            cv2.LINE_AA,
        )

        cx, cy = det.center
        radius = max(4, int(round(6 * scale)))
        cv2.circle(frame, (cx, cy), radius, RED, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), radius + 2, BLACK, 2, cv2.LINE_AA)
        arm = max(10, int(round(16 * scale)))
        cv2.line(frame, (cx - arm, cy), (cx + arm, cy), RED, 2, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - arm), (cx, cy + arm), RED, 2, cv2.LINE_AA)

        coord_text = f"({cx}, {cy})"
        cscale = 0.5 * scale
        (cw, ch), cb = cv2.getTextSize(coord_text, FONT, cscale, 1)
        tx = min(frame.shape[1] - cw - 8, cx + arm + 6)
        ty = min(frame.shape[0] - 8, cy + ch // 2 + 2)
        _put_text(
            frame,
            coord_text,
            (tx, ty),
            cscale,
            WHITE,
            1,
            background=(20, 20, 20),
            pad=3,
        )


def draw_hud(frame: np.ndarray, info: HudInfo) -> None:
    scale = _scale_for(frame)
    pad = int(round(12 * scale))
    x = pad
    y = pad
    status_color = STATUS_COLORS.get(info.status_kind, WHITE)
    title_scale = 0.78 * scale
    row_scale = 0.5 * scale
    title_th = max(1, int(round(2 * scale)))

    (tw, th), tb = cv2.getTextSize(info.status, FONT_BOLD, title_scale, title_th)
    lines = [
        f"FPS: {info.processed_fps:5.1f}  (inference {info.inference_ms:4.1f} ms)",
        f"Display FPS: {info.display_fps:5.1f}   Capture FPS: {info.capture_fps:5.1f}",
        f"Camera: {info.camera_label}   Resolution: {info.resolution[0]}x{info.resolution[1]}",
        f"Model: {info.model_label}   Confidence threshold: {info.conf:.2f}",
        f"Pickleballs detected: {info.n_detections}",
    ]
    row_h = int(round(22 * scale))
    panel_w = max(tw, int(round(470 * scale))) + 2 * pad
    panel_h = pad + th + tb + row_h * len(lines) + pad
    panel_w = min(panel_w, frame.shape[1] - 1)
    _panel(frame, (x, y), (x + panel_w, y + panel_h))

    dot_r = max(5, int(round(7 * scale)))
    cy = y + pad + th // 2
    cv2.circle(frame, (x + pad + dot_r, cy), dot_r, status_color, -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        info.status,
        (x + pad + 2 * dot_r + 10, y + pad + th),
        FONT_BOLD,
        title_scale,
        status_color,
        title_th,
        cv2.LINE_AA,
    )
    ty = y + pad + th + tb + int(round(10 * scale))
    for line in lines:
        cv2.putText(
            frame,
            line,
            (x + pad, ty),
            FONT,
            row_scale,
            WHITE,
            1,
            cv2.LINE_AA,
        )
        ty += row_h


def draw_controls(frame: np.ndarray, state: ControlState) -> dict[str, tuple[int, int, int, int]]:
    """Draw clickable controls and return their rectangles (x1, y1, x2, y2)."""
    scale = _scale_for(frame)
    font_scale = 0.5 * scale
    thickness = 1
    padding = int(round(8 * scale))
    gap = int(round(6 * scale))
    button_h = int(round(34 * scale))
    bar_h = button_h + 2 * padding

    labels = [
        ("toggle", "STOP CAMERA" if state.running else "START CAMERA"),
        ("camera", f"CAMERA {state.camera_label}"),
        ("resolution", f"{state.resolution[0]}x{state.resolution[1]}"),
        ("conf_down", "CONF -"),
        ("conf_value", f"{state.conf:.2f}"),
        ("conf_up", "CONF +"),
        ("exit", "EXIT"),
    ]

    # Flow layout: wrap to a second row when the window is narrow.
    rows: list[list[tuple[str, str, int]]] = [[]]
    used = padding
    for key, text in labels:
        (tw, _), _ = cv2.getTextSize(text, FONT_BOLD, font_scale, thickness)
        bw = tw + 2 * padding
        if rows[-1] and used + bw + gap > frame.shape[1] - padding:
            rows.append([])
            used = padding
        rows[-1].append((key, text, bw))
        used += bw + gap
    bar_h = len(rows) * (button_h + gap) - gap + 2 * padding

    bar_top = frame.shape[0] - bar_h
    _panel(frame, (0, bar_top), (frame.shape[1] - 1, frame.shape[0] - 1), alpha=0.72)

    rects: dict[str, tuple[int, int, int, int]] = {}
    y = bar_top + padding
    for row in rows:
        x = padding
        for key, text, bw in row:
            x1, y1, x2, y2 = x, y, x + bw, y + button_h
            if key == "toggle":
                color = (40, 40, 200) if state.running else GREEN_DARK
                fg = WHITE
            elif key == "exit":
                color = (30, 30, 110)
                fg = WHITE
            elif key == "conf_value":
                color = (55, 55, 55)
                fg = WHITE
            else:
                color = (45, 45, 45)
                fg = WHITE
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1, cv2.LINE_AA)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 90), 1, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(text, FONT_BOLD, font_scale, thickness)
            tx = x1 + (bw - tw) // 2
            ty = y1 + (button_h + th) // 2
            cv2.putText(frame, text, (tx, ty), FONT_BOLD, font_scale, fg, thickness, cv2.LINE_AA)
            if key != "conf_value":
                rects[key] = (x1, y1, x2, y2)
            x = x2 + gap
        y += button_h + gap
    return rects


def draw_hint(frame: np.ndarray, text: str) -> None:
    scale = _scale_for(frame)
    font_scale = 0.42 * scale
    (tw, th), _ = cv2.getTextSize(text, FONT, font_scale, 1)
    x = max(8, (frame.shape[1] - tw) // 2)
    y = frame.shape[0] - int(round(12 * scale))
    _put_text(frame, text, (x, y), font_scale, WHITE, 1, background=(15, 15, 15), pad=3)


def draw_message(
    frame: np.ndarray,
    title: str,
    subtitle: str = "",
    color: tuple[int, int, int] = WHITE,
    dim: bool = True,
) -> None:
    if dim:
        shade = frame.copy()
        shade[:] = (18, 18, 18)
        cv2.addWeighted(shade, 0.78, frame, 0.22, 0, frame)
    scale = _scale_for(frame)
    t_scale = 0.9 * scale
    s_scale = 0.5 * scale
    (tw, th), tb = cv2.getTextSize(title, FONT_BOLD, t_scale, 2)
    cv2.putText(
        frame,
        title,
        ((frame.shape[1] - tw) // 2, frame.shape[0] // 2 - 6),
        FONT_BOLD,
        t_scale,
        color,
        2,
        cv2.LINE_AA,
    )
    if subtitle:
        (sw, sh), _ = cv2.getTextSize(subtitle, FONT, s_scale, 1)
        cv2.putText(
            frame,
            subtitle,
            ((frame.shape[1] - sw) // 2, frame.shape[0] // 2 + th + tb),
            FONT,
            s_scale,
            WHITE,
            1,
            cv2.LINE_AA,
        )


def draw_toast(frame: np.ndarray, text: str, color: tuple[int, int, int] = ORANGE) -> None:
    scale = _scale_for(frame)
    font_scale = 0.52 * scale
    (tw, th), tb = cv2.getTextSize(text, FONT_BOLD, font_scale, 1)
    x1 = max(8, (frame.shape[1] - tw) // 2 - 12)
    y1 = max(8, frame.shape[0] - int(round(150 * scale)))
    x2 = min(frame.shape[1] - 8, x1 + tw + 24)
    y2 = y1 + th + tb + 14
    _panel(frame, (x1, y1), (x2, y2), alpha=0.85)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        text,
        (x1 + 12, y1 + th + 7),
        FONT_BOLD,
        font_scale,
        color,
        1,
        cv2.LINE_AA,
    )


HELP_LINES = (
    "SPACE      start / stop camera",
    "C          select next camera index",
    "R          cycle capture resolution",
    "+ / -      confidence threshold",
    "P          save annotated snapshot",
    "H          toggle this help",
    "Q / ESC    exit application",
    "",
    "On-screen buttons are clickable.",
)


def draw_help(frame: np.ndarray) -> None:
    scale = _scale_for(frame)
    font_scale = 0.52 * scale
    line_h = int(round(26 * scale))
    pad = int(round(18 * scale))
    width = int(round(430 * scale))
    height = pad * 2 + line_h * (len(HELP_LINES) + 1)
    x1 = (frame.shape[1] - width) // 2
    y1 = (frame.shape[0] - height) // 2
    _panel(frame, (x1, y1), (x1 + width, y1 + height), alpha=0.9)
    cv2.rectangle(frame, (x1, y1), (x1 + width, y1 + height), GREEN, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        "CONTROLS",
        (x1 + pad, y1 + pad + int(18 * scale)),
        FONT_BOLD,
        0.7 * scale,
        GREEN,
        2,
        cv2.LINE_AA,
    )
    ty = y1 + pad + int(52 * scale)
    for line in HELP_LINES:
        if line:
            cv2.putText(frame, line, (x1 + pad, ty), FONT, font_scale, WHITE, 1, cv2.LINE_AA)
        ty += line_h


def hit_test(rects: dict[str, tuple[int, int, int, int]], x: int, y: int) -> str | None:
    for key, (x1, y1, x2, y2) in rects.items():
        if x1 <= x <= x2 and y1 <= y <= y2:
            return key
    return None
