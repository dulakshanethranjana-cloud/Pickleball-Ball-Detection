"""Automatic / court-based calibration.

Two calibration routes are supported on top of the chessboard routines:

1. ``mode: court_homography`` - the four outer court corners are located in
   each camera image (manually supplied in the config, or proposed by a
   classical white-line detector on a sample frame).  A planar homography
   H = K [r1 r2 t] gives the camera pose relative to the court plane using an
   assumed pinhole model (horizontal FOV).  This yields a usable relative
   pose + metric scale, but intrinsics are ASSUMED, so 3D accuracy is limited;
   this is reported in every calibration report and never hidden.

2. ``mode: file`` - load a verified calibration produced by chessboard
   stereo calibration (``stereo_calibration.calibrate_stereo``) or by the
   synthetic fixture generator.

``mode: none`` disables 3D reconstruction (2D tracking only).
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from calibration.camera_calibration import Intrinsics, default_intrinsics
from calibration.court_model import CourtModel
from calibration.stereo_calibration import StereoCalibration, _orthonormalize


# --------------------------------------------------------------------------- pose from court corners
def solve_pose_from_corners(corners_px, K: np.ndarray, court: CourtModel) -> dict:
    """Planar homography pose (X_cam = R @ X_world + t) from 4 court corners."""
    img = np.asarray(corners_px, dtype=np.float64).reshape(-1, 2)
    if img.shape[0] != 4:
        raise ValueError("exactly 4 court corners are required")
    world = np.array(court.corners(), dtype=np.float64)  # (4,3), z=0
    wxy = world[:, :2]
    H, _ = cv2.findHomography(wxy, img, 0)
    if H is None:
        raise ValueError("homography could not be estimated from the supplied corners")
    M = np.linalg.inv(K) @ H
    m1, m2, m3 = M[:, 0], M[:, 1], M[:, 2]
    n1, n2 = np.linalg.norm(m1), np.linalg.norm(m2)
    if n1 < 1e-12 or n2 < 1e-12:
        raise ValueError("degenerate homography")
    lam = 2.0 / (n1 + n2)
    r1, r2, t = lam * m1, lam * m2, lam * m3
    r3 = np.cross(r1, r2)
    R_raw = np.column_stack([r1, r2, r3])
    R, ortho_err = _orthonormalize(R_raw)
    centre = np.zeros(3)
    if (R @ centre + t)[2] < 0:  # camera must see the court in front (+Z)
        r1, r2, t = -r1, -r2, -t
        R_raw = np.column_stack([r1, r2, np.cross(r1, r2)])
        R, ortho_err = _orthonormalize(R_raw)
    # Reprojection error of the 4 corners with the final pose.
    proj = (np.c_[world, np.ones(4)] @ (K @ np.hstack([R, t.reshape(3, 1)])).T)
    uv = proj[:, :2] / proj[:, 2:3]
    reproj = float(np.sqrt(((uv - img) ** 2).sum(axis=1)).mean())
    warnings = []
    if ortho_err > 0.05:
        warnings.append(f"homography pose is noticeably non-orthogonal (err {ortho_err:.3f}); corners may be imprecise")
    if reproj > 3.0:
        warnings.append(f"mean corner reprojection error {reproj:.2f} px is high")
    warnings.append("intrinsics were assumed; 3D accuracy is not guaranteed")
    return {"R": R, "t": t, "H": H, "reprojection_error_px": reproj,
            "orthogonality_error": float(ortho_err), "warnings": warnings}


# --------------------------------------------------------------------------- classical white-line court detection
def white_line_mask(frame: np.ndarray, sat_max: int = 70, val_min: int = 140) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] <= sat_max) & (hsv[:, :, 2] >= val_min)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return mask


def detect_line_segments(frame: np.ndarray, min_length_ratio: float = 0.12, max_gap: int = 12,
                         canny_lo: int = 50, canny_hi: int = 150, hough_thresh: int = 50) -> np.ndarray:
    """Return Nx4 segments [x1,y1,x2,y2] in pixels detected on the white-line mask."""
    mask = white_line_mask(frame)
    edges = cv2.Canny(mask, canny_lo, canny_hi)
    h, w = frame.shape[:2]
    min_len = max(20, int(min_length_ratio * math.hypot(w, h)))
    raw = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=hough_thresh,
                          minLineLength=min_len, maxLineGap=max_gap)
    if raw is None:
        return np.zeros((0, 4), dtype=np.float64)
    return raw.reshape(-1, 4).astype(np.float64)


def _line_intersection(l1: np.ndarray, l2: np.ndarray) -> np.ndarray | None:
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(d) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / d
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / d
    return np.array([px, py], dtype=np.float64)


def order_corners_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = (pts[:, 0] - pts[:, 1])
    order = [int(np.argmin(s)), int(np.argmin(d)), int(np.argmax(s)), int(np.argmax(d))]
    if len(set(order)) == 4:
        return pts[order]
    # The min/max heuristics collide on trapezoid-like quads (the same vertex wins
    # two slots). Walk around the centroid instead: in image coordinates increasing
    # atan2 is visually clockwise, i.e. TL -> TR -> BR -> BL once started at min(x+y).
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    cyc = pts[np.argsort(ang)]
    cyc = np.roll(cyc, -int(np.argmin(cyc.sum(axis=1))), axis=0)
    cross = (cyc[1][0] - cyc[0][0]) * (cyc[2][1] - cyc[0][1]) - (cyc[1][1] - cyc[0][1]) * (cyc[2][0] - cyc[0][0])
    if cross < 0:
        cyc = cyc[[0, 3, 2, 1]]
    return cyc


def detect_court_quad(frame: np.ndarray, min_length_ratio: float = 0.15) -> dict:
    """Best-effort classical detection of the outer court quadrilateral.

    Heuristic: detect white line segments, intersect non-parallel pairs inside
    the image margin, take the convex hull of those intersections and reduce it
    to a quadrilateral.  Works best on clean, unoccluded views; manual corners
    in the config are always more reliable.
    """
    h, w = frame.shape[:2]
    segs = detect_line_segments(frame, min_length_ratio=min_length_ratio)
    if len(segs) < 4:
        return {"ok": False, "corners_px": None, "segments": segs,
                "message": f"only {len(segs)} white-line segments found"}
    margin = 0.05
    pts = []
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            a1 = math.atan2(segs[i][3] - segs[i][1], segs[i][2] - segs[i][0]) % math.pi
            a2 = math.atan2(segs[j][3] - segs[j][1], segs[j][2] - segs[j][0]) % math.pi
            diff = abs(a1 - a2)
            diff = min(diff, math.pi - diff)
            if diff < math.radians(12):
                continue
            p = _line_intersection(segs[i], segs[j])
            if p is None:
                continue
            if -margin * w <= p[0] <= (1 + margin) * w and -margin * h <= p[1] <= (1 + margin) * h:
                pts.append(p)
    if len(pts) < 4:
        return {"ok": False, "corners_px": None, "segments": segs,
                "message": f"only {len(pts)} valid line intersections inside the frame"}
    hull = cv2.convexHull(np.array(pts, dtype=np.float32).reshape(-1, 1, 2))
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(np.float32)
            break
    if quad is None:
        return {"ok": False, "corners_px": None, "segments": segs,
                "message": "convex hull of line intersections did not reduce to 4 corners"}
    area_ratio = float(cv2.contourArea(quad) / (w * h))
    if area_ratio < 0.02:
        return {"ok": False, "corners_px": None, "segments": segs,
                "message": f"detected quadrilateral too small (area {area_ratio:.3f} of frame)"}
    corners = order_corners_tl_tr_br_bl(quad)
    return {"ok": True, "corners_px": corners, "segments": segs, "area_ratio": area_ratio,
            "message": "quadrilateral proposed by classical line detection (verify visually; "
                       "corner-to-world assignment is assumed TL=nearest)"}


# --------------------------------------------------------------------------- stereo assembly
def build_stereo_from_court(corners1_px, corners2_px, size1: tuple[int, int], size2: tuple[int, int],
                            hfov1_deg: float, hfov2_deg: float, court: CourtModel,
                            intrinsics1: Intrinsics | None = None,
                            intrinsics2: Intrinsics | None = None) -> StereoCalibration:
    w1, h1 = size1
    w2, h2 = size2
    intr1 = intrinsics1 or default_intrinsics(w1, h1, hfov1_deg, source="assumed_hfov")
    intr2 = intrinsics2 or default_intrinsics(w2, h2, hfov2_deg, source="assumed_hfov")
    pose1 = solve_pose_from_corners(corners1_px, intr1.K(), court)
    pose2 = solve_pose_from_corners(corners2_px, intr2.K(), court)
    return StereoCalibration(
        camera1=intr1, camera2=intr2,
        R1=pose1["R"], t1=pose1["t"], R2=pose2["R"], t2=pose2["t"],
        rms=None, source="court_homography_assumed_intrinsics",
        metadata={
            "solver": "planar homography H = K [r1 r2 t] on 20ft x 44ft court plane",
            "reprojection_error_px": [pose1["reprojection_error_px"], pose2["reprojection_error_px"]],
            "orthogonality_error": [pose1["orthogonality_error"], pose2["orthogonality_error"]],
            "warnings": pose1["warnings"] + pose2["warnings"],
            "note": "Intrinsics are assumed from horizontal FOV; treat 3D output as approximate. "
                    "Use chessboard stereo calibration for metrically verified reconstruction.",
        })


def _load_intrinsics_section(cfg: dict | None, size: tuple[int, int], hfov_default: float) -> Intrinsics | None:
    cfg = cfg or {}
    if cfg.get("source") == "chessboard":
        path = cfg.get("chessboard_file")
        if path and Path(path).is_file():
            intr = Intrinsics.load(path)
            return intr.scale(size[0], size[1])
        return None
    if "fx" in cfg:
        return Intrinsics(fx=float(cfg["fx"]), fy=float(cfg.get("fy", cfg["fx"])),
                          cx=float(cfg.get("cx", (size[0] - 1) / 2)), cy=float(cfg.get("cy", (size[1] - 1) / 2)),
                          distortion=list(cfg.get("distortion", [0, 0, 0, 0, 0])),
                          width=size[0], height=size[1], source=str(cfg.get("source", "config")))
    return None


def resolve_calibration_path(config: dict, project_root) -> Path | None:
    cal = (config.get("calibration", {}) or {})
    rel = cal.get("file")
    if not rel:
        return None
    p = Path(rel)
    if not p.is_absolute():
        p = Path(project_root) / p
    return p


def load_or_build_calibration(config: dict, project_root, sample_frames: dict | None = None) -> tuple[StereoCalibration | None, dict]:
    """Return (stereo_calibration or None, report).  Never raises for missing calibration."""
    cal_cfg = (config.get("calibration", {}) or {})
    court = CourtModel.from_dict(config.get("court"))
    mode = str(cal_cfg.get("mode", "file")).lower()
    report: dict = {"mode": mode, "stereo": None, "warnings": []}

    if mode == "none":
        report["message"] = "calibration disabled (mode=none): 2D tracking only"
        return None, report

    if mode == "file":
        path = resolve_calibration_path(config, project_root)
        if path is None or not path.is_file():
            report["message"] = f"calibration file not found: {path}"
            report["warnings"].append(report["message"])
            return None, report
        stereo = StereoCalibration.load(path)
        valid = stereo.validate()
        report.update({"stereo": str(path), "source": stereo.source, "validation": valid,
                       "baseline_m": stereo.baseline_m()})
        report["warnings"].extend(valid["issues"])
        return stereo, report

    if mode == "court_homography":
        cc = cal_cfg.get("court", {}) or {}
        cams = cal_cfg.get("cameras", {}) or {}
        corners = {}
        sizes = {}
        for idx in (1, 2):
            key = f"camera{idx}"
            pts = cc.get(f"corners_{key}_px")
            frame = (sample_frames or {}).get(key)
            if pts is None and frame is not None and cc.get("auto_detect", False):
                quad = detect_court_quad(frame)
                report[f"auto_detect_{key}"] = {k: quad[k] for k in ("ok", "message")}
                if quad["ok"]:
                    pts = quad["corners_px"]
            if pts is None:
                report["message"] = (f"no court corners available for {key}: supply "
                                     f"calibration.court.corners_{key}_px or enable auto_detect with a clear frame")
                report["warnings"].append(report["message"])
                return None, report
            corners[idx] = np.asarray(pts, dtype=np.float64).reshape(4, 2)
            if frame is not None:
                sizes[idx] = (frame.shape[1], frame.shape[0])
            else:
                ccfg = cams.get(key, {}) or {}
                sizes[idx] = (int(ccfg.get("width", 1280)), int(ccfg.get("height", 720)))
        intr = {}
        for idx in (1, 2):
            ccfg = cams.get(f"camera{idx}", {}) or {}
            hfov = float(ccfg.get("hfov_deg", cc.get("hfov_deg", 70.0)))
            intr[idx] = _load_intrinsics_section(ccfg, sizes[idx], hfov)
        try:
            intr1 = intr[1] or default_intrinsics(sizes[1][0], sizes[1][1],
                                                  float(cams.get("camera1", {}).get("hfov_deg", cc.get("hfov_deg", 70.0))))
            intr2 = intr[2] or default_intrinsics(sizes[2][0], sizes[2][1],
                                                  float(cams.get("camera2", {}).get("hfov_deg", cc.get("hfov_deg", 70.0))))
            stereo = build_stereo_from_court(corners[1], corners[2], sizes[1], sizes[2],
                                             float(cams.get("camera1", {}).get("hfov_deg", 70.0)),
                                             float(cams.get("camera2", {}).get("hfov_deg", 70.0)),
                                             court, intrinsics1=intr1, intrinsics2=intr2)
        except Exception as exc:  # noqa: BLE001 - report, never crash the pipeline for calibration
            report["message"] = f"court-homography calibration failed: {exc}"
            report["warnings"].append(report["message"])
            return None, report
        valid = stereo.validate()
        report.update({"stereo": "court_homography", "source": stereo.source,
                       "validation": valid, "baseline_m": stereo.baseline_m(),
                       "pose_errors_px": stereo.metadata.get("reprojection_error_px")})
        report["warnings"].extend(stereo.metadata.get("warnings", []))
        report["warnings"].extend(valid["issues"])
        return stereo, report

    report["message"] = f"unknown calibration mode: {mode!r}"
    report["warnings"].append(report["message"])
    return None, report
