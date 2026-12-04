"""Out-of-domain tennis court models on the 57 Wikimedia pickleball images.

Two research-only checkpoints are surveyed:

* ``TennisCourtDetector`` (yastrebksv) - BallTrackerNet heatmap model with 14
  court-intersection channels.  No upstream LICENSE file exists.
* ``tennis_analysis`` ResNet-50 keypoint regressor (abdullahtarek, mirrored by
  ``kjfk/tennis-court-keypoints-mirror``) - 14 normalised court landmarks.
  No upstream LICENSE file exists.

Both models were trained on tennis, so their predictions are **not** pickleball
accuracy.  They are included to answer one question: does a tennis court model
transfer well enough to justify further work?  The harness fits a homography to
the official tennis reference court, then re-uses that homography to project a
pickleball layout inside the detected outer rectangle.  That re-interpretation is
explicitly a geometry probe, not a genuine pickleball model.

Only writes under ``experiments/``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    Timer,
    is_convex_quad,
    list_images,
    quad_area_fraction,
    read_image,
    save_json,
    write_image,
)

# ---------------------------------------------------------------------------
# Official tennis reference court (from yastrebksv/TennisCourtDetector
# court_reference.py).  Pixel coordinates in the 1655x3433 reference frame.
# ---------------------------------------------------------------------------
TENNIS_REF = np.array(
    [
        [286, 561], [1379, 561],        # 0,1 far baseline left/right
        [286, 2935], [1379, 2935],      # 2,3 near baseline left/right
        [423, 561], [423, 2935],        # 4,5 far/near left singles corner
        [1242, 561], [1242, 2935],      # 6,7 far/near right singles corner
        [423, 1110], [1242, 1110],      # 8,9 far service line left/right
        [423, 2386], [1242, 2386],      # 10,11 near service line left/right
        [832, 1110], [832, 2386],       # 12,13 far/near centre service mark
    ],
    dtype=np.float32,
)
REF_LEFT, REF_RIGHT = 286.0, 1379.0
REF_TOP, REF_BOTTOM = 561.0, 2935.0

# Pickleball court in feet, same convention as run_pickleball_yolopose.py.
PICKLEBALL_SEGMENTS: list[tuple[str, tuple[float, float], tuple[float, float]]] = [
    ("baseline", (-10.0, 0.0), (10.0, 0.0)),
    ("baseline", (-10.0, 44.0), (10.0, 44.0)),
    ("sideline", (-10.0, 0.0), (-10.0, 44.0)),
    ("sideline", (10.0, 0.0), (10.0, 44.0)),
    ("kitchen_line", (-10.0, 15.0), (10.0, 15.0)),
    ("kitchen_line", (-10.0, 29.0), (10.0, 29.0)),
    ("centerline", (0.0, 15.0), (0.0, 29.0)),
]

CLASS_COLORS = {
    "baseline": (0, 0, 255),
    "sideline": (255, 96, 0),
    "kitchen_line": (0, 220, 0),
    "centerline": (255, 0, 255),
    "other_court_line": (0, 165, 255),
}


def feet_to_ref(x: float, y: float) -> tuple[float, float]:
    """Map pickleball feet onto the tennis outer rectangle."""
    xr = REF_LEFT + (x + 10.0) / 20.0 * (REF_RIGHT - REF_LEFT)
    yr = REF_TOP + (44.0 - y) / 44.0 * (REF_BOTTOM - REF_TOP)
    return float(xr), float(yr)


PICKLEBALL_REF_SEGMENTS = [
    (cls, feet_to_ref(*a), feet_to_ref(*b))
    for cls, a, b in PICKLEBALL_SEGMENTS
]


# ---------------------------------------------------------------------------
# BallTrackerNet (vendored architecture)
# ---------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, pad=1, stride=1, bias=True):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=pad, bias=bias),
            nn.ReLU(),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return self.block(x)


class BallTrackerNet(nn.Module):
    def __init__(self, out_channels=15):
        super().__init__()
        self.conv1 = ConvBlock(3, 64)
        self.conv2 = ConvBlock(64, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv3 = ConvBlock(64, 128)
        self.conv4 = ConvBlock(128, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv5 = ConvBlock(128, 256)
        self.conv6 = ConvBlock(256, 256)
        self.conv7 = ConvBlock(256, 256)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.conv8 = ConvBlock(256, 512)
        self.conv9 = ConvBlock(512, 512)
        self.conv10 = ConvBlock(512, 512)
        self.ups1 = nn.Upsample(scale_factor=2)
        self.conv11 = ConvBlock(512, 256)
        self.conv12 = ConvBlock(256, 256)
        self.conv13 = ConvBlock(256, 256)
        self.ups2 = nn.Upsample(scale_factor=2)
        self.conv14 = ConvBlock(256, 128)
        self.conv15 = ConvBlock(128, 128)
        self.ups3 = nn.Upsample(scale_factor=2)
        self.conv16 = ConvBlock(128, 64)
        self.conv17 = ConvBlock(64, 64)
        self.conv18 = ConvBlock(64, out_channels)

    def forward(self, x):
        x = self.conv1(x); x = self.conv2(x); x = self.pool1(x)
        x = self.conv3(x); x = self.conv4(x); x = self.pool2(x)
        x = self.conv5(x); x = self.conv6(x); x = self.conv7(x); x = self.pool3(x)
        x = self.conv8(x); x = self.conv9(x); x = self.conv10(x)
        x = self.ups1(x); x = self.conv11(x); x = self.conv12(x); x = self.conv13(x)
        x = self.ups2(x); x = self.conv14(x); x = self.conv15(x)
        x = self.ups3(x); x = self.conv16(x); x = self.conv17(x); x = self.conv18(x)
        return x


class ResNetKeypoints(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from torchvision import models

        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 14 * 2)
        self.model = model

    def forward(self, x):
        return self.model(x)


def _load_balltracker(path: Path) -> tuple[BallTrackerNet, float]:
    t0 = time.perf_counter()
    model = BallTrackerNet(out_channels=15)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model, (time.perf_counter() - t0) * 1000.0


def _load_resnet(path: Path) -> tuple[ResNetKeypoints, float]:
    t0 = time.perf_counter()
    model = ResNetKeypoints()
    model.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model, (time.perf_counter() - t0) * 1000.0


def _peak(heatmap: np.ndarray) -> tuple[float, float, float]:
    """Return (x, y, peak_probability) from one sigmoid heatmap."""
    idx = int(np.argmax(heatmap))
    y, x = divmod(idx, heatmap.shape[1])
    return float(x), float(y), float(heatmap[y, x])


def _run_balltracker(model: BallTrackerNet, image: np.ndarray) -> dict:
    h, w = image.shape[:2]
    inp_img = cv2.resize(image, (640, 360), interpolation=cv2.INTER_LINEAR)
    inp = (inp_img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    with torch.no_grad():
        out = model(torch.from_numpy(inp))
        prob = torch.sigmoid(out)[0].cpu().numpy()  # (15,360,640)
    points = np.zeros((14, 2), dtype=np.float32)
    conf = np.zeros((14,), dtype=np.float32)
    for i in range(14):
        x, y, p = _peak(prob[i])
        points[i] = (x * (w / 640.0), y * (h / 360.0))
        conf[i] = p
    return {"keypoints": points, "confidence": conf}


def _run_resnet(model: ResNetKeypoints, image: np.ndarray) -> dict:
    h, w = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inp = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = (inp - mean) / std
    tensor = torch.from_numpy(inp.transpose(2, 0, 1)[None]).float()
    with torch.no_grad():
        out = model(tensor)[0].cpu().numpy()
    kp = out.reshape(14, 2).astype(np.float32)
    kp[:, 0] *= w / 224.0
    kp[:, 1] *= h / 224.0
    return {"keypoints": kp, "confidence": None}


def _tennis_reprojection(
    points: np.ndarray, mask: np.ndarray
) -> tuple[float | None, float | None, int, np.ndarray | None]:
    if int(mask.sum()) < 6:
        return None, None, 0, None
    src = points[mask].astype(np.float32)
    dst = TENNIS_REF[mask].astype(np.float32)
    h_img_to_ref, inliers = cv2.findHomography(
        src, dst, cv2.RANSAC, 8.0, maxIters=5000, confidence=0.999
    )
    if h_img_to_ref is None or not np.isfinite(h_img_to_ref).all():
        return None, None, 0, None
    projected = cv2.perspectiveTransform(points.reshape(-1, 1, 2), h_img_to_ref)
    projected = projected.reshape(-1, 2)
    errors = np.linalg.norm(projected - TENNIS_REF, axis=1)
    return (
        float(np.median(errors)),
        float(np.max(errors)),
        int(0 if inliers is None else inliers.sum()),
        h_img_to_ref,
    )


def _project_pickleball(
    h_img_to_ref: np.ndarray,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    h_ref_to_img = np.linalg.inv(h_img_to_ref)
    segs: list[dict] = []
    for cls, a, b in PICKLEBALL_REF_SEGMENTS:
        pts = np.array([[a, b]], dtype=np.float32)
        proj = cv2.perspectiveTransform(pts, h_ref_to_img)[0]
        segs.append(
            {
                "class_name": cls,
                "image_px": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in proj],
            }
        )
    corners_ref = np.array(
        [
            feet_to_ref(-10.0, 44.0),
            feet_to_ref(10.0, 44.0),
            feet_to_ref(10.0, 0.0),
            feet_to_ref(-10.0, 0.0),
        ],
        dtype=np.float32,
    )
    corners = cv2.perspectiveTransform(corners_ref.reshape(-1, 1, 2), h_ref_to_img).reshape(-1, 2)
    return segs, corners.astype(np.float32), h_ref_to_img


def _white_line_distance(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 165), (180, 70, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    inv = (mask == 0).astype(np.uint8)
    return cv2.distanceTransform(inv, cv2.DIST_L2, 3)


def _line_support(segments: list[dict], dist: np.ndarray) -> dict:
    h, w = dist.shape
    all_d: list[float] = []
    for seg in segments:
        a = np.array(seg["image_px"][0], dtype=np.float32)
        b = np.array(seg["image_px"][1], dtype=np.float32)
        t = np.linspace(0.0, 1.0, 80, dtype=np.float32)[:, None]
        pts = a[None, :] * (1.0 - t) + b[None, :] * t
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        if not inside.any():
            continue
        xs = np.clip(pts[inside, 0], 0, w - 1).astype(np.int32)
        ys = np.clip(pts[inside, 1], 0, h - 1).astype(np.int32)
        all_d.extend(float(v) for v in dist[ys, xs])
    if not all_d:
        return {"samples": 0, "median_px": None, "hit_3px": 0.0, "hit_8px": 0.0}
    arr = np.asarray(all_d)
    return {
        "samples": int(arr.size),
        "median_px": round(float(np.median(arr)), 2),
        "hit_3px": round(float((arr <= 3).mean()), 4),
        "hit_8px": round(float((arr <= 8).mean()), 4),
    }


def _draw(
    image: np.ndarray,
    keypoints: np.ndarray,
    conf: np.ndarray | None,
    segments: list[dict] | None,
    corners: np.ndarray | None,
    label: str,
    color: tuple[int, int, int],
) -> np.ndarray:
    out = image.copy()
    if segments:
        for seg in segments:
            a = tuple(int(round(v)) for v in seg["image_px"][0])
            b = tuple(int(round(v)) for v in seg["image_px"][1])
            cv2.line(out, a, b, CLASS_COLORS[seg["class_name"]], 2, cv2.LINE_AA)
    if corners is not None:
        pts = np.round(corners).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, (0, 255, 255), 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(keypoints):
        c = float(conf[i]) if conf is not None else 1.0
        kp_color = (0, 255, 0) if c >= 0.5 else (0, 165, 255)
        cv2.circle(out, (int(round(x)), int(round(y))), 5, kp_color, -1, cv2.LINE_AA)
        cv2.circle(out, (int(round(x)), int(round(y))), 5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(
            out, str(i), (int(round(x)) + 6, int(round(y)) - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, kp_color, 1, cv2.LINE_AA,
        )
    h, w = out.shape[:2]
    scale = max(0.5, min(1.0, w / 1500.0))
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(out, (0, 0), (tw + 20, th + base + 14), (0, 0, 0), -1)
    cv2.putText(out, label, (10, th + 8), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
    return out


def _evaluate(
    points: np.ndarray,
    conf: np.ndarray | None,
    image: np.ndarray,
    kp_conf: float,
    strict_conf: float,
    model_name: str,
) -> dict:
    h, w = image.shape[:2]
    if conf is None:
        mask = np.ones(14, dtype=bool)
        reasons = ["no_per_keypoint_confidence"]
        strict_count = None
    else:
        mask = conf >= kp_conf
        strict_count = int((conf >= strict_conf).sum())
        reasons = []
        if strict_count < 8:
            reasons.append("fewer_than_8_confident_keypoints")
    record: dict = {
        "keypoints_px": [[round(float(x), 1), round(float(y), 1)] for x, y in points],
        "confidence": None if conf is None else [round(float(v), 4) for v in conf],
        "valid_keypoints": int(mask.sum()),
        "strict_valid_keypoints": strict_count,
        "reasons": reasons,
        "geometry": None,
        "reliable": False,
    }
    if int(mask.sum()) < 6:
        reasons.append("too_few_keypoints_for_homography")
        return record

    med, mx, inliers, h_img_to_ref = _tennis_reprojection(points, mask)
    record["tennis_reprojection"] = {
        "median_px": None if med is None else round(med, 2),
        "max_px": None if mx is None else round(mx, 2),
        "inliers": inliers,
    }
    if h_img_to_ref is None:
        reasons.append("homography_failed")
        return record

    segments, corners, _ = _project_pickleball(h_img_to_ref)
    area_fraction = quad_area_fraction(corners, (h, w))
    convex = is_convex_quad(corners)
    dist = _white_line_distance(image)
    support = _line_support(segments, dist)
    inside = (
        (corners[:, 0] >= -0.05 * w) & (corners[:, 0] <= 1.05 * w)
        & (corners[:, 1] >= -0.05 * h) & (corners[:, 1] <= 1.05 * h)
    )
    geometry = {
        "outer_corners_px": [[round(float(x), 1), round(float(y), 1)] for x, y in corners],
        "area_fraction": round(area_fraction, 4),
        "convex": bool(convex),
        "corners_inside_frame": bool(inside.all()),
        "line_support": support,
        "projected_segments": segments,
    }
    record["geometry"] = geometry

    reliable = True
    if int(mask.sum()) < 8:
        reliable = False
        reasons.append("too_few_valid_keypoints")
    if strict_count is not None and strict_count < 8:
        reliable = False
        reasons.append("too_few_strictly_confident_keypoints")
    if med is not None and med > 8.0:
        reliable = False
        reasons.append("high_tennis_reprojection")
    if mx is not None and mx > 35.0:
        reliable = False
        reasons.append("high_max_reprojection")
    if not convex:
        reliable = False
        reasons.append("non_convex_outer")
    if not (0.005 <= area_fraction <= 0.95):
        reliable = False
        reasons.append("implausible_area")
    if not inside.all():
        reliable = False
        reasons.append("corners_outside_frame")
    if support["median_px"] is None or support["median_px"] > 12.0:
        reliable = False
        reasons.append("weak_line_support")
    record["reliable"] = bool(reliable)
    record["reasons"] = reasons
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path,
                        default=REPO / "data" / "court_lines" / "raw" / "images")
    parser.add_argument("--balltracker", type=Path,
                        default=HERE / "weights" / "tennis_court_detector_original.pth")
    parser.add_argument("--resnet", type=Path,
                        default=HERE / "weights" / "tennis_keypoints_model.pth")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--overlays", type=Path, default=HERE / "overlays")
    parser.add_argument("--kp-conf", type=float, default=0.1,
                        help="threshold used to fit geometry")
    parser.add_argument("--strict-conf", type=float, default=0.5,
                        help="threshold required for a reliable detection")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    images = list_images(args.images)
    if args.limit:
        images = images[: args.limit]
    if not images:
        print(f"no images under {args.images}")
        return 2

    balltracker, bt_load_ms = _load_balltracker(args.balltracker)
    resnet, rn_load_ms = _load_resnet(args.resnet)

    timer = Timer()
    records: list[dict] = []
    for index, path in enumerate(images, 1):
        image = read_image(path)
        if image is None:
            records.append({"image": path.name, "ok": False, "error": "unreadable"})
            continue
        record: dict = {"image": path.name, "ok": True, "models": {}}

        with timer:
            bt = _run_balltracker(balltracker, image)
        bt_ms = timer.samples_ms[-1]
        bt_eval = _evaluate(
            bt["keypoints"], bt["confidence"], image,
            args.kp_conf, args.strict_conf, "balltracker",
        )
        record["models"]["tennis_court_detector"] = {
            "latency_ms": round(bt_ms, 2),
            **bt_eval,
        }
        bt_overlay = _draw(
            image, bt["keypoints"], bt["confidence"],
            bt_eval["geometry"]["projected_segments"] if bt_eval["geometry"] else None,
            np.asarray(bt_eval["geometry"]["outer_corners_px"]) if bt_eval["geometry"] else None,
            f"TennisCourtDetector (tennis): reliable={bt_eval['reliable']}",
            (0, 165, 255),
        )
        write_image(args.overlays / "tennis_court_detector" / f"{path.stem}.jpg", bt_overlay)

        with timer:
            rn = _run_resnet(resnet, image)
        rn_ms = timer.samples_ms[-1]
        rn_eval = _evaluate(
            rn["keypoints"], None, image,
            args.kp_conf, args.strict_conf, "resnet",
        )
        record["models"]["tennis_resnet50"] = {
            "latency_ms": round(rn_ms, 2),
            **rn_eval,
        }
        rn_overlay = _draw(
            image, rn["keypoints"], None,
            rn_eval["geometry"]["projected_segments"] if rn_eval["geometry"] else None,
            np.asarray(rn_eval["geometry"]["outer_corners_px"]) if rn_eval["geometry"] else None,
            f"Tennis ResNet50 (tennis): reliable={rn_eval['reliable']}",
            (255, 0, 255),
        )
        write_image(args.overlays / "tennis_resnet50" / f"{path.stem}.jpg", rn_overlay)

        records.append(record)
        if index % 10 == 0 or index == len(images):
            print(f"  {index}/{len(images)} processed", flush=True)

    def summarize(model_key: str, load_ms: float) -> dict:
        evals = [r["models"][model_key] for r in records if r.get("ok")]
        lat = Timer()
        lat.samples_ms = [e["latency_ms"] for e in evals]
        reliable = [e for e in evals if e.get("reliable")]
        with_geom = [e for e in evals if e.get("geometry")]
        reason_counts: dict[str, int] = {}
        for e in evals:
            for reason in e.get("reasons", []):
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
        med = [e["tennis_reprojection"]["median_px"] for e in evals
               if e.get("tennis_reprojection") and e["tennis_reprojection"]["median_px"] is not None]
        return {
            "model_load_ms": round(load_ms, 2),
            "timing": lat.summary(),
            "total": len(evals),
            "homography_computed": len(with_geom),
            "reliable_geometry": len(reliable),
            "reliable_rate": round(len(reliable) / max(1, len(evals)), 4),
            "tennis_reprojection_median_px": {
                "n": len(med),
                "p50": round(float(np.median(med)), 2) if med else None,
                "p90": round(float(np.percentile(med, 90)), 2) if med else None,
            },
            "reasons": reason_counts,
        }

    report = {
        "tool": "out-of-domain tennis baselines",
        "note": (
            "Tennis models evaluated on pickleball images. Predictions are NOT "
            "pickleball accuracy; the pickleball layout is a geometry probe fitted "
            "inside the detected tennis outer rectangle."
        ),
        "weights": {
            "tennis_court_detector": {
                "path": str(args.balltracker),
                "architecture": "BallTrackerNet, 15 output channels, 14 keypoints",
                "license": "none found upstream (yastrebksv/TennisCourtDetector); research-only",
            },
            "tennis_resnet50": {
                "path": str(args.resnet),
                "architecture": "torchvision ResNet-50, fc 2048->28 (14 keypoints)",
                "license": "none found upstream (abdullahtarek/tennis_analysis); mirror claims MIT; research-only",
            },
        },
        "settings": {"kp_conf": args.kp_conf, "strict_conf": args.strict_conf,
                     "device": "cpu"},
        "images_dir": str(args.images),
        "summary": {
            "tennis_court_detector": summarize("tennis_court_detector", bt_load_ms),
            "tennis_resnet50": summarize("tennis_resnet50", rn_load_ms),
        },
        "records": records,
    }
    save_json(args.out / "tennis_baselines_benchmark.json", report)
    print(f"wrote {args.out / 'tennis_baselines_benchmark.json'}")
    print(f"  BallTrackerNet reliable={report['summary']['tennis_court_detector']['reliable_geometry']}"
          f"/{report['summary']['tennis_court_detector']['total']}")
    print(f"  ResNet50 reliable={report['summary']['tennis_resnet50']['reliable_geometry']}"
          f"/{report['summary']['tennis_resnet50']['total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
