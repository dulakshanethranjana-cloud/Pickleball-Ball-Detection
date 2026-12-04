"""Render synthetic pickleball court images with exact line masks.

Every image is rasterised from a 20 x 44 ft court plane viewed by a random
pinhole camera.  Line polygons are projected from known court coordinates, so
the labels are exact by construction -- they are *synthetic*, not ground truth
for real footage, and must never be reported as real-world accuracy.

Output layout (YOLO instance segmentation):

    <out>/images/*.jpg
    <out>/labels/*.txt          # class cx cy ... normalised polygon
    <out>/manifest.json         # provenance, seeds, class/line counts
    <out>/previews/*.jpg        # optional visual check

Example:
    PYTHONPATH=src python tools/build_court_line_synthetic_dataset.py \
        --out data/court_lines/synth_20261203 --count 240
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pickleball_ai.geometry.court_geometry import (  # noqa: E402
    PICKLEBALL_COURT_LENGTH_FT as COURT_LENGTH,
    PICKLEBALL_COURT_WIDTH_FT as COURT_WIDTH,
)

LINE_HALF_WIDTH_FT = 0.167 / 2.0  # 2-inch painted line
CLASSES = ("baseline", "sideline", "kitchen_line", "centerline", "other_court_line")
KITCHEN_Y = (COURT_LENGTH / 2.0 - 7.0, COURT_LENGTH / 2.0 + 7.0)


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def look_at(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Right-handed camera matrix (x right, y down, z forward), OpenCV style."""
    forward = target - eye
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:  # looking straight down
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rot = np.stack([right, down, forward])  # rows: camera axes in world
    return rot, -rot @ eye


class Camera:
    def __init__(self, eye, target, width, height, fov_deg, roll_deg=0.0):
        self.width = width
        self.height = height
        self.f = 0.5 * width / math.tan(math.radians(fov_deg) / 2.0)
        self.cx, self.cy = width / 2.0, height / 2.0
        rot, trans = look_at(np.asarray(eye, float), np.asarray(target, float))
        if roll_deg:
            a = math.radians(roll_deg)
            roll = np.array(
                [[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]
            )
            rot = roll @ rot
            trans = -rot @ np.asarray(eye, float)
        self.rot, self.trans = rot, trans

    def project(self, points: np.ndarray) -> np.ndarray | None:
        cam = points @ self.rot.T + self.trans
        if np.any(cam[:, 2] <= 0.2):
            return None
        uv = cam[:, :2] / cam[:, 2:3]
        return uv * np.array([self.f, self.f]) + np.array([self.cx, self.cy])


def band(a: tuple[float, float], b: tuple[float, float], half_w: float) -> np.ndarray:
    """Rectangle of width 2*half_w around segment a-b on the court plane."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = b - a
    d /= max(1e-9, np.linalg.norm(d))
    n = np.array([-d[1], d[0]]) * half_w
    return np.array([a + n, b + n, b - n, a - n])


def court_lines(rng: np.random.Generator) -> list[tuple[int, np.ndarray]]:
    w, L = COURT_WIDTH, COURT_LENGTH
    lines: list[tuple[int, np.ndarray]] = [
        (0, band((0, 0), (w, 0), LINE_HALF_WIDTH_FT)),
        (0, band((0, L), (w, L), LINE_HALF_WIDTH_FT)),
        (1, band((0, 0), (0, L), LINE_HALF_WIDTH_FT)),
        (1, band((w, 0), (w, L), LINE_HALF_WIDTH_FT)),
        (2, band((0, KITCHEN_Y[0]), (w, KITCHEN_Y[0]), LINE_HALF_WIDTH_FT)),
        (2, band((0, KITCHEN_Y[1]), (w, KITCHEN_Y[1]), LINE_HALF_WIDTH_FT)),
        (3, band((w / 2, KITCHEN_Y[0]), (w / 2, KITCHEN_Y[1]), LINE_HALF_WIDTH_FT)),
    ]
    # Neighbouring-court paint visible in the frame (class 4).
    extra = rng.integers(0, 3)
    if extra >= 1:
        y = -8.0 if rng.random() < 0.5 else L + 8.0
        lines.append((4, band((-6, y), (w + 6, y), LINE_HALF_WIDTH_FT)))
    if extra == 2:
        x = -8.0 if rng.random() < 0.5 else w + 8.0
        lines.append((4, band((x, -10), (x, L + 10), LINE_HALF_WIDTH_FT)))
    if rng.random() < 0.35:  # extension beyond the baseline (common in parks)
        lines.append((4, band((w / 2, L), (w / 2, L + 10), LINE_HALF_WIDTH_FT)))
    return lines


def random_camera(rng: np.random.Generator) -> Camera:
    width, height = (640, 480) if rng.random() < 0.7 else (960, 540)
    near_side = rng.random() < 0.5
    y_sign = -1.0 if near_side else 1.0
    eye = np.array(
        [
            rng.uniform(-14, COURT_WIDTH + 14),
            y_sign * rng.uniform(6, 30) + (0.0 if near_side else COURT_LENGTH),
            rng.uniform(4, 22),
        ]
    )
    target = np.array(
        [rng.uniform(3, COURT_WIDTH - 3), COURT_LENGTH * rng.uniform(0.3, 0.75), rng.uniform(0, 2)]
    )
    return Camera(eye, target, width, height, rng.uniform(32, 78), rng.uniform(-2.5, 2.5))


def clip_to_image(poly: np.ndarray, width: int, height: int) -> np.ndarray | None:
    rect = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    area, inter = cv2.intersectConvexConvex(poly.astype(np.float32), rect)
    if area <= 0 or inter is None or len(inter) < 3:
        return None
    return np.asarray(inter, np.float32).reshape(-1, 2)


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
def render(rng: np.random.Generator, index: int) -> tuple[np.ndarray, list[tuple[int, np.ndarray]], float]:
    cam = random_camera(rng)
    w, h = cam.width, cam.height
    surface_colour = tuple(int(c) for c in rng.integers(60, 200, 3))
    background = tuple(int(c) for c in rng.integers(25, 120, 3))
    frame = np.zeros((h, w, 3), np.uint8)
    gradient = np.linspace(0.75, 1.15, h, dtype=np.float32)[:, None, None]
    frame[:] = np.clip(np.array(background, np.float32) * gradient, 0, 255).astype(np.uint8)

    corners = np.array([[0, 0, 0], [COURT_WIDTH, 0, 0], [COURT_WIDTH, COURT_LENGTH, 0], [0, COURT_LENGTH, 0]], float)
    uv = cam.project(corners)
    instances: list[tuple[int, np.ndarray]] = []
    court_area = 0.0
    if uv is not None:
        court_poly = clip_to_image(uv, w, h)
        if court_poly is not None:
            court_area = abs(cv2.contourArea(court_poly.astype(np.float32))) / float(w * h)
            cv2.fillPoly(frame, [np.round(court_poly).astype(np.int32)], surface_colour, cv2.LINE_AA)

    for class_id, rect in court_lines(rng):
        world = np.column_stack([rect, np.zeros(4)])
        uv = cam.project(world)
        if uv is None:
            continue
        clipped = clip_to_image(uv, w, h)
        if clipped is None:
            continue
        if abs(cv2.contourArea(clipped.astype(np.float32))) < 30:
            continue
        shade = int(rng.integers(215, 255))
        colour = (shade, shade, shade) if rng.random() < 0.85 else (int(shade * 0.9), int(shade * 0.97), shade)
        cv2.fillPoly(frame, [np.round(clipped).astype(np.int32)], colour, cv2.LINE_AA)
        instances.append((class_id, clipped))

    # Degradations a phone/broadcast camera introduces.
    if rng.random() < 0.7:
        k = int(rng.choice([3, 5]))
        frame = cv2.GaussianBlur(frame, (k, k), rng.uniform(0.3, 1.2))
    noise = rng.normal(0, rng.uniform(1.5, 6.0), frame.shape)
    frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    quality = int(rng.integers(62, 95))
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return frame, instances, court_area


def label_line(class_id: int, poly: np.ndarray, w: int, h: int) -> str:
    pts = np.clip(poly, 0, [w - 1, h - 1])
    coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in pts)
    return f"{class_id} {coords}\n"


def draw_preview(frame: np.ndarray, instances, path: Path) -> None:
    colours = [(0, 0, 255), (0, 200, 0), (255, 120, 0), (0, 255, 255), (255, 0, 255)]
    out = frame.copy()
    for class_id, poly in instances:
        cv2.polylines(out, [np.round(poly).astype(np.int32)], True, colours[class_id], 2, cv2.LINE_AA)
    cv2.putText(out, "SYNTHETIC (exact labels, not real GT)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(out, "SYNTHETIC (exact labels, not real GT)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(str(path), out)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "data/court_lines/synth_20261203")
    parser.add_argument("--count", type=int, default=240)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--previews", type=int, default=12)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    images = args.out / "images"
    labels = args.out / "labels"
    previews = args.out / "previews"
    if args.out.exists() and any(args.out.iterdir()) and not args.overwrite:
        raise SystemExit(f"{args.out} already exists; pass --overwrite")
    for d in (images, labels, previews):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    class_counts = {name: 0 for name in CLASSES}
    accepted = 0
    attempts = 0
    records = []
    while accepted < args.count:
        attempts += 1
        if attempts > args.count * 4:
            break
        frame, instances, court_area = render(rng, accepted)
        h, w = frame.shape[:2]
        if not instances:
            continue
        # Need a readable court: reasonable size, outer + internal paint.
        classes = {cid for cid, _ in instances}
        if court_area < 0.015 or len(instances) < 5:
            continue
        if not (classes & {0, 1}) or not (classes & {2, 3}):
            continue
        name = f"synth_{accepted:05d}"
        cv2.imwrite(str(images / f"{name}.jpg"), frame)
        with (labels / f"{name}.txt").open("w", encoding="utf-8") as fh:
            for class_id, poly in instances:
                fh.write(label_line(class_id, poly, w, h))
        for cid, _ in instances:
            class_counts[CLASSES[cid]] += 1
        if accepted < args.previews:
            draw_preview(frame, instances, previews / f"{name}.jpg")
        records.append(
            {
                "image": f"images/{name}.jpg",
                "lines": [CLASSES[cid] for cid, _ in instances],
                "size": [w, h],
            }
        )
        accepted += 1

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "tools/build_court_line_synthetic_dataset.py",
        "seed": args.seed,
        "label_kind": "synthetic (exact by construction; NOT real-world ground truth)",
        "court_ft": {"width": COURT_WIDTH, "length": COURT_LENGTH, "line_width_ft": LINE_HALF_WIDTH_FT * 2},
        "classes": list(CLASSES),
        "requested": args.count,
        "created": accepted,
        "attempts": attempts,
        "class_counts": class_counts,
        "images_with_other_court_line": sum("other_court_line" in r["lines"] for r in records),
        "records": records,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("created", "attempts", "class_counts", "images_with_other_court_line")}, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
