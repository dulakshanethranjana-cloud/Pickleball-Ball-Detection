"""Extract usable frames from pickleball videos for line annotation.

The output is a flat YOLO workspace::

    <out>/images/<session>_cam1_<clip>_<frame>.jpg
    <out>/labels/                 (empty until a human annotates)

Blurry frames and near-duplicates are skipped so annotation effort is spent on
distinct, sharp views.  Duplicate filtering is shared across every clip passed
in one invocation, per camera, so overlapping recordings do not flood the set.
No labels are produced here.

Examples::

    # One recording per camera, separate runs (no synchronized grouping)
    python tools/extract_frames.py --session s01 --camera 1 \
        --video recordings/s01/cam1/clip.mp4 --out data/court_lines/raw
    python tools/extract_frames.py --session s01 --camera 2 \
        --video recordings/s01/cam2/clip.mp4 --out data/court_lines/raw

For synchronized Camera 1/2 clips, prefer ``extract_camera_pair.py`` so the
paired frames are also grouped for leakage-safe splitting.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from court_line_dataset import dhash64_array


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")
    return cleaned or "clip"


def frame_name(
    session: str, camera: str | None, video_stem: str, frame_index: int
) -> str:
    """Build a collision-free image name for a camera/session/clip frame."""

    parts = [_slug(value) for value in (session, video_stem) if value]
    if camera:
        parts.insert(1 if session else 0, f"cam{_slug(camera)}")
    parts.append(f"{frame_index:06d}")
    return "_".join(parts) + ".jpg"


def _sharpness(frame: np.ndarray, width: int = 640) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if gray.shape[1] > width:
        scale = width / gray.shape[1]
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _hamming(a: int, b: int) -> int:
    return int(a ^ b).bit_count()


def extract(
    video: Path,
    out_images: Path,
    every_seconds: float,
    min_sharpness: float,
    max_frames: int,
    max_hash_distance: int,
    camera: str | None = None,
    session: str = "",
    seen_hashes: list[int] | None = None,
    manifest: list[dict] | None = None,
    jpeg_quality: int = 95,
) -> dict:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return {"video": str(video), "error": "cannot open"}
    if seen_hashes is None:
        seen_hashes = []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(round(fps * every_seconds)))
    written = 0
    blurry = 0
    duplicate = 0
    exists = 0
    frame_index = 0
    while written < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % stride:
            frame_index += 1
            continue
        current = frame_index
        frame_index += 1
        timestamp_s = current / fps if fps else 0.0
        record = {
            "image": frame_name(session, camera, video.stem, current),
            "video": str(video),
            "camera": camera,
            "session": session,
            "timestamp_s": round(timestamp_s, 3),
        }
        sharpness = _sharpness(frame)
        record["sharpness"] = round(sharpness, 1)
        if sharpness < min_sharpness:
            blurry += 1
            record["status"] = "blurry"
            if manifest is not None:
                manifest.append(record)
            continue
        out = out_images / record["image"]
        if out.exists():
            exists += 1
            record["status"] = "exists"
            if manifest is not None:
                manifest.append(record)
            continue
        digest = dhash64_array(frame)
        if digest is not None and any(
            _hamming(digest, other) <= max_hash_distance for other in seen_hashes
        ):
            duplicate += 1
            record["status"] = "duplicate"
            if manifest is not None:
                manifest.append(record)
            continue
        ok = cv2.imwrite(str(out), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            record["status"] = "write-failed"
            if manifest is not None:
                manifest.append(record)
            continue
        if digest is not None:
            seen_hashes.append(digest)
        written += 1
        record["status"] = "written"
        if manifest is not None:
            manifest.append(record)
    cap.release()
    return {
        "video": str(video),
        "camera": camera,
        "session": session,
        "fps": round(fps, 3),
        "frames": total,
        "written": written,
        "skipped_blurry": blurry,
        "skipped_duplicate": duplicate,
        "skipped_existing": exists,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="append", required=True, help="repeatable")
    parser.add_argument("--out", required=True)
    parser.add_argument("--session", default="", help="short session name, e.g. s01")
    parser.add_argument("--camera", choices=("1", "2"), default=None)
    parser.add_argument("--every-seconds", type=float, default=1.0)
    parser.add_argument("--min-sharpness", type=float, default=40.0)
    parser.add_argument("--max-frames-per-video", type=int, default=400)
    parser.add_argument("--max-hash-distance", type=int, default=5)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    args = parser.parse_args(argv)

    out = Path(args.out)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    report = []
    manifest: list[dict] = []
    seen_by_camera: dict[str, list[int]] = {}
    for name in args.video:
        key = args.camera or "all"
        seen = seen_by_camera.setdefault(key, [])
        report.append(
            extract(
                Path(name),
                images,
                args.every_seconds,
                args.min_sharpness,
                args.max_frames_per_video,
                args.max_hash_distance,
                camera=args.camera,
                session=args.session,
                seen_hashes=seen,
                manifest=manifest,
                jpeg_quality=args.jpeg_quality,
            )
        )
    (out / "extract_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "extract_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    suffix_parts = [part for part in (args.session, f"cam{args.camera}" if args.camera else "") if part]
    if suffix_parts:
        suffix = "_".join(_slug(part) for part in suffix_parts)
        (out / f"extract_report_{suffix}.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        (out / f"extract_manifest_{suffix}.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
    total = sum(item.get("written", 0) for item in report)
    existing = len(list(images.glob("*")))
    print(json.dumps({"videos": len(report), "frames_written": total, "images_in_dataset": existing}, indent=2))
    return 0 if (total or existing) else 1


if __name__ == "__main__":
    sys.exit(main())
