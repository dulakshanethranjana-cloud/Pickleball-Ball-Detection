"""Extract synchronized Camera 1 / Camera 2 frames for court-line annotation.

This is the preferred extractor when both cameras recorded the same session.
It samples both videos on one timeline, writes sharp non-duplicate frames, and
records a ``frame_groups.json`` manifest so the splitter keeps Camera 1 and
Camera 2 frames of the same instant in the same train/val/test split.

If ``camera2`` started later than ``camera1``, pass ``--camera2-offset-s`` with
the delay (seconds).  Clap once in view of both cameras to measure it.

Example::

    python tools/extract_camera_pair.py \
        --camera1 recordings/s01/cam1/clip.mp4 \
        --camera2 recordings/s01/cam2/clip.mp4 \
        --session s01 --out data/court_lines/raw \
        --every-seconds 1.5 --max-pairs 250

Outputs::

    <out>/images/s01_t000001500_cam1.jpg
    <out>/images/s01_t000001500_cam2.jpg
    <out>/frame_groups.json
    <out>/extract_pair_report_s01.json

No labels are produced here.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from court_line_dataset import dhash64_array
from extract_frames import _hamming, _sharpness, _slug


class _Reader:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ValueError(f"cannot open video: {path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.duration = total / self.fps if total > 0 and self.fps > 0 else math.inf
        self.index = -1
        self.frame: np.ndarray | None = None
        self.ended = False

    def at(self, target: int) -> np.ndarray | None:
        if target < 0:
            return None
        while self.index < target and not self.ended:
            ok, frame = self.cap.read()
            if not ok:
                self.ended = True
                self.frame = None
                break
            self.index += 1
            self.frame = frame
        if self.index != target:
            return None
        return self.frame

    def close(self) -> None:
        self.cap.release()


def pair_image_name(session: str, camera: str, millis: int) -> str:
    prefix = f"{_slug(session)}_" if session else ""
    return f"{prefix}t{millis:09d}_cam{camera}.jpg"


def _write_frame(
    frame: np.ndarray, name: str, out_images: Path, jpeg_quality: int
) -> str:
    path = out_images / name
    if path.exists():
        return "exists"
    ok = cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    return "written" if ok else "write-failed"


def _merge_groups(path: Path, new_groups: dict[str, str]) -> list[str]:
    existing: dict[str, str] = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"existing frame group manifest is not a JSON object: {path}")
        existing = {str(k): str(v) for k, v in data.items()}
    conflicts = [
        name for name, key in new_groups.items() if name in existing and existing[name] != key
    ]
    for name, key in new_groups.items():
        existing.setdefault(name, key)
    path.write_text(json.dumps(existing, indent=2, sort_keys=True), encoding="utf-8")
    return conflicts


def _sampling_start(offset_s: float) -> float:
    return max(0.0, -offset_s)


def _sampling_end(duration1: float, duration2: float, offset_s: float) -> float:
    if math.isinf(duration1) or math.isinf(duration2):
        return math.inf
    return min(duration1, duration2 - offset_s)


def _accept(
    frame: np.ndarray,
    seen: list[int],
    min_sharpness: float,
    max_hash_distance: int,
) -> tuple[str, int | None]:
    if _sharpness(frame) < min_sharpness:
        return "blurry", None
    digest = dhash64_array(frame)
    if digest is not None and any(
        _hamming(digest, other) <= max_hash_distance for other in seen
    ):
        return "duplicate", digest
    return "ok", digest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera1", required=True)
    parser.add_argument("--camera2", required=True)
    parser.add_argument("--session", default="s01")
    parser.add_argument("--out", required=True)
    parser.add_argument("--camera2-offset-s", type=float, default=0.0)
    parser.add_argument("--every-seconds", type=float, default=1.5)
    parser.add_argument("--min-sharpness", type=float, default=40.0)
    parser.add_argument("--max-hash-distance", type=int, default=5)
    parser.add_argument("--max-pairs", type=int, default=300)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    args = parser.parse_args(argv)

    out = Path(args.out)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)

    try:
        reader1 = _Reader(Path(args.camera1))
        reader2 = _Reader(Path(args.camera2))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    offset = float(args.camera2_offset_s)
    start = _sampling_start(offset)
    end = _sampling_end(reader1.duration, reader2.duration, offset)
    if math.isfinite(end) and end < start:
        print("camera 2 offset leaves no overlapping footage", file=sys.stderr)
        reader1.close()
        reader2.close()
        return 2

    seen = {"1": [], "2": []}
    stats = {
        camera: {"written": 0, "blurry": 0, "duplicate": 0, "exists": 0, "missing": 0}
        for camera in ("1", "2")
    }
    new_groups: dict[str, str] = {}
    manifest: list[dict] = []
    sampled = 0
    groups_written = 0
    t = start
    tolerance = 1e-9
    while sampled < args.max_pairs:
        if math.isfinite(end) and t > end + tolerance:
            break
        frame1 = reader1.at(int(round(t * reader1.fps)))
        frame2 = reader2.at(int(round((t + offset) * reader2.fps)))
        if frame1 is None and frame2 is None:
            if reader1.ended and reader2.ended:
                break
            t += args.every_seconds
            continue
        if frame1 is None or frame2 is None:
            # Keep only instants visible in both cameras so pairs stay paired.
            if frame1 is not None:
                stats["2"]["missing"] += 1
            if frame2 is not None:
                stats["1"]["missing"] += 1
            t += args.every_seconds
            continue

        sampled += 1
        millis = int(round(t * 1000))
        group_key = f"{_slug(args.session)}_t{millis:09d}"
        names: dict[str, str] = {}
        statuses: dict[str, str] = {}
        for camera, frame in (("1", frame1), ("2", frame2)):
            status, digest = _accept(
                frame, seen[camera], args.min_sharpness, args.max_hash_distance
            )
            if status != "ok":
                stats[camera][status] += 1
                statuses[camera] = status
                continue
            name = pair_image_name(args.session, camera, millis)
            result = _write_frame(frame, name, images, args.jpeg_quality)
            stats[camera][result] += 1
            statuses[camera] = result
            if result == "written":
                names[camera] = name
                if digest is not None:
                    seen[camera].append(digest)
        if names:
            groups_written += 1
            for name in names.values():
                new_groups[name] = group_key
        manifest.append(
            {
                "group": group_key,
                "timestamp_s": round(t, 3),
                "status": statuses,
                "images": names,
            }
        )
        t += args.every_seconds

    reader1.close()
    reader2.close()

    if new_groups:
        conflicts = _merge_groups(out / "frame_groups.json", new_groups)
    else:
        conflicts = []

    report = {
        "session": args.session,
        "camera1": str(args.camera1),
        "camera2": str(args.camera2),
        "camera2_offset_s": offset,
        "every_seconds": args.every_seconds,
        "sampled_pairs": sampled,
        "groups_written": groups_written,
        "images_written": stats["1"]["written"] + stats["2"]["written"],
        "per_camera": stats,
        "group_conflicts": conflicts,
        "manifest": manifest,
    }
    report_path = out / f"extract_pair_report_{_slug(args.session)}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "session": args.session,
                "sampled_pairs": sampled,
                "groups_written": groups_written,
                "images_written": report["images_written"],
                "report": str(report_path),
            },
            indent=2,
        )
    )
    return 0 if report["images_written"] else 1


if __name__ == "__main__":
    sys.exit(main())
