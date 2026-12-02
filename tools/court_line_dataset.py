"""Tools for building and auditing a YOLO-seg pickleball court-line dataset.

The functions here deliberately avoid any network access.  They work on files
the user already owns or has permission to use, and they never invent labels.

Label format (Ultralytics YOLO segmentation)::

    <class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>

All coordinates are normalised to [0, 1].  Class ids follow
:data:`COURT_LINE_CLASSES`.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

COURT_LINE_CLASSES: tuple[str, ...] = (
    "baseline",
    "sideline",
    "kitchen_line",
    "centerline",
    "other_court_line",
)
CLASS_ALIASES = {
    "baseline": 0,
    "base_line": 0,
    "back_line": 0,
    "sideline": 1,
    "side_line": 1,
    "kitchen": 2,
    "kitchen_line": 2,
    "nvz": 2,
    "non_volley_line": 2,
    "centerline": 3,
    "center_line": 3,
    "other_court_line": 4,
    "other": 4,
    "court_line": 4,
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# Label parsing / validation
# ---------------------------------------------------------------------------
@dataclass
class LabelIssue:
    path: Path
    line: int
    severity: str  # "error" | "warning"
    message: str

    def as_dict(self) -> dict:
        return {
            "path": str(self.path),
            "line": int(self.line),
            "severity": self.severity,
            "message": self.message,
        }


@dataclass
class LabelStats:
    instances: Counter = field(default_factory=Counter)
    polygons: int = 0
    images: int = 0
    empty_labels: int = 0
    errors: int = 0
    warnings: int = 0

    def as_dict(self) -> dict:
        return {
            "images": int(self.images),
            "polygons": int(self.polygons),
            "empty_labels": int(self.empty_labels),
            "errors": int(self.errors),
            "warnings": int(self.warnings),
            "instances_per_class": {
                COURT_LINE_CLASSES[i]: int(self.instances.get(i, 0))
                for i in range(len(COURT_LINE_CLASSES))
            },
        }


def polygon_area_normalized(points: Sequence[Sequence[float]]) -> float:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * 0.5)


def parse_seg_line(
    text: str, line_no: int = 0
) -> tuple[Optional[int], Optional[np.ndarray], list[LabelIssue]]:
    """Parse one YOLO-seg label line.

    Returns ``(class_id, polygon, issues)``.  ``polygon`` is None when the line
    is unusable (an error was appended).  Warnings do not discard the polygon.
    """

    issues: list[LabelIssue] = []
    tokens = text.strip().split()
    if not tokens:
        return None, None, issues
    try:
        class_id = int(float(tokens[0]))
    except ValueError:
        issues.append(LabelIssue(Path("?"), line_no, "error", "non-numeric class id"))
        return None, None, issues
    if class_id < 0 or class_id >= len(COURT_LINE_CLASSES):
        issues.append(
            LabelIssue(
                Path("?"),
                line_no,
                "error",
                f"class id {class_id} outside 0..{len(COURT_LINE_CLASSES) - 1}",
            )
        )
        return None, None, issues
    values = tokens[1:]
    if len(values) < 6 or len(values) % 2 != 0:
        issues.append(
            LabelIssue(
                Path("?"),
                line_no,
                "error",
                f"polygon needs >= 3 x/y pairs (got {len(values)} values)",
            )
        )
        return None, None, issues
    try:
        coords = np.asarray([float(v) for v in values], dtype=np.float64).reshape(-1, 2)
    except ValueError:
        issues.append(LabelIssue(Path("?"), line_no, "error", "non-numeric coordinate"))
        return None, None, issues
    if not np.all(np.isfinite(coords)):
        issues.append(LabelIssue(Path("?"), line_no, "error", "non-finite coordinate"))
        return None, None, issues
    tolerance = 1e-3
    if np.any(coords < -tolerance) or np.any(coords > 1.0 + tolerance):
        issues.append(
            LabelIssue(Path("?"), line_no, "error", "coordinate outside [0, 1]")
        )
        return None, None, issues
    coords = np.clip(coords, 0.0, 1.0)
    duplicates = int(len(coords) - np.unique(np.round(coords, 6), axis=0).shape[0])
    if duplicates:
        issues.append(
            LabelIssue(Path("?"), line_no, "warning", f"{duplicates} duplicate point(s)")
        )
    area = polygon_area_normalized(coords)
    if area < 1e-7:
        issues.append(LabelIssue(Path("?"), line_no, "error", "zero-area polygon"))
        return None, None, issues
    if area < 1e-5:
        issues.append(LabelIssue(Path("?"), line_no, "warning", "very small polygon"))
    return class_id, coords, issues


def validate_label_file(
    label_path: Path, allow_empty: bool = True
) -> tuple[list[LabelIssue], Counter]:
    """Validate a single label file and return (issues, class counts)."""

    issues: list[LabelIssue] = []
    counts: Counter = Counter()
    if not label_path.exists():
        issues.append(LabelIssue(label_path, 0, "error", "label file missing"))
        return issues, counts
    text = label_path.read_text(encoding="utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        if not allow_empty:
            issues.append(LabelIssue(label_path, 0, "error", "empty label file"))
        return issues, counts
    for index, line in enumerate(lines, start=1):
        class_id, polygon, line_issues = parse_seg_line(line, index)
        for issue in line_issues:
            issue.path = label_path
            issues.append(issue)
        if class_id is not None and polygon is not None:
            counts[class_id] += 1
    return issues, counts


def iter_dataset_pairs(root: Path) -> list[tuple[Path, Path]]:
    """Find image/label pairs in a YOLO layout (``images`` + ``labels``).

    Supports both ``root/images/<split>`` and ``root/<split>/images`` layouts.
    Images without a label file are still returned with the expected label path
    so they can be reported as missing labels.
    """

    pairs: list[tuple[Path, Path]] = []
    if not root.is_dir():
        return pairs
    seen_images: set[Path] = set()
    candidates: list[tuple[Path, Path]] = []
    images_root = root / "images"
    labels_root = root / "labels"
    if images_root.is_dir():
        for split_dir in sorted(p for p in images_root.iterdir() if p.is_dir()):
            for image in sorted(split_dir.iterdir()):
                if image.suffix.lower() in IMAGE_SUFFIXES:
                    candidates.append((image, labels_root / split_dir.name / f"{image.stem}.txt"))
        # Flat layout used while annotating: images/*.jpg + labels/*.txt
        for image in sorted(images_root.iterdir()):
            if image.suffix.lower() in IMAGE_SUFFIXES:
                candidates.append((image, labels_root / f"{image.stem}.txt"))
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        nested_images = split_dir / "images"
        nested_labels = split_dir / "labels"
        if nested_images.is_dir():
            for image in sorted(nested_images.iterdir()):
                if image.suffix.lower() in IMAGE_SUFFIXES:
                    candidates.append((image, nested_labels / f"{image.stem}.txt"))
    for image, label in candidates:
        if image in seen_images:
            continue
        seen_images.add(image)
        pairs.append((image, label))
    return pairs


def validate_dataset(
    root: str | Path, report_path: Optional[str | Path] = None
) -> dict:
    """Audit a YOLO-seg dataset directory and return a JSON-serialisable report."""

    root = Path(root)
    if not root.is_dir():
        report = {
            "root": str(root),
            "ok": False,
            "error": f"dataset root does not exist: {root}",
        }
        if report_path:
            Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    pairs = iter_dataset_pairs(root)
    stats = LabelStats()
    issues: list[LabelIssue] = []
    if not pairs:
        report = {
            "root": str(root),
            "ok": False,
            "error": "no images found (expected images/<split>/ or <split>/images/)",
        }
        if report_path:
            Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    for image, label in pairs:
        stats.images += 1
        if not label.exists():
            issues.append(LabelIssue(label, 0, "error", f"missing label for {image.name}"))
            continue
        file_issues, counts = validate_label_file(label)
        if not label.read_text(encoding="utf-8", errors="replace").strip():
            stats.empty_labels += 1
        stats.polygons += sum(counts.values())
        stats.instances.update(counts)
        issues.extend(file_issues)

    for split in ("train", "val", "test"):
        images_dir = root / "images" / split
        labels_dir = root / "labels" / split
        if labels_dir.is_dir():
            for label in labels_dir.glob("*.txt"):
                if not any(
                    (images_dir / f"{label.stem}{suffix}").exists()
                    for suffix in IMAGE_SUFFIXES
                ):
                    issues.append(
                        LabelIssue(label, 0, "warning", "orphan label (no matching image)")
                    )
    flat_labels = root / "labels"
    if flat_labels.is_dir():
        flat_images = root / "images"
        for label in flat_labels.glob("*.txt"):
            if not any(
                (flat_images / f"{label.stem}{suffix}").exists() for suffix in IMAGE_SUFFIXES
            ):
                issues.append(
                    LabelIssue(label, 0, "warning", "orphan label (no matching image)")
                )

    stats.errors = sum(1 for issue in issues if issue.severity == "error")
    stats.warnings = sum(1 for issue in issues if issue.severity == "warning")
    class_counts = {COURT_LINE_CLASSES[i]: int(stats.instances.get(i, 0)) for i in range(5)}
    missing_classes = [name for name, count in class_counts.items() if count == 0]
    report = {
        "root": str(root.resolve()),
        **stats.as_dict(),
        "class_presence": {name: count > 0 for name, count in class_counts.items()},
        "missing_classes": missing_classes,
        "ok": stats.errors == 0 and stats.images > 0,
        "issues": [issue.as_dict() for issue in issues[:500]],
        "issues_truncated": max(0, len(issues) - 500),
    }
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Near-duplicate detection (dHash)
# ---------------------------------------------------------------------------
def dhash64(image_path: Path, hash_size: int = 8) -> Optional[int]:
    """Difference hash for near-duplicate grouping.  Returns a 64-bit int."""

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    return dhash64_array(image, hash_size)


def dhash64_array(image: np.ndarray, hash_size: int = 8) -> Optional[int]:
    """Difference hash for an in-memory BGR or grayscale image."""

    if image is None or image.size == 0:
        return None
    gray = image
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def near_duplicate_groups(
    images: Sequence[Path], max_distance: int = 5
) -> tuple[list[list[Path]], list[Optional[int]]]:
    """Group images whose dHash Hamming distance is <= ``max_distance``.

    Returns the groups (only groups of size > 1 are returned) and the hashes in
    input order (None for unreadable images).
    """

    hashes = [dhash64(path) for path in images]
    valid = [i for i, h in enumerate(hashes) if h is not None]
    uf = _UnionFind(len(images))
    for pos, i in enumerate(valid):
        hi = hashes[i]
        for j in valid[pos + 1 :]:
            if (hi ^ hashes[j]).bit_count() <= max_distance:
                uf.union(i, j)
    buckets: dict[int, list[Path]] = defaultdict(list)
    for i in valid:
        buckets[uf.find(i)].append(images[i])
    groups = [group for group in buckets.values() if len(group) > 1]
    groups.sort(key=len, reverse=True)
    return groups, hashes


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
@dataclass
class SplitResult:
    train: int = 0
    val: int = 0
    test: int = 0
    groups: int = 0
    duplicates_merged: int = 0
    frame_groups_applied: int = 0
    group_manifest: Optional[str] = None
    missing_labels: list[str] = field(default_factory=list)
    output: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "train": self.train,
            "val": self.val,
            "test": self.test,
            "groups": self.groups,
            "duplicates_merged": self.duplicates_merged,
            "frame_groups_applied": self.frame_groups_applied,
            "group_manifest": self.group_manifest,
            "missing_labels": self.missing_labels,
            "output": self.output,
        }


def load_frame_groups(
    root: str | Path, manifest: Optional[str | Path] = None
) -> tuple[dict[str, str], Optional[Path]]:
    """Load ``frame_groups.json`` (image name -> group key) if present.

    The manifest is written by the two-camera extractor so that paired frames
    from Camera 1 and Camera 2 are kept in the same split.  A malformed
    manifest is an error, not something to silently ignore.
    """

    path = Path(manifest) if manifest is not None else Path(root) / "frame_groups.json"
    if not path.exists():
        if manifest is not None:
            raise FileNotFoundError(f"frame group manifest not found: {path}")
        return {}, None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"frame group manifest must be a JSON object: {path}")
    groups: dict[str, str] = {}
    for name, key in data.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"invalid group key for {name!r} in {path}")
        groups[Path(str(name)).name] = key.strip()
    return groups, path


def _copy_pair(image: Path, label: Path, split: str, output: Path, link: bool) -> bool:
    image_dir = output / "images" / split
    label_dir = output / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    target_image = image_dir / image.name
    target_label = label_dir / f"{image.stem}.txt"
    if link:
        try:
            if not target_image.exists():
                target_image.hardlink_to(image)
        except OSError:
            shutil.copy2(image, target_image)
    else:
        shutil.copy2(image, target_image)
    shutil.copy2(label, target_label)
    return True


def split_dataset(
    root: str | Path,
    output: str | Path,
    ratios: tuple[float, float, float] = (0.7, 0.2, 0.1),
    seed: int = 42,
    max_hash_distance: int = 5,
    link: bool = False,
    skip_errors: bool = True,
    overwrite: bool = False,
    group_manifest: Optional[str | Path] = None,
) -> SplitResult:
    """Split a labelled YOLO-seg dataset into train/val/test 70/20/10.

    Near-duplicate images (e.g. consecutive video frames) are kept in the *same*
    split.  A ``frame_groups.json`` manifest, written by the paired-camera
    extractor, additionally keeps Camera 1/Camera 2 frames of the same instant
    together.  Both constraints are applied before the split.
    """

    root = Path(root)
    output = Path(output)
    if not root.is_dir():
        raise ValueError(f"dataset root does not exist: {root}")
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"output directory is not empty: {output}")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("split ratios must sum to 1.0")

    pairs = iter_dataset_pairs(root)
    usable: list[tuple[Path, Path]] = []
    result = SplitResult(output=str(output.resolve()))
    for image, label in pairs:
        if not label.exists():
            result.missing_labels.append(image.name)
            if not skip_errors:
                raise FileNotFoundError(f"missing label for {image}")
            continue
        issues, _ = validate_label_file(label)
        if any(issue.severity == "error" for issue in issues):
            result.missing_labels.append(f"{image.name} (invalid label)")
            if not skip_errors:
                raise ValueError(f"invalid label: {label}")
            continue
        usable.append((image, label))
    if not usable:
        raise ValueError("no usable image/label pairs found")

    images = [image for image, _ in usable]
    groups, _ = near_duplicate_groups(images, max_hash_distance)
    frame_groups, manifest_path = load_frame_groups(root, group_manifest)
    result.group_manifest = None if manifest_path is None else str(manifest_path.resolve())

    name_count = Counter(image.name for image in images)
    duplicated = sorted(name for name, count in name_count.items() if count > 1)
    if frame_groups and duplicated:
        raise ValueError(
            "frame_groups.json cannot be applied because image names are not unique: "
            + ", ".join(duplicated[:5])
        )

    index_of = {image.name: index for index, image in enumerate(images)}
    uf = _UnionFind(len(images))
    for group in groups:
        first = index_of[group[0].name]
        for image in group[1:]:
            uf.union(first, index_of[image.name])

    by_key: dict[str, list[int]] = defaultdict(list)
    for name, key in frame_groups.items():
        index = index_of.get(name)
        if index is not None:
            by_key[key].append(index)
    result.frame_groups_applied = sum(1 for members in by_key.values() if len(members) > 1)
    for members in by_key.values():
        first = members[0]
        for index in members[1:]:
            uf.union(first, index)

    buckets: dict[int, list[Path]] = defaultdict(list)
    for index, image in enumerate(images):
        buckets[uf.find(index)].append(image)
    group_list = [sorted(group, key=lambda path: path.name) for group in buckets.values()]
    group_list.sort(key=lambda group: group[0].name)

    rng = random.Random(seed)
    order = list(range(len(group_list)))
    rng.shuffle(order)
    total = len(usable)
    target_train = ratios[0] * total
    target_val = (ratios[0] + ratios[1]) * total
    assigned = 0
    label_lookup = {image: label for image, label in usable}
    train_groups = val_groups = test_groups = 0
    for group_id in order:
        members = group_list[group_id]
        if assigned < target_train:
            split = "train"
            train_groups += 1
        elif assigned < target_val:
            split = "val"
            val_groups += 1
        else:
            split = "test"
            test_groups += 1
        for image in members:
            _copy_pair(image, label_lookup[image], split, output, link)
        assigned += len(members)
        if split == "train":
            result.train += len(members)
        elif split == "val":
            result.val += len(members)
        else:
            result.test += len(members)

    result.groups = len(group_list)
    result.duplicates_merged = sum(len(group) - 1 for group in groups)
    _write_dataset_yaml(output, root.name)
    (output / "split_report.json").write_text(
        json.dumps(result.as_dict(), indent=2), encoding="utf-8"
    )
    return result


def _write_dataset_yaml(output: Path, name: str) -> Path:
    lines = [
        "# Generated by tools/prepare_court_line_dataset.py",
        f"path: {output.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(COURT_LINE_CLASSES)}",
        "names:",
    ]
    lines.extend(f"  {i}: {cls}" for i, cls in enumerate(COURT_LINE_CLASSES))
    path = output / "dataset.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()
