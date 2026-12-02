"""JSON format for manually reviewed ball annotations.

One record describes a single video frame.  A frame is annotated only when the
reviewer is confident about it; unclear moments stay unannotated.  The header
carries a ``reviewed`` flag so downstream evaluation can refuse to report
metrics for annotations that were never checked by a human.

Phase values are deliberately the reviewer's vocabulary (``flying``,
``first_contact``, ``bouncing``, ``rolling``, ``stopped``, ``unknown``); the
mapping from the model's internal phases lives in the evaluator.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ANNOTATION_FORMAT = "pickleball-annotations"
ANNOTATION_VERSION = 1
PHASES = ("flying", "first_contact", "bouncing", "rolling", "stopped", "unknown")


class AnnotationError(ValueError):
    """Raised when an annotation file is malformed or loses information."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass
class Annotation:
    frame_number: int
    timestamp: float
    ball_visible: bool
    phase: str = "unknown"
    ball_center_x: Optional[float] = None
    ball_center_y: Optional[float] = None
    is_first_ground_contact: bool = False
    notes: str = ""

    def errors(self, fps: float = 0.0, frame_count: Optional[int] = None) -> list[str]:
        prefix = f"frame {self.frame_number!r}"
        problems: list[str] = []
        if isinstance(self.frame_number, bool) or not isinstance(self.frame_number, int):
            problems.append(f"{prefix}: frame_number must be an integer")
        elif self.frame_number < 0:
            problems.append(f"{prefix}: frame_number must be >= 0")
        elif frame_count is not None and self.frame_number >= frame_count:
            problems.append(f"{prefix}: frame_number exceeds frame_count {frame_count}")
        if not _is_number(self.timestamp):
            problems.append(f"{prefix}: timestamp must be a number")
        elif float(self.timestamp) < 0:
            problems.append(f"{prefix}: timestamp must be >= 0")
        elif fps > 0 and abs(float(self.timestamp) - self.frame_number / fps) > 1.5 / fps:
            # A whole-frame drift usually means the annotator stored wall-clock
            # time instead of the video timestamp; keep the file trustworthy.
            problems.append(
                f"{prefix}: timestamp {self.timestamp} does not match frame/fps "
                f"({self.frame_number / fps:.3f})"
            )
        if not isinstance(self.ball_visible, bool):
            problems.append(f"{prefix}: ball_visible must be true or false")
        if self.phase not in PHASES:
            problems.append(f"{prefix}: phase {self.phase!r} is not one of {list(PHASES)}")
        for name, value in (("ball_center_x", self.ball_center_x), ("ball_center_y", self.ball_center_y)):
            if value is not None and not _is_number(value):
                problems.append(f"{prefix}: {name} must be a number or null")
        if self.ball_visible and (self.ball_center_x is None or self.ball_center_y is None):
            problems.append(f"{prefix}: visible ball needs ball_center_x and ball_center_y")
        if self.ball_visible and _is_number(self.ball_center_x) and float(self.ball_center_x) < 0:
            problems.append(f"{prefix}: ball_center_x must be >= 0")
        if self.ball_visible and _is_number(self.ball_center_y) and float(self.ball_center_y) < 0:
            problems.append(f"{prefix}: ball_center_y must be >= 0")
        if not isinstance(self.is_first_ground_contact, bool):
            problems.append(f"{prefix}: is_first_ground_contact must be true or false")
        if self.is_first_ground_contact and self.phase != "first_contact":
            problems.append(
                f"{prefix}: is_first_ground_contact requires phase 'first_contact'"
            )
        if not isinstance(self.notes, str):
            problems.append(f"{prefix}: notes must be a string")
        return problems

    def to_dict(self) -> dict:
        return {
            "frame_number": int(self.frame_number),
            "timestamp": round(float(self.timestamp), 4),
            "ball_visible": bool(self.ball_visible),
            "ball_center_x": None if self.ball_center_x is None else round(float(self.ball_center_x), 2),
            "ball_center_y": None if self.ball_center_y is None else round(float(self.ball_center_y), 2),
            "phase": self.phase,
            "is_first_ground_contact": bool(self.is_first_ground_contact),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Annotation":
        if not isinstance(data, dict):
            raise AnnotationError(f"annotation entry must be an object, got {type(data).__name__}")
        try:
            return cls(
                frame_number=data["frame_number"],
                timestamp=data["timestamp"],
                ball_visible=data.get("ball_visible", False),
                phase=data.get("phase", "unknown"),
                ball_center_x=data.get("ball_center_x"),
                ball_center_y=data.get("ball_center_y"),
                is_first_ground_contact=data.get("is_first_ground_contact", False),
                notes=data.get("notes", ""),
            )
        except KeyError as exc:
            raise AnnotationError(f"annotation entry is missing {exc.args[0]!r}") from exc


@dataclass
class AnnotationFile:
    video_id: str
    source: str
    fps: float
    frame_count: int
    width: int
    height: int
    annotations: dict[int, Annotation] = field(default_factory=dict)
    reviewed: bool = False
    reviewed_at: Optional[str] = None
    created: str = field(default_factory=_utc_now)
    updated: str = field(default_factory=_utc_now)

    # -- record access -----------------------------------------------------
    def get(self, frame_number: int) -> Optional[Annotation]:
        return self.annotations.get(int(frame_number))

    def upsert(self, annotation: Annotation) -> None:
        self.annotations[int(annotation.frame_number)] = annotation
        self.updated = _utc_now()

    def remove(self, frame_number: int) -> bool:
        removed = self.annotations.pop(int(frame_number), None) is not None
        if removed:
            self.updated = _utc_now()
        return removed

    def sorted_annotations(self) -> list[Annotation]:
        return [self.annotations[key] for key in sorted(self.annotations)]

    def mark_reviewed(self) -> None:
        self.reviewed = True
        self.reviewed_at = _utc_now()
        self.updated = self.reviewed_at

    def frame_for_timestamp(self, timestamp: float) -> int:
        return int(round(float(timestamp) * float(self.fps)))

    # -- validation --------------------------------------------------------
    def errors(self) -> list[str]:
        problems: list[str] = []
        if not isinstance(self.video_id, str) or not self.video_id.strip():
            problems.append("video_id must be a non-empty string")
        if not _is_number(self.fps) or float(self.fps) <= 0:
            problems.append("fps must be a positive number")
        if isinstance(self.frame_count, bool) or not isinstance(self.frame_count, int) or self.frame_count <= 0:
            problems.append("frame_count must be a positive integer")
        if not isinstance(self.width, int) or self.width <= 0:
            problems.append("width must be a positive integer")
        if not isinstance(self.height, int) or self.height <= 0:
            problems.append("height must be a positive integer")
        if not isinstance(self.reviewed, bool):
            problems.append("reviewed must be true or false")
        safe_fps = float(self.fps) if _is_number(self.fps) and float(self.fps) > 0 else 0.0
        safe_count = (
            int(self.frame_count)
            if isinstance(self.frame_count, int)
            and not isinstance(self.frame_count, bool)
            and self.frame_count > 0
            else None
        )
        for annotation in self.sorted_annotations():
            problems.extend(annotation.errors(safe_fps, safe_count))
        return problems

    # -- serialisation -----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format": ANNOTATION_FORMAT,
            "version": ANNOTATION_VERSION,
            "video_id": self.video_id,
            "source": self.source,
            "fps": round(float(self.fps), 6),
            "frame_count": int(self.frame_count),
            "width": int(self.width),
            "height": int(self.height),
            "reviewed": bool(self.reviewed),
            "reviewed_at": self.reviewed_at,
            "created": self.created,
            "updated": self.updated,
            "annotations": [item.to_dict() for item in self.sorted_annotations()],
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        problems = self.errors()
        if problems:
            raise AnnotationError("cannot save invalid annotations:\n" + "\n".join(problems))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(path)
        return path


def _annotation_file_from_dict(data: dict) -> AnnotationFile:
    if not isinstance(data, dict):
        raise AnnotationError("annotation file must be a JSON object")
    fmt = data.get("format")
    if fmt is not None and fmt != ANNOTATION_FORMAT:
        raise AnnotationError(f"unsupported format {fmt!r}")
    version = data.get("version")
    if version is not None and int(version) > ANNOTATION_VERSION:
        raise AnnotationError(f"unsupported version {version!r}")
    for key in ("video_id", "fps", "frame_count", "width", "height", "annotations"):
        if key not in data:
            raise AnnotationError(f"annotation file is missing {key!r}")
    if not isinstance(data["annotations"], list):
        raise AnnotationError("annotations must be a list")

    entries: dict[int, Annotation] = {}
    problems: list[str] = []
    for index, raw in enumerate(data["annotations"]):
        annotation = Annotation.from_dict(raw)
        if annotation.frame_number in entries:
            problems.append(f"duplicate annotation for frame {annotation.frame_number}")
            continue
        entries[int(annotation.frame_number)] = annotation
    if problems:
        raise AnnotationError("invalid annotations:\n" + "\n".join(problems))

    try:
        result = AnnotationFile(
            video_id=str(data["video_id"]),
            source=str(data.get("source", "")),
            fps=float(data["fps"]),
            frame_count=int(data["frame_count"]),
            width=int(data["width"]),
            height=int(data["height"]),
            annotations=entries,
            reviewed=bool(data.get("reviewed", False)),
            reviewed_at=data.get("reviewed_at"),
            created=str(data.get("created", "")),
            updated=str(data.get("updated", "")),
        )
    except (TypeError, ValueError) as exc:
        raise AnnotationError(f"invalid annotation header: {exc}") from exc

    problems = result.errors()
    if problems:
        raise AnnotationError("invalid annotations:\n" + "\n".join(problems))
    return result


def load_annotations(path: str | Path) -> AnnotationFile:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as exc:
        raise AnnotationError(f"{path}: invalid JSON: {exc}") from exc
    return _annotation_file_from_dict(data)


def save_annotations(annotations: AnnotationFile, path: str | Path) -> Path:
    return annotations.save(path)
