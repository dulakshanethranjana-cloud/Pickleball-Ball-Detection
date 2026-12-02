"""Frame-accurate video stepping and annotation state, independent of the GUI.

The GUI in ``tools/annotate_video.py`` is a thin layer over this controller:
all seek/mark/save behaviour is testable headlessly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2

from .schema import PHASES, Annotation, AnnotationFile, load_annotations

SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)


class VideoAnnotation:
    """Open a video, keep the annotation file in sync, and expose frame edits."""

    def __init__(
        self,
        video_path: str | Path,
        annotations_path: str | Path,
        video_id: Optional[str] = None,
        start_frame: int = 0,
        autosave: bool = True,
    ) -> None:
        self.video_path = Path(video_path)
        self.annotations_path = Path(annotations_path)
        self.autosave = autosave
        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            raise OSError(f"could not open video: {self.video_path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if self.frame_count <= 0 or self.width <= 0 or self.height <= 0:
            self.cap.release()
            raise OSError(f"video metadata is incomplete: {self.video_path}")

        if self.annotations_path.exists():
            self.annotations = load_annotations(self.annotations_path)
            if self.annotations.frame_count != self.frame_count:
                raise ValueError(
                    f"{self.annotations_path} has frame_count={self.annotations.frame_count}, "
                    f"video has {self.frame_count}"
                )
            if abs(self.annotations.fps - self.fps) > 0.01:
                raise ValueError(
                    f"{self.annotations_path} has fps={self.annotations.fps}, video has {self.fps}"
                )
        else:
            self.annotations = AnnotationFile(
                video_id=video_id or self.video_path.stem,
                source=str(self.video_path),
                fps=self.fps,
                frame_count=self.frame_count,
                width=self.width,
                height=self.height,
            )

        self.playing = False
        self.speed = 1.0
        self._next_index = 0
        self.frame: Optional[object] = None
        self.frame_number = -1
        if not self.seek(start_frame):
            self.cap.release()
            raise OSError(f"could not read the first frame of {self.video_path}")

    # -- playback ----------------------------------------------------------
    def read_frame(self, index: int) -> Optional[object]:
        index = max(0, min(int(index), self.frame_count - 1))
        if index != self._next_index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self._next_index = index
        ok, frame = self.cap.read()
        self._next_index = index + 1
        return frame if ok and frame is not None else None

    def seek(self, index: int) -> bool:
        target = max(0, min(int(index), self.frame_count - 1))
        frame = self.read_frame(target)
        if frame is None:
            return False
        self.frame = frame
        self.frame_number = target
        return True

    def step(self, delta: int) -> bool:
        self.playing = False
        target = self.frame_number + int(delta)
        if target < 0 or target >= self.frame_count:
            return False
        return self.seek(target)

    def advance(self) -> bool:
        """Move to the next frame while playing; pause at the last frame."""
        if self.frame_number + 1 >= self.frame_count:
            self.playing = False
            return False
        return self.seek(self.frame_number + 1)

    def toggle_play(self) -> bool:
        if self.frame_number + 1 >= self.frame_count:
            self.playing = False
        else:
            self.playing = not self.playing
        return self.playing

    def set_speed(self, direction: int) -> float:
        index = SPEEDS.index(self.speed) if self.speed in SPEEDS else SPEEDS.index(1.0)
        index = max(0, min(len(SPEEDS) - 1, index + int(direction)))
        self.speed = SPEEDS[index]
        return self.speed

    @property
    def timestamp(self) -> float:
        return self.frame_number / self.fps

    # -- annotations -------------------------------------------------------
    def current(self) -> Optional[Annotation]:
        return self.annotations.get(self.frame_number)

    def _editable(self) -> Annotation:
        existing = self.current()
        if existing is not None:
            return existing
        return Annotation(
            frame_number=self.frame_number,
            timestamp=self.timestamp,
            ball_visible=False,
        )

    def _store(self, annotation: Annotation) -> None:
        annotation.timestamp = self.timestamp
        errors = annotation.errors(self.fps, self.frame_count)
        if errors:
            raise ValueError("; ".join(errors))
        self.annotations.upsert(annotation)
        if self.autosave:
            self.save()

    def mark_ball(self, x: float, y: float) -> Annotation:
        self.playing = False
        annotation = self._editable()
        annotation.ball_visible = True
        annotation.ball_center_x = max(0.0, min(float(x), float(self.width - 1)))
        annotation.ball_center_y = max(0.0, min(float(y), float(self.height - 1)))
        self._store(annotation)
        return annotation

    def toggle_ball_visible(self) -> Annotation:
        self.playing = False
        annotation = self._editable()
        annotation.ball_visible = not annotation.ball_visible
        if not annotation.ball_visible:
            annotation.ball_center_x = None
            annotation.ball_center_y = None
        self._store(annotation)
        return annotation

    def set_phase(self, phase: str) -> Annotation:
        if phase not in PHASES:
            raise ValueError(f"unknown phase {phase!r}")
        self.playing = False
        annotation = self._editable()
        annotation.phase = phase
        annotation.is_first_ground_contact = phase == "first_contact"
        self._store(annotation)
        return annotation

    def set_note(self, text: str) -> Annotation:
        self.playing = False
        annotation = self._editable()
        annotation.notes = str(text)
        self._store(annotation)
        return annotation

    def delete_current(self) -> bool:
        removed = self.annotations.remove(self.frame_number)
        if removed and self.autosave:
            self.save()
        return removed

    def mark_reviewed(self) -> None:
        self.annotations.mark_reviewed()
        if self.autosave:
            self.save()

    def save(self) -> Path:
        return self.annotations.save(self.annotations_path)

    def close(self) -> None:
        self.playing = False
        self.cap.release()

    # -- navigation helpers ------------------------------------------------
    def annotated_frames(self) -> list[int]:
        return sorted(self.annotations.annotations)

    def next_annotated(self) -> Optional[int]:
        for frame in self.annotated_frames():
            if frame > self.frame_number:
                return frame
        return None

    def previous_annotated(self) -> Optional[int]:
        for frame in reversed(self.annotated_frames()):
            if frame < self.frame_number:
                return frame
        return None
