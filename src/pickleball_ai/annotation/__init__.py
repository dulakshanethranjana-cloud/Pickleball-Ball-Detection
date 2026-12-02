"""Manual ball/phase annotations and the video annotation tooling."""

from .schema import (
    ANNOTATION_FORMAT,
    ANNOTATION_VERSION,
    PHASES,
    Annotation,
    AnnotationError,
    AnnotationFile,
    load_annotations,
    save_annotations,
)

__all__ = [
    "ANNOTATION_FORMAT",
    "ANNOTATION_VERSION",
    "PHASES",
    "Annotation",
    "AnnotationError",
    "AnnotationFile",
    "load_annotations",
    "save_annotations",
]
