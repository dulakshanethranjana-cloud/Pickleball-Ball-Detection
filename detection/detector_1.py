"""Optional baseline detector: YOLOv8n-ball — the checkpoint supplied as `best.zip`.

This is one of the two ORIGINAL user-trained checkpoints, kept as a comparison
baseline. The project's five required ball-detection models are TrackNetV3,
TrackNetV4, YOLO26n, WASB-SBDT and DEIMv2 (see RESOURCE_INVENTORY.md section 2A);
this model is not one of them and was not replaced by any of them.

`best.zip` is a PyTorch zip-serialised checkpoint (not a multi-file archive)
holding one Ultralytics YOLOv8n DetectionModel trained on pickleball data with a
single class `ball`. This adapter loads that original file unchanged.
"""
from __future__ import annotations

from .base import DetectorBase

MODEL_ID = "yolov8n_ball"
DISPLAY_NAME = "YOLOv8n-ball"
CHECKPOINT_REL = "models/ball_detection/best.zip"
SHORT_NAME = "YOLOv8n_ball"
ORIGINAL_FILENAME = "best.zip"
ARCHITECTURE = "Ultralytics YOLOv8n DetectionModel (nc=1, class 'ball'), 3,138,003 params"
SHA256 = "95aa463c4160264183a4b2ddbc0c8b2a46d3bca749558ef0e2c6b528b9b45c0d"
LICENCE = "AGPL-3.0 (Ultralytics code and YOLOv8n weights)"


class YOLOv8nBallDetector(DetectorBase):
    model_id = MODEL_ID
    display_name = DISPLAY_NAME
    architecture = ARCHITECTURE
    licence = LICENCE

    def __init__(self, checkpoint, **kwargs):
        kwargs.setdefault("expected_sha256", SHA256)
        super().__init__(checkpoint, **kwargs)
