"""Optional baseline detector: YOLO11n-ball — the checkpoint `pickleball_ball_best.pt`.

One of the two ORIGINAL user-trained checkpoints, kept as a comparison baseline.
The five required ball-detection models are TrackNetV3, TrackNetV4, YOLO26n,
WASB-SBDT and DEIMv2 (RESOURCE_INVENTORY.md section 2A).

Ultralytics YOLO11n DetectionModel trained on pickleball data with a single
class `ball`. Loaded from the original file unchanged.
"""
from __future__ import annotations

from .base import DetectorBase

MODEL_ID = "yolo11n_ball"
DISPLAY_NAME = "YOLO11n-ball"
CHECKPOINT_REL = "models/ball_detection/pickleball_ball_best.pt"
SHORT_NAME = "YOLO11n_ball"
ORIGINAL_FILENAME = "pickleball_ball_best.pt"
ARCHITECTURE = "Ultralytics YOLO11n DetectionModel (nc=1, class 'ball'), 2,604,883 params"
SHA256 = "b4c755620b78a91701c6b5d080ed19ebb6316f82ee43633e55da87e46b8c6326"
LICENCE = "AGPL-3.0 (Ultralytics code and YOLO11n weights)"


class YOLO11nBallDetector(DetectorBase):
    model_id = MODEL_ID
    display_name = DISPLAY_NAME
    architecture = ARCHITECTURE
    licence = LICENCE

    def __init__(self, checkpoint, **kwargs):
        kwargs.setdefault("expected_sha256", SHA256)
        super().__init__(checkpoint, **kwargs)
