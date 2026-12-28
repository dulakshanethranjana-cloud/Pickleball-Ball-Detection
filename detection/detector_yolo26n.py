"""Ball detection model: YOLO26n (Ultralytics).

Original weights, preserved byte-identical (never re-exported or converted):

  * `models/ball_detection/YOLO26n/checkpoints/best.pt`
    - fine-tuned on pickleball data (60 epochs requested, imgsz 640, lr0 0.01,
      batch 16, Tesla T4, best cloud checkpoint). Its detection head is a single
      class whose name in the checkpoint is `item` (verified: `names == {0: 'item'}`),
      so `detection.models.yolo26n.classes` must accept that name (an empty list
      `classes: []` accepts every class the checkpoint can output).
  * `models/ball_detection/YOLO26n/pretrained/yolo26n.pt`
    - official Ultralytics COCO release: 80 classes, 2,572,280 params, the ball
      hypothesis is COCO class 32 `sports ball` (generic, NOT pickleball-trained).
      Select it with `detection.models.yolo26n.checkpoint` and
      `classes: ["sports ball"]`.

YOLO26n is an Ultralytics DetectionModel, so it uses the same adapter code path
as the two baseline models (`DetectorBase`); only its identity differs.
Licence: Ultralytics code and YOLO26 weights are AGPL-3.0.
"""
from __future__ import annotations

from .base import DetectorBase

MODEL_ID = "yolo26n"
DISPLAY_NAME = "YOLO26n"
SHORT_NAME = "YOLO26n"
ORIGINAL_FILENAME = "best.pt"
CHECKPOINT_REL = "models/ball_detection/YOLO26n/checkpoints/best.pt"
ARCHITECTURE = ("Ultralytics YOLO26n DetectionModel (yolo26n.yaml), 640x640; "
                "fine-tuned checkpoint = 2,504,190 params, 1 class named 'item'; "
                "COCO pretrained = 2,572,280 params, 80 classes, 'sports ball' at index 32")
SHA256 = "b56ffb7f00ac8386ab04ba1e6c8910c4a3c9e21703383b11facf2feb60313012"
PRETRAINED_REL = "models/ball_detection/YOLO26n/pretrained/yolo26n.pt"
PRETRAINED_SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
LICENCE = "AGPL-3.0 (Ultralytics code and YOLO26 weights)"


class YOLO26nDetector(DetectorBase):
    model_id = MODEL_ID
    display_name = DISPLAY_NAME
    architecture = ARCHITECTURE

    def __init__(self, checkpoint, **kwargs):
        kwargs.setdefault("expected_sha256", SHA256)
        super().__init__(checkpoint, **kwargs)

    def info(self) -> dict:
        info = super().info()
        info["raw_class_names"] = self.names()
        info["licence"] = LICENCE
        info["checkpoint_kind"] = ("pickleball fine-tuned (single class 'item')"
                                   if len(self.names()) == 1 else "COCO 80-class pretrained")
        return info