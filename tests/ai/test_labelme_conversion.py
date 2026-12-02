"""Tests for Labelme polygon JSON conversion."""

from __future__ import annotations

import json

import cv2
import numpy as np

from labelme_to_yolo_seg import class_id_for, convert_file, main


def test_class_aliases_map_to_five_classes():
    assert class_id_for("baseline") == 0
    assert class_id_for("kitchen") == 2
    assert class_id_for("center_line") == 3
    assert class_id_for("other court line") == 4
    assert class_id_for("net") is None


def test_convert_polygon_and_rectangle(tmp_path):
    json_path = tmp_path / "image.json"
    json_path.write_text(
        json.dumps({
            "imageWidth": 100,
            "imageHeight": 80,
            "shapes": [
                {
                    "label": "baseline",
                    "shape_type": "polygon",
                    "points": [[10, 10], [90, 10], [90, 20], [10, 20]],
                },
                {
                    "label": "other_court_line",
                    "shape_type": "rectangle",
                    "points": [[20, 50], [40, 60]],
                },
            ],
        }),
        encoding="utf-8",
    )
    lines, errors = convert_file(json_path, 100, 80)
    assert not errors
    assert len(lines) == 2
    assert lines[0].startswith("0 ")
    assert lines[1].startswith("4 ")


def test_converter_writes_empty_label_for_no_shapes(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(images / "empty.jpg"), image)
    (images / "empty.json").write_text(
        json.dumps({"imageWidth": 100, "imageHeight": 80, "shapes": []}),
        encoding="utf-8",
    )
    out = tmp_path / "labels"
    assert main(["--images", str(images), "--out", str(out)]) == 0
    assert (out / "empty.txt").read_text(encoding="utf-8") == ""


def test_converter_rejects_unknown_label(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    cv2.imwrite(str(images / "bad.jpg"), np.zeros((80, 100, 3), dtype=np.uint8))
    (images / "bad.json").write_text(
        json.dumps({
            "imageWidth": 100,
            "imageHeight": 80,
            "shapes": [
                {"label": "net", "shape_type": "polygon",
                 "points": [[10, 10], [90, 10], [90, 20]]}
            ],
        }),
        encoding="utf-8",
    )
    out = tmp_path / "labels"
    assert main(["--images", str(images), "--out", str(out)]) == 1
    assert not (out / "bad.txt").exists()


def test_converter_append_adds_class_four_only(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    cv2.imwrite(str(images / "court.jpg"), np.zeros((80, 100, 3), dtype=np.uint8))
    (images / "court.json").write_text(
        json.dumps({
            "imageWidth": 100,
            "imageHeight": 80,
            "shapes": [
                {"label": "other_court_line", "shape_type": "polygon",
                 "points": [[5, 60], [20, 60], [20, 65], [5, 65]]}
            ],
        }),
        encoding="utf-8",
    )
    out = tmp_path / "labels"
    out.mkdir()
    (out / "court.txt").write_text(
        "0 0.1 0.1 0.9 0.1 0.9 0.2 0.1 0.2\n", encoding="utf-8"
    )
    assert main(["--images", str(images), "--out", str(out), "--append"]) == 0
    text = (out / "court.txt").read_text(encoding="utf-8")
    assert "0 0.1" in text and "4 0.05" in text
