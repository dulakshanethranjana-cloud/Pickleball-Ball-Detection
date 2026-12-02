"""Tests for split leakage verification."""

from __future__ import annotations

import json

import cv2
import numpy as np

from check_split_leakage import main


def _write_split_image(root, split: str, name: str, seed: int):
    folder = root / "images" / split
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)
    cv2.imwrite(str(folder / name), image)
    return folder / name


def test_manifest_group_across_splits_is_reported(tmp_path):
    split = tmp_path / "split"
    _write_split_image(split, "train", "a.jpg", 1)
    _write_split_image(split, "val", "b.jpg", 2)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "frame_groups.json").write_text(
        json.dumps({"a.jpg": "s01_t000", "b.jpg": "s01_t000"}), encoding="utf-8"
    )
    assert main(["--raw", str(raw), "--split", str(split)]) == 1
    report = json.loads((split / "leakage_report.json").read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert report["frame_group_leaks"]


def test_identical_images_across_splits_are_reported(tmp_path):
    split = tmp_path / "split"
    image_path = _write_split_image(split, "train", "a.jpg", 1)
    val = split / "images" / "val"
    val.mkdir(parents=True)
    cv2.imwrite(str(val / "copy.jpg"), cv2.imread(str(image_path)))
    assert main(["--split", str(split)]) == 1
    report = json.loads((split / "leakage_report.json").read_text(encoding="utf-8"))
    assert report["hash_leaks"]


def test_clean_grouped_split_passes(tmp_path):
    split = tmp_path / "split"
    _write_split_image(split, "train", "a.jpg", 10)
    _write_split_image(split, "train", "b.jpg", 11)
    _write_split_image(split, "val", "c.jpg", 12)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "frame_groups.json").write_text(
        json.dumps({"a.jpg": "s01_t000", "b.jpg": "s01_t000", "c.jpg": "s01_t001"}),
        encoding="utf-8",
    )
    assert main(["--raw", str(raw), "--split", str(split)]) == 0
    report = json.loads((split / "leakage_report.json").read_text(encoding="utf-8"))
    assert report["ok"] is True
