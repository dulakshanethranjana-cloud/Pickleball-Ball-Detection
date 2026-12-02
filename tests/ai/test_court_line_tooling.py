"""Tests for the court-line dataset tooling and assisted label proposals."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from court_line_dataset import (
    COURT_LINE_CLASSES,
    dhash64,
    near_duplicate_groups,
    parse_seg_line,
    split_dataset,
    validate_dataset,
)


@pytest.fixture()
def workspace(tmp_path):
    def make_image(name: str, seed: int) -> None:
        rng = np.random.default_rng(seed)
        image = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / "images" / name), image)

    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    return tmp_path


def test_parse_seg_line_accepts_valid_polygon():
    class_id, polygon, issues = parse_seg_line("0 0.1 0.1 0.9 0.1 0.9 0.2 0.1 0.2")
    assert class_id == 0
    assert polygon is not None and polygon.shape == (4, 2)
    assert not [issue for issue in issues if issue.severity == "error"]


@pytest.mark.parametrize(
    "line",
    [
        "9 0.1 0.1 0.9 0.1 0.9 0.9",
        "0 0.1 0.1 0.9 0.1",
        "0 0.1 0.1 0.9 0.1 0.9",
        "0 -0.2 0.1 0.9 0.1 0.9 0.9",
        "0 0.1 0.1 0.9 0.1 0.9 0.1",
    ],
)
def test_parse_seg_line_rejects_invalid(line):
    class_id, polygon, issues = parse_seg_line(line)
    assert class_id is None
    assert polygon is None
    assert any(issue.severity == "error" for issue in issues)


def test_validate_dataset_reports_missing_label_and_counts(workspace):
    cv2.imwrite(
        str(workspace / "images" / "a.jpg"),
        np.zeros((32, 32, 3), dtype=np.uint8),
    )
    (workspace / "labels" / "a.txt").write_text(
        "0 0.1 0.1 0.9 0.1 0.9 0.2 0.1 0.2\n"
        "2 0.1 0.5 0.9 0.5 0.9 0.6 0.1 0.6\n",
        encoding="utf-8",
    )
    cv2.imwrite(
        str(workspace / "images" / "b.jpg"),
        np.ones((32, 32, 3), dtype=np.uint8),
    )
    report = validate_dataset(workspace)
    assert report["ok"] is False
    assert report["images"] == 2
    assert report["instances_per_class"]["baseline"] == 1
    assert report["instances_per_class"]["kitchen_line"] == 1
    assert report["missing_classes"] == ["sideline", "centerline", "other_court_line"]
    assert any("missing label" in issue["message"] for issue in report["issues"])


def test_validate_dataset_clean_split_is_ok(tmp_path):
    for split in ("train", "val"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        cv2.imwrite(
            str(tmp_path / "images" / split / f"{split}.jpg"),
            np.zeros((16, 16, 3), dtype=np.uint8),
        )
        (tmp_path / "labels" / split / f"{split}.txt").write_text(
            "0 0.0 0.0 1.0 0.0 1.0 0.1 0.0 0.1\n", encoding="utf-8"
        )
    report = validate_dataset(tmp_path)
    assert report["ok"] is True
    assert report["errors"] == 0


def test_dhash_groups_identical_images(workspace):
    rng = np.random.default_rng(7)
    image = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
    for name in ("one.jpg", "two.jpg", "three.jpg"):
        cv2.imwrite(str(workspace / "images" / name), image)
    other = np.full((96, 96, 3), 200, dtype=np.uint8)
    cv2.imwrite(str(workspace / "images" / "other.jpg"), other)
    images = sorted((workspace / "images").glob("*.jpg"))
    groups, hashes = near_duplicate_groups(images, max_distance=5)
    assert all(h is not None for h in hashes)
    assert len(groups) == 1
    assert {path.name for path in groups[0]} == {"one.jpg", "three.jpg", "two.jpg"}


def test_split_keeps_duplicates_together(workspace):
    rng = np.random.default_rng(11)
    for index in range(12):
        image = rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)
        name = f"img{index:02d}.jpg"
        cv2.imwrite(str(workspace / "images" / name), image)
        (workspace / "labels" / f"img{index:02d}.txt").write_text(
            "1 0.1 0.1 0.9 0.1 0.9 0.2 0.1 0.2\n", encoding="utf-8"
        )
    # Two extra copies of img00 are near-duplicates of it.
    for copy in ("copy_a.jpg", "copy_b.jpg"):
        cv2.imwrite(str(workspace / "images" / copy), cv2.imread(str(workspace / "images" / "img00.jpg")))
        (workspace / "labels" / f"{Path(copy).stem}.txt").write_text(
            "1 0.1 0.1 0.9 0.1 0.9 0.2 0.1 0.2\n", encoding="utf-8"
        )
    output = workspace / "split"
    result = split_dataset(workspace, output, seed=3)
    assert result.train + result.val + result.test == 14
    assert result.duplicates_merged == 2
    splits = {}
    for split in ("train", "val", "test"):
        names = {path.name for path in (output / "images" / split).iterdir()}
        for name in names:
            splits[name] = split
        assert len(list((output / "labels" / split).glob("*.txt"))) == len(names)
    assert splits["img00.jpg"] == splits["copy_a.jpg"] == splits["copy_b.jpg"]
    yaml_text = (output / "dataset.yaml").read_text(encoding="utf-8")
    assert "nc: 5" in yaml_text
    for name in COURT_LINE_CLASSES:
        assert name in yaml_text
    report = json.loads((output / "split_report.json").read_text(encoding="utf-8"))
    assert report["groups"] >= 3


def test_split_honours_two_camera_frame_groups(workspace):
    rng = np.random.default_rng(21)
    for index in range(10):
        image = rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)
        cv2.imwrite(str(workspace / "images" / f"img{index:02d}.jpg"), image)
        (workspace / "labels" / f"img{index:02d}.txt").write_text(
            "0 0.1 0.1 0.9 0.1 0.9 0.2 0.1 0.2\n", encoding="utf-8"
        )
    (workspace / "frame_groups.json").write_text(
        json.dumps({
            "img00.jpg": "s01_t000",
            "img01.jpg": "s01_t000",
            "img02.jpg": "s01_t001",
            "img03.jpg": "s01_t001",
        }),
        encoding="utf-8",
    )
    output = workspace / "split"
    result = split_dataset(workspace, output, seed=5)
    assert result.frame_groups_applied == 2
    assert result.group_manifest is not None
    splits = {}
    for split in ("train", "val", "test"):
        for path in (output / "images" / split).iterdir():
            splits[path.name] = split
    assert splits["img00.jpg"] == splits["img01.jpg"]
    assert splits["img02.jpg"] == splits["img03.jpg"]
    report = json.loads((output / "split_report.json").read_text(encoding="utf-8"))
    assert report["frame_groups_applied"] == 2


def test_propose_line_polygons_end_view():
    from assisted_court_line_labels import propose_line_polygons

    corners = np.array([[0, 0], [400, 0], [400, 1000], [0, 1000]], dtype=np.float64)
    polygons, orientation = propose_line_polygons(corners, (1000, 400), "auto")
    assert orientation == "end"
    assert set(polygons) == {0, 1, 2, 3}
    assert all(len(items) == 2 for items in polygons.values())
    for items in polygons.values():
        for polygon in items:
            assert polygon[:, 0].min() >= -1 and polygon[:, 0].max() <= 401
            assert polygon[:, 1].min() >= -1 and polygon[:, 1].max() <= 1001


def test_propose_line_polygons_side_view():
    from assisted_court_line_labels import propose_line_polygons

    corners = np.array([[0, 0], [1000, 0], [1000, 400], [0, 400]], dtype=np.float64)
    polygons, orientation = propose_line_polygons(corners, (400, 1000), "auto")
    assert orientation == "side"
    kitchen = polygons[2]
    assert len(kitchen) == 2
    center = polygons[3]
    assert len(center) == 2


def test_validate_missing_dataset_root(tmp_path):
    report = validate_dataset(tmp_path / "missing")
    assert report["ok"] is False
    assert "does not exist" in report["error"]


def test_frame_names_include_camera_and_session():
    from extract_camera_pair import pair_image_name
    from extract_frames import frame_name

    assert frame_name("s01", "1", "clip", 42) == "s01_cam1_clip_000042.jpg"
    assert frame_name("", "2", "clip", 0) == "cam2_clip_000000.jpg"
    assert frame_name("s01", None, "clip", 7) == "s01_clip_000007.jpg"
    assert pair_image_name("s01", "2", 1500) == "s01_t000001500_cam2.jpg"
