"""Tests for the court-line dataset automation, review UI and promotion gates."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from benchmark_court_geometry_pipeline import KITCHEN_FROM_NET_FT, ideal_segments
from court_line_dataset import COURT_LINE_CLASSES
from court_line_review_web import apply_action, build_queue, write_report
from court_line_sources import classify_license, inspect_image, near_duplicate_groups
from download_court_line_sources import _licence_allows_download
from ingest_court_line_images import ingest
from promote_court_line_model import gate_results, metrics_from_eval
from validate_court_line_dataset import evaluate_gates


def _court_like_image(seed: int, size: int = 480) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.full((size, size, 3), 80, dtype=np.uint8)
    image[:] = rng.integers(60, 110, (size, size, 3), dtype=np.uint8)
    offset = (seed * 17) % 120
    top, left = 40 + offset, 30 + offset
    bottom, right = min(size - 20, top + 320), min(size - 20, left + 340)
    cv2.rectangle(image, (left, top), (right, bottom), (240, 240, 240), 4)
    cv2.line(image, (left, (top + bottom) // 2), (right, (top + bottom) // 2), (245, 245, 245), 3)
    cv2.line(image, ((left + right) // 2, top), ((left + right) // 2, (top + bottom) // 2), (245, 245, 245), 3)
    cv2.line(image, ((left + right) // 2, (top + bottom) // 2), ((left + right) // 2, bottom), (245, 245, 245), 3)
    cv2.putText(
        image,
        f"court-{seed}",
        (20, size - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return image


def _write_polygon_label(path: Path, class_ids: list[int], shape=(480, 480)) -> None:
    height, width = shape
    lines = []
    for index, class_id in enumerate(class_ids):
        x0 = 0.1 + 0.01 * index
        y0 = 0.1
        polygon = [
            (x0, y0),
            (x0 + 0.5, y0),
            (x0 + 0.5, y0 + 0.04),
            (x0, y0 + 0.04),
        ]
        values = " ".join(f"{x:.6f} {y:.6f}" for x, y in polygon)
        lines.append(f"{class_id} {values}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    "value,status",
    [
        ("CC BY 4.0", "free"),
        ("cc0", "free"),
        ("MIT", "free"),
        ("CC BY-NC 4.0", "restricted"),
        ("All rights reserved", "restricted"),
        ("", "unknown"),
        ("proprietary", "unknown"),
    ],
)
def test_license_policy(value, status):
    assert classify_license(value)[0] == status


def test_ingest_quarantines_corrupt_and_deduplicates(tmp_path):
    source = tmp_path / "downloads" / "source_a"
    source.mkdir(parents=True)
    for seed in (1, 2, 3):
        image = _court_like_image(seed)
        path = source / f"court_{seed}.jpg"
        cv2.imwrite(str(path), image)
        path.with_suffix(".jpg.json").write_text(
            json.dumps(
                {
                    "source": "unit-test",
                    "license": "CC BY 4.0",
                    "author": "test",
                    "source_url": "https://example.invalid",
                    "court_id": f"court_{seed}",
                }
            ),
            encoding="utf-8",
        )
    shutil.copy2(source / "court_1.jpg", source / "court_exact.jpg")
    shutil.copy2(source / "court_1.jpg.json", source / "court_exact.jpg.json")
    near = cv2.resize(_court_like_image(1), (470, 470))
    cv2.imwrite(str(source / "court_near.jpg"), near)
    (source / "broken.jpg").write_bytes(b"not an image")

    report = ingest(
        source_specs=[
            {
                "name": "source_a",
                "id": "source_a",
                "url": "https://example.invalid",
                "root": str(source),
                "license": "CC BY 4.0",
            }
        ],
        raw_root=tmp_path / "raw",
        downloads_root=tmp_path / "downloads",
        quarantine_root=tmp_path / "quarantine",
        min_side=64,
        min_sharpness=0.0,
        max_hash_distance=8,
    )
    assert report["ingested"] >= 2
    assert report["exact_duplicates"] >= 1
    assert report["quarantined"] >= 1
    manifest = json.loads((tmp_path / "raw" / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert any(entry.get("license") == "CC BY 4.0" for entry in manifest["images"])
    # Duplicates must not be counted as usable dataset entries.
    assert len(manifest["images"]) == report["ingested"]
    assert all(entry.get("status") == "ingested" and entry.get("raw_path") for entry in manifest["images"])
    assert len(manifest.get("rejected", [])) == (
        report["exact_duplicates"] + report["near_duplicates"] + report["quarantined"]
    )
    assert (tmp_path / "raw" / "attribution.csv").exists()
    assert list((tmp_path / "quarantine").rglob("broken.jpg"))


def test_review_accept_reclassify_delete_and_negative(tmp_path):
    root = tmp_path / "raw"
    images = root / "images"
    images.mkdir(parents=True)
    cv2.imwrite(str(images / "img_a.jpg"), _court_like_image(10))
    cv2.imwrite(str(images / "img_b.jpg"), _court_like_image(11))
    cv2.imwrite(str(images / "img_c.jpg"), _court_like_image(12))
    _write_polygon_label(root / "labels_assisted" / "img_a.txt", [0, 1, 2])
    _write_polygon_label(root / "labels_assisted" / "img_b.txt", [0, 1])

    queue = build_queue(root)
    assert {item["image"] for item in queue} == {"img_a.jpg", "img_b.jpg", "img_c.jpg"}

    result = apply_action(
        root,
        "img_a.jpg",
        "accepted",
        classes={0: 1, 2: 3},
        deleted=[1],
    )
    assert result["state"]["status"] == "accepted"
    classes = [
        int(line.split()[0])
        for line in (root / "labels" / "img_a.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert classes == [1, 3]

    apply_action(root, "img_b.jpg", "negative")
    assert (root / "labels" / "img_b.txt").read_text(encoding="utf-8") == ""

    # Accepting an image with no candidate polygons must become a negative,
    # never a positive label with zero instances.
    empty = apply_action(root, "img_c.jpg", "accepted")
    assert empty["state"]["status"] == "negative"
    assert empty["warning"]
    assert (root / "labels" / "img_c.txt").read_text(encoding="utf-8") == ""

    report = write_report(root)
    assert report["accepted_images"] == 1
    assert report["negative_images"] == 2
    assert report["class_instances"].get("sideline") == 1
    assert report["class_instances"].get("centerline") == 1
    assert (root / "annotation_review_report.md").exists()


def test_wikimedia_per_file_license_is_downloadable():
    entry = {
        "provider": "wikimedia",
        "license_status": "unknown",
        "provenance": {"free_files": 40, "query": {"generator": "search"}},
    }
    assert _licence_allows_download(entry, False)
    assert not _licence_allows_download(
        {"provider": "roboflow", "license_status": "unknown"}, False
    )
    assert _licence_allows_download(
        {"provider": "roboflow", "license_status": "unknown"}, True
    )


def _make_labelled_root(tmp_path: Path, classes_per_image: list[int], courts: int) -> Path:
    root = tmp_path / "raw"
    images = root / "images"
    images.mkdir(parents=True)
    statuses = {}
    manifest = {"images": []}
    for index, class_id in enumerate(classes_per_image):
        name = f"img_{index:03d}.jpg"
        image = _court_like_image(index)
        cv2.imwrite(str(images / name), image)
        _write_polygon_label(root / "labels" / f"img_{index:03d}.txt", [class_id])
        statuses[name] = {"status": "accepted", "class_counts": {COURT_LINE_CLASSES[class_id]: 1}}
        manifest["images"].append(
            {
                "raw_path": str(images / name),
                "court_id": f"court_{index % courts}",
                "court_id_known": True,
                "license": "CC BY 4.0",
                "source_name": "unit-test",
                "brightness": 100 + index,
                "saturation_mean": 30 + index,
                "quality_bin": "normal" if index % 2 else "dark",
            }
        )
    (root / "review_status.json").write_text(json.dumps(statuses), encoding="utf-8")
    (root / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_split_root_assume_reviewed_counts_nested_images(tmp_path):
    split = tmp_path / "split"
    split_names = {"train": [0, 1, 2], "val": [3], "test": [4]}
    for split_name, class_ids in split_names.items():
        image_dir = split / "images" / split_name
        label_dir = split / "labels" / split_name
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for index, class_id in enumerate(class_ids):
            name = f"{split_name}_{index}"
            cv2.imwrite(str(image_dir / f"{name}.jpg"), _court_like_image(index + 40))
            _write_polygon_label(label_dir / f"{name}.txt", [class_id])
    report = evaluate_gates(
        root=split,
        split=None,
        manifest_path=None,
        min_images=5,
        min_reviewed=5,
        min_class_instances=1,
        min_courts=0,
        max_invalid=0,
        max_missing_labels=0,
        allow_unreviewed=False,
        assume_reviewed=True,
        strict_courts=False,
        min_test_images=1,
        max_hash_distance=5,
    )
    assert report["counts"]["reviewed"] == 5
    assert report["ok"], report["essential_failures"]


def test_validation_gates_pass_and_fail(tmp_path):
    # One image per class so the five-class head can learn every class.
    root = _make_labelled_root(tmp_path, list(range(5)), courts=3)
    report = evaluate_gates(
        root=root,
        split=None,
        manifest_path=None,
        min_images=5,
        min_reviewed=5,
        min_class_instances=1,
        min_courts=3,
        max_invalid=0,
        max_missing_labels=0,
        allow_unreviewed=False,
        assume_reviewed=False,
        strict_courts=True,
        min_test_images=1,
        max_hash_distance=5,
    )
    assert report["ok"], report["essential_failures"]
    assert report["manifest"]["court_ids_known"] == 3

    images = root / "images"
    for path in sorted(images.glob("*")):
        cv2.imwrite(str(path), _court_like_image(int(path.stem.split("_")[1]) + 50))
    for label in sorted((root / "labels").glob("*.txt")):
        _write_polygon_label(label, [0])
    failed = evaluate_gates(
        root=root,
        split=None,
        manifest_path=None,
        min_images=5,
        min_reviewed=5,
        min_class_instances=1,
        min_courts=3,
        max_invalid=0,
        max_missing_labels=0,
        allow_unreviewed=False,
        assume_reviewed=False,
        strict_courts=True,
        min_test_images=1,
        max_hash_distance=5,
    )
    assert not failed["ok"]
    assert any("zero instances" in item for item in failed["essential_failures"])


def test_ideal_segments_and_near_duplicate_helpers(tmp_path):
    segments = ideal_segments(__import__("pickleball_ai.geometry.court_geometry", fromlist=["CourtSpec"]).CourtSpec())
    assert len(segments[0]) == 2
    kitchen_ys = {round(point[1], 3) for segment in segments[2] for point in segment}
    assert kitchen_ys == {round(22 - KITCHEN_FROM_NET_FT, 3), round(22 + KITCHEN_FROM_NET_FT, 3)}

    image = _court_like_image(99)
    path = tmp_path / "court_sources_test.jpg"
    cv2.imwrite(str(path), image)
    info = inspect_image(path, min_side=32, min_sharpness=0.0)
    assert info["ok"] and info["dhash"]
    groups = near_duplicate_groups(
        [{"dhash": info["dhash"]}, {"dhash": info["dhash"]}], max_distance=0
    )
    assert len(groups) == 1
    path.unlink(missing_ok=True)


def test_promotion_gate_logic():
    eval_report = {
        "metrics": {
            "results_dict": {
                "metrics/precision(M)": 0.8,
                "metrics/recall(M)": 0.7,
                "metrics/mAP50(M)": 0.75,
                "metrics/mAP50-95(M)": 0.45,
            },
            "per_class": {
                "baseline": {"r": 0.8},
                "sideline": {"r": 0.75},
                "kitchen_line": {"r": 0.7},
                "centerline": {"r": 0.6},
                "other_court_line": {"r": 0.2},
            },
        }
    }
    metrics = metrics_from_eval(eval_report)
    assert metrics["mask_map50"] == 0.75
    assert metrics["mask_map50_95"] == 0.45
    gates, passed = gate_results(
        eval_metrics=metrics,
        geometry={
            "segmentation_reliability": 0.9,
            "corner_error_fraction_mean": 0.01,
            "kitchen_error_ft_median": 0.4,
            "segmentation_failure_rate": 0.05,
        },
        min_map50=0.6,
        min_map50_95=0.3,
        min_class_recall=0.4,
        min_reliability=0.8,
        max_corner_fraction=0.03,
        max_kitchen_error_ft=1.0,
        max_failure_rate=0.1,
    )
    assert passed
    assert any("advisory" in gate["gate"] for gate in gates)

    gates, passed = gate_results(
        eval_metrics=metrics,
        geometry={
            "segmentation_reliability": 0.2,
            "corner_error_fraction_mean": 0.2,
            "kitchen_error_ft_median": 3.0,
            "segmentation_failure_rate": 0.8,
        },
        min_map50=0.6,
        min_map50_95=0.3,
        min_class_recall=0.4,
        min_reliability=0.8,
        max_corner_fraction=0.03,
        max_kitchen_error_ft=1.0,
        max_failure_rate=0.1,
    )
    assert not passed
