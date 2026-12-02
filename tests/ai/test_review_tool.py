"""Tests for the assisted-label review helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from review_court_line_labels import (
    load_status,
    promote_label,
    read_label,
    render_review,
    save_status,
)


def test_render_review_draws_all_classes():
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    polygons = {
        0: [np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.2], [0.1, 0.2]])],
        4: [np.array([[0.1, 0.7], [0.4, 0.7], [0.4, 0.75], [0.1, 0.75]])],
    }
    canvas, counts = render_review(image, polygons, [], "test.jpg")
    assert canvas.shape == image.shape
    assert counts["baseline"] == 1
    assert counts["other_court_line"] == 1
    assert not np.array_equal(canvas, image)


def test_read_label_reports_invalid_lines(tmp_path):
    label = tmp_path / "bad.txt"
    label.write_text("0 0.1 0.1 0.9 0.1\n4 0.1 0.1 0.9 0.1 0.9 0.2 0.1 0.2\n", encoding="utf-8")
    polygons, errors = read_label(label)
    assert errors
    assert 4 in polygons


def test_promote_label_never_clobbers_without_overwrite(tmp_path):
    source = tmp_path / "labels_assisted" / "a.txt"
    target = tmp_path / "labels" / "a.txt"
    source.parent.mkdir()
    target.parent.mkdir()
    source.write_text("0 0.1 0.1 0.9 0.1 0.9 0.2 0.1 0.2\n", encoding="utf-8")
    target.write_text("0 0.2 0.2 0.8 0.2 0.8 0.3 0.2 0.3\n", encoding="utf-8")
    assert promote_label(source, target) == "exists-different"
    assert "0.2 0.2" in target.read_text(encoding="utf-8")
    assert promote_label(source, target, overwrite=True) == "copied"
    assert "0.1 0.1" in target.read_text(encoding="utf-8")


def test_review_status_roundtrip(tmp_path):
    path = tmp_path / "review_status.json"
    data = {"a.jpg": {"status": "accepted"}}
    save_status(path, data)
    assert load_status(path) == data
    assert json.loads(path.read_text(encoding="utf-8")) == data
