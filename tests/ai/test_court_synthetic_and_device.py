"""Tests for device reporting and the synthetic court-line generator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import build_court_line_synthetic_dataset as synth
from pickleball_ai.detection.ball_detector import describe_device, resolve_device


def test_describe_device_reports_the_resolved_device():
    text = describe_device("auto")
    resolved = text.split("->")[1].split("[")[0].strip()
    assert resolved == resolve_device("auto")
    assert resolved in {"cpu", "cuda:0", "mps"}


def test_describe_device_honours_explicit_request():
    assert "-> cpu" in describe_device("cpu")


def test_synthetic_generator_writes_valid_seg_labels(tmp_path: Path):
    code = synth.main(["--out", str(tmp_path), "--count", "4", "--seed", "11", "--previews", "1"])
    assert code == 0
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["created"] == 4
    assert manifest["label_kind"].startswith("synthetic")
    assert set(manifest["class_counts"]) == set(manifest["classes"])
    assert manifest["classes"] == list(synth.CLASSES)

    labels = sorted((tmp_path / "labels").glob("*.txt"))
    assert len(labels) == 4
    for path in labels:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert lines
        for line in lines:
            parts = line.split()
            assert len(parts) >= 9 and len(parts) % 2 == 1
            assert 0 <= int(parts[0]) < len(synth.CLASSES)
            coords = [float(v) for v in parts[1:]]
            assert all(0.0 <= value <= 1.0 for value in coords)


def test_synthetic_generator_refuses_to_overwrite(tmp_path: Path):
    synth.main(["--out", str(tmp_path), "--count", "2", "--seed", "5", "--previews", "0"])
    with pytest.raises(SystemExit):
        synth.main(["--out", str(tmp_path), "--count", "2", "--seed", "5", "--previews", "0"])


def test_dual_cli_exposes_list_cameras():
    from pickleball_ai.live_dual_cli import _build_parser

    args = _build_parser(Path.cwd()).parse_args(["--list-cameras"])
    assert args.list_cameras is True
