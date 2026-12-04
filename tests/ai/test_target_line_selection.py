"""Automatic target-line selection on synthetic single-line scenes.

Ground truth (`Scene.expected`) is consumed only by the evaluation harness
(`tools/evaluate_target_line_selection.py`).  The selection API receives two
frames plus calibrations and never sees a scene label, target name or label
file, so these tests also guard against ground-truth leakage.
"""

from __future__ import annotations

import inspect

import pytest

from evaluate_target_line_selection import (
    UNCERTAIN,
    _calibration,
    _make_cameras,
    build_scenes,
)
from pickleball_ai.automation import line_detection
from pickleball_ai.automation.line_detection import select_joint_target_lines
from pickleball_ai.geometry.court_geometry import CourtSpec
from synth_court_video import render_scene

COURT = CourtSpec()
WIDTH, HEIGHT = 960, 540
SCENES = {scene.slug: scene for scene in build_scenes()}


def _select(scene):
    cameras = _make_cameras(scene)
    frames = [
        render_scene(camera, COURT, WIDTH, HEIGHT, scene.effects) for camera in cameras
    ]
    calibrations = [_calibration(camera) for camera in cameras]
    return select_joint_target_lines(
        calibrations[0], [frames[0]], calibrations[1], [frames[1]], COURT
    )


@pytest.mark.parametrize(
    "slug",
    [
        "baseline_y0__clean",
        "baseline_ymax__clean",
        "sideline_x0__clean",
        "sideline_xmax__clean",
    ],
)
def test_clean_scene_selects_the_aimed_line(slug):
    scene = SCENES[slug]
    result = _select(scene)
    assert result.ok and not result.ambiguous
    assert result.target_a.name == scene.target
    assert result.target_b.name == scene.target
    assert result.symmetry == "identity"
    assert abs(result.paint_offset_a_px) <= 3.0
    assert abs(result.paint_offset_b_px) <= 3.0


@pytest.mark.parametrize(
    "slug",
    [
        "baseline_y0__shadow",
        "baseline_y0__occluded",
        "baseline_y0__broken_paint",
        "baseline_y0__faded",
        "baseline_y0__low_light",
        "baseline_y0__distractors",
        "baseline_y0__perspective",
        "sideline_x0__broken_paint",
        "sideline_x0__low_light",
        "sideline_xmax__perspective",
    ],
)
def test_adverse_conditions_still_select_the_aimed_line(slug):
    scene = SCENES[slug]
    result = _select(scene)
    assert result.ok, result.reason
    assert result.target_a.name == scene.target
    assert result.target_b.name == scene.target


@pytest.mark.parametrize(
    "slug", ["baseline_y0__target_absent", "sideline_x0__target_absent"]
)
def test_erased_target_reports_uncertain_and_never_substitutes(slug):
    result = _select(SCENES[slug])
    assert result.status == UNCERTAIN
    assert not result.ok
    assert result.target_a is None and result.target_b is None
    assert "ambiguous" in result.reason.lower() or "below" in result.reason.lower()


def test_selection_api_accepts_no_ground_truth_input():
    parameters = set(inspect.signature(select_joint_target_lines).parameters)
    banned = {"target", "target_line", "expected", "truth", "ground_truth", "label"}
    assert not parameters & banned


def test_detection_module_does_not_import_the_evaluation_harness():
    source = inspect.getsource(line_detection)
    for needle in ("evaluate_target_line_selection", "build_scenes", "Scene("):
        assert needle not in source
