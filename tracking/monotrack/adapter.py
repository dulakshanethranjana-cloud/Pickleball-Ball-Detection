"""MonoTrack adapter (UNAVAILABLE - documented honestly, no fake weights).

Investigation summary (see docs/MONOTRACK_SYNTHNET_INVESTIGATION.md):
  * MonoTrack: "MonoTrack: Shuttle- Trajectory Recovery for Tracking Multiple
    Objects and Predicting Their Trajectories" (Liu et al., CVPRW 2022,
    https://github.com/jhwang7628/monotrack).
  * Domain: badminton, monocular broadcast video.
  * Original pipeline: court/line detection -> person detection + pose
    (MMDetection / MMPose) -> modified TrackNet ball detector -> HitNet
    (event/court-position classifier) -> trajectory recovery trained on the
    authors' own dataset.
  * Pretrained weights: NOT published in the repository. The README requires
    dataset preparation and training of the HitNet components.
  * Therefore it cannot be run here without training, which is out of scope.
    This adapter exposes the availability report so that the UI/app fails with
    a clear, truthful message instead of pretending the method works.
"""
from __future__ import annotations

import os
from pathlib import Path

from tracking.base import TrackerUnavailableError

REPO_URL = "https://github.com/jhwang7628/monotrack"
PAPER = "Liu et al., 'MonoTrack: Shuttle Trajectory Recovery ...', CVPRW 2022"

# Files the original pipeline needs before it could run. None of them ships with the repo.
EXPECTED_ASSETS = [
    {"name": "court_detection_checkpoint", "role": "court keypoint detection (MMDetection)"},
    {"name": "pose_checkpoint", "role": "player pose estimation (MMPose)"},
    {"name": "tracknet_checkpoint", "role": "modified TrackNet ball detector"},
    {"name": "hitnet_checkpoint", "role": "HitNet shot/court-position classifier (trained by the authors)"},
]


def availability(project_root: str | os.PathLike | None = None, config: dict | None = None) -> dict:
    asset_dir = None
    if project_root:
        asset_dir = Path(project_root) / "models" / "tracking" / "monotrack"
    present, missing = [], []
    for asset in EXPECTED_ASSETS:
        found = False
        if asset_dir and asset_dir.is_dir():
            found = any(asset_dir.glob(asset["name"] + "*"))
        (present if found else missing).append(asset["name"])
    return {
        "method": "monotrack",
        "kind": "trajectory_module",
        "available": False,
        "paper": PAPER,
        "repository": REPO_URL,
        "domain": "badminton, monocular broadcast video",
        "architecture": {
            "stages": ["court/line detection", "player detection (MMDetection)",
                       "pose estimation (MMPose)", "modified TrackNet ball tracker",
                       "HitNet event/court classifier", "trajectory recovery"],
            "input": "single camera video stream",
            "output": "2D/3D shuttle trajectory recovery (badminton-specific)",
        },
        "reason": ("No pretrained checkpoints are published for MonoTrack and the original "
                   "implementation code is not vendored in this project. The repository "
                   "requires dataset preparation and training of HitNet before any "
                   "trajectory recovery can run."),
        "missing_assets": missing,
        "present_assets": present,
        "license": "NOASSERTION / custom (see repository); research use - verify before redistribution",
        "to_enable": [
            "Vendor the original repository code (jhwang7628/monotrack) with its license",
            "Obtain or train the court, pose, TrackNet and HitNet checkpoints",
            "Place checkpoints under models/tracking/monotrack/ and re-run the combination",
        ],
    }


class MonoTrackAdapter:
    name = "monotrack"
    kind = "trajectory_module"

    def __init__(self, config: dict | None = None, project_root: str | os.PathLike | None = None) -> None:
        self.config = dict(config or {})
        self.project_root = project_root

    def availability(self) -> dict:
        return availability(self.project_root, self.config)

    def is_available(self) -> bool:
        return bool(self.availability()["available"])

    def initialize(self, *args, **kwargs):
        info = self.availability()
        raise TrackerUnavailableError(
            "MonoTrack is not available in this build: " + info["reason"] +
            " Missing assets: " + ", ".join(info["missing_assets"] or ["all"]))
