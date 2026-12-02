"""Synthetic fixtures shared by the automated tests."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from pickleball_ai.datatypes import TrackSample
import synth_court_video

BALL_RADIUS_FT = 0.2
TRUTH = (
    (0.55, (10.0, 22.0), "IN", "IN"),
    (1.65, (19.92, 26.0), "ON LINE", "IN"),
    (2.75, (22.2, 34.0), "OUT", "OUT"),
)
FPS = 30.0
FRAMES = 111

CAMERAS = {
    "camera1": ((-16.0, -14.0, 17.0), (10.0, 21.0, 1.0)),
    "camera2": ((36.0, 58.0, 16.0), (10.0, 23.0, 1.0)),
}


def make_camera(camera_id: str, width: int = 960, height: int = 540):
    eye, target = CAMERAS[camera_id]
    return synth_court_video.make_camera(
        camera_id, eye, target, width, height, fov_deg=50.0
    )


def make_arcs():
    return synth_court_video.build_arcs(
        [item[0] for item in TRUTH],
        [item[1] for item in TRUTH],
        start_point=(8.0, 14.0),
        radius=BALL_RADIUS_FT,
    )


def synthetic_samples(
    camera_id: str,
    frames: int = FRAMES,
    fps: float = FPS,
    start: int = 0,
    stop: int | None = None,
) -> list[TrackSample]:
    camera = make_camera(camera_id)
    arcs = make_arcs()
    stop = frames if stop is None else stop
    samples: list[TrackSample] = []
    for frame in range(start, stop):
        timestamp = frame / fps
        position = synth_court_video.position_at(timestamp, arcs, (24.0, 41.0))
        uv, depth = camera.project([position])
        u = float(np.round(uv[0, 0]))
        v = float(np.round(uv[0, 1]))
        radius_px = float(
            round(camera.intrinsics.fx * BALL_RADIUS_FT / max(1e-6, depth[0]))
        )
        samples.append(
            TrackSample(
                track_id=1,
                frame_index=frame,
                timestamp=timestamp,
                cx=u,
                cy=v,
                radius_px=radius_px,
                conf=0.99,
                detected=True,
            )
        )
    return samples


def true_center_pixel(camera_id: str, point: Sequence[float]) -> tuple[float, float]:
    camera = make_camera(camera_id)
    uv, _ = camera.project([(point[0], point[1], BALL_RADIUS_FT)])
    return float(uv[0, 0]), float(uv[0, 1])
