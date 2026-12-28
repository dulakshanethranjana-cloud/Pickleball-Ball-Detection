"""Pickleball court model and world-frame convention.

World frame (metres, right-handed):
  * origin at the centre of the court on the ground plane (Z = 0 is the floor)
  * +X across the court width (from the left sideline to the right sideline
    when standing behind the near baseline looking down-court)
  * +Y along the court length toward the far baseline
  * +Z up

Court (USA Pickleball / IFP dimensions):
  20 ft x 44 ft playing surface = 6.096 m x 13.4112 m
  kitchen (non-volley zone) lines 7 ft = 2.1336 m from the net on each side
  net: 36 in (0.9144 m) at the posts, 34 in (0.8636 m) at the centre
  ball: ~74 mm diameter outdoor pickleball -> radius ~0.037 m
"""
from __future__ import annotations

from dataclasses import dataclass, field

FT = 0.3048  # metres per foot

COURT_LENGTH_FT = 44.0
COURT_WIDTH_FT = 20.0
KITCHEN_FT = 7.0
NET_HEIGHT_CENTRE_FT = 34.0 / 12.0
NET_HEIGHT_POST_FT = 3.0
BALL_RADIUS_FT = 0.074 / FT / 2.0  # 74 mm diameter

COURT_LENGTH_M = COURT_LENGTH_FT * FT   # 13.4112
COURT_WIDTH_M = COURT_WIDTH_FT * FT     # 6.096
KITCHEN_M = KITCHEN_FT * FT             # 2.1336
NET_HEIGHT_CENTRE_M = NET_HEIGHT_CENTRE_FT * FT
NET_HEIGHT_POST_M = NET_HEIGHT_POST_FT * FT
BALL_RADIUS_M = 0.037


@dataclass
class CourtModel:
    length_m: float = COURT_LENGTH_M
    width_m: float = COURT_WIDTH_M
    kitchen_half_length_m: float = KITCHEN_M
    net_height_centre_m: float = NET_HEIGHT_CENTRE_M
    net_height_post_m: float = NET_HEIGHT_POST_M
    line_width_m: float = 0.0508  # 2 in
    ball_radius_m: float = BALL_RADIUS_M
    _extra: dict = field(default_factory=dict)

    @property
    def half_length(self) -> float:
        return self.length_m / 2.0

    @property
    def half_width(self) -> float:
        return self.width_m / 2.0

    def corners(self) -> list[tuple[float, float, float]]:
        """Outer corners on the ground: near-left, near-right, far-right, far-left."""
        hw, hl = self.half_width, self.half_length
        return [(-hw, -hl, 0.0), (hw, -hl, 0.0), (hw, hl, 0.0), (-hw, hl, 0.0)]

    def corner_names(self) -> list[str]:
        return ["near_left", "near_right", "far_right", "far_left"]

    def line_segments(self) -> list[dict]:
        """All painted lines on the ground (z=0) plus the net top."""
        hw, hl, k = self.half_width, self.half_length, self.kitchen_half_length_m
        segs: list[dict] = []

        def add(name: str, p1, p2, kind: str = "line") -> None:
            segs.append({"name": name, "p1": tuple(p1), "p2": tuple(p2), "kind": kind})

        add("near_baseline", (-hw, -hl, 0.0), (hw, -hl, 0.0))
        add("far_baseline", (-hw, hl, 0.0), (hw, hl, 0.0))
        add("left_sideline", (-hw, -hl, 0.0), (-hw, hl, 0.0))
        add("right_sideline", (hw, -hl, 0.0), (hw, hl, 0.0))
        add("near_kitchen", (-hw, -k, 0.0), (hw, -k, 0.0))
        add("far_kitchen", (-hw, k, 0.0), (hw, k, 0.0))
        add("near_centre", (0.0, -hl, 0.0), (0.0, -k, 0.0))
        add("far_centre", (0.0, k, 0.0), (0.0, hl, 0.0))
        add("net_top", (-hw, 0.0, self.net_height_post_m), (hw, 0.0, self.net_height_post_m), kind="net")
        return segs

    def net_posts(self) -> list[tuple[float, float, float]]:
        hw = self.half_width
        return [(-hw, 0.0, 0.0), (hw, 0.0, 0.0)]

    def in_bounds(self, x: float, y: float, margin: float = 0.0) -> bool:
        return abs(x) <= self.half_width + margin and abs(y) <= self.half_length + margin

    def region(self, x: float, y: float, line_tol: float = 0.03) -> str:
        hw, hl, k = self.half_width, self.half_length, self.kitchen_half_length_m
        if abs(abs(x) - hw) <= line_tol or abs(abs(y) - hl) <= line_tol or abs(abs(y) - k) <= line_tol or abs(x) <= line_tol:
            inside = abs(x) <= hw + line_tol and abs(y) <= hl + line_tol
            if inside:
                return "on_line"
        if abs(x) > hw or abs(y) > hl:
            return "out"
        side = "near" if y < 0 else "far"
        if abs(y) < k:
            return f"{side}_kitchen"
        return f"{side}_service"

    def to_dict(self) -> dict:
        return {
            "length_m": self.length_m, "width_m": self.width_m,
            "kitchen_half_length_m": self.kitchen_half_length_m,
            "net_height_centre_m": self.net_height_centre_m,
            "net_height_post_m": self.net_height_post_m,
            "line_width_m": self.line_width_m, "ball_radius_m": self.ball_radius_m,
            "frame": "+X across court, +Y along court (far), +Z up, origin at court centre on floor",
        }

    @classmethod
    def from_dict(cls, d: dict | None) -> "CourtModel":
        d = d or {}
        return cls(
            length_m=float(d.get("length_m", COURT_LENGTH_M)),
            width_m=float(d.get("width_m", COURT_WIDTH_M)),
            kitchen_half_length_m=float(d.get("kitchen_half_length_m", KITCHEN_M)),
            net_height_centre_m=float(d.get("net_height_centre_m", NET_HEIGHT_CENTRE_M)),
            net_height_post_m=float(d.get("net_height_post_m", NET_HEIGHT_POST_M)),
            line_width_m=float(d.get("line_width_m", 0.0508)),
            ball_radius_m=float(d.get("ball_radius_m", BALL_RADIUS_M)),
        )
