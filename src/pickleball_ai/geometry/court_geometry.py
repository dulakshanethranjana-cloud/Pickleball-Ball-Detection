"""Official pickleball court geometry and line-call classification.

Court coordinates are expressed in feet with the origin at one outer corner:

    x in [0, width_ft]    across the court (sideline to sideline)
    y in [0, length_ft]   along the court (baseline to baseline)

The 20 x 44 ft rectangle is the *outside* edge of the painted lines, as
specified by USA Pickleball.  The lines are painted inside that rectangle and
are part of the playable surface.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..datatypes import CourtClassification
from .perspective_transform import point_to_segment_distance

PICKLEBALL_COURT_WIDTH_FT = 20.0
PICKLEBALL_COURT_LENGTH_FT = 44.0
PICKLEBALL_LINE_WIDTH_FT = 2.0 / 12.0  # 2 inches


@dataclass(frozen=True)
class CourtSpec:
    length_ft: float = PICKLEBALL_COURT_LENGTH_FT
    width_ft: float = PICKLEBALL_COURT_WIDTH_FT
    line_width_ft: float = PICKLEBALL_LINE_WIDTH_FT

    def __post_init__(self) -> None:
        if self.length_ft <= 0 or self.width_ft <= 0:
            raise ValueError("court dimensions must be positive")
        if not 0.0 <= self.line_width_ft < min(self.width_ft, self.length_ft) * 0.25:
            raise ValueError("line width is not plausible for the court size")

    @property
    def corners(self) -> tuple[tuple[float, float], ...]:
        w, length = self.width_ft, self.length_ft
        return ((0.0, 0.0), (w, 0.0), (w, length), (0.0, length))

    def boundary_segments(self) -> tuple[tuple[str, tuple[float, float], tuple[float, float]], ...]:
        w, length = self.width_ft, self.length_ft
        return (
            ("sideline x=0", (0.0, 0.0), (0.0, length)),
            ("baseline y=0", (0.0, 0.0), (w, 0.0)),
            ("sideline x=max", (w, 0.0), (w, length)),
            ("baseline y=max", (0.0, length), (w, length)),
        )

    def is_inside(self, point: tuple[float, float]) -> bool:
        x, y = point
        return 0.0 <= x <= self.width_ft and 0.0 <= y <= self.length_ft

    def signed_distance_to_boundary(self, point: tuple[float, float]) -> float:
        """Distance to the outer boundary in feet.

        Positive inside, zero on the outer edge, negative outside.
        """
        x, y = float(point[0]), float(point[1])
        if self.is_inside(point):
            return float(min(x, self.width_ft - x, y, self.length_ft - y))
        best = float("inf")
        for _, a, b in self.boundary_segments():
            best = min(best, point_to_segment_distance(x, y, a[0], a[1], b[0], b[1]))
        return -float(best)

    def nearest_boundary_line(self, point: tuple[float, float]) -> str:
        x, y = float(point[0]), float(point[1])
        best_name = "sideline x=0"
        best = float("inf")
        for name, a, b in self.boundary_segments():
            d = point_to_segment_distance(x, y, a[0], a[1], b[0], b[1])
            if d < best:
                best = d
                best_name = name
        return best_name

    def classify(self, point: tuple[float, float], uncertainty_ft: float = 0.0) -> CourtClassification:
        uncertainty_ft = max(0.0, float(uncertainty_ft))
        signed = self.signed_distance_to_boundary(point)
        # signed > line_width -> strictly inside past the painted line
        # -unc <= signed <= line_width + unc -> touching line (ON LINE)
        # signed < -unc -> outside
        in_threshold = self.line_width_ft + uncertainty_ft
        out_threshold = -uncertainty_ft
        if signed > in_threshold:
            technical = "IN"
            margin = signed - in_threshold
        elif signed >= out_threshold:
            technical = "ON LINE"
            margin = min(signed - out_threshold, in_threshold - signed)
        else:
            technical = "OUT"
            margin = out_threshold - signed

        # Official ruling: ON LINE counts as IN.  It is only uncertain when the
        # uncertainty interval straddles the outer edge, i.e. the ball could be
        # both outside and touching/in.
        official = "OUT" if technical == "OUT" else "IN"
        official_uncertain = (signed - uncertainty_ft < 0.0) and (
            signed + uncertainty_ft >= 0.0
        )
        near_inner_edge = abs(signed - self.line_width_ft) <= uncertainty_ft
        borderline = official_uncertain or near_inner_edge

        return CourtClassification(
            technical=technical,
            official=official,
            signed_distance_ft=signed,
            nearest_line=self.nearest_boundary_line(point),
            borderline=borderline,
            official_uncertain=official_uncertain,
            margin_ft=margin,
        )


@dataclass(frozen=True)
class CourtPlot:
    """Mapping between court feet and a camera image."""

    homography_img_to_court: object  # numpy 3x3
    homography_court_to_img: object

    def image_to_court(self, u: float, v: float) -> tuple[float, float]:
        from .perspective_transform import apply_homography

        pt = apply_homography(self.homography_img_to_court, [(u, v)])[0]
        return float(pt[0]), float(pt[1])
