"""Court geometry and line-call rules."""

from __future__ import annotations

import pytest

from pickleball_ai.geometry.court_geometry import CourtSpec


@pytest.fixture()
def court() -> CourtSpec:
    return CourtSpec()


def test_signed_distance(court: CourtSpec) -> None:
    assert court.signed_distance_to_boundary((10.0, 22.0)) == pytest.approx(10.0)
    assert court.signed_distance_to_boundary((0.0, 22.0)) == pytest.approx(0.0)
    assert court.signed_distance_to_boundary((-2.0, 22.0)) == pytest.approx(-2.0)
    assert court.signed_distance_to_boundary((22.0, 22.0)) == pytest.approx(-2.0)


def test_classify_inside(court: CourtSpec) -> None:
    result = court.classify((10.0, 22.0))
    assert result.technical == "IN"
    assert result.official == "IN"
    assert not result.borderline


def test_classify_on_line_is_officially_in(court: CourtSpec) -> None:
    result = court.classify((19.92, 26.0))
    assert result.technical == "ON LINE"
    assert result.official == "IN"
    assert not result.official_uncertain


def test_classify_outer_edge_uncertainty(court: CourtSpec) -> None:
    # 0.10 ft outside: within a +/-0.25 ft uncertainty the ruling is undecided.
    result = court.classify((20.10, 26.0), uncertainty_ft=0.25)
    assert result.technical == "ON LINE"
    assert result.official_uncertain
    assert result.official == "IN"


def test_classify_out(court: CourtSpec) -> None:
    result = court.classify((22.2, 34.0))
    assert result.technical == "OUT"
    assert result.official == "OUT"
    assert not result.official_uncertain


def test_official_uncertainty_does_not_flag_deep_inside(court: CourtSpec) -> None:
    result = court.classify((10.0, 22.0), uncertainty_ft=2.0)
    # Even a 2 ft uncertainty at 10 ft inside cannot produce an OUT ruling.
    assert not result.official_uncertain
    assert result.official == "IN"


def test_official_uncertainty_flags_far_outside_only_when_interval_reaches_line(
    court: CourtSpec,
) -> None:
    assert not court.classify((22.0, 22.0), uncertainty_ft=0.5).official_uncertain
    assert court.classify((20.3, 22.0), uncertainty_ft=0.5).official_uncertain


def test_invalid_court_rejected() -> None:
    with pytest.raises(ValueError):
        CourtSpec(length_ft=0.0)
    with pytest.raises(ValueError):
        CourtSpec(line_width_ft=10.0)
