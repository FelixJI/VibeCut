from dataclasses import replace
from fractions import Fraction

import pytest

from vibecut.analysis.cast import FaceSighting, rank_cast


def sight(time, window, vector, *, source="source", view="front", face=0, yaw=179, background=False):
    return FaceSighting(source, window, Fraction(time), view, face, yaw, 0, vector, background)


def test_multiple_candidates_and_overlap_views_use_one_vote_per_window():
    a, b, passer, background = (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)
    rows = (
        sight(0, "one", a),
        sight(0, "one", a, view="orbit", yaw=-179),
        sight(0, "one", b, face=1, yaw=150),
        sight(1, "one", passer),
        sight(2, "one", passer),
        sight(3, "one", background, background=True),
        sight(4, "one", a, source="another-source"),
        sight(4, "two", b),
        sight(5, "two", background, background=True),
    )
    report = rank_cast(reversed(rows))
    assert not report.unresolved
    assert [group.window_count for group in report.candidates] == [2, 2]
    assert {tuple(item.embedding for item in group.sightings) for group in report.candidates} == {
        (a, a, a), (b, b),
    }


@pytest.mark.parametrize("second", (
    sight(0, "one", (1, 0), face=1),
    sight(0, "one", (1, 0), view="orbit", yaw=-170),
))
def test_distinct_coobserved_people_make_a_later_lookalike_unresolved(second):
    first = sight(0, "one", (1, 0))
    later = sight(4, "two", (1, 0))
    report = rank_cast((first, second, later))
    assert report.candidates == ()
    assert report.unresolved == (later,)


def test_coobserved_lookalikes_do_not_compete_by_face_index():
    first = sight(0, "one", (1, 0))
    left = sight(4, "two", (1, 0))
    right = sight(4, "two", (1, 0), face=1)
    report = rank_cast((first, right, left))
    assert report.candidates == ()
    assert report.unresolved == (left, right)


def test_complete_link_does_not_bridge_two_different_endpoints():
    first = sight(0, "one", (1, 0))
    bridge = sight(1, "two", (0.8, 0.6))
    endpoint = sight(2, "three", (0.28, 0.96))
    report = rank_cast((first, bridge, endpoint), same_threshold=.7)
    assert report.candidates[0].sightings == (first, bridge)
    assert report.unresolved == (endpoint,)


def test_explicit_background_windows_do_not_create_a_candidate():
    rows = (
        sight(0, "one", (1, 0)),
        sight(3, "two", (1, 0), background=True),
        sight(5, "three", (1, 0), background=True),
    )
    assert rank_cast(rows).candidates == ()


def test_empty_and_invalid_evidence():
    assert rank_cast([]).candidates == ()
    example = sight(0, "one", (1, 0))
    for invalid in (
        (example, example),
        (example, sight(1, "two", (1,))),
        (replace(example, time=0.1),),
        (replace(example, embedding=(0, 0)),),
        (replace(example, embedding=(1, float("nan"))),),
    ):
        with pytest.raises(ValueError):
            rank_cast(invalid)
