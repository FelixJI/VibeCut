"""Which displayed frames are sent when the user remembers a brief event?"""

from fractions import Fraction as F

import pytest

from vibecut.analysis.sampling import (
    FEATURE_BINNING_NEAREST, experiment_baseline, include_marked_times, observation_slots, parse_sample_time, plan_sampling,
)


def test_timecodes_use_the_source_clock_without_float_rounding():
    assert [parse_sample_time(text) for text in ("49.4", "0:49.40", "00:00:49.400", "247/5")] == [F(247, 5)] * 4
    assert parse_sample_time("1:02:03.0001") == F(37230001, 10000)
    assert parse_sample_time("65:01") == 3901
    assert parse_sample_time("1001/30000") == F(1001, 30000)


@pytest.mark.parametrize("text", [
    "", "   ", "2:3", "0:60", "01:60:00", "1:02:60", "00:00:01:05", "-1", "-0.3", "1/0",
    "nan", "1e9", "1:02/3", "00:03:04.", "1.2.3", "49秒", "9" * 5000,
])
def test_bad_mark_has_an_actionable_message(text):
    with pytest.raises(ValueError, match="--at"):
        parse_sample_time(text)


def test_recover_a_short_event_while_keeping_the_other_eleven_sample_slots():
    base = plan_sampling(F(312), samples=12, verified_fps=F(5))
    assert all(not 48 <= t < 51 for t in base.times)
    marked, actual = include_marked_times(base, (F("49.4"),), verified_fps=F(5))
    assert actual == (F("49.4"),)
    assert marked.times == base.times[:1] + actual + base.times[2:]
    assert marked.views == base.views and marked.duration_s == base.duration_s
    assert marked.feature_binning == FEATURE_BINNING_NEAREST and marked.identity() != base.identity()
    assert include_marked_times(base, (), verified_fps=F(5)) == (base, ())
    assert include_marked_times(base, (F("39.1"),), verified_fps=F(5)) == (base, (F(39),))


def test_source_boundaries_and_repeated_times_land_on_the_displayed_frame():
    fps = F(30000, 1001)
    duration = 300 / fps
    base = plan_sampling(duration, samples=4, verified_fps=fps)
    marks = (duration - F(1, 10000), F(0), 1 / fps, F("0.03336"), F("0.03337"))
    result, actual = include_marked_times(base, marks, verified_fps=fps)
    assert actual == (F(0), 1 / fps, 299 / fps)
    assert len(result.times) == 4 and set(actual) <= set(result.times)
    assert result.frame_indices(fps)[:2] == (0, 1)
    assert include_marked_times(base, tuple(reversed(marks)), verified_fps=fps) == (result, actual)
    for outside in (-1 / fps, duration, duration + 1 / fps):
        with pytest.raises(ValueError, match="--at"):
            include_marked_times(base, (outside,), verified_fps=fps)


def test_burst_does_not_consume_all_the_nearby_uniform_slots():
    base = plan_sampling(F(312), samples=12, verified_fps=F(5))
    requested = (F("49.4"), F("49.6"), F("49.8"))
    result, actual = include_marked_times(base, requested, verified_fps=F(5))
    assert actual == requested and set(requested) <= set(result.times)
    assert len(result.times) == 12 and len(set(result.times) & set(base.times)) == 9
    # Replacing the three closest original points misses the whole first 49 seconds.
    assert result.times[0] == 13 and result.times[-1] == 299
    assert max(b - a for a, b in zip(result.times, result.times[1:])) <= 52


def test_deduplicate_before_enforcing_the_available_slot_count():
    base = plan_sampling(F(8), samples=2, verified_fps=F(2))
    marked, actual = include_marked_times(base, (F("0.1"), F(0), F("7.98")), verified_fps=F(2))
    assert actual == marked.times == (0, F("7.5"))
    with pytest.raises(ValueError, match=r"--at.*--samples.*--max-requests"):
        include_marked_times(base, (F(0), F("0.5"), F(1)), verified_fps=F(2))
    single = plan_sampling(F(2), samples=12, verified_fps=F(1, 2))
    assert include_marked_times(single, (F("1.9"), F("0.3")), verified_fps=F(1, 2)) == (single, (0,))


def test_explicit_experiment_and_inexact_source_clock_are_not_markable():
    exp = experiment_baseline(F(24), verified_fps=F(30))
    with pytest.raises(ValueError):
        include_marked_times(exp, (F(0),), verified_fps=F(30))
    base = plan_sampling(F(24), samples=2, verified_fps=F(30))
    with pytest.raises(ValueError):
        include_marked_times(base, (F(1),), verified_fps=F(30000, 1001))
    for invalid in (True, 0.7, "11"):
        with pytest.raises(ValueError, match="--at"):
            include_marked_times(base, (invalid,), verified_fps=F(30))


def test_scheduling_does_not_rename_unchanged_pictures_when_other_marks_move():
    base = plan_sampling(F(8), samples=4, verified_fps=F(1))
    original = dict(observation_slots(base, base, (), verified_fps=F(1)))
    assert original == {1: "s00", 3: "s01", 5: "s02", 7: "s03"}

    def slots(*requested):
        marked, actual = include_marked_times(base, requested, verified_fps=F(1))
        rows = observation_slots(marked, base, actual, verified_fps=F(1))
        assert len({name for _, name in rows}) == len(marked.times)
        assert [t for t, _ in rows[:len(actual)]] == list(actual)
        assert set(t for t, _ in rows) == set(marked.times)
        return dict(rows)

    first = slots(0, 1)
    second = slots(2, 1)
    assert first.items() & second.items() == {(1, original[1]), (5, original[5]), (7, original[7])}
    assert first[0] != second[2] and first[0] not in original.values()
    assert slots(1, 2) == second
    assert slots(1, 2, 6)[2] == second[2]


def test_marked_tail_gets_the_first_observation_batch_with_its_exact_frame_id():
    fps = F(30000, 1001)
    base = plan_sampling(300 / fps, samples=3, verified_fps=fps)
    marked, actual = include_marked_times(base, (F(10),), verified_fps=fps)
    order = observation_slots(marked, base, actual, verified_fps=fps)
    assert order == ((299 / fps, "f299"), (50 / fps, "s00"), (150 / fps, "s01"))
