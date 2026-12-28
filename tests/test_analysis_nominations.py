from fractions import Fraction
from math import inf, nan

import pytest

from vibecut.analysis.nominations import nominate_changes
from vibecut.analysis.sampling import experiment_baseline, plan_sampling_with_nominations


FPS = Fraction(24)
FRAME_TIMES = tuple(Fraction(frame) / FPS for frame in range(240))
DURATION = Fraction(10)


@pytest.mark.parametrize(
    ("changes", "audio", "expected"),
    [
        pytest.param({84: 7, 85: 5, 86: 6}, (), (("motion-peak", 84), ("motion-peak", 86)), id="short-appearance"),
        pytest.param({}, (), (), id="static-scenery"),
        pytest.param({84: 18, 85: 25, 86: 24, 87: 23}, (), (("motion-peak", 85),), id="rapid-turn"),
        pytest.param({}, ((80, -28), (84, -12), (88, -28), (92, -14)), (("loudness-peak", 84),), id="wind"),
        pytest.param({84: 7}, (), (("motion-peak", 84),), id="without-audio"),
    ],
)
def test_signals_and_fixed_budget_sampling(changes, audio, expected):
    luma = [changes.get(frame, 0) for frame in range(1, len(FRAME_TIMES))]
    levels = tuple((FRAME_TIMES[frame], level) for frame, level in audio)
    nominations = nominate_changes(FRAME_TIMES, luma, audio_rms_dbfs=levels)
    assert tuple((n.kind, int(n.time * FPS)) for n in nominations) == expected
    assert all(n.source for n in nominations)

    baseline = experiment_baseline(DURATION, verified_fps=FPS)
    experiment = plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=nominations)
    anchors = experiment_baseline(DURATION, verified_fps=FPS, samples=8)
    assert baseline.views == experiment.views
    assert len(baseline.times) * len(baseline.views) == len(experiment.times) * len(experiment.views) == 168
    assert set(anchors.times) <= set(experiment.times)
    assert all(any(lo <= t < lo + 2 for t in experiment.times) for lo in range(0, 10, 2))
    if expected:
        first_event_frame = FRAME_TIMES[expected[0][1]]
        assert first_event_frame not in baseline.times
        assert first_event_frame in experiment.times
    if len(expected) > 1:
        assert not set(FRAME_TIMES[84:87]).intersection(baseline.times)
        assert FRAME_TIMES[expected[1][1]] not in experiment.times


def test_isolated_cut_keeps_the_display_frames_on_both_sides():
    luma = [2] * (len(FRAME_TIMES) - 1)
    luma[83] = 30
    nominations = nominate_changes(FRAME_TIMES, luma)
    assert [(n.kind, n.time) for n in nominations] == [("hard-cut", FRAME_TIMES[84])]
    experiment = plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=nominations)
    assert {FRAME_TIMES[83], FRAME_TIMES[84]} <= set(experiment.times)


def test_audio_peak_uses_nearest_verified_frame_and_does_not_extrapolate():
    times = (Fraction(0), Fraction(1, 24), Fraction(2, 24))
    nominations = nominate_changes(
        times, (0, 0), audio_rms_dbfs=((Fraction(0), -inf), (Fraction(1, 72), -25), (Fraction(1, 32), -14),
                                       (Fraction(1, 16), -20), (Fraction(9, 10), 0)),
    )
    assert [(n.kind, n.time) for n in nominations] == [("loudness-peak", times[1])]


@pytest.mark.parametrize(
    ("times", "luma", "audio"),
    [
        ((Fraction(1),), (), ()),
        ((Fraction(0), Fraction(0)), (2,), ()),
        ((Fraction(0), 1.0), (2,), ()),
        ((Fraction(0), Fraction(1)), (), ()),
        ((Fraction(0), Fraction(1)), (nan,), ()),
        ((Fraction(0),), (), ((Fraction(0), 1),)),
        ((Fraction(0),), (), ((Fraction(0), -12), (Fraction(0), -11))),
    ],
)
def test_rejects_invalid_signal_coordinates_or_values(times, luma, audio):
    with pytest.raises(ValueError):
        nominate_changes(times, luma, audio_rms_dbfs=audio)
