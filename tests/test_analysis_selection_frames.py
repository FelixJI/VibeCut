"""A time-lapse highlight must survive real output clock conversion."""

from dataclasses import replace
from fractions import Fraction as F

import pytest
from test_contracts import make_source

from vibecut.analysis.candidates import discover_candidates
from vibecut.analysis.draft import _whole_frames, sequence_from_analysis
from vibecut.analysis.focus import parse_focus
from vibecut.analysis.plan import CandidateWindow, ModelSelection, Observation
from vibecut.analysis.sampling import plan_sampling
from vibecut.analysis.select import SelectionParams, build_selection_plan


def decision(window, time, score=1.0, image="target"):
    return ModelSelection(window.candidate_id, True, score, 1.0, "bright",
                          img_ids=(image,), times_rel=(time,))


@pytest.mark.parametrize("rate,frames", [(F(1), 48), (F(3, 2), 44), (F(30000, 1001), 900)])
def test_original_coverage_shot_can_play_its_chosen_frame_in_both_aspects(rate, frames):
    source = make_source(fps=rate)
    source = replace(source, video=replace(source.video, nb_frames=frames))
    duration = frames / rate
    sampling = plan_sampling(duration, samples=12, verified_fps=rate)
    candidates = discover_candidates((), sampling, source_id=source.source_id)
    window = candidates[0]
    view = next(v for v in sampling.views if v.view_id == window.view_id)
    i, time = next((i, t) for i, t in enumerate(sampling.times) if window.start_rel <= t < window.end_rel)
    image = Observation(f"s{i:02d}.{view.view_id}", time, view.view_id, (), "bright", "good", "static")
    focus = parse_focus("风景优先，剪出1秒")
    choices = (decision(window, time, image=image.img_id),)
    plan = build_selection_plan(candidates, choices, focus, duration, verified_fps=rate, project_fps=F(30),
                                direction_of=lambda c, s: (view.yaw_deg, view.pitch_deg))
    shot, = plan.segments
    assert plan.status == "complete" and shot.duration_rel == 1
    assert window.start_rel <= shot.cut_in_rel <= time < shot.cut_out_rel <= window.end_rel
    if rate == 1:
        assert (shot.cut_in_rel, shot.cut_out_rel) == (2, 3)
    if rate > 24:
        before = build_selection_plan(candidates, choices, focus, duration).segments[0]
        assert (shot.cut_in_rel, shot.cut_out_rel) == (before.cut_in_rel, before.cut_out_rel)
    data = dict(schema_version=2, source_id=source.source_id, status="succeeded",
                plan_status=plan.status, plan=plan.to_json(), focus=focus.to_json(),
                metering=dict(budget=dict(effective_samples=len(sampling.times))),
                candidates=[c.to_json() for c in candidates], observations=[image.to_json()])
    for aspect in ("16:9", "9:16"):
        for original_rate in (True, False):
            seq = sequence_from_analysis(data, {source.source_id: source}, F(30), aspect, use_source_fps=original_rate)
            clip, = seq.clips
            assert clip.cut_in_rel <= time < clip.cut_out_rel
            if original_rate:
                assert clip.cut_in_rel <= time and time + 1 / rate <= clip.cut_out_rel


def test_shorter_than_a_source_picture_is_still_playable_at_the_project_rate():
    window = CandidateWindow("c1", "s", F(0), F(5, 3), "eq", "coverage", 0.4)
    choice = decision(window, F(4, 3))
    args = ((window,), (choice,), parse_focus("剪出1秒"), F(6))
    before = build_selection_plan(*args)
    assert build_selection_plan(*args, verified_fps=F(3, 2), project_fps=F(30)) == before
    impossible = build_selection_plan(*args, verified_fps=F(3, 2), project_fps=F(3, 2))
    assert impossible.status == "empty" and "证据" in impossible.shortfall_reason

    # Each source frame lasts two seconds. A one-second preview can
    # start on the selected frame without borrowing its predecessor.
    window = replace(window, end_rel=F(8))
    args = ((window,), (decision(window, F(4)),), parse_focus("剪出1秒"), F(8))
    short = build_selection_plan(*args, verified_fps=F(1, 2), project_fps=F(30))
    shot, = short.segments
    assert (shot.cut_in_rel, shot.cut_out_rel) == (4, 5)
    assert build_selection_plan(*args, verified_fps=F(1, 2)).status == "empty"


@pytest.mark.parametrize("occupied,expected", [(F(3), "complete"), (F(5, 2), "short")])
def test_retimed_shot_does_not_enter_another_selected_interval(occupied, expected):
    first = CandidateWindow("c1", "s", occupied, occupied + 2, "west", "motion", 0.8)
    other = CandidateWindow("c2", "s", F(0), F(8), "east", "coverage", 0.4)
    result = build_selection_plan(
        (first, other), (decision(first, F(3)), decision(other, F(2), 0.6, "east")),
        parse_focus("剪出3秒"), F(8), SelectionParams(tolerance_s=F(0)), verified_fps=F(1),
    )
    assert result.status == expected
    assert result.segments[-1].cut_in_rel == occupied
    if expected == "complete":
        earlier, later = result.segments
        assert (earlier.cut_in_rel, earlier.cut_out_rel) == (2, 3)
        assert earlier.evidence[0].img_id == "east" and earlier.cut_out_rel <= later.cut_in_rel
    else:
        assert len(result.segments) == 1 and result.total_duration_s == 2
        assert "证据" in result.shortfall_reason


@pytest.mark.parametrize("favor_first", [True, False])
def test_two_selected_views_must_play_on_the_same_clock(favor_first):
    rate = F(3, 2)
    first = CandidateWindow("c1", "s", F(1, 3), F(7, 3), "west", "coverage", 0.4)
    second = CandidateWindow("c2", "s", F(11, 3), F(17, 3), "east", "coverage", 0.4)
    choices = (decision(first, F(2), 1 if favor_first else 0.8),
               decision(second, F(4), 0.8 if favor_first else 1, "east"))
    result = build_selection_plan(
        (first, second), choices, parse_focus("风景优先，剪出4秒"), F(34, 3),
        verified_fps=rate, project_fps=F(30),
    )
    assert result.status == "complete"
    assert 3 <= result.total_duration_s <= 4
    assert [s.view_id for s in result.segments] == ["west", "east"]
    for segment, candidate, t in zip(result.segments, (first, second), (F(2), F(4)), strict=True):
        assert candidate.start_rel <= segment.cut_in_rel <= t < segment.cut_out_rel <= candidate.end_rel
        assert segment.evidence[0].time_rel == t
        start, stop = _whole_frames(segment.cut_in_rel, segment.cut_out_rel, F(30), [t], make_source(fps=rate))
        assert start <= t < stop


def test_merged_evidence_cannot_outvote_the_selected_picture_on_a_slower_clock():
    primary = CandidateWindow("c1", "s", F(0), F(2), "eq", "coverage", 0.4)
    nearby = replace(primary, candidate_id="c2")
    lower = replace(decision(nearby, F(0), 0.3), img_ids=("early", "late"), times_rel=(F(0), F(1)))
    plan = build_selection_plan(
        (primary, nearby), (decision(primary, F(1, 2)), lower),
        parse_focus("剪出2秒"), F(2), verified_fps=F(30), project_fps=F(1),
    )
    shot, = plan.segments
    times = [e.time_rel for e in shot.evidence]
    start, stop = _whole_frames(shot.cut_in_rel, shot.cut_out_rel, F(1), times, make_source(fps=F(30)))
    assert F(1, 2) in times
    assert start == F(1, 2) and stop == F(3, 2)


@pytest.mark.parametrize("rate,lo,hi,t,target,use_source", [
    # Source clocks would deliver 2 seconds, the project delivers 7/3.
    (F(1), F(8, 3), F(16, 3), F(4), 4, False),
    # Only the source clock reaches the goal within one second.
    (F(3, 2), F(5, 3), F(11, 3), F(8, 3), 3, True),
    # Only the source clock can retain this final picture for the minimum take.
    (F(3, 2), F(11, 3), F(16, 3), F(14, 3), 1, True),
])
def test_use_whole_output_frames_when_choosing_a_fallback_rate(rate, lo, hi, t, target, use_source):
    window = CandidateWindow("c1", "s", lo, hi, "eq", "coverage", 0.4)
    plan = build_selection_plan(
        (window,), (decision(window, t),), parse_focus(f"剪出{target}秒"), hi,
        verified_fps=rate, project_fps=F(30),
    )
    shot, = plan.segments
    chosen = rate if use_source else F(30)
    start, stop = _whole_frames(shot.cut_in_rel, shot.cut_out_rel, chosen, [t], make_source(fps=rate))
    assert start <= t < stop
    if use_source:
        assert target - (stop - start) <= 1
    else:
        assert stop - start == F(7, 3)


@pytest.mark.parametrize("fps", [F(1), F(30)])
def test_unplayable_saved_analysis_does_not_suggest_an_impossible_retry(fps):
    source = make_source(fps=F(1))
    with pytest.raises(ValueError, match="图像证据") as error:
        _whole_frames(F(3, 2), F(5, 2), fps, [F(2)], source)
    assert "--source-fps" not in str(error.value)
