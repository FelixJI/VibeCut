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
    # Moving the start back to 4s permits a full project-rate cut.
    (F(3, 2), F(11, 3), F(16, 3), F(14, 3), 1, False),
    # Without that frame, only the source clock can keep the last picture.
    (F(3, 2), F(25, 6), F(16, 3), F(14, 3), 1, True),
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
        assert stop - start == (F(1) if target == 1 else F(7, 3))


@pytest.mark.parametrize("fps", [F(1), F(30)])
def test_unplayable_saved_analysis_does_not_suggest_an_impossible_retry(fps):
    source = make_source(fps=F(1))
    with pytest.raises(ValueError, match="图像证据") as error:
        _whole_frames(F(3, 2), F(5, 2), fps, [F(2)], source)
    assert "--source-fps" not in str(error.value)


@pytest.mark.parametrize("fps,count", [(F(30000, 1001), 2), (F(25), 1), (F(2), 1)])
def test_fill_last_second_only_if_whole_output_frames_fall_short(fps, count):
    main = CandidateWindow("c1", "s", F(11), F(14), "eq-30", "coverage", 0.9)
    earlier = CandidateWindow("c2", "s", F(2), F(6), "eq-90", "coverage", 0.4)
    choices = (decision(main, F(12)), decision(earlier, F(4), 0.8, "earlier"))
    focus = parse_focus("风景优先，剪出4秒")
    plan = build_selection_plan((main, earlier), choices, focus, F(16), verified_fps=F(2), project_fps=fps)

    assert len(plan.segments) == count
    assert plan.total_duration_s <= 4 and plan.status == "complete"
    assert plan.segments[-1].cut_in_rel == 11 and plan.segments[-1].cut_out_rel == 14
    seconds = F(0)
    for segment in plan.segments:
        t = segment.evidence[0].time_rel
        start, stop = _whole_frames(segment.cut_in_rel, segment.cut_out_rel, fps, [t], make_source(fps=F(2)))
        assert start <= t < stop
        seconds += stop - start
    assert 3 <= seconds <= plan.total_duration_s
    # No other chosen picture: never invent a shot to reach the target.
    limited = build_selection_plan((main, earlier), choices[:1], focus, F(16), verified_fps=F(2), project_fps=fps)
    assert limited.total_duration_s == 3 and len(limited.segments) == 1
    assert limited.segments[0].evidence == plan.segments[-1].evidence


def test_source_fps_advice_must_work_for_the_entire_saved_sequence():
    source = make_source(fps=F(1))
    source = replace(source, video=replace(source.video, nb_frames=8))
    view = "eq-90"
    pair = (
        CandidateWindow("a", source.source_id, F(3, 2), F(7, 2), view, "coverage", 0.9),
        CandidateWindow("b", source.source_id, F(5), F(13, 2), view, "coverage", 0.8),
    )
    images = [Observation(f"s{i:02d}.{view}", F(t), view, (), "bright", "good", "static")
              for i, t in enumerate((2, 6))]
    choices = tuple(decision(c, o.time_rel, image=o.img_id) for c, o in zip(pair, images, strict=True))
    focus = parse_focus("风景优先，剪出4秒")
    old = build_selection_plan(pair, choices, focus, F(8), direction_of=lambda c, s: (-90, 0))
    assert len(old.segments) == 2
    data = dict(schema_version=2, source_id=source.source_id, status="succeeded",
                plan_status=old.status, plan=old.to_json(), focus=focus.to_json(),
                metering=dict(budget=dict(effective_samples=2)), candidates=[c.to_json() for c in pair],
                observations=[o.to_json() for o in images])

    # The first shot can only be played on the source clock. The second
    # can only be played on the project clock: switching is no remedy.
    for use_source in (False, True):
        with pytest.raises(ValueError, match="图像证据") as error:
            sequence_from_analysis(data, {source.source_id: source}, F(30), use_source_fps=use_source)
        assert "--source-fps" not in str(error.value)


def test_fractional_remainder_still_displays_the_last_picture_of_an_earlier_shot():
    rate, fps = F(24), F(30000, 1001)
    source = make_source(fps=rate)
    early = CandidateWindow("first", source.source_id, F(11, 24), F(3, 2), "p+180", "coverage", 0.3)
    later = CandidateWindow("later", source.source_id, F(37, 6), F(49, 6), "eq+30", "coverage", 0.3)
    times = (F(17, 12), F(149, 24))
    choices = (decision(later, times[1], image="s06.eq+30"), decision(early, times[0], 0.9, "s01.p+180"))
    # The higher-ranked shot uses two seconds. The remaining 1.04 s
    # right-aligned to the earlier shot would lose its cited picture.
    focus = replace(parse_focus("风景优先"), target_duration_s=F(76, 25))
    result = build_selection_plan((early, later), choices, focus, F(23, 2),
                                  verified_fps=rate, project_fps=fps)
    assert result.status == "complete" and result.total_duration_s <= focus.target_duration_s
    for segment, candidate, t in zip(result.segments, (early, later), times, strict=True):
        assert candidate.start_rel <= segment.cut_in_rel <= t < segment.cut_out_rel <= candidate.end_rel
        assert segment.evidence[0].time_rel == t
        for clock in (fps, rate):
            left, right = _whole_frames(segment.cut_in_rel, segment.cut_out_rel, clock, [t], source)
            assert left <= t < right


@pytest.mark.parametrize("fps", [F(30), F(30000, 1001)])
def test_last_highlight_can_require_an_earlier_start_within_the_available_interval(fps):
    rate = F(7, 3)
    plan = plan_sampling(3 / rate, samples=3, verified_fps=rate)
    windows = discover_candidates((), plan, source_id="s")
    window = next(c for c in windows if c.view_id == "eq-30")
    t = plan.times[-1]
    result = build_selection_plan(
        windows, (decision(window, t, image="s02.eq-30"),), parse_focus("剪出1秒"), plan.duration_s,
        verified_fps=rate, project_fps=fps,
    )
    shot, = result.segments
    assert shot.evidence[0].time_rel == t == F(6, 7)
    assert (shot.cut_in_rel, shot.cut_out_rel) == (0, 1)
    left, right = _whole_frames(shot.cut_in_rel, shot.cut_out_rel, fps, [t], make_source(fps=rate))
    assert left <= t < right <= window.end_rel


@pytest.mark.parametrize("occupied_end", [F(9, 7), F(55, 42)])
def test_an_earlier_start_must_not_consume_an_occupied_picture(occupied_end):
    rate = F(7, 3)
    occupied = CandidateWindow("one", "s", F(0), occupied_end, "east", "motion", 0.8)
    late = CandidateWindow("two", "s", F(9, 7), F(33, 14), "west", "coverage", 0.3)
    result = build_selection_plan(
        (occupied, late), (decision(occupied, F(3, 7)), decision(late, F(15, 7), .9, "late")),
        replace(parse_focus("风景优先"), target_duration_s=occupied_end + 1), F(18, 7),
        SelectionParams(tolerance_s=F(0)), verified_fps=rate, project_fps=F(30),
    )
    if occupied_end > F(9, 7):
        assert result.status == "short" and len(result.segments) == 1
        assert result.segments[0].cut_out_rel == occupied_end
        return
    first, second = result.segments
    assert first.cut_out_rel <= second.cut_in_rel <= F(15, 7) < second.cut_out_rel <= late.end_rel


@pytest.mark.parametrize(("rate", "count", "target", "chosen_clock", "other_clock"), [
    (F(3, 2), 3, 2, F(30), F(3, 2)),
    (F(3, 2), 3, 2, F(30000, 1001), F(3, 2)),
    (F(60), 30, 1, F(60), F(30)),
])
def test_a_secondary_image_cannot_hide_a_lost_anchor_on_reopen(rate, count, target, chosen_clock, other_clock):
    from vibecut.analysis.features import SampleFeatures

    source = make_source(fps=rate)
    source = replace(source, video=replace(source.video, nb_frames=int(rate * target)))
    sampling = plan_sampling(F(target), samples=count, verified_fps=rate)
    index = 1 if count == 3 else 19
    feature = SampleFeatures(index, sampling.times[index], (), (0, 0, .5, 0, 0, 0))
    candidates = discover_candidates((feature,), sampling, source_id=source.source_id)
    by_origin = {c.origin: c for c in candidates if c.view_id == "eq-30"}
    early, late = by_origin["coverage"], by_origin["motion"]
    if count == 3:
        early, late = late, early
    images = tuple(Observation(f"s{i:02d}.eq-30", sampling.times[i], "eq-30", (),
                               "scene", "good", "static") for i in (0, count - 1))
    choices = (decision(early, images[0].time_rel, .3, images[0].img_id),
               decision(late, images[1].time_rel, .99, images[1].img_id))
    focus = parse_focus(f"剪出{target}秒")
    plan = build_selection_plan(candidates, choices, focus, sampling.duration_s, verified_fps=rate,
                                project_fps=chosen_clock, direction_of=lambda c, s: (-30, 0))
    data = dict(schema_version=2, source_id=source.source_id, status="succeeded",
                plan_status=plan.status, plan=plan.to_json(), focus=focus.to_json(),
                metering=dict(budget=dict(effective_samples=count)), candidates=[c.to_json() for c in candidates],
                observations=[o.to_json() for o in images])
    sources = {source.source_id: source}
    shot, = data["plan"]["segments"]
    assert len(shot["evidence"]) == 2
    clip, = sequence_from_analysis(data, sources, chosen_clock).clips
    assert clip.cut_in_rel <= images[1].time_rel < clip.cut_out_rel
    with pytest.raises(ValueError, match="图像证据"):
        sequence_from_analysis(data, sources, other_clock, use_source_fps=other_clock == rate)
    assert shot.pop("anchor_img_id") == images[1].img_id
    # Older drafts did not identify a primary image. Their existing
    # evidence rules still allow playback using the earlier observation.
    assert sequence_from_analysis(data, sources, other_clock).clips
    shot["anchor_img_id"] = "unlisted"
    with pytest.raises(ValueError, match="证据"):
        sequence_from_analysis(data, sources, chosen_clock)


@pytest.mark.parametrize("fps", [F(30), F(30000, 1001)])
@pytest.mark.parametrize("partial_view", ["eq-30", "eq+30"])
def test_retiming_a_person_shot_respects_partial_pictures_outside_the_initial_cut(fps, partial_view):
    rate = F(3, 2)
    samples = plan_sampling(F(2), samples=3, verified_fps=rate)
    windows = discover_candidates((), samples, source_id="s")
    window = next(c for c in windows if c.view_id == "eq-30")
    observations = tuple(
        Observation(f"s{i:02d}.{view}", t, view, ("person",), "group", "good", "static",
                    "partial" if view == partial_view and i == 2 else "primary")
        for view in ("eq-30", "eq+30") for i, t in enumerate(samples.times)
    )
    # The centered proposal excludes the partial sample. Moving forward to
    # the middle source frame would bring that sample back into the take.
    plan = build_selection_plan(
        windows, (decision(window, samples.times[1], image="s01.eq-30"),),
        parse_focus("人物优先，剪出1秒"), samples.duration_s, observations=observations,
        verified_fps=rate, project_fps=fps,
    )
    shot, = plan.segments
    assert plan.status == "complete" and shot.duration_rel == 1
    assert shot.evidence[0].img_id == "s01.eq-30"
    assert (shot.cut_out_rel <= samples.times[2]) == (partial_view == "eq-30")
    left, right = _whole_frames(shot.cut_in_rel, shot.cut_out_rel, fps, [samples.times[1]], make_source(fps=rate))
    assert left <= samples.times[1] < right


@pytest.mark.parametrize("fps", [F(30), F(30000, 1001)])
def test_fractional_room_before_an_occupied_cut_can_keep_a_full_second(fps):
    rate = F(76, 25)
    samples = plan_sampling(24 / rate, samples=12, verified_fps=rate)
    windows = discover_candidates((), samples, source_id="s")
    by_id = {c.candidate_id: c for c in windows}
    early, later = by_id["c0002"], by_id["c0005"]
    focus = replace(parse_focus("风景优先"), target_duration_s=F(303, 100))
    choices = (decision(early, samples.times[2], .8, "s02.p+090L"),
               decision(later, samples.times[3], .99, "s03.eq-30"))
    result = build_selection_plan(windows, choices, focus, samples.duration_s, verified_fps=rate, project_fps=fps)
    first, second = result.segments
    assert result.status == "complete" and 3 <= result.total_duration_s <= focus.target_duration_s
    assert early.start_rel <= first.cut_in_rel and first.duration_rel >= 1
    assert first.cut_out_rel <= second.cut_in_rel == F(149, 76)
    for shot, choice in zip(result.segments, choices, strict=True):
        assert shot.evidence[0].img_id == choice.img_ids[0]
        begin, end = _whole_frames(shot.cut_in_rel, shot.cut_out_rel, fps, list(choice.times_rel), make_source(fps=rate))
        assert begin <= choice.times_rel[0] < end


def test_capped_evidence_keeps_its_original_order_with_a_later_primary_picture():
    windows = tuple(CandidateWindow(f"c{i}", "s", F(i), F(i + 4), "eq", "coverage", .5) for i in range(5))
    choices = tuple(decision(c, c.start_rel + 2, .9 if i == 4 else .5, f"image{i}") for i, c in enumerate(windows))
    args = windows, choices, parse_focus("剪出30秒"), F(60)
    original, = build_selection_plan(*args).segments
    timed, = build_selection_plan(*args, verified_fps=F(30), project_fps=F(30)).segments
    assert timed.evidence == original.evidence
    assert [e.img_id for e in timed.evidence] == ["image0", "image1", "image2", "image4"]
    assert timed.anchor_img_id == "image4"


@pytest.mark.parametrize("fps,visible", [(F(30), 3), (F(30000, 1001), 2)])
@pytest.mark.parametrize("partial", [(0,), (0, 1)])
def test_retiming_can_start_on_the_first_clean_picture_after_a_partial(fps, visible, partial):
    rate = F(10, 3)
    samples = plan_sampling(5 / rate, samples=12, verified_fps=rate)
    windows = discover_candidates((), samples, source_id="s")
    window = next(c for c in windows if c.view_id == "eq-30")
    observations = tuple(
        Observation(f"s{i:02d}.eq-30", t, "eq-30", ("person",), "group", "good", "static",
                    "partial" if i in partial else "primary")
        for i, t in enumerate(samples.times)
    )
    t = samples.times[-1]
    plan = build_selection_plan(
        windows, (decision(window, t, image="s04.eq-30"),), parse_focus("人物优先，剪出1秒"),
        samples.duration_s, observations=observations, verified_fps=rate, project_fps=fps,
    )
    # A clean cut may start before the original 7/20, but must not
    # include a partial picture at the exact start of the cut.
    if 1 in partial:
        assert not plan.segments
        return
    shot, = plan.segments
    assert (shot.cut_in_rel, shot.cut_out_rel) == (F(3, 10), F(13, 10))
    left, right = _whole_frames(shot.cut_in_rel, shot.cut_out_rel, fps, [t], make_source(fps=rate))
    assert sum(left + i / fps >= t for i in range(int((right - left) * fps))) == visible
