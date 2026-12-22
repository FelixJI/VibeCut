"""Person composition remains bound to the actual time, camera and available evidence."""
from fractions import Fraction as F

from vibecut.analysis.framing import person_candidates, person_samples, valid_person_cut
from vibecut.analysis.plan import CandidateWindow, ModelSelection, Observation


def window(name, view, start=0, origin="coverage"):
    return CandidateWindow(name, "source", F(start), F(start + 4), view, origin, 0.3)


def sample(view, time, role):
    return Observation(f"{view}-{time}", F(time), view, (), "", "", "", person_framing=role)


def test_other_camera_must_be_observed_at_the_same_time_and_uses_its_own_images():
    original = window("c0002", "left")
    observations = (sample("left", 1, "partial"), sample("right", 2, "primary"))
    assert person_candidates((original,), observations, max_candidates=2) == (original,)
    clear = sample("right", 1, "primary")
    observations += (clear,)
    result = person_candidates((original,), observations, max_candidates=2)
    assert result[0] == original
    assert result[1].view_id == "right" and result[1].candidate_id != original.candidate_id
    index = {(o.view_id, o.time_rel): o for o in observations}
    assert person_samples(original, index, [observations[0]]) == []
    assert person_samples(result[1], index, []) == [clear, observations[1]]


def test_full_budget_swaps_unsupported_coverage_views_without_losing_directions():
    candidates = (window("one", "left"), window("two", "right", 4))
    observations = (sample("left", 1, "partial"), sample("right", 1, "primary"),
                    sample("right", 5, "absent"), sample("left", 5, "primary"))
    result = person_candidates(candidates, observations, max_candidates=2)
    assert [(c.candidate_id, c.view_id, c.start_rel) for c in result] == [("one", "right", 0), ("two", "left", 4)]
    assert result == person_candidates(candidates, observations[::-1], max_candidates=2)


def test_full_budget_uses_motion_slot_before_displacing_clear_coverage():
    candidates = (window("one", "left"), window("two", "right", 4), window("three", "left", 8, "motion"))
    observations = (sample("left", 1, "partial"), sample("right", 1, "primary"),
                    sample("right", 5, "primary"), sample("left", 9, "absent"))
    result = person_candidates(candidates, observations, max_candidates=3)
    assert set(result) == {candidates[0], candidates[1], window("three", "right")}
    assert [c.start_rel for c in result] == [0, 0, 4]


def test_cut_checks_unsent_interior_samples_and_does_not_borrow_other_view_or_trimmed_anchor():
    candidate = window("id", "left")
    selected = ModelSelection("id", True, 1, 1, "clear", img_ids=("left-1",), times_rel=(F(1),))
    refs = [(candidate, selected, "left-1", F(1))]
    observations = (sample("left", 1, "primary"), sample("left", 2, "partial"), sample("right", 2, "primary"))
    assert valid_person_cut(candidate, F(1), F(2), refs, observations)
    assert not valid_person_cut(candidate, F(1), F(3), refs, observations)
    assert not valid_person_cut(candidate, F(2), F(3), refs, observations)
    assert not valid_person_cut(candidate, F(1), F(2), refs, (sample("right", 1, "primary"),))
    assert not valid_person_cut(candidate, F(1), F(2), [(candidate, selected, "wrong", F(1))], observations)


def test_legacy_observations_keep_original_selection_behavior():
    candidate = window("old", "first")
    legacy = Observation("img", F(1), "first", (), "", "", "")
    assert person_candidates((candidate,), (legacy,), max_candidates=2) == (candidate,)
    assert person_samples(candidate, {("first", F(1)): legacy}, [legacy]) == [legacy]
    assert valid_person_cut(candidate, F(0), F(2), [], ())


def test_trimmed_partial_cut_does_not_spend_budget_reserved_for_complete_camera():
    from vibecut.analysis.focus import parse_focus
    from vibecut.analysis.select import build_selection_plan

    left, right = window("one", "left"), window("two", "right")
    observations = (sample("left", 1, "primary"), sample("left", 2, "partial"),
                    sample("right", 1, "primary"), sample("right", 2, "primary"))
    selected = (
        ModelSelection("one", True, 1, 1, "left", img_ids=("left-1",), times_rel=(F(1),)),
        ModelSelection("two", True, 0.8, 1, "right", img_ids=("right-1",), times_rel=(F(1),)),
    )
    focus = parse_focus("人物", priority="person", target_duration_s=F(4))
    plan = build_selection_plan((left, right), selected, focus, F(4), observations=observations)
    assert plan.status == "complete" and plan.total_duration_s == 4
    assert [s.view_id for s in plan.segments] == ["right"]
    assert [ref.img_id for ref in plan.segments[0].evidence] == ["right-1"]


def test_observation_framing_validates_new_and_legacy_records():
    import pytest

    from vibecut.analysis.errors import ValidationFailureError
    from vibecut.analysis.validate import observations_for_batch

    item = {"img_id": "i", "subjects": [], "scene": "scene", "quality": "good", "motion_hint": "static"}
    raw, frames = {"observations": [item]}, {"i": (F(1), "left")}
    assert observations_for_batch(raw, frames)[0].person_framing is None
    item["person_framing"] = "partial"
    assert observations_for_batch(raw, frames)[0].to_json()["person_framing"] == "partial"
    item["person_framing"] = "unrecognized"
    with pytest.raises(ValidationFailureError):
        observations_for_batch(raw, frames)


def test_two_clear_views_are_compared_with_spare_capacity():
    original = window("one", "left")
    observations = (sample("left", 1, "primary"), sample("right", 1, "primary"))
    result = person_candidates((original,), observations, max_candidates=2)
    assert result[0] == original and result[1].view_id == "right"
    assert person_candidates((original,), observations, max_candidates=1) == (original,)


def test_legacy_fallback_is_local_and_explicit_unknown_cannot_establish_framing():
    candidate = window("one", "left")
    legacy = Observation("left-1", F(1), "left", (), "", "", "")
    other = (sample("right", 1, "absent"), sample("left", 4, "partial"))
    selected = ModelSelection("one", True, 1, 1, "legacy", img_ids=("left-1",), times_rel=(F(1),))
    refs = [(candidate, selected, "left-1", F(1))]
    for obs, accepted in ((legacy, True), (sample("left", 1, "unknown"), False)):
        observations = (obs, *other)
        index = {(o.view_id, o.time_rel): o for o in observations}
        assert bool(person_samples(candidate, index, [obs])) == accepted
        assert valid_person_cut(candidate, F(0), F(4), refs, observations) == accepted
    assert not valid_person_cut(candidate, F(0), F(4), [(candidate, selected, "missing", F(1))], (legacy,))


def test_rejected_first_anchor_preserves_later_evidence_in_same_interval():
    from dataclasses import replace

    from vibecut.analysis.focus import parse_focus
    from vibecut.analysis.select import build_selection_plan

    candidate = replace(window("one", "left"), end_rel=F(12))
    observations = (sample("left", 1, "primary"), sample("left", 2, "partial"),
                    sample("left", 10, "primary"), sample("left", 11, "primary"))
    selected = ModelSelection("one", True, 1, 1, "clear", img_ids=("left-1", "left-11"), times_rel=(F(1), F(11)))
    focus = parse_focus("人物", priority="person", target_duration_s=F(4))
    plan = build_selection_plan((candidate,), (selected,), focus, F(12), observations=observations)
    assert plan.status == "complete"
    assert [(s.cut_in_rel, s.cut_out_rel) for s in plan.segments] == [(8, 12)]
    assert [e.img_id for e in plan.segments[0].evidence] == ["left-11"]


def test_repeated_windows_are_not_independent_time_support():
    from vibecut.analysis.framing import recurring_views

    observations = (sample("burst", 1, "primary"), sample("burst", 2, "primary"),
                    sample("other", 6, "primary"), sample("other", 12, "primary"),
                    sample("burst", 12, "partial"), sample("other", 20, "primary"))
    candidates = (window("a", "burst"), window("b", "burst", 1), window("c", "other", 4),
                  window("d", "other", 10), window("e", "burst", 10))
    assert recurring_views(candidates, observations, F(4)) == {"other"}
    assert not recurring_views(candidates, observations, F(8))


def test_recurring_person_composition_is_bounded_and_does_not_override_action_focus():
    from vibecut.analysis.focus import parse_focus
    from vibecut.analysis.select import build_selection_plan

    candidates = (window("a", "burst"), window("b", "other", 4), window("c", "other", 12))
    observations = (sample("burst", 1, "primary"), sample("other", 6, "primary"), sample("other", 14, "primary"))
    focus = parse_focus("人物", priority="person", target_duration_s=F(4))
    for score, expected in ((0.9, "other"), (0.65, "other"), (0.4, "burst")):
        selected = (ModelSelection("a", True, .95, .85, "a", img_ids=("burst-1",), times_rel=(F(1),)),
                    ModelSelection("b", True, score, .8, "b", img_ids=("other-6",), times_rel=(F(6),)))
        plan = build_selection_plan(candidates, selected, focus, F(16), observations=observations)
        assert [s.view_id for s in plan.segments] == [expected]
        action = parse_focus("人物跳跃动作", priority="person", target_duration_s=F(4))
        plan = build_selection_plan(candidates, selected, action, F(16), observations=observations)
        assert [s.view_id for s in plan.segments] == ["burst"]


def test_invalid_top_anchor_cannot_lend_its_rank_to_a_low_score():
    from vibecut.analysis.focus import parse_focus
    from vibecut.analysis.select import build_selection_plan

    candidates = (window("a", "left"), window("b", "left", 4), window("c", "right", 12))
    observations = (sample("left", 1, "primary"), sample("left", 2, "partial"),
                    sample("left", 5, "primary"), sample("right", 14, "primary"))
    selected = tuple(ModelSelection(key, True, weight, 1, key, img_ids=(o.img_id,), times_rel=(o.time_rel,))
                     for key, weight, o in (("a", 1, observations[0]), ("b", .1, observations[2]),
                                           ("c", .9, observations[3])))
    focus = parse_focus("人物", priority="person", target_duration_s=F(4))
    plan = build_selection_plan(candidates, selected, focus, F(16), observations=observations)
    assert [s.view_id for s in plan.segments] == ["right"]


def test_partial_before_anchor_allows_safe_shorter_take():
    from dataclasses import replace

    from vibecut.analysis.focus import parse_focus
    from vibecut.analysis.select import build_selection_plan

    candidate = replace(window("one", "left"), end_rel=F(12))
    observations = (sample("left", 2, "partial"), sample("left", 10, "primary"))
    selected = ModelSelection("one", True, 1, 1, "one", img_ids=("left-10",), times_rel=(F(10),))
    focus = parse_focus("人物", priority="person", target_duration_s=F(12))
    plan = build_selection_plan((candidate,), (selected,), focus, F(12), observations=observations)
    assert plan.status == "short"
    segment, = plan.segments
    assert 2 < segment.cut_in_rel <= 10 < segment.cut_out_rel <= 12
    assert segment.evidence[0].img_id == "left-10"


def test_stable_span_is_local_to_camera_and_breaks_at_motion_or_missing_time():
    from dataclasses import replace

    from vibecut.analysis.framing import stable_person_spans

    def clear(t):
        return replace(sample("left", t, "primary"), quality="good", motion_hint="static")

    observations = (clear(1), clear(3), replace(clear(4), motion_hint="slight"), clear(5), clear(6),
                    replace(clear(7), person_framing="partial"), clear(8), clear(14), clear(15),
                    replace(clear(2), view_id="right", img_id="right-2"))
    spans = stable_person_spans(observations[::-1], F(4))
    assert spans["left-1"] == spans["left-3"] == 2
    assert spans["left-5"] == spans["left-6"] == 1
    assert spans["left-14"] == spans["left-15"] == 1
    assert not any(spans.get(key) for key in ("left-4", "left-7", "left-8", "right-2"))


def test_one_stable_moment_beats_scattered_high_scores_without_borrowing_evidence():
    from dataclasses import replace

    from vibecut.analysis.focus import parse_focus
    from vibecut.analysis.select import build_selection_plan

    candidates = (window("a", "burst"), window("b", "clear", 4),
                  window("c", "burst", 12), window("d", "clear", 12))
    observations = tuple(replace(sample(v, t, "primary"), quality="good", motion_hint="static")
                         for v, t in (("burst", 1), ("burst", 13), ("clear", 4), ("clear", 6),
                                      ("clear", 9), ("clear", 15)))
    selected = (ModelSelection("a", True, .95, .9, "a", img_ids=("burst-1",), times_rel=(F(1),)),
                ModelSelection("b", True, .85, .9, "b", img_ids=("clear-6",), times_rel=(F(6),)))
    focus = parse_focus("人物", priority="person", target_duration_s=F(4))
    plan = build_selection_plan(candidates, selected, focus, F(16), observations=observations)
    segment, = plan.segments
    assert segment.view_id == "clear"
    assert [e.img_id for e in segment.evidence] == ["clear-6"]
    assert segment.cut_out_rel <= 8


def test_person_ranking_checks_unsent_samples_of_actual_cut_not_only_best_anchor():
    from dataclasses import replace

    from vibecut.analysis.focus import parse_focus
    from vibecut.analysis.select import build_selection_plan

    def steady(view, t):
        return replace(sample(view, t, "primary"), quality="good", motion_hint="static")

    candidates = (window("a", "left", 4), window("b", "right", 12))
    selected = (ModelSelection("a", True, .9, .9, "a", img_ids=("left-5",), times_rel=(F(5),)),
                ModelSelection("b", True, .85, .85, "b", img_ids=("right-14",), times_rel=(F(14),)))
    focus = parse_focus("人物", priority="person", target_duration_s=F(4))
    # The competing cuts have the same two seconds of local stable support.
    samples = (steady("left", 4), steady("left", 5), steady("left", 6),
               steady("right", 12), steady("right", 14), steady("right", 16))
    for time, expected in ((7, "right"), (8, "left")):
        extra = replace(steady("left", time), motion_hint="slight")
        plan = build_selection_plan(candidates, selected, focus, F(20), observations=(*samples, extra))
        segment, = plan.segments
        assert segment.view_id == expected
        assert len(segment.evidence) == 1


def test_unrelated_low_score_stable_cut_cannot_flip_existing_order():
    from dataclasses import replace

    from vibecut.analysis.focus import parse_focus
    from vibecut.analysis.select import build_selection_plan

    candidates = (window("a", "repeat"), window("b", "single", 4), window("c", "third", 8),
                  window("d", "repeat", 12))
    observations = (sample("repeat", 1, "primary"), sample("repeat", 13, "primary"),
                    sample("single", 6, "primary"),
                    *(replace(sample("third", t, "primary"), quality="good", motion_hint="static") for t in (9, 10)))
    selected = tuple(ModelSelection(key, True, weight, 1, key, img_ids=(o.img_id,), times_rel=(o.time_rel,))
                     for key, weight, o in (("a", .55, observations[0]), ("b", .85, observations[2]),
                                            ("c", .1, observations[3])))
    focus = parse_focus("人物", priority="person", target_duration_s=F(4))
    for choices in (selected[:2], selected):
        plan = build_selection_plan(candidates, choices, focus, F(16), observations=observations)
        assert [s.view_id for s in plan.segments] == ["repeat"]


def test_retained_score_cannot_gain_stability_from_excluded_boundary_samples():
    from dataclasses import replace

    from vibecut.analysis.focus import parse_focus
    from vibecut.analysis.select import build_selection_plan

    def point(view, t, motion):
        return replace(sample(view, t, "primary"), quality="good", motion_hint=motion)

    candidates = (window("a", "left"), window("b", "right", 8))
    selected = (ModelSelection("a", True, .8, 1, "a", img_ids=("left-1",), times_rel=(F(1),)),
                ModelSelection("b", True, .85, 1, "b", img_ids=("right-9",), times_rel=(F(9),)))
    focus = parse_focus("人物", priority="person", target_duration_s=F(4))
    observations = (point("left", 1, "slight"), point("left", 3, "static"), point("right", 9, "slight"))
    for extra in ((), (point("left", 4, "static"),)):
        plan = build_selection_plan(candidates, selected, focus, F(12), observations=observations + extra)
        assert [s.view_id for s in plan.segments] == ["right"]
