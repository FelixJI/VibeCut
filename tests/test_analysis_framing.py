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
    assert observations_for_batch(raw, frames)[0].person_framing == "unknown"
    item["person_framing"] = "partial"
    assert observations_for_batch(raw, frames)[0].to_json()["person_framing"] == "partial"
    item["person_framing"] = "unrecognized"
    with pytest.raises(ValidationFailureError):
        observations_for_batch(raw, frames)
