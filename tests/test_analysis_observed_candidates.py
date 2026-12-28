"""Budgeted coverage from already observed views, independent of scene text."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from vibecut.analysis.candidates import candidate_observations, observed_candidates
from vibecut.analysis.plan import CandidateWindow, Observation
from vibecut.analysis.sampling import plan_sampling


def window(view="eq-90", start=F(0), end=F(1)):
    return CandidateWindow("c0002", "asset", start, end, view, "motion", 0.6)


def sample(t, view, quality):
    return Observation(f"{view}@{t}", t, view, (), "scene", quality, "static")


def test_sparse_slots_cover_distant_moments_and_preserve_existing_ids():
    fps = F(30000, 1001)
    plan = plan_sampling(F(9000) / fps, samples=12, verified_fps=fps)
    base = (window(),)
    obs = [sample(t, view, quality) for t in plan.times
           for view, quality in (("eq-90", "poor"), ("eq+90", "good"), ("eq+30", "acceptable"))]
    result = observed_candidates(base, obs, plan, max_candidates=3, verified_fps=fps)
    assert result == observed_candidates(base, list(reversed(obs)), plan, max_candidates=3, verified_fps=fps)
    assert result[:1] == base and len({c.candidate_id for c in result}) == len(result) == 3
    for c, t in zip(result[1:], (plan.times[0], plan.times[-1]), strict=True):
        assert c.view_id == "eq+90" and c.source_id == "asset"
        assert 0 <= c.start_rel <= t < c.end_rel <= plan.duration_s
    single = observed_candidates(base, obs, plan, max_candidates=2, verified_fps=fps)[-1]
    assert plan.duration_s / 3 < single.start_rel < 2 * plan.duration_s / 3


@pytest.mark.parametrize("qualities", [(), ("good",), ("poor", "poor"), ("good", "good"),
                                         ("acceptable", "acceptable")])
def test_no_relative_visual_evidence_does_not_expand_the_prompt(qualities):
    plan = plan_sampling(F(40), samples=2, verified_fps=F(30))
    obs = [sample(plan.times[0], v.view_id, q) for v, q in zip(plan.views, qualities)]
    base = (window(),)
    assert observed_candidates(base, obs, plan, max_candidates=24, verified_fps=F(30)) == base


def test_already_covered_tied_best_and_full_budget_do_not_add_redundant_candidates():
    plan = plan_sampling(F(40), samples=2, verified_fps=F(30))
    t = plan.times[0]
    obs = [sample(t, "eq-90", "good"), sample(t, "eq+30", "good"), sample(t, "eq+90", "poor")]
    # Coverage is half-open. A shot that ends exactly at t cannot show it.
    covered = (window(end=t + F(1, 30)),)
    assert observed_candidates(covered, obs, plan, max_candidates=2, verified_fps=F(30)) == covered
    expired = (replace(covered[0], end_rel=t),)
    assert observed_candidates(expired, obs, plan, max_candidates=1, verified_fps=F(30)) == expired
    added = observed_candidates(expired, obs, plan, max_candidates=24, verified_fps=F(30))
    assert len(added) == 2 and added[1].start_rel <= t < added[1].end_rel
    assert observed_candidates(added, obs, plan, max_candidates=24, verified_fps=F(30)) == added


@pytest.mark.parametrize("index", [0, 6, -1])
def test_dense_windows_include_the_nominated_picture_in_the_actual_selector_summary(index):
    plan = plan_sampling(F(5), samples=20, verified_fps=F(30))
    anchor = plan.times[index]
    obs = [sample(t, "eq+90", "good" if t == anchor else "poor") for t in plan.times]
    obs.append(sample(anchor, "eq-90", "poor"))
    base, added = observed_candidates((window(),), obs, plan, max_candidates=2, verified_fps=F(30))
    assert base == window() and 0 <= added.start_rel < added.end_rel <= plan.duration_s
    assert added.end_rel - added.start_rel >= 1
    seen = candidate_observations(added, {(o.view_id, o.time_rel): o for o in obs})
    assert sample(anchor, "eq+90", "good") in seen


def test_covered_time_is_rescued_when_the_selector_cannot_see_an_interior_sample():
    plan = plan_sampling(F(12), samples=5, verified_fps=F(25))
    middle = plan.times[2]
    obs = [sample(t, "eq+90", "good" if t == middle else "poor") for t in plan.times]
    obs += [sample(middle, "eq-90", "poor")]
    original = window("eq+90", end=F(12))
    lookup = {(o.view_id, o.time_rel): o for o in obs}
    assert all(o.time_rel != middle for o in candidate_observations(original, lookup))
    base, new = observed_candidates((original,), obs, plan, max_candidates=2, verified_fps=F(25))
    assert base == original and sample(middle, "eq+90", "good") in candidate_observations(new, lookup)


def test_dense_overlap_reuses_an_endpoint_already_shown_to_the_selector():
    plan = plan_sampling(F(4), samples=8, verified_fps=F(30))
    obs = [sample(t, view, quality) for t in plan.times
           for view, quality in (("eq+90", "good"), ("eq-90", "poor"))]
    by_sample = {(o.view_id, o.time_rel): o for o in obs}
    base, *extras = observed_candidates((window(),), obs, plan, max_candidates=24, verified_fps=F(30))
    offered = set()
    for c in extras:
        new = {o.img_id for o in candidate_observations(c, by_sample)}
        assert new - offered
        offered.update(new)
    assert len(offered) == len(plan.times)


@pytest.mark.parametrize("frames,samples,rate,direction,indices", [
    (45, 12, F(30), "p+090L", (4,)),
    (45, 12, F(30), "p+090L", (7,)),
    (60, 48, F(30), "p+090L", (26,)),
    (58, 12, F(30000, 1001), "p+090", (0, 6)),
    (12, 12, F(1), "p+090", (4,)),
    (24, 24, F(24000, 1001), "p+090", (1,)),
])
def test_each_dense_summary_image_can_be_the_only_selected_frame(frames, samples, rate, direction, indices):
    from test_contracts import make_source

    from vibecut.analysis.candidates import discover_candidates
    from vibecut.analysis.draft import sequence_from_analysis
    from vibecut.analysis.focus import parse_focus
    from vibecut.analysis.plan import ModelSelection
    from vibecut.analysis.select import build_selection_plan

    src = make_source(fps=rate)
    src = replace(src, video=replace(src.video, nb_frames=frames))
    duration = frames / rate
    plan = plan_sampling(duration, samples=samples, verified_fps=rate)
    view = next(v for v in plan.views if v.view_id == direction)
    obs = [Observation(f"s{i:02d}.{v.view_id}", when, v.view_id, (), "scene",
                       "good" if i in indices and v == view else "poor", "static")
           for i, when in enumerate(plan.times) for v in plan.views]
    base = discover_candidates((), plan, source_id=src.source_id)
    result = observed_candidates(base, obs, plan, max_candidates=24, verified_fps=rate)
    new, = result[len(base):]
    seen = candidate_observations(new, {(o.view_id, o.time_rel): o for o in obs})
    assert {f"s{i:02d}.{direction}" for i in indices} <= {o.img_id for o in seen}
    assert new.end_rel - new.start_rel >= 1

    # The model is allowed to cite just the second image. It also needs
    # a complete frame after a one-second target shortens the window.
    focus = parse_focus("风景优先", target_duration_s=F(1))
    for image in seen:
        t = image.time_rel
        choice = ModelSelection(new.candidate_id, True, 1.0, 1.0, "clear", img_ids=(image.img_id,), times_rel=(t,))
        selected = build_selection_plan(result, (choice,), focus, duration,
                                        direction_of=lambda c, s: (view.yaw_deg, view.pitch_deg))
        data = dict(schema_version=2, source_id=src.source_id, status="succeeded",
                    plan_status=selected.status, plan=selected.to_json(), focus=focus.to_json(),
                    metering=dict(budget=dict(effective_samples=samples)),
                    candidates=[c.to_json() for c in result], observations=[o.to_json() for o in obs])
        for aspect in ("16:9", "9:16"):
            clip, = sequence_from_analysis(data, {src.source_id: src}, rate, aspect).clips
            assert clip.cut_in_rel <= t and t + 1 / rate <= clip.cut_out_rel


def test_no_dense_take_when_the_only_clear_image_would_be_hidden_inside():
    plan = plan_sampling(F(3, 2), samples=12, verified_fps=F(30))
    t = plan.times[5]
    obs = [sample(when, "eq+90", "good" if when == t else "poor") for when in plan.times]
    obs.append(sample(t, "eq-90", "poor"))
    base = (window(),)
    assert observed_candidates(base, obs, plan, max_candidates=24, verified_fps=F(30)) == base
