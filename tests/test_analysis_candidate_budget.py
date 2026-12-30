"""Which original evidence survives when all candidate slots are taken?"""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from vibecut.analysis.candidates import candidate_observations, discover_candidates, observed_candidates
from vibecut.analysis.focus import parse_focus
from vibecut.analysis.plan import CandidateWindow, Observation
from vibecut.analysis.sampling import plan_sampling


def _window(number, view, start, end, origin="coverage"):
    return CandidateWindow(f"c{number:04d}", "pano", F(start), F(end), view,
                           origin, 0.3 if origin == "coverage" else 0.8)


def _scene(plan, clear, fair=()):
    return [Observation(f"s{i:02d}.{v.view_id}", t, v.view_id, (), "scene",
                        "good" if (t, v.view_id) in clear else
                        "acceptable" if (t, v.view_id) in fair else "poor", "static")
            for i, t in enumerate(plan.times) for v in plan.views]


def _offered(candidates, obs):
    lookup = {(o.view_id, o.time_rel): o for o in obs}
    return {(o.time_rel, o.view_id) for c in candidates for o in candidate_observations(c, lookup)}


def _choose(base, obs, plan, *, shift=True):
    result = observed_candidates(base, obs, plan, verified_fps=F(4), max_candidates=len(base),
                                 focus=parse_focus("风景优先") if shift else None)
    assert len(result) == len({c.candidate_id for c in result}) == len(base)
    assert {c.view_id for c in result} >= {c.view_id for c in base}
    before = {c.candidate_id: c for c in base}
    assert all(c == before[c.candidate_id] for c in result if c.candidate_id in before)
    assert {t for t, _ in _offered(base, obs)} <= {t for t, _ in _offered(result, obs)}
    return result


def test_only_repeated_motion_can_fund_a_missed_camera():
    plan = plan_sampling(F(24), samples=3, verified_fps=F(4))
    wanted = (F(12), "p+180")
    obs = _scene(plan, {wanted})
    base = (_window(1, "eq-90", 8, 16), _window(2, "p+180", 16, 24),
            _window(3, "eq-90", 10, 14, "motion"), _window(4, "eq+90", 2, 6, "motion"))
    result = _choose(base, obs, plan)
    assert _offered(result, obs) == _offered(base, obs) | {wanted}
    assert base[0] in result and base[2] not in result and base[3] in result
    assert result == _choose(base, list(reversed(obs)), plan)
    assert result == _choose(result, obs, plan)


@pytest.mark.parametrize("other", [
    _window(1, "eq-90", 8, 13),   # same image, but the action continues past the end
    _window(1, "eq-90", 0, 24),   # first and last summary images omit the middle
    _window(1, "eq+90", 8, 16),   # same time, another camera
])
def test_keep_motion_unless_both_time_interval_and_selector_evidence_survive(other):
    plan = plan_sampling(F(24), samples=3, verified_fps=F(4))
    obs = _scene(plan, {(12, "p+180")})
    base = (other, _window(2, "eq-90", 10, 14, "motion"))
    assert _choose(base, obs, plan) == base


@pytest.mark.parametrize("first", ["eq-90", "eq+90"])
def test_keep_the_action_at_its_camera_when_two_gaps_compete(first):
    plan = plan_sampling(F(24), samples=3, verified_fps=F(4))
    second = "eq+90" if first == "eq-90" else "eq-90"
    desired = {(F(4), first), (F(20), second)}
    obs = _scene(plan, desired)
    base = (_window(1, "eq-90", 8, 16), _window(2, "eq+90", 8, 16),
            _window(3, "eq-90", 10, 14, "motion"))
    result = _choose(base, obs, plan)
    assert _offered(result, obs) == desired | {(F(12), "eq-90")}
    assert any(c.view_id == "eq-90" and c.start_rel <= 10 and c.end_rel >= 14 for c in result)


def _crowded_panorama():
    plan = plan_sampling(F(312), samples=12, verified_fps=F(4))
    base = discover_candidates((), plan, source_id="pano")
    motion = tuple(_window(i + 15, "eq-150", t - 2, t + 2, "motion")
                   for i, t in enumerate(plan.times[2:]))
    return plan, base, motion


def test_tied_camera_can_free_the_last_witness_for_a_later_unique_shot():
    plan, base, motion = _crowded_panorama()
    # The two left polar cameras are the only witnesses at 39s. Spending
    # the upper one on 143s would strand the only useful view at 299s.
    clear = {(143, "p+090L"), (143, "p+090"), (299, "p-090L")}
    obs = _scene(plan, clear)
    initial = _offered(base + motion, obs)
    assert {v for t, v in initial if t == 39} == {"p+090L", "p-090L"}
    assert initial.isdisjoint(clear)
    result = _choose(base + motion, obs, plan)
    assert _offered(result, obs) & clear == {(143, "p+090"), (299, "p-090L")}
    assert set(motion) <= set(result)
    assert _choose(base + motion, list(reversed(obs)), plan) == result
    assert _choose(result, obs, plan) == result


def test_full_long_panorama_keeps_each_camera_and_every_unique_motion():
    plan, base, motion = _crowded_panorama()
    wanted = (F(143), "p+180")
    obs = _scene(plan, {wanted})
    assert _offered(base, obs).isdisjoint(_offered(motion, obs))
    assert len(base) == 14 and wanted not in _offered(base + motion, obs)
    result = _choose(base + motion, obs, plan)
    assert wanted in _offered(result, obs) and set(motion) <= set(result)
    assert len(result) == 24
    assert _offered(base + motion, obs) - _offered(result, obs) == {(F(273), "p+180")}


@pytest.mark.parametrize("hint,framing", [("strong", "unknown"), ("static", "primary")])
def test_poor_picture_can_still_be_the_only_action_or_subject_at_its_camera(hint, framing):
    plan, base, motion = _crowded_panorama()
    old = (F(273), "p+180")
    desired = (F(143), "p+180")
    obs = [replace(o, motion_hint=hint, person_framing=framing)
           if (o.time_rel, o.view_id) == old else o for o in _scene(plan, {desired})]
    candidates = base + motion
    assert old in _offered(candidates, obs) and desired not in _offered(candidates, obs)
    assert _choose(candidates, obs, plan) == candidates

    # A strong signal on a different camera at the same time must not
    # prevent the weak one from moving.
    other = min(v for t, v in _offered(candidates, obs) if t == old[0] and v != old[1])
    obs = [replace(o, motion_hint=hint, person_framing=framing)
           if (o.time_rel, o.view_id) == (old[0], other) else o for o in _scene(plan, {desired})]
    offered = _offered(_choose(candidates, obs, plan), obs)
    assert desired in offered and (old[0], other) in offered and old not in offered


@pytest.mark.parametrize(("text", "priority", "shift"), [
    ("风景优先，剪出4秒", None, True),
    ("优先风景，剪出 4 秒", None, True),
    ("请只保留沿途的风景", None, True),
    ("剪成12.5秒的风景短片", None, True),
    ("沿途风光", None, True),
    ("12秒以后的风光", None, False),
    ("风景优先", "person", False),
    ("第12秒的风景，剪出4秒", None, False),
    ("保留片头的风景", None, False),
    ("风景优先，不要山路", None, False),
    ("包含落日的风景", None, False),
    ("优先风景，拍下骑行", None, False),
    ("保留桥上的人", "scenery", False),
    ("12秒附近", "scenery", False),
    ("优先看灯塔", None, False),
])
def test_only_general_scenery_can_retime_a_weak_camera(text, priority, shift):
    plan = plan_sampling(F(24), samples=3, verified_fps=F(4))
    base = (_window(1, "p+180", 8, 16), _window(2, "eq-90", 8, 16))
    obs = _scene(plan, {(4, "p+180")})
    focus = parse_focus(text, priority=priority)
    chosen = observed_candidates(base, obs, plan, verified_fps=F(4), max_candidates=2, focus=focus)
    assert _offered(chosen, obs) == {(4 if shift else 12, "p+180"), (12, "eq-90")}


def test_no_loss_of_good_or_lone_evidence_and_no_change_when_quality_ties():
    plan = plan_sampling(F(24), samples=3, verified_fps=F(4))
    base = (_window(1, "p+180", 8, 16), _window(2, "eq-90", 8, 16))
    obs = _scene(plan, {(4, "p+180")})
    assert _choose(base, obs, plan, shift=False) == base
    assert _choose(base[:1], obs, plan) == base[:1]
    assert _choose(base, _scene(plan, set()), plan) == base
    for q in ("good", "acceptable"):
        existing = [replace(o, quality=q) if o.view_id == "p+180" and o.time_rel == 12
                    else o for o in obs]
        assert _choose(base, existing, plan) == base


def test_equal_quality_cameras_do_not_block_a_later_unique_view():
    plan = plan_sampling(F(24), samples=3, verified_fps=F(4))
    base = (_window(1, "eq+90", 8, 16), _window(2, "p+180", 8, 16),
            _window(3, "eq-90", 8, 16))
    # At 4s either camera works. At 20s only the first does. The last
    # camera keeps the original time, so both gaps can be filled.
    obs = _scene(plan, {(4, "eq+90"), (4, "p+180"), (20, "eq+90")})
    result = _choose(base, obs, plan)
    assert _offered(result, obs) == {(4, "p+180"), (20, "eq+90"), (12, "eq-90")}
    assert result == _choose(base, list(reversed(obs)), plan)


def test_reopening_a_full_set_does_not_trade_away_the_preserved_action():
    plan = plan_sampling(F(24), samples=3, verified_fps=F(4))
    base = (_window(1, "eq-90", 8, 16), _window(2, "eq+90", 8, 16),
            _window(3, "p+180", 8, 16), _window(4, "eq-90", 10, 14, "motion"))
    obs = _scene(plan, {(4, "eq+90"), (20, "eq-90")}, fair={(12, "eq+90")})
    result = _choose(base, obs, plan)
    assert (4, "eq+90") in _offered(result, obs) and base[0] in result
    assert _choose(result, obs, plan) == result


def _motion_at(plan, indices):
    from vibecut.analysis.features import SECTOR_COUNT, SampleFeatures

    features = tuple(SampleFeatures(i, t, (), (0.5,) * SECTOR_COUNT)
                     for i, t in enumerate(plan.times) if i in indices)
    base = discover_candidates(features, plan, source_id="pano")
    assert len(base) == 24
    return base


@pytest.mark.parametrize(("locked", "other", "earlier"), [
    ("p-090L", "p+090L", True),
    ("p+090L", "p-090L", False),
])
def test_dense_tied_endpoint_survives_an_unavailable_camera(locked, other, earlier):
    plan = plan_sampling(F(6), samples=12, verified_fps=F(4))
    base = _motion_at(plan, {1, 11})
    t = plan.times[6]
    clear = {(t, locked), (t, other)}
    if earlier:
        # This proposal also shows sample 6, but its old camera must
        # keep the action at sample 0. It cannot spend a slot.
        clear.add((plan.times[5], locked))
    obs = [replace(o, motion_hint="strong") if o.view_id == locked and o.time_rel == plan.times[0] else o
           for o in _scene(plan, clear)]
    assert _offered(base, obs).isdisjoint(clear)
    result = _choose(base, obs, plan)
    assert _offered(result, obs) & clear == {(t, other)}
    assert all(c in result for c in base if c.origin == "motion" or c.view_id == locked)
    assert _choose(base, list(reversed(obs)), plan) == result


def test_confirmed_clear_picture_can_witness_another_cameras_old_time():
    plan = plan_sampling(F(312), samples=12, verified_fps=F(4))
    base = _motion_at(plan, {5, 11})
    clear = {(F(13), "p+180"), (F(91), "eq-150")}
    obs = _scene(plan, clear)
    assert _offered(base, obs).isdisjoint(clear)
    result = _choose(base, obs, plan)
    assert clear <= _offered(result, obs)
    assert all(c in result for c in base if c.origin == "motion")
    assert _choose(result, obs, plan) == result


@pytest.mark.parametrize("witness", ["moved", "acceptable", "poor"])
def test_every_offered_endpoint_can_preserve_a_time_without_hiding_a_better_view(witness):
    plan = plan_sampling(F(6), samples=12, verified_fps=F(4))
    base = _motion_at(plan, {1, 11})
    t = plan.times
    clear = {(t[3], "eq+90")}
    fair = {(t[5], "p+090L"), (t[9], "p-090L")}
    if witness == "moved":
        # To allow sample 9, the earlier shot switches camera. Its new
        # two-image summary now witnesses both samples 5 and 6.
        fair = {(t[5], "p+090L"), (t[5], "p-090L"), (t[6], "p-090L"), (t[9], "p+090L")}
    elif witness == "acceptable":
        clear.update(fair | {(t[6], "eq-90")})
        fair = {(t[6], "p+090L")}
    obs = _scene(plan, clear, fair)
    # eq+90 can move to sample 3 once both its old samples 6 and 9
    # appear on another camera, even if that image is not the best.
    result = _choose(base, obs, plan)
    offered = _offered(result, obs)
    assert clear <= offered
    assert (t[6], "p-090L" if witness == "moved" else "p+090L") in offered
    assert all(c in result for c in base if c.origin == "motion")
    assert _choose(result, obs, plan) == result
    assert _choose(base, list(reversed(obs)), plan) == result


def test_tied_endpoints_can_split_between_cameras_to_make_room_for_unique_view():
    plan = plan_sampling(F(6), samples=12, verified_fps=F(4))
    base = _motion_at(plan, {1, 11})
    t = plan.times
    clear = {(t[3], "eq+90")}
    fair = {(t[5], "p-090L"), (t[5], "p+180"), (t[6], "p-090L"),
            (t[6], "p+090L"), (t[8], "p-090L")}
    obs = _scene(plan, clear, fair)
    # One shot can show samples 5 and 6, but that camera alone can show
    # sample 8. Two other cameras can cover 5 and 6 separately.
    result = _choose(base, obs, plan)
    offered = _offered(result, obs)
    assert clear <= offered
    assert {t[5], t[6], t[8]} <= {at for at, _ in offered & fair}
    assert all(c in result for c in base if c.origin == "motion")
    assert _choose(base, list(reversed(obs)), plan) == result
    assert _choose(result, obs, plan) == result


def test_saturated_long_plan_can_keep_all_old_times_amid_many_ties():
    plan = plan_sampling(F(312), samples=64, verified_fps=F(4))
    base = discover_candidates((), plan, source_id="pano")
    original = _offered(base, _scene(plan, set()))
    # At each instant most cameras have tied best pictures. The original
    # camera slots are all weak, but their original times are still needed.
    clear = {(t, v.view_id) for i, t in enumerate(plan.times) for j, v in enumerate(plan.views)
             if i % len(plan.views) != j} - original
    obs = _scene(plan, clear)
    result = _choose(base, obs, plan)
    usable = _offered(result, obs) & clear
    assert len({t for t, _ in usable}) == len(base)
    assert _choose(result, obs, plan) == result


@pytest.mark.parametrize("fps", [F(30000, 1001), F(25), F(30)])
def test_either_dense_endpoint_can_be_selected_on_the_project_clock(fps):
    from vibecut.analysis.frames import fit_frame_window

    plan = plan_sampling(F(348, 30), samples=12, verified_fps=F(30))
    base = _motion_at(plan, {1, 11})
    early, late = plan.times[:2]
    obs = _scene(plan, {(late, "p+180")}, {(early, "p+180")})
    result = observed_candidates(base, obs, plan, max_candidates=24, verified_fps=F(30),
                                 project_fps=fps, focus=parse_focus("风景优先"))
    assert len(result) == 24 and all(c in result for c in base if c.origin == "motion")
    new, = (c for c in result if c not in base)
    assert _offered([new], obs) == {(early, "p+180"), (late, "p+180")}
    for when in (early, late):
        for output in (F(30), fps):
            assert fit_frame_window(new.start_rel, new.end_rel, output, [when], F(30))
    if fps == 30:
        assert new.end_rel - new.start_rel == 1


def test_a_shortened_shared_window_must_still_show_the_only_good_picture():
    from vibecut.analysis.frames import fit_frame_window
    from vibecut.analysis.select import _clip_window

    rate = F(24000, 1001)
    plan = plan_sampling(264 / rate, samples=12, verified_fps=rate)
    base = _motion_at(plan, {1, 11})
    early, late = plan.times[:2]
    obs = _scene(plan, {(late, "p+180")}, {(early, "p+180")})
    result = observed_candidates(base, obs, plan, max_candidates=24, verified_fps=rate,
                                 project_fps=F(30), focus=parse_focus("风景优先"))
    new, = (c for c in result if c not in base)
    assert (late, "p+180") in _offered([new], obs)
    a, b = _clip_window(late - new.start_rel, F(1), new.end_rel - new.start_rel)
    for fps in (rate, F(30)):
        assert fit_frame_window(new.start_rel + a, new.start_rel + b, fps, [late], rate)


@pytest.mark.parametrize(("slots", "target", "cap"), [(24, F(26, 25), F(15)), (26, F(4), F(26, 25))])
def test_dense_endpoint_survives_the_requested_cut_between_minimum_and_full(slots, target, cap):
    from types import SimpleNamespace

    from vibecut.analysis.draft import _whole_frames
    from vibecut.analysis.plan import ModelSelection
    from vibecut.analysis.select import SelectionParams, build_selection_plan

    rate, fps = F(24), F(30000, 1001)
    plan = plan_sampling(276 / rate, samples=12, verified_fps=rate)
    base = _motion_at(plan, {1, 11})
    early, late = plan.times[:2]
    obs = _scene(plan, {(late, "p+180")}, {(early, "p+180")})
    focus = replace(parse_focus("风景优先"), target_duration_s=target)
    params = SelectionParams(max_segment_s=cap)
    result = observed_candidates(base, obs, plan, max_candidates=slots, verified_fps=rate,
                                 project_fps=fps, focus=focus, max_segment_s=cap)
    assert (late, "p+180") in _offered(result, obs)
    source = SimpleNamespace(video=SimpleNamespace(fps=rate))
    for shot in result:
        if (late, "p+180") not in _offered([shot], obs):
            continue
        selected = ModelSelection(shot.candidate_id, True, 1, 1, "clear",
                                  img_ids=("s01.p+180",), times_rel=(late,))
        cut, = build_selection_plan(result, (selected,), focus, plan.duration_s, params).segments
        assert cut.cut_out_rel - cut.cut_in_rel == min(target, cap)
        for clock in (rate, fps):
            left, right = _whole_frames(cut.cut_in_rel, cut.cut_out_rel, clock, [late], source)
            assert left <= late < right
