"""Explicit temporal requests and the evidence retained by the final clips."""

from fractions import Fraction as F

import pytest

from vibecut.analysis.coverage import coverage_report, resolve_coverage
from vibecut.analysis.plan import EvidenceRef, SegmentDraft, SelectionPlan


@pytest.mark.parametrize("text,expected", [
    ("开头、中段和结尾各选一段。排除全黑画面，剪出12秒。", "thirds"),
    ("不要黑场，前、中、后各来一段", "thirds"),
    ("用三个镜头覆盖首中尾", "thirds"),
    ("把全景剪成一分钟，均匀覆盖全程", "thirds"),
    ("开头一段，中间一段，结尾一段", "thirds"),
    ("片头、片中、片尾各挑一个镜头", "thirds"),
    ("开头，中间，结尾都要有", "thirds"),
    ("四个时刻各选一次，剪出16秒", "4"),
    ("四个时间点每个取一段", "4"),
    ("把这 4 个时间点分别保留一段", "4"),
    ("两个采样时刻各取一段", "2"),
    ("开头、中段、结尾各取4秒，剪成12秒", "thirds"),
    ("首中尾各四秒，合计十二秒", "thirds"),
    ("开场、中场、收尾分别保留三秒", "thirds"),
    ("从视频头中尾各剪4秒，总长12秒", "thirds"),
    ("十秒短片，首中尾各出现一次", "thirds"),
    ("四个时刻各留四秒，成片16秒", "4"),
    ("两个时间点各取两秒，共四秒", "2"),
    ("三个时刻各取1.5秒", "3"),
    ("四个时刻各只取四秒", "4"),
    ("两个时刻每个只取1.5秒，总时长3秒", "2"),
    ("首中尾各只留一秒，成片3秒", "thirds"),
    ("首中尾各取两秒太平均，只留最后一个时刻", None),
    ("请勿首中尾各挑4秒", None),
    ("四个时间点各有四秒画面，但只留最后一个时刻", None),
    ("四个时刻各四秒？不要。", None),
    ("四个时刻各四秒？不要", None),
    ("首中尾各保留两秒半不是我想要的", None),
    ("四个时刻各取两秒半，剪出十秒", "4"),
    ("开头中间结尾各取半秒", "thirds"),
    ("两个时刻各取四秒还是算了。", None),
    ("首中尾各取一段，还是算了", None),
    ("四个时刻各取一段，算了", None),
    ("首中尾各取一段，我不需要", None),
    ("首中尾各选一段，排除黑场", "thirds"),
    ("四个时刻各取一段，不要黑场", "4"),
    ("首中尾各取一段，不需要字幕", "thirds"),
    ("四个时刻各选一次我不需要了，剪出16秒", None),
    ("四个时刻各选一次，我不需要了，剪出16秒", None),
    ("四个时刻各选一次，还是不要，剪出16秒", None),
    ("首中尾各取一段，还是不要，剪出12秒", None),
    ("首中尾各取一段，我还是不需要了。", None),
    ("首中尾各取一段，不需要字幕，剪出12秒", "thirds"),
    ("四个时刻各选一次，还是不要片尾，剪出16秒", "4"),
    ("首中尾各取一段，不用加字幕，剪出12秒", "thirds"),
    ("首中尾各有2秒黑场，请去掉", None),
    ("首中尾各4秒左右的地方拍到了人", None),
    ("不要按四个时刻各取四秒，只保留最后一段", None),
    ("首中尾各留两秒不是我想要的", None),
    ("四个时刻各取两秒，算了，还是只要开头", None),
    ("只要结尾，前中后各取三秒太平均", None),
    ("只留最后一个时刻各角度两秒", None),
    ("开头中段结尾各4秒处有灯光", None),
    ("从第4个时刻各取两秒", None),
    ("四个镜头各取两秒", None),
    ("风景优先，剪四段", None),
    ("前四秒里只要最后一个时刻", None),
    ("首中尾各选一段太死板了，不要这样剪", None),
    ("不要开头、中间和结尾各选一段", None),
    ("别把四个时刻各选一次", None),
    ("四个时刻各取一次不要了", None),
    ("首中尾各一段不是我想要的", None),
    ("前中后各一段不合适", None),
    ("请特别注意覆盖首中尾", "thirds"),
    ("只保留开头中间结尾各一段", "thirds"),
    ("没必要覆盖全程", None),
    ("四个时刻各一段？不，只有最后好看", None),
    ("只要日落，不必覆盖首中尾", None),
    ("从14个时刻各选一次", None),
    ("第4个时刻各选一次", None),
    ("剪四个时刻中最精彩的一段", None),
    ("首中尾各选一段，四个时刻各选一次", None),
    ("只关注中间跑步的人，其他风景不重要", None),
])
def test_only_unambiguous_distribution_requests_activate_coverage(text, expected):
    assert resolve_coverage(text, "auto") == expected


def test_explicit_coverage_controls():
    assert resolve_coverage("给我一段风景", "thirds") == "thirds"
    assert resolve_coverage("覆盖首中尾", "focus") is None
    assert resolve_coverage("首中尾各一段", "5") == "5"
    assert resolve_coverage("首中尾各取一段，还是不要", "thirds") == "thirds"
    for invalid in ("1", "9", "end", "3.0", "02"):
        with pytest.raises(ValueError):
            resolve_coverage("海边", invalid)


def shot(name, left, right, *times):
    refs = tuple(EvidenceRef("c" + name, F(t), "view", name + str(i), "pano") for i, t in enumerate(times))
    return SegmentDraft(name, "pano", F(left), F(right), "view", "visible", refs, 0.8, 0.9)


def test_duration_can_be_met_without_reaching_the_middle():
    plan = SelectionPlan("complete", (shot("a", 11, 15, 13), shot("b", 37, 41, 39),
                                      shot("c", 297, 301, 299)), F(12), F(12))
    detail = coverage_report("thirds", F(312), plan)
    assert detail["status"] == "partial" and detail["covered"] == 2
    assert detail["missing"] == ["中段"] and "中段" in detail["message"]


def test_only_one_moment_per_shot_and_half_open_source_thirds():
    # First shot straddles a boundary. It can only count once, and the
    # second cut starts at a non-integral time before its middle evidence.
    a = shot("a", 0, F(7, 2), F(10, 3), 2, 2)
    b = shot("b", F(7, 2), 6, 4)
    c = shot("c", 6, 10, F(20, 3))
    plan = SelectionPlan("complete", (a, b, c), F(10), F(10))
    detail = coverage_report("thirds", F(10), plan)
    assert detail["status"] == "complete" and detail["covered"] == 3
    assert [row["time_rel"] for row in detail["matches"]] == ["2/1", "4/1", "20/3"]
    moments = coverage_report("4", F(10), plan)
    assert moments["covered"] == 3 and moments["status"] == "partial"
    assert "3/4" in moments["message"]


def test_two_references_in_one_segment_do_not_make_two_shots():
    plan = SelectionPlan("short", (shot("a", 0, 4, 1, 3),), F(8), F(4))
    assert coverage_report("2", F(5), plan)["covered"] == 1
    assert coverage_report("thirds", F(5), plan)["covered"] == 1


def test_sharing_time_selects_distinct_shots_before_filling_the_remaining_duration():
    from vibecut.analysis.coverage import choose_coverage

    # A single excellent wide window overlaps both of the shorter cuts.
    # Each alternative has already been checked against the sample it cites.
    offers = [
        (F(8), 0.99, (F(6), F(12), "wide")),
        (F(6), 0.80, (F(4), F(8), "start")),
        (F(10), 0.60, (F(8), F(12), "middle")),
        (F(10), 0.85, (F(8), F(12), "clear middle")),
        (F(22), 0.90, (F(20), F(24), "end")),
    ]
    selected = choose_coverage("thirds", F(24), 3, offers)
    assert [row[2] for row in selected] == ["start", "clear middle", "end"]
    assert len(choose_coverage("4", F(24), 4, offers)) == 3
    assert not choose_coverage("thirds", F(24), 0, offers)


def test_two_moments_can_be_in_the_same_third_but_cannot_make_two_thirds():
    from vibecut.analysis.coverage import choose_coverage

    offers = [(F(n), 0.8, (F(n - 1), F(n + 1))) for n in [2, 4, 6, 27]]
    assert len(choose_coverage("thirds", F(30), 3, offers)) == 2
    assert len(choose_coverage("4", F(30), 4, offers)) == 4
    assert len(choose_coverage("4", F(30), 2, offers)) == 2
    assert not choose_coverage("4", F(30), 4, [])


def test_separate_citations_from_one_recommendation_only_count_once():
    from dataclasses import replace

    first = shot("a", 0, 4, 1)
    second = shot("b", 4, 8, 5)
    same = replace(second.evidence[0], candidate_id=first.evidence[0].candidate_id)
    repeated = replace(second, evidence=(same,))
    plan = SelectionPlan("complete", (first, repeated), F(8), F(8))
    assert coverage_report("2", F(8), plan)["covered"] == 1
    # Another decision supports the first picture too. It is needed
    # there to let the long recommendation count towards the second.
    other = replace(first.evidence[0], candidate_id="alternative")
    first = replace(first, evidence=first.evidence + (other,))
    result = coverage_report("2", F(8), replace(plan, segments=(first, repeated)))
    assert [m["candidate_id"] for m in result["matches"]] == ["alternative", "ca"]


def test_multi_picture_recommendation_can_yield_to_an_overlapping_alternative():
    from vibecut.analysis.coverage import choose_coverage

    offers = [
        (F(2), 0.95, (F(0), F(4), "long")),
        (F(2), 0.80, (F(0), F(4), "alternative")),
        (F(9), 0.95, (F(7), F(11), "long")),
    ]
    result = choose_coverage("2", F(12), 2, offers, candidate_of=lambda cut: cut[2])
    assert [row[2] for row in result] == ["alternative", "long"]


def schedule(windows, target, duration, mode, *, rate=F(30), clock=F(30), person=False, observations=()):
    from vibecut.analysis.focus import parse_focus
    from vibecut.analysis.plan import CandidateWindow, ModelSelection
    from vibecut.analysis.select import build_selection_plan, plan_duration_at

    candidates, selections = [], []
    for i, (view, start, end, times, weight) in enumerate(windows):
        cid = f"c{i}"
        ids = tuple(f"{view}-{t}" for t in times)
        candidates.append(CandidateWindow(cid, "pano", F(start), F(end), view, "coverage", 0.6))
        selections.append(ModelSelection(cid, True, weight, 1.0, "clear", img_ids=ids, times_rel=tuple(map(F, times))))
    focus = parse_focus("剪出短片", priority="person" if person else "scenery", target_duration_s=F(target))
    plan = build_selection_plan(tuple(candidates), tuple(selections), focus, F(duration),
                                coverage_mode=mode, verified_fps=rate, project_fps=clock, observations=observations)
    assert plan.total_duration_s <= target
    assert all(a.cut_out_rel <= b.cut_in_rel for a, b in zip(plan.segments, plan.segments[1:]))
    if plan.segments:
        playable = plan_duration_at(plan, rate, clock)
        assert playable is not None and 0 < playable <= target
    return plan


def test_redistribute_duration_without_omitting_a_requested_third():
    windows = [("a", 0, 2, (1,), .95), ("b", 5, 11, (8,), .75), ("c", 12, 18, (15,), .85)]
    plan = schedule(windows, 12, 18, "thirds")
    assert plan.total_duration_s == 12
    assert coverage_report("thirds", F(18), plan)["covered"] == 3
    # A shorter target cannot hold three separate one-second shots.
    short = schedule(windows, 2, 18, "thirds")
    assert short.total_duration_s == 2 and coverage_report("thirds", F(18), short)["covered"] == 2


def test_keep_four_recommended_moments_within_sixteen_seconds():
    windows = [(str(i), 6 * i, 6 * i + 6, (6 * i + 3,), score)
               for i, score in enumerate([.60, .81, .81, .72])]
    normal = schedule(windows, 16, 24, None)
    covered = schedule(windows, 16, 24, "4")
    assert normal.total_duration_s == covered.total_duration_s == 16
    assert coverage_report("4", F(24), normal)["covered"] == 3
    assert [s.evidence[0].time_rel for s in covered.segments] == [3, 9, 15, 21]


@pytest.mark.parametrize("mode", ["thirds", "3"])
def test_keep_the_only_late_option_even_when_it_has_a_higher_early_score(mode):
    windows = [("a", 1, 6, (1, 5), 1.0),
               ("b", 1, 5, (1, 3), .8),
               ("c", 1, 5, (1, 3), .7),
               ("d", 1, 5, (1, 3), .6)]
    plan = schedule(windows, 3, 6, mode)
    assert plan.total_duration_s == 3
    assert [s.evidence[0].time_rel for s in plan.segments] == [1, 3, 5]
    assert {s.view_id for s in plan.segments} == {"a", "b", "c"}


def test_reserve_the_only_compatible_recommendations_for_the_last_two_moments():
    windows = [("a", 0, 8, (1, 3, 5, 7), .6),
               ("b", 0, 8, (3, 5), 1.0),
               ("c", 0, 8, (1, 3), .5),
               ("d", 0, 8, (3,), .4)]
    plan = schedule(windows, 8, 8, "4")
    assert [s.view_id for s in plan.segments] == ["c", "d", "b", "a"]
    assert plan.total_duration_s == 8


def test_duplicate_motion_and_coverage_windows_cannot_be_split_to_fill_a_count():
    from dataclasses import replace
    from vibecut.analysis.focus import parse_focus
    from vibecut.analysis.plan import CandidateWindow
    from vibecut.analysis.select import build_selection_plan
    from vibecut.analysis.service import _selections_from_meta

    candidates = tuple(CandidateWindow(cid, "pano", F(0), F(2), "eq-30", kind, .9)
                       for cid, kind in (("c0007", "coverage"), ("c0008", "motion")))
    evidence = {c.candidate_id: {"s00.eq-30": F(1, 3), "s02.eq-30": F(5, 3)} for c in candidates}
    decisions = [dict(candidate_id=cid, relevance=.9, confidence=1.0,
                      reason="clear", img_ids=list(images)) for cid, images in evidence.items()]
    selections = _selections_from_meta(decisions, candidates, evidence)
    assert len(selections) == 2
    plan = build_selection_plan(candidates, tuple(selections), parse_focus("风景2秒"), F(2),
                                verified_fps=F(30), coverage_mode="2")
    assert len(plan.segments) == 1 and plan.total_duration_s == 2
    assert coverage_report("2", F(2), plan)["covered"] == 1
    assert {r.candidate_id for r in plan.segments[0].evidence} == set(evidence)

    # Reporting must also handle an ordinary plan with two pieces of the same window.
    piece = plan.segments[0]
    left = replace(piece, cut_out_rel=F(1), evidence=tuple(r for r in piece.evidence if r.time_rel < 1))
    right = replace(piece, segment_id="seg002", cut_in_rel=F(1),
                    evidence=tuple(r for r in piece.evidence if r.time_rel >= 1))
    split = replace(plan, segments=(left, right))
    assert coverage_report("2", F(2), split, candidates)["covered"] == 1


def test_one_recommended_event_cannot_be_split_to_fill_a_moment_count():
    windows = [("a", 0, 8, (1, 3, 5, 7), .95)]
    plan = schedule(windows, 8, 16, "4")
    assert len(plan.segments) == 1 and plan.total_duration_s == 8
    others = [(str(i), 8 + 2 * i, 10 + 2 * i, (9 + 2 * i,), .7) for i in range(3)]
    alternatives = schedule(windows + others, 8, 16, "4")
    report = coverage_report("4", F(16), alternatives)
    assert report["covered"] == 4 and len({m["candidate_id"] for m in report["matches"]}) == 4


@pytest.mark.parametrize("rate,clock", [(F(5), F(5)), (F(24000, 1001), F(30000, 1001))])
def test_adjacent_evidence_keeps_displayed_frames_without_reusing_time(rate, clock):
    unit = round(rate) / rate
    moments = [i * unit + x / rate for i, x in enumerate([round(rate) - 1, 3, 2, 1])]
    windows = [(str(i), 0, unit * 4, (t,), .85) for i, t in enumerate(moments)]
    result = schedule(windows, 4 * unit, 4 * unit, "4", rate=rate, clock=clock)
    assert [cut.evidence[0].time_rel for cut in result.segments] == moments
    assert result.total_duration_s == 4 * unit
    changed = windows[:1] + [("other", 0, 4 * unit, (moments[0],), .99)] + windows[2:]
    repeated = schedule(changed, 4 * unit, 4 * unit, "4", rate=rate, clock=clock)
    assert coverage_report("4", 4 * unit, repeated)["covered"] == 3


def test_person_priority_never_uses_a_partial_evidence_frame_for_coverage():
    from vibecut.analysis.plan import Observation

    windows = [(view, t - 1, t + 1, (t,), .95) for view, t in zip("abc", (1, 5, 9))]
    images = [Observation(f"{view}-{t}", F(t), view, ("person",), "", "good", "static",
                          "partial" if view == "b" else "primary") for view, t in zip("abc", (1, 5, 9))]
    result = schedule(windows, 6, 10, "thirds", person=True, observations=images)
    assert [s.view_id for s in result.segments] == ["a", "c"]
    assert coverage_report("thirds", F(10), result)["missing"] == ["中段"]
