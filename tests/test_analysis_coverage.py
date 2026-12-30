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
