"""Focus parsing: Chinese text -> bounded fields (pure CPU)."""

import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vibecut.analysis.focus import FocusError, parse_focus


def test_person_priority_and_duration():
    f = parse_focus("人物优先，重点拍跳舞的人，不要夜市摊位，剪出45秒")
    assert f.priority == "person"
    assert f.person_weight > f.scenery_weight
    assert f.target_duration_s == Fraction(45)
    assert f.exclude_terms == ("夜市摊位",)
    assert "跳舞的人" in f.include_terms


def test_scenery_priority_minutes():
    f = parse_focus("风景优先，包含海边日落，排除游客，目标1分钟")
    assert f.priority == "scenery"
    assert f.scenery_weight > f.person_weight
    assert f.target_duration_s == Fraction(60)
    assert f.exclude_terms == ("游客",)


def test_spaced_preferences_preserve_names():
    focus = parse_focus("重点拍： 和平广场，排除 和平饭店")
    assert focus.include_terms == ("和平广场",)
    assert focus.exclude_terms == ("和平饭店",)


def test_empty_preference_stops_at_clause_boundary():
    focus = parse_focus("包含： ；排除：\t夜景")
    assert focus.include_terms == ()
    assert focus.exclude_terms == ("夜景",)


def test_explicit_args_win():
    f = parse_focus("人物优先 剪出45秒", priority="scenery", target_duration_s=Fraction(10))
    assert f.priority == "scenery"
    assert f.target_duration_s == Fraction(10)


def test_balanced_default_duration():
    f = parse_focus("随便看看")
    assert f.priority == "balanced"
    assert f.target_duration_s == Fraction(30)


def test_bounds_rejected():
    with pytest.raises(FocusError):
        parse_focus("")
    with pytest.raises(FocusError):
        parse_focus("x" * 501)
    with pytest.raises(FocusError):
        parse_focus("剪出0秒的片段")


def test_json_roundtrip_bounded():
    f = parse_focus("人物优先，不要广告牌")
    data = f.to_json()
    assert data["priority"] == "person"
    assert data["target_duration_s"] == "30/1"
    assert len(data["exclude_terms"]) <= 4


@pytest.mark.parametrize("text,expected", [
    ("原片有2小时5分30秒，只剪气球", 37),
    ("原片2小时15分钟，风景优先", 37),
    ("拍了一个小时零五分钟的全景，想看日落", 37),
    ("1小时30分钟的360全景，别拍人", 37),
    ("素材1h32min，保留人物", 37),
    ("第1小时05分钟到第1小时08分钟的雪山", 37),
    ("每隔一小时挑三秒", 37),
    ("每小时选10秒", 37),
    ("时长只有5秒的镜头不要", 37),
    ("原片长一个半小时，剪出12秒不要帆船", 12),
    ("每两小时选两秒，合计6秒", 6),
    ("成片0小时1分15秒", 75),
    ("剪成0.1小时", 360),
    ("每段2秒，优先风景，剪出4秒", 4),
    ("每段两秒，剪出两秒的短片", 2),
    ("每段2秒，剪出四秒", 4),
    ("三十分钟的原片，做成一分20秒", 80),
    ("每段分别保留2秒与3秒", 37),
    ("每段分别保留2秒和3秒，成片8秒", 8),
    ("剪成12秒的片头，只要风景", 12),
    ("做成10秒的片尾", 10),
    ("去掉10秒的片尾", 37),
    ("一分的短片", 60),
    ("两分的短片", 120),
    ("目标总时长20秒，日落两三秒，人物8秒", 20),
    ("日落2到3秒，人物8秒，目标总时长20秒", 20),
    ("目标总时长20秒，日落2秒或3秒，人物8秒", 20),
    ("前五秒不要，剪出一分半", 90),
    ("前五秒不要，优先风景", 37),
    ("前5秒和后3秒都不要", 37),
    ("最前面五秒、最后面三秒去掉", 37),
    ("前2秒与后4秒略过，成片6秒", 6),
    ("两个时刻分别保留一分和两秒", 37),
    ("开头和结尾分别保留一分、二分和三秒", 37),
    ("原片时长：00:30，成片时长：4秒", 4),
    ("每段时长：00:02，剪出4秒", 4),
    ("每段时长: 00:02，成片时长: 4秒", 4),
    ("原片时长 00:01:30，优先风景", 37),
    ("片头保留10秒或20秒，剪出30秒", 30),
    ("剪成10秒或十秒的片头", 10),
    ("每隔30秒挑选2秒", 37),
    ("每隔一分挑选两秒，风景优先", 37),
    ("每隔30秒挑选2秒，明确总时长6秒", 6),
    ("原片时长01:20，剪出12秒", 12),
    ("原片时长1分20秒，剪出12秒", 12),
    ("00:30处有人，剪出4秒", 4),
    ("每段控制在2秒或3秒，成片4秒", 4),
    ("最后面3秒也删掉", 37),
    ("原片时长：30分钟，剪出4秒", 4),
    ("每段时长: 2秒，成片时长：4秒", 4),
    ("原片长度：约2分钟，选风景", 37),
    ("两个时刻分别保留2秒和3秒", 37),
    ("分别留1秒、2秒与3秒，共6秒", 6),
    ("开头和结尾分别保留2秒和3秒", 37),
    ("成片时长：4秒，每段时长：2秒", 4),
    ("每段保留2秒，做成4秒的短片", 4),
    ("剪成两分零五秒", 125),
    ("剪出2分十秒", 130),
    ("成片十五秒，片尾只留2秒", 15),
    ("三十秒的短片", 30),
    ("缩到六百秒", 600),
    ("做成十二秒半的短片", Fraction(25, 2)),
    ("成片3秒半", Fraction(7, 2)),
    ("剪成三点五秒", Fraction(7, 2)),
    ("把30秒的短片剪成两秒", 2),
    ("三十分钟的全景视频，选出日落", 37),
    ("全景视频长三十分钟，风景优先", 37),
    ("三分钟的素材，第十二秒有日落", 37),
    ("十分喜欢三分法的构图", 37),
    ("有十分之一秒的闪光", 37),
    ("30分钟的全景原片，选出风景，剪出4秒", 4),
    ("日落12秒，人物8秒，目标总时长20秒", 20),
    ("总长30秒，每段4秒", 30),
    ("不要开头10秒，成片15秒", 15),
    ("第45秒看海，剪成 30 s", 30),
    ("原片10分钟，精简到20秒", 20),
    ("剪出1分30秒", 90),
    ("剪出 1 分钟 20.5 秒", Fraction(161, 2)),
    ("重点拍日落，1.5分钟", 90),
    ("1分05秒的短片", 65),
    ("每个镜头最多3秒，剪成1分半的短片", 90),
    ("每段最多3秒，成片半分钟", 30),
    ("去掉开头5秒和结尾3秒，做一个15秒的视频", 15),
    ("目标1分钟，成片60秒", 60),
    ("第10秒有人，目标12秒", 12),
    ("只保留最前面10秒", 10),
    ("10 分钟", 600),
    ("每段2秒", 37),
    ("每段保留两秒", 37),
    ("每段只要三秒", 37),
    ("首中尾都要两秒", 37),
    ("两个时间点都取三秒", 37),
    ("收尾都只留1.5秒", 37),
    ("四个时刻都保留半秒", 37),
    ("开头、中间、结尾每个取三秒", 37),
    ("开头，中间和结尾都留两秒，整片6秒", 6),
    ("每段分别保留2秒、3秒、7秒", 37),
    ("原片总共15分钟，每次选4秒", 37),
    ("四个时刻各取四秒", 37),
    ("每个镜头留三秒，首中尾各来一个镜头", 37),
    ("分别保留三秒", 37),
    ("每次最多 5 秒", 37),
    ("每段挑4秒，每个时刻只选一次", 37),
    ("两个时刻各取两秒，共四秒", 4),
    ("整体十二秒，开头三秒，中间和结尾各留四秒", 12),
    ("覆盖开头、中段和结尾，分别保留2秒、3秒、7秒，合计12秒", 12),
    ("原片一共15分钟，成片20秒", 20),
    ("原片三分钟，成片只需10秒", 10),
    ("全片十二秒，每段不超过四秒", 12),
    ("每段只留两秒，最后剪成10秒", 10),
    ("保留15秒", 15),
    ("每30秒抽一次", 37),
    ("第45秒有一辆车", 37),
    ("第1分30秒至1分45秒拍到了人", 37),
    ("选第10秒-20秒之间的片段", 37),
    ("每段2到3秒", 37),
    ("不要30到40秒", 37),
    ("开头5秒和结尾3秒去掉", 37),
    ("5分制里选4分以上的动作", 37),
    ("总长25秒，每段2-4秒", 25),
    ("输出16:9，剪出12秒", 12),
    ("每个镜头控制在3秒", 37),
    ("不要前10秒和最后5秒", 37),
    ("剪出9:16的短片", 37),
    ("不要开头10秒", 37),
    ("18分钟原片", 37),
    ("30分钟的全景原片，重点是日落", 37),
    ("5分钟的360全景素材，优先人物", 37),
    ("每个镜头至少4秒", 37),
    ("去掉开头和结尾各10秒", 37),
    ("两段各2秒", 37),
    ("每个镜头大概2秒", 37),
    ("人像优先，原片长 20 分钟", 37),
])
def test_output_duration_distinguishes_total_from_source_and_shot_times(text, expected):
    spec = parse_focus(text, default_duration_s=Fraction(37))
    assert spec.target_duration_s == expected
    assert spec.text == text


@pytest.mark.parametrize("text", [
    "目标总时长一小时", "剪出半小时", "成片1个半小时", "做成1h05min",
    "成片1分钟，片长90秒", "剪出15秒，成片20秒", "风景，10秒或20秒", "剪出-2秒",
    "剪出10秒-20秒", "目标10秒–20秒", "剪成10秒或是12秒", "目标 10 / 20 秒",
    "压缩为15–30s", "剪出10秒，或者20秒", "请剪出 00:12 的成片，开头5秒要美",
    "目标1:20，包含花絮", "剪成 00:01:30",
    "剪成10秒或20秒的片头", "做成两秒或四秒的片尾", "做成一分或两分的片头",
    "成片时长:00:04", "成片时长：00:04",
    "控制在10秒或20秒", "剪成10秒或20秒的短片，人物3秒",
    "剪出10分01秒", "原片长5分钟，成片0秒",
    "剪出10秒或20秒", "10秒或20秒的短片", "一分或两分的短片", "片长两三秒，成片四秒",
    "剪成十一分钟", "十到二十秒的短片", "剪出两三秒", "目标四秒，成片6秒",
    "首中尾各取4秒，合计用时10秒，成片十二秒",
    "片长15秒，合计十二秒", "共四秒，成片六秒", "整体20秒，全片10秒",
    "剪出零秒", "剪出六百零一秒", "剪出负五秒", "做成十几秒的成片",
    "目标 10 到 20 秒", "剪出 00:30 的短片", "剪出.5秒", "目标−5秒",
])
def test_ambiguous_or_invalid_target_can_be_overridden(text):
    with pytest.raises(FocusError, match="--target-duration"):
        parse_focus(text)
    spec = parse_focus(text, target_duration_s=Fraction(19, 2), priority="scenery")
    assert spec.target_duration_s == Fraction(19, 2)
    assert spec.priority == "scenery"
    assert spec.text == text
