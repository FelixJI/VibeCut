"""A named subject must be visible in the image being offered to selection."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from vibecut.analysis.candidates import candidate_observations
from vibecut.analysis.focus import excludes_people, parse_focus
from vibecut.analysis.plan import CandidateWindow, Observation
from vibecut.analysis.sampling import plan_sampling
from vibecut.analysis.subjects import subject_evidence
from vibecut.analysis.subject_views import subject_candidates


def picture(key, *subjects, scene="清晰", quality="good", at=F(1), view=None):
    return Observation(key, at, view or key, subjects, scene, quality, "static", "absent")


@pytest.mark.parametrize("request_text, expected", [
    ("只保留海面上的帆船", "abc"),
    ("只要海面上银色的帆船", "ac"),
    ("找海面上的绿色帆船", ""),
    ("要帆船不要灯塔", "ab"),
    ("别拍灯塔只保留帆船", "ab"),
    ("只留帆船，灯塔也去掉", "ab"),
    ("帆船和灯塔同框", "c"),
    ("同时拍到灯塔与帆船", "c"),
    ("找帆船和灯塔一同入镜的片段", "c"),
    ("请保留帆船和纸鸢，必须同框", ""),
    ("优先拍风景", ""),
    ("不要帆船", ""),
])
def test_subject_evidence_is_local_and_independent_of_observation_order(request_text, expected):
    rows = [
        picture("a", "银色帆船", "海面"),
        picture("b", "蓝色帆船"),
        picture("c", "银色帆船", "灯塔"),
        picture("d", "灯塔"),
        picture("e", "灯塔", "帆船局部"),
        picture("f", "银色帆船", quality="acceptable"),
        picture("g", "海面", scene="中央银色帆船"),
    ]
    focus = parse_focus(request_text)
    evidence = subject_evidence(focus, rows)
    assert set(evidence) == set(expected)
    assert evidence == subject_evidence(focus, rows[::-1])
    assert not subject_evidence(parse_focus(request_text, priority="person"), rows)


def test_only_confirmed_detail_can_support_a_short_name_and_partial_views_still_count_as_exclusions():
    rows = [
        picture("front", "紫色水上飞机带白标志", scene="中央紫色水上飞机，远处雪山"),
        picture("back", "紫色水上飞机", scene="中央雪山，远处紫色水上飞机"),
        picture("missing", "紫色水上飞机", scene="未见水上飞机"),
        picture("uncertain", "紫色水上飞机带白标志", scene="晴朗"),
        picture("clear", "雪山"),
        picture("edge", "雪山", "紫色水上飞机局部"),
        picture("different", "雪山", "银色水上飞机"),
    ]

    def offered(text):
        return set(subject_evidence(parse_focus(text), rows))

    assert offered("找紫色水上飞机") == {"front"}
    assert not offered("只要飞机")
    assert offered("保留雪山，避开水上飞机") == {"clear"}
    assert offered("保留雪山，不要紫色水上飞机") == {"clear", "different"}
    assert not offered("保留水上飞机和雪山同框，排除银色水上飞机")


def test_separate_views_or_an_absent_label_cannot_establish_cooccurrence():
    rows = [picture("left", "木屋"), picture("right", "瀑布"),
            picture("false", "瀑布", "木屋", scene="有瀑布，未见木屋")]
    assert not subject_evidence(parse_focus("同一画面中要有木屋和瀑布"), rows)


def crowded():
    plan = plan_sampling(F(24), samples=3, verified_fps=F(5))
    x, y, z = plan.times
    a, b = [view.view_id for view in plan.views[:2]]
    rows = [
        picture("old", "山脊", view=a, at=x),
        picture("same-time", "山坡", view=b, at=x),
        picture("middle", "湖面", view=b, at=y),
        picture("end", "草原", view=b, at=z),
        picture("target", "橘色纸鸢", view=a, at=y),
        picture("also", "橘色纸鸢", view=a, at=z),
    ]
    windows = tuple(CandidateWindow(f"c{i:04d}", "tour", o.time_rel - 2, o.time_rel + 2,
                                    o.view_id, "coverage", 0.3) for i, o in enumerate(rows[:4], 1))
    return plan, rows, windows


def choose(plan, rows, base, slots=0, original=None):
    focus = parse_focus("剪出12秒，找纸鸢")
    return subject_candidates(
        base, rows, plan, focus, subject_evidence(focus, rows),
        original_candidates=base if original is None else original,
        max_candidates=len(base) + slots, verified_fps=F(5), min_take_s=F(1),
    )


def test_move_a_redundant_view_without_losing_a_direction_or_sample_time():
    plan, rows, base = crowded()
    result = choose(plan, rows, base)
    assert result == choose(plan, rows[::-1], base)
    assert len(result) == 4 and len({c.candidate_id for c in result}) == 4
    assert result[:3] == base[1:] and result[3].candidate_id == "c0005"
    assert {c.view_id for c in result} == {c.view_id for c in base}
    index = {(o.view_id, o.time_rel): o for o in rows}
    assert {o.time_rel for c in result for o in candidate_observations(c, index)} == set(plan.times)
    assert candidate_observations(result[-1], index) == [rows[-2]]
    more = choose(plan, rows, base, slots=2)
    assert more[:4] == base
    assert [candidate_observations(c, index) for c in more[4:]] == [[rows[-2]], [rows[-1]]]


@pytest.mark.parametrize("bound", ["action", "person", "only-time", "other-source", "covered-action", "quality", "downgrade"])
def test_no_trade_when_evidence_or_source_would_be_lost(bound):
    plan, rows, base = crowded()
    original = base
    if bound == "action":
        rows[0] = replace(rows[0], motion_hint="strong")
    if bound == "person":
        rows[0] = replace(rows[0], person_framing="primary")
    if bound == "only-time":
        rows.pop(1)
    if bound == "other-source":
        base = (replace(base[0], source_id="other"), *base[1:])
    if bound == "covered-action":
        original += (replace(base[0], candidate_id="c0007", origin="motion"),)
    if bound == "downgrade":
        rows[1] = replace(rows[1], quality="poor")
    if bound == "quality":
        rows[-2:] = [replace(o, quality="poor") for o in rows[-2:]]
    assert choose(plan, rows, base, original=original) == base


def test_replacing_a_redundant_action_keeps_its_original_witness_and_protects_its_cover():
    plan, rows, base = crowded()
    base += (replace(base[0], candidate_id="c0005", origin="motion"),)
    # Only the duplicate motion slot can move. Its covering camera must stay.
    targets = [replace(o, view_id=plan.views[-1].view_id) for o in rows[-2:]]
    result = choose(plan, rows[:-2] + targets, base)
    assert result[:4] == base[:4] and result[4].candidate_id == "c0006"
    assert result[4].view_id == targets[0].view_id


@pytest.mark.parametrize("text", [
    "想同时看到帆船和热气球，不要有人",
    "排除人物，给我红色热气球",
    "找旋转木马，不想看到演员",
    "只要空舞台",
])
def test_excluded_people_and_word_fragments_do_not_force_person_only_selection(text):
    assert parse_focus(text).priority != "person"
    assert parse_focus(text, priority="person").priority == "person"


@pytest.mark.parametrize("text", [
    "不要错过演员", "街头表演", "跳舞的朋友", "不要孩子，只拍舞者", "独舞",
    "请识别舞者", "请识别人物，保留他们清晰入镜的片段", "剪出告别舞片段",
    "请识别有人的画面", "分别给演员和舞者一个镜头",
    "请辨别有人的画面，保留他们清晰入镜的片段", "请甄别有人的画面，保留他们清晰入镜的片段",
    "请分别让演员入镜", "请识别让人物入镜的画面", "分别拍人物",
    "请保留导演分别让演员入镜的片段", "请保留导演分别拍人物的片段",
    "请剪出独舞的片段", "剪出独舞片段", "剪出街舞比赛", "双人舞的片段", "只保留街舞的精彩片段", "保留民族舞的镜头",
])
def test_performers_still_use_person_framing(text):
    focus = parse_focus(text)
    assert focus.priority == "person"
    assert "人物" not in focus.exclude_terms


@pytest.mark.parametrize("text", [
    "不要裁掉人物的头，保留完整构图", "不要剪掉人物，保留他们完整入镜的片段",
    "不要让人物出画，保留完整构图", "避免人物被裁切", "不要拍到人物的一半",
    "别让人物出框", "尽量别让人物的头被裁掉", "不要让人物只露一半",
    "不要把人物的腿裁掉", "不要把人物的手臂剪掉",
    "不要人物被遮挡", "避免人物被挡住",
    "不要把人物挡住", "不要把人物的脸挡住", "避免将人物遮挡",
    "别剪去演员", "请勿删掉舞者", "不要把人物剪掉", "请不要让人物被裁掉", "不要把人物的头裁掉",
])
def test_negating_removal_keeps_person_framing(text):
    focus = parse_focus(text)
    assert focus.text == text and focus.priority == "person"
    assert not focus.exclude_terms and not excludes_people(text)


@pytest.mark.parametrize("framing", [
    "不要裁掉人物的头", "不要剪掉人物", "不要把人物剪掉",
    "不要让人物出画", "避免人物被裁切", "不要拍到人物的一半",
    "不要把人物的腿裁掉", "不要把人物的手臂剪掉", "不要人物被遮挡", "避免人物被挡住",
    "不要把人物挡住", "不要把人物的脸挡住", "避免将人物遮挡",
])
def test_framing_constraint_preserves_the_adjacent_subject(framing):
    rows = [picture("a", "黄色帆船"), replace(picture("b", "黄色帆船"), person_framing="primary"),
            replace(picture("c", "人物"), person_framing="primary")]
    for sep in ("", "，"):
        for text in ("找湖上黄色帆船" + sep + framing, framing + sep + "找湖上黄色帆船"):
            assert set(subject_evidence(parse_focus(text), rows)) == {"a", "b"}
    for instruction in ("只留", "只拍"):
        focus = parse_focus(framing + instruction + "湖上黄色帆船")
        assert set(subject_evidence(focus, rows)) == {"a", "b"}


@pytest.mark.parametrize("framing", [
    "不要把人物挡住", "不要把人物的脸挡住", "不要将人物的脸遮挡",
    "不要把人物挡住就好", "不要把人物的脸挡住即可",
])
def test_blocking_constraint_keeps_the_person_and_the_next_exclusion(framing):
    sail = replace(picture("a", "黄色帆船"), person_framing="primary")
    rows = [sail, picture("b", "热气球"), picture("c", "黄色帆船", "热气球")]
    prefix = "只保留湖上黄色帆船，" + framing
    assert set(subject_evidence(parse_focus(prefix), [sail])) == {"a"}
    for sep in ("，", "\n", " ", ""):
        focus = parse_focus(prefix + sep + "排除热气球")
        assert focus.exclude_terms == ("热气球",)
        assert set(subject_evidence(focus, rows)) == {"a"}


@pytest.mark.parametrize("verb", ["遮挡", "挡住"])
def test_a_person_blocking_another_subject_does_not_nominate_that_subject(verb):
    rows = [picture("a", "黄色帆船"), replace(picture("b", "热气球"), person_framing="primary"),
            replace(picture("c", "黄色帆船", "热气球"), person_framing="primary")]
    for instruction in (
        f"不要人物{verb}热气球的镜头", f"不要让人物{verb}热气球的镜头",
        f"不要把人物{verb}热气球的镜头留下", f"不要将人物{verb}热气球的画面保留",
        f"不要将人物的脸{verb}热气球的镜头留下",
    ):
        focus = parse_focus("只保留湖上黄色帆船，" + instruction)
        assert focus.priority != "person"
        assert set(subject_evidence(focus, rows)) == {"a"}


@pytest.mark.parametrize("exclude", ["请勿拍空中的热气球", "请勿拍热气球", "勿拍热气球"])
def test_negative_request_after_framing_excludes_single_and_joint_views(exclude):
    rows = [replace(picture("sail", "黄色帆船"), person_framing="primary"),
            picture("other", "热气球"), picture("both", "黄色帆船", "热气球")]
    for framing in ("，不要把人物挡住", "，", ""):
        focus = parse_focus("只保留湖上黄色帆船" + framing + exclude)
        assert set(subject_evidence(focus, rows)) == {"sail"}


def test_protecting_people_does_not_veto_a_subject_or_clear_another_exclusion():
    rows = [replace(picture("a", "纸鸢"), person_framing="primary"),
            replace(picture("b", "纸鸢", "风车"), person_framing="primary")]
    focus = parse_focus("保留纸鸢，不要剪掉人物，不要风车", priority="balanced")
    assert set(subject_evidence(focus, rows)) == {"a"}


@pytest.mark.parametrize("verb, subject, command", [
    ("只要", "旋转木马", "别让人物入镜"), ("只要", "旋转木马", "别拍人物"),
    ("拍", "旋转木马", "别让人物入镜"), ("找", "旋转木马", "别拍人物"),
    ("找", "旋转木马", "别让人物入镜"), ("只要", "街区", "别拍人物"), ("保留", "广告", "别让人物入镜"),
])
def test_unpunctuated_switch_keeps_the_subject_and_the_exclusion(verb, subject, command):
    rows = [replace(picture(str(i), subject), person_framing=role)
            for i, role in enumerate(("primary", "absent"))]
    focus = parse_focus(verb + subject + command)
    assert focus.priority != "person"
    assert set(subject_evidence(focus, rows)) == {"1"}


@pytest.mark.parametrize("exclude", [
    "不要有人", "不要有人物", "避开人物", "不要出现人物", "排除行人", "剪去人物",
    "请不要拍人物", "不需要人物", "不要包含人物", "不要包括人物", "请勿拍摄人物",
    "尽量别出现人物", "最好别有人", "尽可能别再让人物入镜", "最好别包含人物",
    "裁掉人物", "剪掉人物", "删掉人物", "去掉人物",
    "不要让人物出镜", "不要让人物入画", "避免人物出现", "不要拍到人物",
    "不含人物", "请避开人物", "请剪去人物", "不要人物入镜", "别让行人出镜", "别让人物入镜",
    "不要让人物入镜", "请不要让人物入镜", "别让任何人物出镜", "不要再出现人物", "不要拍到其他人",
    "不要让画面里出现人物", "不出现人物", "不要把人物拍进去", "人物不要入镜", "人物也去掉",
])
def test_people_not_named_in_subjects_can_still_contradict_an_exclusion(exclude):
    rows = [replace(picture(str(i), "旋转木马"), person_framing=role)
            for i, role in enumerate(("primary", "secondary", "partial", "absent"))]
    focus = parse_focus("只要旋转木马，" + exclude)
    assert focus.priority != "person"
    assert set(subject_evidence(focus, rows)) == {"3"}
    assert set(subject_evidence(parse_focus("只要旋转木马"), rows)) == set("0123")


@pytest.mark.parametrize("negative", ["不需要", "不要包含", "不要包括", "不要重点拍", "不需要再包含", "尽量别包含"])
@pytest.mark.parametrize("subject", ["人物", "风筝"])
def test_negated_requests_never_set_an_affirmative_model_hint(negative, subject):
    text = f"包含纸鸢，{negative}{subject}，需要灯塔"
    focus = parse_focus(text)
    payload = focus.prompt_identity()
    assert set(payload["include_terms"]) == {"纸鸢", "灯塔"}
    assert payload["text"] == text
    assert focus.priority != "person"


def test_literal_negative_character_in_an_observed_name():
    assert set(subject_evidence(parse_focus("保留勿忘我"), [picture("flower", "勿忘我")])) == {"flower"}
    rows = [picture("device", "无人机"), picture("operator", "飞手")]
    assert set(subject_evidence(parse_focus("只要无人机，避开飞手"), rows)) == {"device"}
    focus = parse_focus("只保留湖上黄色帆船，不要把人物挡住无人机的镜头留下")
    assert set(subject_evidence(focus, [*rows, picture("boat", "黄色帆船")])) == {"boat"}


@pytest.mark.parametrize("remove", ["剪去", "剪掉", "裁掉", "裁去", "剪除", "删去"])
def test_removing_a_named_subject_does_not_nominate_it(remove):
    rows = [picture("x", "帆船"), picture("y", "灯塔"), picture("z", "帆船", "灯塔")]
    focus = parse_focus("只要灯塔，" + remove + "帆船")
    assert not subject_evidence(focus, rows[:1])
    assert set(subject_evidence(focus, rows)) == {"y"}


@pytest.mark.parametrize("prompt, label", [
    ("只要红色热气球", "气球"),
    ("只要红色热气球", "热气球"),
    ("剪出山地自行车片段", "自行车"),
    ("想看水上飞机", "飞机"),
    ("只要大型水上飞机", "飞机"),
    ("只要小型水下机器人", "机器人"),
    ("只要电动水上摩托", "摩托"),
    ("保留热气球的画面", "气球"),
    ("找红色的风筝", "蓝色风筝"),
])
def test_missing_compound_or_colour_cannot_be_evidenced_by_a_substring(prompt, label):
    assert not subject_evidence(parse_focus(prompt), [picture("only", label, scene="蓝色玩具气球")])


def test_keep_an_existing_lower_quality_subject_when_another_direction_can_move():
    plan, rows, base = crowded()
    rows[0] = replace(rows[0], subjects=("橘色纸鸢",), quality="acceptable")
    # Both cameras can show the second moment. Only one can move without
    # giving up the first. The third direction keeps the other sample times.
    direction = plan.views[2].view_id
    rows[2:4] = [replace(o, view_id=direction) for o in rows[2:4]]
    base = (*base[:2], *(replace(c, view_id=direction) for c in base[2:]))
    rows[5] = replace(rows[4], img_id="z-alt", view_id=rows[1].view_id)
    result = choose(plan, rows, base)
    index = {(o.view_id, o.time_rel): o for o in rows}
    sent = [o for c in result for o in candidate_observations(c, index)]
    assert {o.img_id for o in sent} >= {"old", "z-alt"}
    assert {o.time_rel for o in sent} == set(plan.times)
    assert {c.view_id for c in base} == {c.view_id for c in result}
    assert len(base) == len(result)


@pytest.mark.parametrize("first, fallback, movable", [
    ("good", "poor", False),
    ("good", "acceptable", False),
    ("acceptable", "poor", False),
    ("good", "good", True),
    ("acceptable", "good", True),
])
def test_keep_best_offered_subject_at_each_time(first, fallback, movable):
    plan, rows, base = crowded()
    rows[:2] = [replace(o, subjects=("纸鸢",), quality=q)
                for o, q in zip(rows[:2], (first, fallback), strict=True)]
    rows[4:] = [replace(rows[4], subjects=("纸鸢",))]
    # A redundant action can make room without weakening the original evidence.
    action = replace(base[2], candidate_id="c0005", origin="motion")
    result = choose(plan, rows, (*base, action))
    assert (base[0] not in result) == movable
    assert (action in result) == movable
    assert all(c in result for c in base[1:])
    assert len(result) == 5
    assert any(c.view_id == rows[4].view_id and c not in base for c in result)


def test_compare_only_visible_times_and_separate_cached_requests(tmp_path):
    import threading
    from types import SimpleNamespace

    from vibecut.analysis.plan import MeteringReport
    from vibecut.analysis.service import AnalysisConfig, _select
    from vibecut.core.cache import Cache

    sampling = plan_sampling(F(24), samples=4)
    view = sampling.views[0].view_id
    t, u, v = sampling.times[:3]
    rows = [picture(name, "云杉", at=at, view=view) for name, at in zip("abc", (t, u, v))]
    windows = tuple(CandidateWindow(str(i), "source", at - 1, at + 1, view, "coverage", 0.3)
                    for i, at in enumerate((t, t, v)))
    recorded = []

    class Client:
        model_id = "fixture"

        def origin(self, endpoint):
            return {"endpoint": endpoint, "key": self.model_id, "variant": None}

        def select(self, focus, payload, ranges, **kwargs):
            recorded.append((bool(focus.get("compare_subject_times")),
                             [o["img_id"] for c in payload for o in c["observed"]]))
            return [], [], []

    source = SimpleNamespace(content_fingerprint="fixture", video=SimpleNamespace(fps=F(30)))
    asset = SimpleNamespace(asset_id="fixture")
    cache = Cache(tmp_path)
    for ids in [(), ("a", "b"), ("a", "b", "c"), ("a", "c"), ()]:
        _select(source, asset, cache, Client(), AnalysisConfig(), parse_focus("只要云杉"),
                windows, rows, sampling, MeteringReport(), threading.Event(), None,
                lambda stage, **data: None, subject_images=ids)
    assert recorded == [(False, ["a", "a", "c"]), (True, ["a", "a", "c"])]
