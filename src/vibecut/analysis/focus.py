"""Chinese focus text -> bounded focus fields (task #5).

Deterministic rule-based conversion (no model inference): topic weights,
include/exclude preferences, target duration. All outputs are bounded so a
hostile/overlong focus can never blow up prompts or budgets. 人优先/风景优先
are explicit; visible-target terms stay short strings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

MAX_FOCUS_TEXT = 500
MAX_TERMS = 4
MAX_TERM_LEN = 16
# Match a source position such as 第1小时5分30秒 as one mention, too.
_HAN_DIGITS = str.maketrans("零〇一二两三四五六七八九", "001223456789")
_NUMBER = r"(?:\d*\.\d+|(?:\d+|[零〇一二两三四五六七八九十百千万几]+)(?:点[零〇一二三四五六七八九\d]+)?|半)"
_HOUR_UNIT = r"(?:个半小时|个?小时|[hH](?![A-Za-z]))"
_MINUTE_UNIT = r"(?:分[多来]?钟|min(?![A-Za-z])|分(?!辨|制|之|以[上下]))"
_SECONDS = r"(?:秒钟?(?:\s*半)?|[sS](?![A-Za-z]))"
_LINK = r"(?:[，,]?(?:或[者是]?|还是)|至|到|[-−－–—~～/])"
_RANGE = re.compile(_LINK)
_DURATION_RE = re.compile(
    r"(?P<clock>(?<!\d)(?<!\d:)\d{1,2}:\d{2}(?::\d{2})?(?![\d:]))|"
    r"(?P<negative>[-−－负]\s*)?"
    rf"(?P<range_start>{_NUMBER}\s*{_LINK}\s*)?"
    rf"(?:(?P<hours>{_NUMBER})\s*(?P<hour_unit>{_HOUR_UNIT})"
    rf"(?:\s*(?P<hour_minutes>{_NUMBER})\s*{_MINUTE_UNIT})?"
    rf"(?:\s*(?P<hour_seconds>{_NUMBER})\s*{_SECONDS})?"
    rf"|(?P<minutes>{_NUMBER})\s*(?P<unit>{_MINUTE_UNIT})"
    rf"(?:\s*(?:(?P<extra>{_NUMBER})\s*{_SECONDS}|(?P<half>半)))?"
    rf"|(?P<seconds>{_NUMBER})\s*{_SECONDS})"
)
# Only nearby qualifiers count. Do not let e.g. "原片" apply to a later total.
_TAKE = r"只?(?:要|保留|留|选取|挑选|取|挑|剪|截取|选|来)"
_EDGE = ("前", "后", "前面", "后面")
_NEXT_PART = re.compile(r"(?:和|及|与|、)(?:开头|结尾|最?[前后]面?)")
_LOCAL_BEFORE = re.compile(
    r"(?:(?:原片|原始?视频|全景视频|片源|素材|拍了|拍摄了|录了)(?:总共|一共|合计|共)?|"
    r"(?:(?:每(?:隔|小时|个?镜头|个?片段|段|次|个时刻|个|部分)?|各自?|分别|镜头|开头|开始|中间|结尾|片头|片尾)都?"
    r"|(?:尾|后|时刻|时间点)都)"
    rf"(?:{_TAKE})?|第|"
    r"(?:不要|去掉|排除|跳过|删掉)(?:片头|片尾)?(?:开头|结尾|最?[前后]面?)?)"
    r"的?(?:总?时长|长度|总?长)?(?:是|有|为|控制在|最多|最少|至少|至多|不要超过|别超过|不超过)?[:：]?(?:大概|大约|约)?$"
)
_LOCAL_AFTER = re.compile(
    r"^长?的?(?:360°?)?(?:全景)?(?:原片|原始?视频|片源|(?:视频)?素材|片头|片尾|(?:短片|短?视频)(?:剪|压缩|精简|缩))"
    r"|^(?:处|时有|出现|出场)|^的?(?:镜头|片段)(?:略过|跳过|去掉|删掉|不要)"
)
_TOTAL_BEFORE = re.compile(
    r"(?:目标|成片|总共|一共|合计(?:用时)?|共|整体|整片|全片|输出|总?时长|总长|片长|"
    r"剪(?:辑)?[成为出个]|(?:压缩|浓缩|精简|缩)[成为到]|做成|控制在)"
    r"的?(?:总?时长|长度|总?长)?(?:只?需(?:要)?|只?要|是|为|:|：)?(?:大约|约)?$"
)
_TOTAL_AFTER = re.compile(r"^的?(?:成片|短片|短视频)")
_SPLIT_RE = re.compile(r"[，,。.、;；\s]+")

_PERSON_TERMS = ("人物", "人们", "有人", "人像", "人物优先", "舞者", "演员", "表演", "跳舞", "舞", "脸", "面孔", "身影",
                 "小孩", "孩子", "朋友", "同伴", "说话", "唱歌", "讲话", "走动的人", "玩家")
_SCENERY_TERMS = ("风景", "景色", "景", "山水", "山", "天空", "云", "云海", "海", "湖", "日落", "夕阳", "日出", "朝霞",
                  "晚霞", "建筑", "城市", "夜景", "星空", "银河", "雪", "花", "树", "森林", "草原", "海边")
_ACTION_TERMS = ("运动", "动作", "跳", "跑", "奔跑", "滑", "滑雪", "滑板", "冲浪", "骑行", "驾驶", "飞", "飞行")
# A following verb cannot disambiguate 尽量别有人 from 辨别有人的画面.
# Require a clause boundary or an explicit modifier for imperative 别.
_DONT = r"(?:(?<!\w)|请|千万|一定|务必|尽量|尽可能|最好|还是|可|切记|记得|注意|但|也|都|就|(?:镜头|画面)[中里]?)别"
# A new camera instruction can follow its subject without punctuation,
# regardless of the verb that introduced that subject. Keep lexical 别
# (分别让, 识别拍摄, ...) inside its word.
_SWITCH = re.compile(r"(?<=\w)(?<![特分识辨甄鉴判])(?=别[让拍])")
_EXCLUDE_PREFIX = ("不要", "排除", "不含", _DONT + "拍", "避免")
_INCLUDE_PREFIX = ("包含", "要包括", "需要", "优先拍", "重点拍")
# A directly excluded person is not a reason to enter person-only selection.
# Keep the original request in the prompt, including every exclusion.
_PEOPLE_WORDS = ("人物", "人像", "人们", "有人", "人群", "行人", "路人")
_PERSON_NAMES = "|".join(sorted(set(_PERSON_TERMS + _PEOPLE_WORDS), key=lambda s: (-len(s), s)))
_HINT_VERBS = "|".join((*_INCLUDE_PREFIX, "包括"))
_PERSON_MODIFIERS = r"再|让|把|将|有|出现|拍[到摄]?|看到?|其他|任何|带有|(?:镜头|画面)[中里]|" + _HINT_VERBS
_REMOVE = r"(?:[剪裁删][去掉除]|去掉|排除|避开)"
_BODY_PART = r"(?:的?(?:头部?|脑袋|脸部?|面部|手脚?|双?脚|身体|上半身|下半身))?"
_CROP = r"(?:裁切|裁剪|[切截裁剪]断|切掉)"
_CUT = rf"(?:被|给)?(?:{_REMOVE}|{_CROP})"
_BLOCK = r"(?:遮挡|挡住)"
# Shared with subject matching for unpunctuated instructions.
REQUEST_PREFIX = (
    r"(?:但是|但|不过)?(?:再|我|请|想|希望|专门|尽量|帮我|只|仅|就|还)*"
    r"(?:优先|重点|给我|需要|包含|保留|留下|留着|留|找|拍|看见|看到|看|剪出|剪|选|要|突出|跟随|展现|抓拍)"
)
_FRAME_LOSS = (
    rf"{_CUT}|被{_BLOCK}"
    r"|(?:出|移出|离开|走出|跑出)(?:画面?|框|镜头)"
    r"|的?(?:只(?:有|露出?|剩下?|拍到))?(?:一半|一部分|半截|局部)"
)
# A restriction on cropping or losing the subject is a framing constraint,
# whether it precedes the person (不要裁掉人物) or follows (避免人物被裁切).
_KEEP_PERSON = re.compile(
    r"(?:不(?:要|许|能|可|想要?|需要|希望|应该?)?|避免|勿|" + _DONT + r")\s*(?:再\s*)?"
    rf"(?:(?:{_REMOVE}|{_CROP})\s*(?P<after>{_PERSON_NAMES}){_BODY_PART}"
    # 把/将 mark the person as the object even without 被. With 让 the
    # person may be blocking another subject, so keep that exclusion.
    rf"|(?:把|将)\s*(?P<blocked>{_PERSON_NAMES}){_BODY_PART}\s*给?{_BLOCK}"
    r"(?:住|起来)?了?(?:就(?:好|行|可以|够)了?|即可)?"
    rf"|(?:(?:把|将|让|拍[到摄]?|看到?)\s*)?(?P<before>{_PERSON_NAMES})"
    # An explicit cut verb can also qualify a short possessive such as 人物的手臂.
    rf"(?:{_BODY_PART}\s*(?:{_FRAME_LOSS})|的\w{{1,3}}?\s*{_CUT}))"
)
_EXCLUDE_REQUEST = (
    r"(?:" + "|".join(_EXCLUDE_PREFIX)
    + r"|不想要?|不需要|不希望|不带|不拍|不让|勿|" + _REMOVE + "|" + _DONT + ")"
)
_EXCLUSION = rf"(?:{_EXCLUDE_REQUEST}|不|没有|无)"
_NEGATED_HINT = re.compile(_EXCLUSION + r"(?:\s*(?:再|" + _HINT_VERBS + r")){1,4}")
_EXCLUDED_PERSON = re.compile(
    _EXCLUSION + r"(?:\s*(?:" + _PERSON_MODIFIERS + r")){0,4}\s*"
    + r"(?P<who>" + _PERSON_NAMES + r"|人(?=$|[\s，,。！？!?、；;]|入镜|出镜|出现))"
)
_PEOPLE_AFTER = re.compile(
    r"(?<!\w)(?:" + "|".join(_PEOPLE_WORDS)
    + r"|人)(?:也|都)?(?:(?:不要|别|不)(?:出现|入镜|出镜)?|去掉|剪去|剪掉|删掉)(?!\w)"
)

# A new negative instruction ends 把人物挡住. A bare 无 can start a noun.
_BLOCK_END = re.compile(
    rf"\s*(?:$|[，,。.、；;！!？?]|(?:(?:并且?|同时|然后|再|请|也)\s*)?"
    rf"(?:{_EXCLUDE_REQUEST}|{REQUEST_PREFIX}))"
)


def focus_clauses(text: str, *, count_protected: bool = False) -> str:
    """Keep both clause boundaries when a framing instruction has no commas."""
    # Count the protected person for priority. Do not nominate an unrelated
    # person as the requested subject, or send a contradictory exclusion.
    def separate(match: re.Match[str]) -> str:
        # Decide after matching the whole framing verb. Backtracking into
        # the possessive would read "脸挡住" as a body part and consume 排除.
        if match["blocked"] and not _BLOCK_END.match(match.string, match.end()):
            # The verb still has an object, as in 不要把人物挡住热气球的镜头留下.
            return match[0]
        person = match["before"] or match["after"] or match["blocked"]
        return f"，{person}，" if count_protected else "，"

    return _KEEP_PERSON.sub(separate, _SWITCH.sub("，", text))


def excludes_people(text: str) -> bool:
    """Use the same direct exclusions for priority and for visual evidence."""
    text = focus_clauses(text)
    return bool(_PEOPLE_AFTER.search(text)) or any(
        m["who"] in _PEOPLE_WORDS or m["who"] == "人" for m in _EXCLUDED_PERSON.finditer(text)
    )


class FocusError(ValueError):
    pass


@dataclass(frozen=True)
class FocusSpec:
    """Bounded, prompt-facing focus fields."""

    text: str
    priority: str  # "person" | "scenery" | "balanced"
    include_terms: tuple[str, ...]
    exclude_terms: tuple[str, ...]
    target_duration_s: Fraction
    person_weight: float
    scenery_weight: float
    action_weight: float
    aspect: str = "16:9"

    def __post_init__(self) -> None:
        if self.priority not in ("person", "scenery", "balanced"):
            raise FocusError(f"bad priority {self.priority!r}")
        if not (0.0 <= self.person_weight <= 1.0 and 0.0 <= self.scenery_weight <= 1.0 and 0.0 <= self.action_weight <= 1.0):
            raise FocusError("topic weights must be within [0, 1]")
        if self.target_duration_s <= 0:
            raise FocusError("target_duration_s must be positive")
        if len(self.include_terms) > MAX_TERMS or len(self.exclude_terms) > MAX_TERMS:
            raise FocusError("too many include/exclude terms")

    def to_json(self) -> dict:
        return {
            "text": self.text,
            "priority": self.priority,
            "include_terms": list(self.include_terms),
            "exclude_terms": list(self.exclude_terms),
            "target_duration_s": f"{self.target_duration_s.numerator}/{self.target_duration_s.denominator}",
            "topic_weights": {"person": self.person_weight, "scenery": self.scenery_weight, "action": self.action_weight},
            "aspect": self.aspect,
        }

    def prompt_identity(self) -> dict:
        """Fields that define selection-cache identity (target duration included)."""
        return self.to_json()


def _extract_terms_after(text: str, prefixes: tuple[str, ...]) -> tuple[str, ...]:
    terms: list[str] = []
    for prefix in prefixes:
        for match in re.finditer(prefix, text):
            rest = text[match.end():].lstrip(" \t\u3000：:")
            term = _SPLIT_RE.split(rest, maxsplit=1)[0].strip("：:!?！？")
            if term and len(term) <= MAX_TERM_LEN and term not in terms:
                terms.append(term)
            if len(terms) >= MAX_TERMS:
                return tuple(terms)
    return tuple(terms)


def _count_terms(text: str, terms: tuple[str, ...]) -> int:
    return sum(text.count(t) for t in terms)


def _amount(token: str | None) -> Fraction:
    """Read one amount, including 十五, 两百零五 or 零五 in 一分零五秒."""
    if not token:
        return Fraction()
    if token == "半":
        return Fraction(1, 2)
    whole, _, part = token.partition("点")
    if whole.isdecimal() or "." in whole:
        return Fraction(token.replace("点", ".").translate(_HAN_DIGITS))

    # Do not turn 两三秒 or the abbreviated 一百二 into a precise duration.
    number = re.fullmatch(r"(?:([1-9])百)?(?:([1-9]?)十([1-9]?)|(0?[0-9]))?",
                          whole.translate(_HAN_DIGITS))
    unclear = "时长数字不明确，请用 --target-duration 指定总秒数"
    if not number:
        raise FocusError(unclear)
    hundreds, tens, units, single = number.groups()
    if hundreds and single and len(single) == 1:
        raise FocusError(unclear)
    ten = 1 if tens == "" else int(tens or 0)
    value = 100 * int(hundreds or 0) + 10 * ten + int(units or single or 0)
    return Fraction(f"{value}.{part.translate(_HAN_DIGITS)}") if part else Fraction(value)


def _duration_groups(text: str) -> list[list[re.Match[str]]]:
    """Bind linked amounts before classifying the request as a whole."""
    groups: list[list[re.Match[str]]] = []
    for match in _DURATION_RE.finditer(text):
        if groups:
            previous = groups[-1][-1]
            link = "".join(text[previous.end():match.start()].split())
            # A minus sign between amounts can be part of the second match.
            # "前5秒和后3秒都不要" shares the exclusion at the end.
            paired = (_NEXT_PART.fullmatch(link)
                      and text[:previous.start()].rstrip().endswith(_EDGE))
            if paired or _RANGE.fullmatch(link) or (not link and match["negative"]):
                groups[-1].append(match)
                continue
        groups.append([match])
    return groups


def _duration_from_text(text: str, default: Fraction) -> Fraction:
    """Prefer the requested total over durations of the input and its parts."""
    groups = _duration_groups(text)
    totals: list[re.Match[str]] = []
    fallback: list[re.Match[str]] = []
    ambiguous = "无法确定唯一成片时长，请用 --target-duration 指定总秒数"
    local = recurring = False
    for i, group in enumerate(groups):
        first, last = group[0], group[-1]
        left = groups[i - 1][-1].end() if i else 0
        right = groups[i + 1][0].start() if i + 1 < len(groups) else len(text)
        before = "".join(text[left:first.start()].split())
        after = "".join(text[last.end():right].split())
        total = _TOTAL_BEFORE.search(before) or _TOTAL_AFTER.search(after)
        if recurring and re.fullmatch(_TAKE, before):
            recurring = False
            continue
        recurring = before.endswith(("每", "每隔"))
        if local and (before in ("、", "和", "及", "与") and not _TOTAL_AFTER.search(after)
                      or _NEXT_PART.fullmatch(before)):
            continue
        # A requested intro or outro can itself be the output.
        suffix = _LOCAL_AFTER.search(after)
        component = suffix and not (total and suffix[0].endswith(("片头", "片尾")))
        local = bool(_LOCAL_BEFORE.search(before) or component
                     or (before.endswith(_EDGE)
                         and re.match(r"^(?:都|也)?(?:不要|去掉|排除|跳过|删掉|略过)", after))
                     or (first["hours"] and not total and (
                         before.endswith(("全景长", "视频长")) or re.match(r"^长?的?(?:360°?)?(?:全景|视频)", after)
                     ))
                     or (not total and re.match(r"^的?(?:360°?)?全景视频", after))
                     or (not total and len(group) > 1
                         and before.endswith(("选", "保留", "取", "从", "在"))))
        if local:
            continue
        if before.endswith("分之") or after.startswith("热度"):
            continue
        # Bare clocks usually locate footage. A clock used for a requested
        # duration needs confirmation in seconds. Preserve portrait ratios.
        if first["clock"] and (not total or first["clock"] == "9:16"):
            continue
        # A bare written 分 can describe a score, composition or emphasis.
        if (not total and len(group) == 1 and first["unit"] == "分"
                and not first["half"] and not first["extra"]
                and not first["minutes"].isdecimal() and "." not in first["minutes"]):
            continue
        (totals if total else fallback).extend(group)

    # Select the scope before interpreting numbers. "日落两三秒" can
    # remain a preference when the whole film has an explicit length.
    options = set()
    for match in totals or fallback:
        minutes = match["minutes"] or match["hour_minutes"]
        if match["clock"] or match["range_start"] or match["unit"] in ("分多钟", "分来钟"):
            raise FocusError(ambiguous)
        seconds = match["seconds"] or match["extra"] or match["hour_seconds"]
        value = 3600 * _amount(match["hours"]) + 60 * _amount(minutes) + _amount(seconds)
        if match["hour_unit"] == "个半小时":
            value += 1800
        if match["half"]:
            value += 30
        elif seconds and match[0].endswith("半"):
            value += Fraction(1, 2)
        if match["negative"]:
            value = -value
        options.add(value)
    if len(options) > 1:
        raise FocusError(ambiguous)
    if not options:
        return default
    value, = options
    if not 1 <= value <= 600:
        raise FocusError("成片时长需在 1 至 600 秒内，可用 --target-duration 指定总秒数")
    return value.limit_denominator(1000)


def parse_focus(
    text: str,
    *,
    priority: str | None = None,
    target_duration_s: Fraction | None = None,
    default_duration_s: Fraction = Fraction(30),
) -> FocusSpec:
    """Convert a Chinese focus description into bounded :class:`FocusSpec` fields.

    Precedence for duration: explicit argument > text-embedded duration >
    default. Priority: explicit argument > keyword majority > "balanced".
    """
    text = (text or "").strip()
    if not text or len(text) > MAX_FOCUS_TEXT:
        raise FocusError(f"focus text must be 1..{MAX_FOCUS_TEXT} chars (got {len(text)})")

    # Keep the user's wording intact, but never repeat a negated request
    # as an affirmative instruction in the structured selection prompt.
    clauses = focus_clauses(text, count_protected=True)
    include = _extract_terms_after(_NEGATED_HINT.sub(" ", clauses), _INCLUDE_PREFIX)
    exclude = _extract_terms_after(clauses, _EXCLUDE_PREFIX)

    # A stage alone is not a performer. Preserve the original dance signal
    # even when the name of a dance is followed by a modifier.
    positive = _EXCLUDED_PERSON.sub(" ", _PEOPLE_AFTER.sub(" ", clauses)).replace("舞台", "")
    person = _count_terms(positive, _PERSON_TERMS)
    scenery = _count_terms(text, _SCENERY_TERMS)
    action = _count_terms(text, _ACTION_TERMS)
    total = person + scenery + action
    if total == 0:
        pw = sw = aw = 1.0 / 3.0
    else:
        pw, sw, aw = person / total, scenery / total, action / total
    if priority is None:
        if person > scenery:
            priority = "person"
        elif scenery > person:
            priority = "scenery"
        else:
            priority = "balanced"

    duration = target_duration_s if target_duration_s is not None else _duration_from_text(text, default_duration_s)
    if not Fraction(1) <= duration <= Fraction(600):
        raise FocusError(f"target duration must be within [1, 600] s (got {duration})")

    return FocusSpec(
        text=text,
        priority=priority,
        include_terms=include,
        exclude_terms=exclude,
        target_duration_s=duration,
        person_weight=round(pw, 4),
        scenery_weight=round(sw, 4),
        action_weight=round(aw, 4),
    )
