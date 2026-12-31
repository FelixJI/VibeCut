"""Find explicit subject evidence for the *offer* to the selector.

Only names in a verified image's subject list can support a new camera.
A scene description may disqualify a name or confirm a shorter spelling,
never supply a subject in a different direction. A match is not a selection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from vibecut.analysis.focus import FocusSpec, excludes_people, focus_clauses
from vibecut.analysis.plan import Observation

_FRAGMENT = re.compile(r"局部|远处|疑似|模糊|似乎|裁切|一角|部分|边缘|看不清|顶部|底部|边角|一小块")
_ABSENT = re.compile(r"未见|没有(?:看到|出现|看见)?|没(?:有)?(?:看到|看见)|看不(?:见|到)|未出现|不在画面|无法看到")
_NEGATIVE = re.compile(
    r"不|(?<![特分])别|排除|避开|避免|禁止|忽略|拒绝|除外|以外|之外|除了|[剪裁删][掉去除]|跳过|移除|剔除|删|略过|没(?:有)?|无|"
    r"去除|舍弃|抛弃|舍去|舍掉|排掉|除去|去掉|过滤|\b(?:no|not|avoid|exclude|without|skip)\b", re.I,
)
_POSITIVE = re.compile(
    r"^(?:但是|但|不过)?(?:再|我|请|想|希望|专门|尽量|帮我|只|仅|就|还)*"
    r"(?:优先|重点|给我|需要|包含|保留|留下|留着|留|找|拍|看见|看到|看|剪出|剪|选|要|突出|跟随|展现|抓拍)"
    r"|(?:保留|留下|留着|优先|为主(?:体)?)$"
)
_PREFIX = re.compile(
    r"^(?:要|能|清楚|单独|优先|重点|保留|需要|包含|包括|留下|留着|找|拍到|拍|看到|看见|看|剪出|剪|选|留|"
    r"突出|跟随|展现|以|有|关于|给我|抓拍|带有)+"
)
_SUFFIX = re.compile(r"的?(?:画面|时刻|部分|片段|镜头|为主(?:体)?|单独留着|就好|优先|即可|重点|也|都|全部)?$")
_REJECT_ACTION = re.compile(
    r"^(?:请|让|含|想看|想要|同时|任何|不要再|不要|不想|避免|拒绝|排除|千万|把|别|不|出现|拍到|拍|看到|看见|有|保留|选|留|要|带有|带)+"
)
_BOUNDARY = re.compile(r"不要|不带|不含|没(?:有)?|排除|避开|别拍|别让|不让|[剪裁删][去掉除]|不想看|只想看|只保留|只留|只要|改拍|改为|只拍")
_JOIN = re.compile(r"、|以及|或者|和|与|或")
_SAME_IMAGE = re.compile(
    r"(?:必须|需要|要|一起)?(?:同框|(?:同时|一起|一同)(?:出现|入镜|在画面[中里])|在?同一(?:个)?画面(?:中|里)?(?:出现)?)"
)
_JOINT_QUALIFIER = re.compile(r"[,，]\s*(?:两者|二者|它们|他们|她们)?(?=" + _SAME_IMAGE.pattern + ")")
_IN_FRAME = re.compile(
    r"同一(?:个)?画面[里中]?(?:要)?(?:同时)?(?:有|能看见|看到|包含)|同框的|(?:同时|一起|一同)(?:能|能够)?(?:看到|看见|拍到|出现|有|包含)"
)
_PLACE = re.compile(r"^(.+?)(附近|旁边|上空|上方|下方|左侧|右侧|前方|后方|上|中|里|旁|下|边)(的?)(.{2,})$")
_PEOPLE = re.compile(r"(?:人|人物|人群|行人|人们|路人)(?:入镜|出镜|出现)?")
_CHINESE = re.compile(r"[\u4e00-\u9fff]{2,}")


def _normalize(text: str) -> str:
    return text.casefold().strip(" ：:‘’“”\"!！?？").replace("色的", "色")


def _foreground(name: str, clauses: list[str]) -> bool:
    """Allow a distant background only when a separate clause locates this subject."""
    background = [c for c in clauses if c.startswith("远处")]
    if len(background) != 1 or any(_FRAGMENT.search(c.removeprefix("远处")) for c in clauses):
        return False
    modifier, _, noun = name.partition("色")
    has_modifier = modifier and len(noun) >= 2
    if not has_modifier:
        noun = name
    if not _CHINESE.fullmatch(noun):
        return False

    def mentions(text, term):
        # The same noun can be split by a size adjective in the caption.
        return any(term[:-1] + size + term[-1] in text for size in ("", "大", "小"))

    if mentions(background[0], noun):
        return False
    compact = modifier + noun if has_modifier else name
    return any(c not in background and re.search("中央|中心|居中|前景|近处|近景", c)
               and mentions(c.replace("色", "") if has_modifier else c, compact) for c in clauses)


@dataclass(frozen=True)
class _Labels:
    # Keep even partial or distant appearances available to veto a candidate.
    all_names: set[str]
    clear: set[str]


def _labels(observation: Observation) -> _Labels:
    scene = _normalize(observation.scene)
    clauses = [s.strip() for s in re.split(r"[,，。；;]", scene)]
    names = {_normalize(subject).removesuffix("居中") for subject in observation.subjects}
    clear = set()
    for label in tuple(names):
        if len(label) < 2 or _FRAGMENT.search(label) or _ABSENT.search(label):
            continue
        # Only shorten a qualified label if this very caption also names
        # its subject without the added detail.
        stem, _, detail = label.partition("带")
        forms = [label]
        if len(stem) >= 2 and len(detail) >= 2 and re.search(re.escape(stem) + r"(?!带)", scene):
            forms.append(stem)
            names.add(stem)
        for name in forms:
            noun = name.partition("色")[2] or name
            if any(noun in c and _ABSENT.search(c) for c in clauses):
                continue
            if not _FRAGMENT.search(scene) or _foreground(name, clauses):
                clear.add(name)
    return _Labels(names, clear)


def _joint_part(part: str) -> str | None:
    """Recognize a same-image requirement before or after a list of names."""
    marker = _SAME_IMAGE.search(part)
    if marker and _JOIN.search(part[:marker.start()]):
        return part[:marker.start()]
    if match := _IN_FRAME.search(part):
        return re.sub(r"(?:都)?保留$", "", part[match.end():])
    if "既有" in part and "又有" in part:
        return part.split("既有", 1)[1].replace("又有", "、")
    return part[:marker.start()] if marker else None


def _clauses(sentence: str):
    """Split only explicit changes of intent, including unpunctuated ones."""
    for raw in re.split(r"[,，]", _JOINT_QUALIFIER.sub("", sentence)):
        part = _normalize(raw)
        if not part:
            continue
        start = 0
        for mark in _BOUNDARY.finditer(part):
            prefix = part[start:mark.start()].rstrip(" 、")
            if len(prefix) < 3 or len(part) - mark.end() < 2:
                continue
            if _NEGATIVE.match(mark.group()):
                if not _POSITIVE.search(prefix) or _NEGATIVE.search(prefix):
                    continue
            elif not _NEGATIVE.search(prefix) or len(_REJECT_ACTION.sub("", prefix)) < 2:
                continue
            yield prefix.removesuffix("了").removesuffix("但")
            start = mark.start()
        yield re.sub(r"^改(?:拍|为)", "只看", part[start:])


def _phrases(text, names):
    # A negation applies to the rest of a list until an explicit positive
    # instruction. A trailing negative verb can also qualify earlier nouns.
    literal_names = sorted((n for n in names if n.startswith("无")), key=len, reverse=True)
    for sentence in re.split(r"[。.！？!?;；\n]", text):
        parts = list(_clauses(sentence))
        marks = []
        for part in parts:
            context = part
            for name in literal_names:
                context = context.replace(name, "*")
            negative = _NEGATIVE.search(context)
            if negative or _FRAGMENT.search(context):
                if negative and negative.start() > 0:
                    for i in reversed(range(len(marks))):
                        if marks[i] is not None:
                            break
                        marks[i] = False
                marks.append(False)
            else:
                marks.append(True if _POSITIVE.search(part) else None)

        include = True
        for part, mark in zip(parts, marks):
            if mark is not None:
                include = mark
            joint = _joint_part(part) if include else None
            items = part if joint is None else joint
            items = re.sub(r"分别(?:给|留|保留)[0-9一二三四五六七八九十两.]+秒$|都可以$", "", items)
            for word in _JOIN.split(items):
                word = re.sub(r"的?(?:也|都)?(?:不想要|不要(?:出现|一起入镜)?|别留|不看|去掉|[剪裁删][去掉除]|排除)$", "", word)
                # Strip a removal verb before its shorter positive prefix.
                # A literal name in an affirmative clause may itself contain 无.
                after_verb = _POSITIVE.sub("", word if include else _NEGATIVE.sub("", word))
                noun = _SUFFIX.sub("", _PREFIX.sub("", after_verb)).strip()
                if word or joint is not None:
                    yield word, noun, include, joint is not None


def _matching(noun, labels):
    """A shorter request may omit the colour, not the other way around."""
    if len(noun) < 2:
        return set()
    return {label for label in labels if label == noun or label.endswith("色" + noun)}


def _excluded(word, noun, names):
    """An appearance with extra detail or at the edge can still be excluded."""
    topics, avoid = set(), set()
    for name in names:
        whole = _FRAGMENT.sub("", name).strip("()（）：: 的，,在")
        bare = whole.partition("色")[2]
        if len(whole) >= 2 and whole in word:
            avoid.add(name)
            if "色" + whole not in word:
                topics.add(whole)
        if len(bare) >= 2 and bare in word and "色" + bare not in word:
            topics.add(bare)
    topic = _REJECT_ACTION.sub("", noun)
    if _CHINESE.fullmatch(topic):
        topics.add(topic)
    avoid.update(name for name in names if any(key in name for key in topics))
    return avoid


def _requested(text: str, names: set[str], labels: set[str]):
    known = names | {noun for name in names if len(noun := name.partition("色")[2]) >= 2}
    wanted, avoid, required = set(), set(), []
    avoid_people = excludes_people(text)
    for word, noun, include, joint in _phrases(focus_clauses(text), names):
        # A location qualifies a subject, unless the entire expression is
        # already a known name. Never nominate the background in its place.
        place = _PLACE.match(noun)
        if place and noun not in known:
            anchor, relation, particle, target = place.groups()
            # A lone positional character can be part of a compound noun.
            # Require a separate cue before treating the prefix as a location.
            if "色" not in anchor and (particle or len(relation) > 1 or "色" in target
                                      or (len(anchor) >= 2 and anchor in known)):
                word = noun = target
        found = _matching(noun, labels)
        if not include:
            if _PEOPLE.fullmatch(_REJECT_ACTION.sub("", noun)):
                avoid_people = True
            avoid.update(found)
            avoid.update(_excluded(word, noun, names))
        else:
            wanted.update(found)
            if joint:
                required.append(found)
    if required:
        # Overlapping or unknown names do not establish two distinct subjects.
        if len(required) < 2 or not all(required) or any(a & b for i, a in enumerate(required) for b in required[:i]):
            return set(), avoid, [], avoid_people
        wanted = set.union(*required)
    return wanted - avoid, avoid, required, avoid_people


def subject_evidence(
    focus: FocusSpec, observations: list[Observation] | tuple[Observation, ...], *, best_only: bool = True,
) -> dict[str, set[str]]:
    """Index supported pictures by image ID. Only the best ties get new slots."""
    if not observations or focus.priority == "person":
        return {}
    pictures = {o.img_id: _labels(o) for o in observations}
    all_names = set().union(*(p.all_names for p in pictures.values()))
    clear = set().union(*(p.clear for p in pictures.values()))
    wanted, avoid, required, avoid_people = _requested(focus.text, all_names, clear)
    if not wanted:
        return {}

    # A framing classification can contradict an exclusion even when the
    # observer did not name the passer-by in the list of subjects.
    best, evidence = {}, {}
    for grade in ("good", "acceptable", "poor"):
        for o in observations:
            labels = pictures[o.img_id]
            if o.quality != grade or avoid & labels.all_names:
                continue
            if avoid_people and o.person_framing in ("primary", "secondary", "partial"):
                continue
            if not all(group & labels.clear for group in required):
                continue
            for term in wanted & labels.clear:
                if not best_only or best.setdefault(term, grade) == grade:
                    evidence.setdefault(o.img_id, set()).add(term)
    return evidence
