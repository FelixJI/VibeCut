"""Temporal coverage is independent of requested playback duration."""

from __future__ import annotations

import re
from bisect import bisect_right
from fractions import Fraction

from vibecut.analysis.plan import SelectionPlan
from vibecut.core.contracts import frac_str

_THIRDS = ("开头", "中段", "结尾")
_COUNTS = dict(zip("二三四五六七八", "2345678"))
_COUNTS["两"] = "2"
_CHOICES = frozenset(_COUNTS.values()) | {"thirds"}
_HEAD = r"(?:开头|开场|开始|片头|前段|首|前|(?<!镜)头)"
_MIDDLE = r"(?:中间|中段|中场|片中|过程|中)"
_END = r"(?:结尾|末尾|收尾|尾声|最后|片尾|后段|尾|后)"
_JOIN = r"(?:[、和及与,，/]|还有)*"
_PARTS = _JOIN.join((_HEAD, _MIDDLE, _END))
_ONE = r"(?:一|1)(?:小?段|次|个镜头|个片段)"
# A per-moment length expresses distribution too. It is neither a total
# duration nor proof that the requested number of seconds is available.
_SPAN = (r"(?:[1-9]\d*(?:\.\d+)?|0\.\d*[1-9]\d*|半|[一二两三四五六七八九十百]+)"
         r"秒钟?半?(?![钟半处前后]|左右的(?:地方|位置|时刻))")
_ACTION = r"(?:只?(?:要|保留|留|包含|选取|挑选|挑|选|来|截取|取|剪))?"
_EACH = (rf"[，,]?(?:(?:各自?|分别|都|每(?:个|部分)都?)(?:{_ACTION}(?:{_ONE}|{_SPAN})|有{_ONE}|出现[一1]次)"
         r"|都(?:要有|要保留|保留)|一个也(?:别|不要)漏)")
_DISTRIBUTE = re.compile(
    rf"(?:覆盖|涵盖|兼顾)(?:全片的)?(?:{_PARTS}|全程(?:的三个阶段)?)"
    rf"|{_PARTS}{_EACH}|{_HEAD}{_ONE}{_JOIN}{_MIDDLE}{_ONE}{_JOIN}{_END}{_ONE}"
)
_MOMENTS = re.compile(r"(?<![第\d零一二两三四五六七八九十百千万])([2-8二两三四五六七八])"
                      rf"个(?:采样|观察)?(?:时刻|时间点)[里中]?{_EACH}")
_NEGATIVE = re.compile(r"(?:不|勿|(?<![特分识])别|无需|没(?:有)?必要|避免|禁止|排除|跳过|放弃)[^，,。；;！？但]*$")
_REJECTED = re.compile(r"(?:就|并|我|还是)?(?:不要了|不是|不合适|算了|没有?必要|不需要|不可取|并非|是[假错])"
                       r"|[，,。！？?!]不要?(?:[，,。！？?!]|$)")
_LOCAL = re.compile(r"(?:仅|只)(?:要|选|取|保留|留|看|关注)(?:开头|结尾|中间|中段|前|后|最后)")


def resolve_coverage(text: str, option: str = "auto") -> str | None:
    """Recognize explicit distribution requests, not a generic shot count."""
    if option == "focus":
        return None
    if option in _CHOICES:
        return option
    if option != "auto":
        raise ValueError("覆盖方式请选择 auto、focus、thirds 或 2 到 8 的整数")
    compact = re.sub(r"\s+", "", text)
    if _LOCAL.search(_DISTRIBUTE.sub("", compact)) or re.search(r"(?:不要|别|不用)(?:这样|这么|如此)", compact):
        return None
    requests = set()
    for pattern in (_DISTRIBUTE, _MOMENTS):
        for match in pattern.finditer(compact):
            if _NEGATIVE.search(compact[:match.start()]) or _REJECTED.match(compact[match.end():]):
                return None
            if pattern is _DISTRIBUTE:
                requests.add("thirds")
            else:
                n = match[1]
                requests.add(_COUNTS.get(n, n))
    return requests.pop() if len(requests) == 1 else None


def requested_count(mode: str) -> int:
    return 3 if mode == "thirds" else int(mode)


def moment_key(mode: str, t: Fraction, duration: Fraction) -> int | Fraction:
    """Use the source-relative evidence, never a candidate midpoint."""
    return (3 * t) // duration if mode == "thirds" else t


def coverage_report(mode: str, duration: Fraction, plan: SelectionPlan) -> dict:
    """Count distinct requested moments, at most one per chronological shot."""
    wanted = requested_count(mode)
    matches = []
    seen = set()
    for shot in plan.segments:
        # For nonoverlapping shots the earliest unused part leaves the
        # later parts available to all subsequent shots.
        for ref in sorted(shot.evidence, key=lambda r: r.time_rel):
            if not (ref.source_id == shot.source_id and ref.view_id == shot.view_id
                    and shot.cut_in_rel <= ref.time_rel < shot.cut_out_rel <= duration):
                continue
            key = moment_key(mode, ref.time_rel, duration)
            if key in seen:
                continue
            seen.add(key)
            matches.append({"segment_id": shot.segment_id, "img_id": ref.img_id,
                            "time_rel": frac_str(ref.time_rel)})
            break
        if len(seen) == wanted:
            break
    missing = [label for i, label in enumerate(_THIRDS) if mode == "thirds" and i not in seen]
    complete = len(seen) == wanted
    label = "首中尾" if mode == "thirds" else "不同时刻"
    message = f"{label}覆盖 {len(seen)}/{wanted}"
    if not complete:
        gap = "、".join(missing) if missing else f"另外 {wanted - len(seen)} 个时刻"
        message += f"，未能为{gap}保留单独且有依据的镜头"
    return {"stage": "coverage", "status": "complete" if complete else "partial",
            "mode": mode, "requested": wanted, "covered": len(seen), "missing": missing,
            "matches": matches, "message": message}


def choose_coverage(mode: str, duration: Fraction, limit: int, offers):
    """Pick distinct nonoverlapping cuts from the selector's equal-share offers.

    Each offer consists of the retained anchor time, quality score and cut.
    One shot gets at most one share of the target. A short take can always
    yield time back to the ordinary duration allocator.
    """
    limit = min(limit, requested_count(mode))
    # Weighted interval scheduling. For every prefix of cuts sorted by
    # end time, keep its best path per (shot count, last third). Earlier
    # thirds cannot recur as the timeline advances. With distinct moments,
    # disjoint intervals alone prevent reusing the same sample.
    ends = []
    prefixes = [{(0, None): (Fraction(0), 0.0, ())}]
    for t, score, cut in sorted(offers, key=lambda entry: entry[2][1]):
        start, end = cut[:2]
        part = moment_key(mode, t, duration) if mode == "thirds" else None
        compatible = prefixes[bisect_right(ends, start)]
        current = prefixes[-1].copy()
        for (count, last), (seconds, quality, chosen) in compatible.items():
            if count >= limit or (part is not None and part == last):
                continue
            key = count + 1, part
            proposal = seconds + end - start, quality + score, chosen + (cut,)
            if key not in current or proposal[:2] > current[key][:2]:
                current[key] = proposal
        ends.append(end)
        prefixes.append(current)
    return max(prefixes[-1].values(), key=lambda row: (len(row[2]), row[0], row[1]))[2]
