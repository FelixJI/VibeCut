"""Temporal coverage is independent of requested playback duration."""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from fractions import Fraction

from vibecut.analysis.plan import CandidateWindow, SelectionPlan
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
# A stand-alone cancellation retracts the request. A following object
# ("不需要字幕") limits that object instead of cancelling the distribution.
_PUNCT = r"[，,。.！？?!；;]"
_REJECTED = re.compile(
    rf"{_PUNCT}*(?:我)?(?:就|并|还是)?(?:不是|不合适|算了|没有?必要|不可取|并非|是[假错]|"
    rf"(?:不需要|不要|不用)(?:了|(?={_PUNCT}|$)))"
    rf"|{_PUNCT}不(?={_PUNCT}|$)"
)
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


def window_key(candidate: CandidateWindow) -> tuple:
    """Motion and coverage discovery can return the exact same shot."""
    return candidate.source_id, candidate.view_id, candidate.start_rel, candidate.end_rel


def coverage_report(mode: str, duration: Fraction, plan: SelectionPlan, candidates=()) -> dict:
    """Count distinct requested moments, at most one per chronological shot."""
    wanted = requested_count(mode)
    # Shots are disjoint, so two of them cannot cite the same time.
    # A single model decision can cite multiple images. It may count
    # only once, even if the ordinary duration pass split a long event.
    windows = {c.candidate_id: window_key(c) for c in candidates}
    choices = []
    for shot in plan.segments:
        options = {}
        for ref in sorted(shot.evidence, key=lambda r: r.time_rel):
            if (ref.source_id == shot.source_id and ref.view_id == shot.view_id
                    and shot.cut_in_rel <= ref.time_rel < shot.cut_out_rel <= duration):
                key = moment_key(mode, ref.time_rel, duration)
                window = windows.get(ref.candidate_id, ref.candidate_id)
                options.setdefault((key, window), ref)
        choices.append((shot.segment_id, options))

    # At most eight shots with four citations each. A shot spanning two
    # parts may have to use its second citation to free the first for
    # another shot. Stop as soon as all requested parts are accounted for.
    best = []

    def assign(index, used, seen, selected):
        nonlocal best
        if len(selected) > len(best):
            best = selected
        if len(best) == wanted or len(selected) + len(choices) - index <= len(best):
            return
        segment_id, options = choices[index]
        for (key, candidate), ref in options.items():
            if key not in seen and candidate not in used:
                assign(index + 1, used | {candidate}, seen | {key}, selected + [(segment_id, ref)])
        assign(index + 1, used, seen, selected)

    assign(0, set(), set(), [])
    matches = [{"segment_id": segment_id, "img_id": ref.img_id, "candidate_id": ref.candidate_id,
                "time_rel": frac_str(ref.time_rel)} for segment_id, ref in best]
    seen = {moment_key(mode, ref.time_rel, duration) for _, ref in best}
    missing = [label for i, label in enumerate(_THIRDS) if mode == "thirds" and i not in seen]
    complete = len(seen) == wanted
    label = "首中尾" if mode == "thirds" else "不同时刻"
    message = f"{label}覆盖 {len(seen)}/{wanted}"
    if not complete:
        gap = "、".join(missing) if missing else f"另外 {wanted - len(seen)} 个时刻"
        message += f"，未能为{gap}保留单独且有依据的镜头"
    status = "complete" if complete else "partial"
    return {"stage": "coverage", "code": status, "status": status,
            "mode": mode, "requested": wanted, "covered": len(seen), "missing": missing,
            "matches": matches, "message": message}


def describe_coverage(mode, duration, plan, selections, minimum, max_segments, candidates):
    """Explain gaps using validated recommendations and the real time budget."""
    report = coverage_report(mode, duration, plan, candidates)
    if report["status"] == "complete":
        return report

    reasons = []
    if plan.target_duration_s < min(minimum, duration) * report["requested"]:
        reasons.append("目标时长不足以给每个时刻保留最短镜头")
    if max_segments < report["requested"]:
        reasons.append("请求的时刻数超过镜头上限")
    moments = {moment_key(mode, t, duration) for s in selections for t in s.times_rel}
    if mode == "thirds":
        absent = [label for i, label in enumerate(_THIRDS) if i not in moments]
        if absent:
            reasons.append("选片中没有" + "、".join(absent) + "的图像证据")
    elif len(moments) < report["requested"]:
        reasons.append(f"选片仅引用了 {len(moments)} 个不同时刻")
    selected = {s.candidate_id for s in selections}
    windows = {window_key(c) for c in candidates if c.candidate_id in selected}
    if len(windows) < report["requested"]:
        reasons.append(f"只有 {len(windows)} 条独立推荐")
    if not reasons:
        reasons.append("按当前帧率、构图和时长未能排出互不重叠的镜头")
    report["message"] += "。" + "，".join(reasons)
    return report


def _keep_compatible(options, remaining):
    """Preserve the best prefix for any set of later window conflicts.

    Each later shot can rule out at most one independent window. If the
    best prefix is blocked, at least one of its windows must be the cause.
    Branch only on those possibilities, to a depth of 'remaining' (the
    overall shot limit is eight). Identical exclusions share a search.
    """
    ranked = sorted(options, key=lambda used: options[used][:2], reverse=True)
    kept = set()
    visited = set()

    def retain(excluded):
        if excluded in visited:
            return
        visited.add(excluded)
        for used in ranked:
            if used.isdisjoint(excluded):
                kept.add(used)
                if len(excluded) < remaining:
                    for window in used:
                        retain(excluded | {window})
                break

    retain(frozenset())
    return {used: options[used] for used in ranked if used in kept}


def choose_coverage(mode: str, duration: Fraction, limit: int, offers, *, candidate_of=None):
    """Pick distinct nonoverlapping cuts from the selector's equal-share offers.

    Each offer consists of the retained anchor time, quality score and cut.
    One shot gets at most one share of the target. A short take can always
    yield time back to the ordinary duration allocator.
    """
    limit = min(limit, requested_count(mode))
    ordered = sorted(offers, key=lambda entry: entry[2][1])
    locations = {}
    if candidate_of:
        for t, _, cut in ordered:
            locations.setdefault(candidate_of(cut), set()).add(t)
    repeated = {key for key, moments in locations.items() if len(moments) > 1}

    # Weighted interval scheduling on end times. Disjoint intervals
    # cannot reuse an image, and earlier thirds cannot recur. If one
    # recommendation cites multiple times, also keep alternatives that
    # leave it available later, even when they score lower now.
    ends = []
    prefixes = [{(0, None): {frozenset(): (Fraction(0), 0.0, ())}}]
    for t, score, cut in ordered:
        start, end = cut[:2]
        part = moment_key(mode, t, duration) if mode == "thirds" else None
        candidate = candidate_of(cut) if candidate_of else None
        compatible = prefixes[bisect_right(ends, start)]
        current = prefixes[-1].copy()
        for (count, last), paths in compatible.items():
            if count >= limit or (part is not None and part == last):
                continue
            key = count + 1, part
            options = current.get(key, {}).copy()
            for used, (seconds, quality, chosen) in paths.items():
                if candidate in used:
                    continue
                taken = used | {candidate} if candidate in repeated else used
                proposal = seconds + end - start, quality + score, chosen + (cut,)
                if taken not in options or proposal[:2] > options[taken][:2]:
                    options[taken] = proposal
            if len(options) > limit:
                options = _keep_compatible(options, limit - count - 1)
            if options:
                current[key] = options
        ends.append(end)
        prefixes.append(current)
    paths = (row for options in prefixes[-1].values() for row in options.values())
    return max(paths, key=lambda row: (len(row[2]), row[0], row[1]))[2]


def coverage_bounds(left, right, t, times, rate, take, placement):
    """Shift a proposed cut without ever extending the selected interval."""
    if placement == "balanced":
        # Share space between neighbouring anchors on actual source frames.
        index = bisect_left(times, t)
        if index:
            left = max(left, math.ceil((times[index - 1] + t) * rate / 2) / rate)
        if index + 1 < len(times):
            right = min(right, math.ceil((t + times[index + 1]) * rate / 2) / rate)
    elif placement == "after":
        left = t
    elif placement == "before":
        right = min(right, t + 1 / rate)
    elif placement == "packed":
        # Earliest start that can still display this evidence frame.
        left = max(left, t + 1 / rate - take)
        right = min(right, left + take)
    return left, right


def allocate_coverage(mode, duration, target, minimum, max_segments, fps, offers_for):
    """Reserve distinct moments, then give unused time back to playable cuts.

    offers_for produces the same validated cuts as ordinary selection.
    A cut contains start, end, candidate, decision and retained citations.
    The anchor time is carried separately until growth is finished.
    """
    limit = min(max_segments, requested_count(mode), target // minimum)
    if limit < 1:
        return []

    def share(count):
        value = target / count
        return max(minimum, Fraction(math.floor(value * fps)) / fps) if fps else value

    def merit(cuts):
        return len(cuts), sum(end - start for start, end, *_ in cuts)

    def proposals(length):
        if fps is None:
            return
        for placement in ("balanced", "after", "before"):
            yield from offers_for(length, (), placement)
        # A cluster of nearby moments may only fit if each following
        # take can start exactly where the preceding take ended.
        cursor = Fraction(0)
        for index in range(3 if mode == "thirds" else limit):
            ends = []
            for t, weight, cut in offers_for(length, ((Fraction(0), cursor),), "packed"):
                if mode == "thirds" and moment_key(mode, t, duration) != index:
                    continue
                yield t, weight, cut
                ends.append(cut[1])
            if ends:
                cursor = min(ends)
            elif mode != "thirds":
                break

    best = ()
    offers = {}
    lengths = list(dict.fromkeys((share(limit), minimum)))
    for length in lengths:
        for batch in (offers_for(length, (), None), proposals(length)):
            for t, weight, cut in batch:
                start, end, anchor, *_ = cut
                offers.setdefault((start, end, anchor.candidate_id, t), (t, weight, (*cut, t)))
            current = choose_coverage(mode, duration, min(limit, target // length), offers.values(),
                                      candidate_of=lambda cut: window_key(cut[2]))
            if merit(current) > merit(best):
                best = current
            if len(best) == limit:
                break
        if len(best) == limit:
            break
        if length == minimum and best and share(len(best)) not in lengths:
            lengths.append(share(len(best)))

    chosen = [entry[:-1] for entry in best]
    remaining = target - merit(chosen)[1]
    pending = set(range(len(chosen)))
    while pending and remaining > 0:
        options = []
        for j in sorted(pending):
            start, end, anchor, selected, _, at = best[j]
            occupied = chosen[:j] + chosen[j + 1:]
            for t, _, cut in offers_for(end - start + remaining, occupied, None):
                if t != at or cut[2] != anchor:
                    continue
                gain = cut[1] - cut[0] - (end - start)
                if gain > 0:
                    options.append(((gain, selected.weight), j, cut))
        if not options:
            break
        (gain, _), j, chosen_cut = max(options, key=lambda item: item[0])
        chosen[j] = chosen_cut
        remaining -= gain
        pending.remove(j)
    return chosen
