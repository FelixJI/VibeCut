"""Bounded selection: merge, dedupe, duration budget, explicit shortfalls.

Rules (task #5 contract):
  * adjacent/highly-overlapping selected candidates merge (union window,
    max weight, concatenated evidence);
  * a segment never overlaps another; total duration respects the target
    within a <=1 s tolerance;
  * no material is fabricated and nothing loops to pad duration - if the
    available relevant material is short, the plan is *short* with an
    explicit reason; zero matches yield an *empty* plan for manual review;
  * every retained segment keeps, within its <= 4 evidence entries, the exact
    anchor (candidate + image) that placed it and supplied its reason: the
    original order is kept and the anchor only displaces the last entry when
    the cap would cut it off.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from vibecut.analysis.focus import FocusSpec
from vibecut.analysis.framing import compare_person_moments, recurring_views, stable_person_spans, steady_person, valid_person_cut
from vibecut.analysis.plan import CandidateWindow, EvidenceRef, ModelSelection, Observation, SegmentDraft, SelectionPlan


@dataclass(frozen=True)
class SelectionParams:
    min_segment_s: Fraction = Fraction(2)
    max_segment_s: Fraction = Fraction(15)
    max_segments: int = 8
    tolerance_s: Fraction = Fraction(1)
    min_take_s: Fraction = Fraction(1)
    merge_gap_s: Fraction = Fraction(1)


def _clip_window(center: Fraction, length: Fraction, duration: Fraction) -> tuple[Fraction, Fraction]:
    length = min(length, duration)
    start = max(Fraction(0), center - length / 2)
    end = min(duration, start + length)
    start = max(Fraction(0), end - length)
    return start, end


def _merge_selected(items):
    groups = []
    for cand, sel in items:
        if (groups and cand.start_rel <= groups[-1]["end"]
                and cand.source_id == groups[-1]["items"][0][0].source_id
                and cand.view_id == groups[-1]["items"][0][0].view_id):
            groups[-1]["end"] = max(groups[-1]["end"], cand.end_rel)
            groups[-1]["items"].append((cand, sel))
        else:
            groups.append({"start": cand.start_rel, "end": cand.end_rel, "items": [(cand, sel)]})
    return groups


def build_selection_plan(
    candidates: tuple[CandidateWindow, ...],
    selections: tuple[ModelSelection, ...],
    focus: FocusSpec,
    duration_s: Fraction,
    params: SelectionParams | None = None,
    *,
    direction_of=None,
    observations: tuple[Observation, ...] | list[Observation] = (),
) -> SelectionPlan:
    params = params or SelectionParams()
    by_id = {c.candidate_id: c for c in candidates}
    items = []
    for sel in selections:
        cand = by_id.get(sel.candidate_id)
        if cand is None or not sel.selected or not sel.img_ids or len(sel.img_ids) != len(sel.times_rel):
            continue
        if any(not cand.start_rel <= t < cand.end_rel for t in sel.times_rel):
            continue
        items.append((cand, sel))
    items.sort(key=lambda item: (item[0].start_rel, item[0].end_rel))
    groups = _merge_selected(items)

    chosen = []
    total = Fraction(0)
    target = focus.target_duration_s
    compare = compare_person_moments(focus, duration_s)
    repeated = recurring_views(candidates, observations, target) if compare else set()

    def person_weight(start, end, anchor, selected):
        # Give each retained sample equal weight, including interior samples
        # not sent to the selector. Never transfer support from another view.
        score = selected.weight * (2 if anchor.view_id in repeated else 1)
        if not compare:
            return score
        inside = [o for o in observations if o.view_id == anchor.view_id and start <= o.time_rel < end]
        if not inside:
            return score / 2
        # Only the retained half-open interval can establish stability. A
        # single steady sample can support quality, but contributes no span.
        spans = stable_person_spans(inside, target)
        quality = int(all(steady_person(o) for o in inside))
        coverage = sum(min(target, spans.get(o.img_id, Fraction(0))) for o in inside) / (target * len(inside))
        stability = (quality + coverage) / 2
        return score * float((1 + stability) / 2)

    def available_cuts(group, remaining, occupied):
        intervals = [(group["start"], group["end"])]
        for used_start, used_end, *_ in occupied:
            intervals = [(lo, hi) for start, end in intervals
                         for lo, hi in ((start, min(end, used_start)), (max(start, used_end), end)) if lo < hi]
        evidence = [(c, s, iid, t) for c, s in group["items"] for iid, t in zip(s.img_ids, s.times_rel)]
        for lo, hi in intervals:
            take = min(hi - lo, params.max_segment_s, remaining)
            for ref in evidence:
                anchor, selected, _, t = ref
                if not lo <= t < hi:
                    continue
                left, right = lo, hi
                a, b = _clip_window(t - lo, take, hi - lo)
                start, end = lo + a, lo + b
                if focus.priority == "person" and any(
                    o.view_id == anchor.view_id and o.person_framing == "partial"
                    and start <= o.time_rel < end for o in observations
                ):
                    # A right boundary is exclusive. On the left use the midpoint
                    # to the anchor so that the partial sample stays outside.
                    for o in observations:
                        if (o.view_id == anchor.view_id and o.person_framing == "partial"
                                and lo <= o.time_rel < hi):
                            if o.time_rel < t:
                                left = max(left, (o.time_rel + t) / 2)
                            else:
                                right = min(right, o.time_rel)
                    if t >= right:
                        continue
                    a, b = _clip_window(t - left, min(take, right - left), right - left)
                    start, end = left + a, left + b
                if end - start < min(params.min_take_s, duration_s):
                    continue
                refs = [item for item in evidence if start <= item[3] < end][:4]
                if ref not in refs:
                    refs[-1] = ref
                if focus.priority == "person" and not valid_person_cut(anchor, start, end, refs, observations):
                    continue
                yield end - start == take, (start, end, anchor, selected, refs)

    while len(chosen) < params.max_segments:
        remaining = target - total
        if remaining <= 0 or (chosen and remaining <= params.tolerance_s):
            break
        options = []
        for group in groups:
            group_score = max(s.weight for _, s in group["items"])
            for full, cut in available_cuts(group, remaining, chosen):
                start, end, anchor, selected, _ = cut
                score = (person_weight(start, end, anchor, selected)
                         if focus.priority == "person" else group_score)
                options.append(((full, score, selected.weight), cut))
        if not options:
            break
        _, best = max(options, key=lambda option: option[0])
        chosen.append(best)
        total += best[1] - best[0]

    # A high-scoring middle cut can strand two unusably short tails.
    # Only rescue a short scenery plan when one continuous, selected view
    # meets the original budget. Other views may interleave in time order.
    if focus.priority == "scenery" and target - total > params.tolerance_s and params.max_segments > 0:
        by_view = sorted(items, key=lambda item: (item[0].source_id, item[0].view_id))
        alternatives = (
            cut
            for group in _merge_selected(by_view)
            for _, cut in available_cuts(group, target, ())
            if target - (cut[1] - cut[0]) <= params.tolerance_s
        )
        replacement = max(alternatives, key=lambda cut: cut[3].weight, default=None)
        if replacement is not None:
            chosen = [replacement]
            total = replacement[1] - replacement[0]

    segments = []
    for index, (start, end, anchor, selected, refs) in enumerate(sorted(chosen, key=lambda item: item[0])):
        evidence = tuple(EvidenceRef(candidate_id=cand.candidate_id, time_rel=t, view_id=cand.view_id,
                                     img_id=iid, source_id=cand.source_id,
                                     direction=direction_of(cand, sel) if direction_of else None)
                         for cand, sel, iid, t in refs)
        segments.append(SegmentDraft(segment_id=f"seg{index + 1:03d}", source_id=anchor.source_id,
                                     cut_in_rel=start, cut_out_rel=end, view_id=anchor.view_id,
                                     reason=selected.reason, evidence=evidence,
                                     relevance=selected.relevance, confidence=selected.confidence))

    if not segments:
        return SelectionPlan(
            status="empty", segments=(), target_duration_s=target, total_duration_s=Fraction(0),
            shortfall_reason="零匹配：模型未选中任何相关候选，请人工审阅候选窗口后手动选择",
        )
    if target - total > params.tolerance_s:
        shortfall = target - total
        return SelectionPlan(
            status="short", segments=tuple(segments), target_duration_s=target, total_duration_s=total,
            shortfall_reason=(
                f"可用相关素材不足：目标 {float(target):.1f}s，实际可选 {float(total):.1f}s，"
                f"缺 {float(shortfall):.1f}s；不虚构、不循环凑时长"
            ),
        )
    return SelectionPlan(status="complete", segments=tuple(segments), target_duration_s=target, total_duration_s=total)
