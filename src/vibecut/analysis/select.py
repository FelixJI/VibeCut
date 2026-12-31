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

import math
from dataclasses import dataclass
from fractions import Fraction

from vibecut.analysis.coverage import allocate_coverage, coverage_bounds, coverage_report, window_key
from vibecut.analysis.focus import FocusSpec
from vibecut.analysis.frames import displays_picture, fit_frame_window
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


def _keep_picture(
    start: Fraction, end: Fraction, left: Fraction, right: Fraction, t: Fraction,
    rate: Fraction, fps: Fraction, minimum: Fraction, *, after: Fraction | None = None,
) -> tuple[Fraction, Fraction, tuple[Fraction, Fraction]] | None:
    """Return the take and its playable window on one output clock."""
    window = fit_frame_window(start, end, fps, [t], rate)
    if window is not None and (after is None or start > after):
        return start, end, window

    length = end - start
    # A slow input picture can occur too far after the proposed cut.
    # Try a displayed start, leaving space for the whole anchor picture
    # whenever the duration allows. Never borrow the next occupied range.
    first = math.ceil(start * rate) / rate
    earliest = max(start, t + 1 / rate - length)
    aligned = math.ceil(earliest * rate) / rate
    # At the end of an interval, moving forward can leave too little
    # footage. Also try the preceding source frame and the latest start
    # that leaves a full take, on both the source and output grids.
    previous = math.floor(start * rate) / rate
    last = min(right - length, t)
    source_start = math.floor(last * rate) / rate
    tick_start = t - math.ceil((t - last) * fps) / fps

    def find_take(starts):
        best = None
        for begin in dict.fromkeys(starts):
            if not left <= begin <= t or (after is not None and begin <= after):
                continue
            stop = min(begin + length, right)
            if stop <= t or stop - begin < minimum:
                continue
            window = fit_frame_window(begin, stop, fps, [t], rate)
            if window is not None:
                if stop - begin == length:
                    return begin, stop, window
                if best is None or begin < best[0]:
                    best = begin, stop, window
        return best

    take = find_take((aligned, earliest, first, previous, last, source_start, tick_start, left, t))
    if take is not None:
        return take

    # Snapping to the next input frame can shorten the take below the
    # minimum. Allow up to one output tick before that frame, then try
    # the first phase with the anchor exactly on an output tick.
    lead = max(last, math.ceil(last * rate) / rate - 1 / fps)
    next_tick = t - math.floor((t - lead) * fps) / fps
    return find_take((lead, next_tick))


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


def _playable_seconds(cuts, rate, fps):
    """Sum complete output frames, or reject a mixed/unplayable timeline."""
    duration = Fraction(0)
    for start, end, times in cuts:
        window = fit_frame_window(start, end, fps, times, rate)
        if window is None:
            return None
        duration += window[1] - window[0]
    return duration


def plan_duration_at(plan: SelectionPlan, rate: Fraction, fps: Fraction) -> Fraction | None:
    cuts = ((s.cut_in_rel, s.cut_out_rel,
             [r.time_rel for r in s.evidence if s.anchor_img_id is None or r.img_id == s.anchor_img_id])
            for s in plan.segments)
    return _playable_seconds(cuts, rate, fps)


def build_selection_plan(
    candidates: tuple[CandidateWindow, ...],
    selections: tuple[ModelSelection, ...],
    focus: FocusSpec,
    duration_s: Fraction,
    params: SelectionParams | None = None,
    *,
    direction_of=None,
    verified_fps: Fraction | None = None,
    project_fps: Fraction | None = None,
    observations: tuple[Observation, ...] | list[Observation] = (),
    coverage_mode: str | None = None,
) -> SelectionPlan:
    # A single sequence must play on one clock. Never combine cuts
    # playable only at the project rate with source-rate-only cuts.
    params = params or SelectionParams()

    def plan_at(fps, mode=None):
        return _build_plan(candidates, selections, focus, duration_s, params,
                           direction_of, observations, verified_fps, fps, mode)

    normal = _ordinary_plan(plan_at, verified_fps, project_fps, focus.target_duration_s, params.tolerance_s)
    if coverage_mode is None:
        return normal

    # Do not switch a playable project to a different clock just to improve
    # distribution. Keep the original result on an equal score.
    project = project_fps or verified_fps

    def merit(plan):
        length = plan.total_duration_s
        direct = True
        if verified_fps is not None:
            length = plan_duration_at(plan, verified_fps, project)
            if length is None:
                direct = False
                length = plan_duration_at(plan, verified_fps, verified_fps)
        if length is None:
            return -1, Fraction(0), False
        return coverage_report(coverage_mode, duration_s, plan, candidates)["covered"], length, direct

    choices = [normal, plan_at(project, coverage_mode)]
    if not merit(normal)[2]:
        choices.append(plan_at(verified_fps, coverage_mode))
    return max(choices, key=merit)


def _ordinary_plan(plan_at, verified_fps, project_fps, target, tolerance):
    plan = plan_at(project_fps or verified_fps)
    if (verified_fps and project_fps and project_fps != verified_fps
            and plan.status != "complete"):
        original = plan_at(verified_fps)
        if not plan.segments and original.segments:
            return original
        # Prefer a directly playable project. Only switch away from it
        # when whole source frames bring a short cut within tolerance.
        if original.status == "complete":
            duration = plan_duration_at(original, verified_fps, verified_fps)
            if duration is not None and target - duration <= tolerance:
                return original
    return plan


def _build_plan(candidates, selections, focus, duration_s, params, direction_of,
                observations, verified_fps, output_fps, coverage_mode):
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

    frame_limited = False
    times = sorted({t for _, s in items for t in s.times_rel}) if coverage_mode else ()

    def available_cuts(group, remaining, occupied, placement=None):
        nonlocal frame_limited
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
                if placement:
                    left, right = coverage_bounds(lo, hi, t, times, verified_fps, take, placement)
                    if not left <= t < right:
                        continue
                a, b = _clip_window(t - left, take, right - left)
                start, end = left + a, left + b
                after = None
                if focus.priority == "person":
                    # A partial picture at the end is excluded by a half-open
                    # take. At the start it must be strictly before the take.
                    partials = [o.time_rel for o in observations if o.view_id == anchor.view_id
                                and o.person_framing == "partial" and left <= o.time_rel < right]
                    after = max((p for p in partials if p < t), default=None)
                    right = min((p for p in partials if p >= t), default=right)
                    if t >= right:
                        continue
                    # Keep the original midpoint policy for trimming a partial
                    # picture. For a clean proposal, any earlier adjustment
                    # strictly after the preceding partial is still eligible.
                    if (after is not None and start <= after) or end > right:
                        if after is not None:
                            midpoint = (after + t) / 2
                            left = min(start, midpoint) if after < start else midpoint
                        a, b = _clip_window(t - left, take, right - left)
                        start, end = left + a, left + b
                minimum = min(params.min_take_s, duration_s)
                if end - start < minimum:
                    continue
                window = None
                if verified_fps is not None:
                    adjusted = _keep_picture(start, end, left, right, t, verified_fps, output_fps,
                                             minimum, after=after)
                    if adjusted is None:
                        frame_limited = True
                        continue
                    start, end, window = adjusted
                refs = [item for item in evidence if start <= item[3] < end][:4]
                if ref not in refs:
                    refs[-1] = ref
                if focus.priority == "person" and not valid_person_cut(anchor, start, end, refs, observations):
                    continue
                if window is not None and len(refs) > 1:
                    refs = [r for r in refs if displays_picture(*window, output_fps, r[3], verified_fps)]
                # Track the deciding picture separately from citation order.
                yield end - start == take, (start, end, anchor, selected, (ref, refs)), t

    if coverage_mode:
        def offers(length, occupied, placement):
            for group in groups:
                for _, cut, at in available_cuts(group, length, occupied, placement):
                    start, end, anchor, selected, _ = cut
                    score = (person_weight(start, end, anchor, selected)
                             if focus.priority == "person" else selected.weight)
                    yield at, score, cut

        chosen = allocate_coverage(coverage_mode, duration_s, target, min(params.min_take_s, duration_s),
                                   params.max_segments, output_fps if verified_fps else None, offers)
        total = sum((end - start for start, end, *_ in chosen), Fraction(0))
    covered = len(chosen)

    while len(chosen) < params.max_segments:
        remaining = target - total
        if remaining <= 0:
            break
        if chosen and remaining <= params.tolerance_s and not coverage_mode:
            # The source intervals may just meet tolerance while their
            # whole output frames do not. Only spend unused source time.
            if verified_fps is None or remaining < min(params.min_take_s, duration_s):
                break
            cuts = ((a, b, [primary[3]]) for a, b, _, _, (primary, _) in chosen)
            visible = _playable_seconds(cuts, verified_fps, output_fps)
            if visible is None or target - visible <= params.tolerance_s:
                break
        options = []
        for group in groups:
            group_score = max(s.weight for _, s in group["items"])
            for full, cut, _ in available_cuts(group, remaining, chosen):
                start, end, anchor, selected, _ = cut
                if coverage_mode and any(window_key(anchor) == window_key(used[2]) for used in chosen):
                    continue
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
    if covered < 2 and focus.priority == "scenery" and target - total > params.tolerance_s and params.max_segments > 0:
        by_view = sorted(items, key=lambda item: (item[0].source_id, item[0].view_id))
        alternatives = (
            cut
            for group in _merge_selected(by_view)
            for _, cut, _ in available_cuts(group, target, ())
            if target - (cut[1] - cut[0]) <= params.tolerance_s
        )
        replacement = max(alternatives, key=lambda cut: cut[3].weight, default=None)
        if replacement is not None:
            chosen = [replacement]
            total = replacement[1] - replacement[0]

    segments = []
    for index, (start, end, anchor, selected, citations) in enumerate(sorted(chosen, key=lambda item: item[0])):
        primary, refs = citations
        evidence = tuple(EvidenceRef(candidate_id=cand.candidate_id, time_rel=t, view_id=cand.view_id,
                                     img_id=iid, source_id=cand.source_id,
                                     direction=direction_of(cand, sel) if direction_of else None)
                         for cand, sel, iid, t in refs)
        segments.append(SegmentDraft(segment_id=f"seg{index + 1:03d}", source_id=anchor.source_id,
                                     cut_in_rel=start, cut_out_rel=end, view_id=anchor.view_id,
                                     reason=selected.reason, evidence=evidence,
                                     relevance=selected.relevance, confidence=selected.confidence,
                                     anchor_img_id=primary[2] if verified_fps and len(refs) > 1 else None))

    if not segments:
        return SelectionPlan(
            status="empty", segments=(), target_duration_s=target, total_duration_s=Fraction(0),
            shortfall_reason=("无法在可用时段内保留所选证据帧，请检查目标时长、候选范围或工程帧率"
                              if frame_limited else "零匹配：模型未选中任何相关候选，请人工审阅候选窗口后手动选择"),
        )
    if target - total > params.tolerance_s:
        shortfall = target - total
        return SelectionPlan(
            status="short", segments=tuple(segments), target_duration_s=target, total_duration_s=total,
            shortfall_reason=(
                f"可用相关素材不足：目标 {float(target):.1f}s，实际可选 {float(total):.1f}s，"
                f"缺 {float(shortfall):.1f}s；不虚构、不循环凑时长"
                + ("。部分时段无法保留所选证据帧" if frame_limited else "")
            ),
        )
    return SelectionPlan(status="complete", segments=tuple(segments), target_duration_s=target, total_duration_s=total)
