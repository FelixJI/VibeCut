"""Bounded candidate discovery from cheap features.

Guarantees (task #5 contract):
  * full-time-span coverage - every third of the timeline contributes at
    least sampled coverage candidates (plus motion windows within the remaining budget);
  * bounded candidate count (``max_candidates``);
  * each candidate carries a view id (equatorial view whose yaw centre is
    nearest the sector) and a bounded [0,1] score;
  * stable ids (c0001...) ordered by (start, view) so caches and evidence
    stay deterministic.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from fractions import Fraction

from vibecut.analysis.features import SECTOR_COUNT, SampleFeatures, sector_yaw_center
from vibecut.analysis.focus import FocusSpec
from vibecut.analysis.frames import fit_frame_window
from vibecut.analysis.select import _clip_window
from vibecut.analysis.plan import CandidateWindow, Observation
from vibecut.analysis.sampling import SamplingPlan
from vibecut.analysis.views import ViewSpec, equatorial_views, wrap_yaw_deg


def _nearest_view(views: tuple[ViewSpec, ...], yaw: float) -> ViewSpec:
    best, best_d = views[0], 1e9
    for v in views:
        d = abs(wrap_yaw_deg(v.yaw_deg - yaw))
        if d < best_d:
            best, best_d = v, d
    return best


def discover_candidates(
    features: tuple[SampleFeatures, ...],
    plan: SamplingPlan,
    *,
    source_id: str,
    max_candidates: int = 24,
    min_len_s: Fraction = Fraction(2),
    max_len_s: Fraction = Fraction(12),
    motion_floor: float = 0.01,
) -> tuple[CandidateWindow, ...]:
    duration = plan.duration_s
    eq = equatorial_views(plan.views)
    if not eq:
        raise ValueError("sampling plan has no equatorial views")
    min_len = min(min_len_s, duration)
    max_len = min(max_len_s, duration)

    windows: list[tuple[Fraction, Fraction, int, str, float]] = []  # start, end, sector, origin, score

    for s in range(SECTOR_COUNT):
        motions = [f.motion[s] if s < len(f.motion) else 0.0 for f in features]
        if not motions or max(motions) <= 0.0:
            continue
        peak_thr = max(motion_floor, 0.5 * max(motions))
        for f in features:
            m = f.motion[s] if s < len(f.motion) else 0.0
            if m < peak_thr or m <= 0:
                continue
            half = min(max(min_len, Fraction(4)), max_len) / 2
            start = max(Fraction(0), f.time - half)
            end = min(duration, f.time + half)
            if end - start <= 0:
                continue
            windows.append((start, end, s, "motion", min(1.0, 0.25 + m * 3.0)))

    # merge overlapping windows of the same sector
    merged: list[dict] = []
    for start, end, s, origin, score in sorted(windows, key=lambda w: (w[2], w[0])):
        for m in merged:
            if m["sector"] == s and start <= m["end"] and end >= m["start"]:
                m["start"] = min(m["start"], start)
                m["end"] = max(m["end"], end)
                m["score"] = max(m["score"], score)
                m["origin"] = "motion" if origin == "motion" or m["origin"] == "motion" else "coverage"
                break
        else:
            merged.append({"start": start, "end": end, "sector": s, "origin": origin, "score": score})

    # Reserve one sampled coverage window per direction, including the poles.
    # Motion candidates use only the remaining slots; all candidates stay bounded.
    coverage = []
    count = min(max_candidates, len(plan.views))
    if count == 0:
        return ()
    # View registration groups cameras by pitch. Give each ring coverage
    # throughout source time even when motion nominations cluster early.
    rings: dict[float, list[ViewSpec]] = {}
    for view in plan.views[:count]:
        rings.setdefault(view.pitch_deg, []).append(view)
    half = max(min_len, min(max_len, duration / len(plan.times))) / 2
    # Custom cameras can also accompany a full ring. Distribute sparse
    # pitches together instead of placing each singleton at the midpoint.
    coverage_groups = [ring for ring in rings.values() if len(ring) >= 3]
    sparse_views = [view for view in plan.views[:count] if len(rings[view.pitch_deg]) < 3]
    if sparse_views:
        coverage_groups.append(sparse_views)
    for ring in coverage_groups:
        for index, view in enumerate(ring):
            target = duration * Fraction(2 * index + 1, 2 * len(ring))
            sample = min(plan.times, key=lambda t: abs(t - target))
            coverage.append((max(Fraction(0), sample - half), min(duration, sample + half), view, "coverage", 0.3))
    motion = []
    for m in sorted(merged, key=lambda m: -m["score"]):
        if m["origin"] != "motion":
            continue
        view = _nearest_view(eq, sector_yaw_center(m["sector"]))
        # Do not offer a temporal window that has no actual sampled image.
        if any(m["start"] <= t < m["end"] for t in plan.times):
            motion.append((m["start"], m["end"], view, m["origin"], m["score"]))
    windows = sorted(coverage + motion[:max_candidates - len(coverage)], key=lambda m: (m[0], m[2].view_id))
    return tuple(
        CandidateWindow(candidate_id=f"c{i + 1:04d}", source_id=source_id,
                        start_rel=start, end_rel=end, view_id=view.view_id, origin=origin, score=round(score, 4))
        for i, (start, end, view, origin, score) in enumerate(windows)
    )


def candidate_observations(
    candidate: CandidateWindow, observations: dict[tuple[str, Fraction], Observation],
) -> list[Observation]:
    """Use the first and last available same-view samples inside the half-open window."""
    start, end = candidate.start_rel, candidate.end_rel
    samples = sorted(
        (o for (view, t), o in observations.items() if view == candidate.view_id and start <= t < end),
        key=lambda o: o.time_rel,
    )
    if len(samples) > 2:
        samples = [samples[0], samples[-1]]
    # Preserve the selector's existing nearest-boundary-first presentation order.
    return sorted(samples, key=lambda o: min(o.time_rel - start, end - o.time_rel))


def _dense_take(t, views, lookup, duration, minimum):
    """Find a full take with this image first or last in the selector."""
    start = min(t, duration - minimum)
    for view in sorted(views):
        # The latest feasible start can still make t the first sample
        # when there is less than one minimum-length take after it.
        if start == t or not any(v == view and start <= when < t for v, when in lookup):
            return view, start, start + minimum
        # Otherwise t must be last. The next sample is an exclusive
        # bound on a displayed frame. Cutting halfway there can leave
        # less than one whole frame for t and break draft rendering.
        end = min((when for v, when in lookup if v == view and when > t), default=duration)
        if end >= minimum:
            return view, end - minimum, end
    return None


def _project_end(shot, times, view_samples, duration, rate, fps):
    """Leave room to render a final picture cited on its own, without changing the summary."""
    if len(times) < 2 or not fps or fps == rate:
        return shot
    last = max(times)
    if fit_frame_window(shot.start_rel, shot.end_rel, fps, [last], rate):
        return shot

    # The last frame must fit an entire output tick. Never include a new
    # sample or pass the source end to create that space.
    right = min((t for _, t in view_samples if t > last), default=duration)
    right = min(right, shot.start_rel + 4)
    ticks = math.ceil((last - shot.start_rel) * fps) + 1
    for stop in (last + 1 / fps, shot.start_rel + ticks / fps):
        end = min(right, math.ceil(stop * rate) / rate)
        if end > shot.end_rel and fit_frame_window(shot.start_rel, end, fps, [last], rate):
            return replace(shot, end_rel=end)
    return shot


def _can_share(shot, t, rate, fps, minimum, duration_limit):
    """Can another sample's take stand in for a shot centred on this picture?"""
    if not fps or fps == rate:
        return True
    left = shot.start_rel
    duration = shot.end_rel - left
    # The output phase also depends on a fractional duration between the
    # full and shortest cuts. Use the same centre and bounds as selection.
    for take in {duration, minimum, min(duration_limit, duration)}:
        a, b = _clip_window(t - left, take, duration)
        if fit_frame_window(left + a, left + b, fps, [t], rate) is None:
            return False
    return True


def _fit_coverage(candidates, options, shown, lookup, weak, free, slots, *,
                  plan_duration, rate, fps, minimum, duration_limit):
    """Fit actual endpoint pictures to vacant or replaceable camera slots."""
    movable = {c.view_id: c for c in weak}
    if not movable and not free:
        return (), set()
    # Prefer a camera whose old images also appear in retained motion.
    cost = {}
    for view, shot in movable.items():
        same = {t for c in candidates if c != shot and c.view_id == view for t in shown[c]}
        cost[view] = len(shown[shot] - same)
    fixed = {t for c in candidates if c not in weak for t in shown[c]}
    # A retired time needs any actual endpoint. A new clear picture needs
    # a best camera at that time. One shot can meet either or both needs.
    original = {t for c in weak for t in shown[c]} - fixed
    wanted = {t: views for t, _, views, *_ in options}
    choices = {t: [] for t in wanted}
    witnesses = {t: [] for t in original}
    clear = {}
    per_view = {}
    for key, observation in lookup.items():
        per_view.setdefault(key[0], {})[key] = observation
    for t, _, views, view, start, end in options:
        for camera in [view, *sorted(views - {view})]:
            if not free and camera not in movable:
                continue
            shot = CandidateWindow("", candidates[0].source_id, start, end, camera, "coverage", 0.3)
            times = {o.time_rel for o in candidate_observations(shot, per_view[camera])}
            if t not in times:
                continue
            shot = _project_end(shot, times, per_view[camera], plan_duration, rate, fps)
            # When a right-aligned trim would shift the first visible
            # frame, keep the start on its sample if both clocks allow it.
            if (len(times) == 2 and start == min(times) and fps and fps != rate
                    and minimum < duration_limit < shot.end_rel - start
                    and all(fit_frame_window(start, start + duration_limit, clock, [max(times)], rate)
                            for clock in (rate, fps))):
                shot = replace(shot, end_rel=start + duration_limit)
            if shot in clear:
                continue
            shown[shot] = times
            # A second endpoint cannot replace its own nomination when
            # only the source clock can display it at this boundary.
            clear[shot] = {at for at in times if camera in wanted.get(at, ()) and (
                at == t or _can_share(shot, at, rate, fps, minimum, duration_limit)
            )}
            for at in clear[shot]:
                choices[at].append(shot)
            for at in times & original:
                witnesses[at].append(shot)

    # Retain the priority order for sparse opportunities. If a camera
    # changes, its old endpoints can be split among independent offers.
    chosen = []
    required = set()
    assigned = ()
    removed = set()
    # Bound ambiguous tie searches per analysis. On exhaustion retain
    # the last verified assignment, never an incomplete branch.
    remaining = 4096
    tried = set()
    paired = {at for times in shown.values() if len(times) == 2 for at in times}

    def minimum_slots(need):
        # A selection request includes at most two endpoints per shot.
        return len(need) - len(need & paired) // 2

    def fit(need, times, available, vacancies, slot_limit):
        nonlocal remaining
        # Even if every unspent camera keeps its original window, the
        # old and new instants must fit in the total remaining slots.
        if remaining <= 0 or minimum_slots(need | times) > len(available) + vacancies:
            return None
        state = (need, times, available, vacancies, slot_limit)
        if state in tried:
            return None
        lost = times - {t for v in available for t in shown[movable[v]]}
        if not need and not lost:
            return (), set(movable) - available
        if minimum_slots(need | lost) > slot_limit:
            return None
        remaining -= 1
        # Spending the only witness of an old time immediately creates
        # an obligation. Do not branch on unrelated cameras first.
        table = witnesses if lost else choices
        at = min(lost or need, key=lambda t: (len(table[t]), t))

        def rank(c):
            return c not in assigned, -len(need & clear[c]), 0 if vacancies else cost[c.view_id]

        feasible = (c for c in table[at] if vacancies or c.view_id in available)
        for shot in sorted(feasible, key=rank):
            still = need - clear[shot]
            old = times - shown[shot]
            if vacancies:
                rest = fit(still, old, available, vacancies - 1, slot_limit - 1)
                if rest is not None:
                    return (shot,) + rest[0], rest[1]
            if shot.view_id in available:
                rest = fit(still, old, available - {shot.view_id}, vacancies, slot_limit - 1)
                if rest is not None:
                    return (shot,) + rest[0], rest[1]
        tried.add(state)
        return None

    # Preserve the widely spaced picks first, then use a spare endpoint.
    def priority(item):
        t, value = item[:2]
        if not chosen:
            return value, -abs(t - plan_duration / 2) if slots <= 1 else -t
        return min(abs(t - previous) for previous in chosen), value

    while options and remaining:
        item = max(options, key=priority)
        options.remove(item)
        t = item[0]
        if t in required or not choices[t]:
            continue
        if len(assigned) < free:
            shot = max(choices[t], key=lambda c: len(clear[c] - required))
            assigned += (shot,)
            required.update(clear[shot])
            chosen.append(t)
            continue
        need = frozenset(required | {t})
        # Prefer vacancies and duplicates over changing an old time.
        for slot_limit in range(minimum_slots(need), free + len(weak) + 1):
            trial = fit(need, frozenset(original), frozenset(movable), free, slot_limit)
            if trial is not None:
                assigned, removed = trial
                required = {at for shot in assigned for at in clear[shot]}
                chosen.append(t)
                break
    # A feasible search can have used a weak camera while leaving a
    # vacancy. Keep its original window as well whenever there is room.
    count = max(0, len(assigned) - free)
    shifted = {movable[v] for v in sorted(removed, key=lambda v: (cost[v], v))[:count]}
    return assigned, shifted


def _replaceable(base, shown, lookup, allow_coverage_shift):
    """Identify redundant motion and the cameras still free to change time."""
    # Both containment and actual selector images matter. A wider shot
    # can hide a shorter one's only image between its two endpoints.
    coverage = [c for c in base if c.origin == "coverage" and shown[c]]
    duplicates = []
    protected = set()
    for motion in sorted((c for c in base if c.origin == "motion"), key=lambda c: c.score):
        keeper = next((c for c in coverage if c.view_id == motion.view_id
                       and c.source_id == motion.source_id
                       and c.start_rel <= motion.start_rel and motion.end_rel <= c.end_rel
                       and shown[motion] and shown[motion] <= shown[c]), None)
        if keeper is not None:
            duplicates.append(motion)
            protected.add(keeper)

    weak = []
    # An already expanded set can have several windows per camera. Its
    # original motion witnesses are no longer identifiable. Keep them all.
    original = len({c.view_id for c in coverage}) == len(coverage)
    if allow_coverage_shift and original:
        # Shift a camera's poor coverage only if every original instant
        # still has another camera. Even a poor image can be the only
        # record of an action or a clearly framed person in this direction.
        weak = [c for c in coverage if c not in protected and all(
            o.quality == "poor" and o.motion_hint != "strong" and o.person_framing != "primary"
            for (view, t), o in lookup.items()
            if view == c.view_id and c.start_rel <= t < c.end_rel
        )]
    return duplicates, weak


def _general_scenery(focus: FocusSpec | None) -> bool:
    """Only move an existing viewpoint in time for an unqualified scenic edit."""
    if focus is None or focus.priority == "person" or focus.include_terms or focus.exclude_terms:
        return False
    # A priority flag alone cannot rule out a named subject or a moment
    # like "第12秒". Ignore only an explicit output length, then require
    # the entire remaining request to refer to general scenery.
    text = re.sub(r"\s+", "", focus.text)
    text = re.sub(r"(?:剪出|剪成|剪辑成|成片|总长|目标)\d+(?:\.\d+)?(?:秒钟?|分钟?|s|min)的?",
                  "", text, count=1, flags=re.IGNORECASE)
    return re.fullmatch(
        r"请?只?(?:想看|保留|看|拍|优先|以)?(?:沿途的?|路上的?|旅行的?)?(?:风景|景色|风光)(?:优先|为主|短片|集锦)?",
        text.strip("，,。.!！；;"),
    ) is not None


def observed_candidates(
    candidates: tuple[CandidateWindow, ...], observations: list[Observation] | tuple[Observation, ...],
    plan: SamplingPlan, *, max_candidates: int, verified_fps: Fraction, min_take_s: Fraction = Fraction(1),
    focus: FocusSpec | None = None, project_fps: Fraction | None = None,
    max_segment_s: Fraction | None = None,
) -> tuple[CandidateWindow, ...]:
    """Offer clear views from a fresh discovery result, preserving actions and sample times."""
    slots = max_candidates - len(candidates)
    if slots < 0 or not candidates:
        return candidates
    allow_coverage_shift = _general_scenery(focus)
    quality = {"good": 2, "acceptable": 1, "poor": 0}
    lookup = {(o.view_id, o.time_rel): o for o in observations}
    by_time = {}
    for o in observations:
        by_time.setdefault(o.time_rel, {})[o.view_id] = quality[o.quality]

    # A long candidate can span a good picture without ever presenting
    # it. Only count images that the selection request actually includes.
    shown = {c: {o.time_rel for o in candidate_observations(c, lookup)} for c in candidates}
    offered = {(c.view_id, t) for c in candidates for t in shown[c]}
    # One second may end inside a source frame. The model can select
    # either endpoint image, so keep both whole on the verified grid.
    rate = Fraction(verified_fps)

    def edge(when):
        return math.ceil(when * rate) / rate

    minimum = min(min_take_s, plan.duration_s)
    options = []
    for i, t in enumerate(plan.times):
        frame = by_time.get(t)
        if not frame or len(set(frame.values())) < 2:
            continue
        best = max(frame.values())
        views = {view for view, value in frame.items() if value == best}
        if any((view, t) in offered for view in views):
            continue

        # Bound the shot by the neighbouring samples and the same four
        # seconds used for motion. The proposed picture must reach the
        # selector even when only the two endpoint samples are sent.
        lo = (plan.times[i - 1] + t) / 2 if i else Fraction(0)
        hi = (t + plan.times[i + 1]) / 2 if i + 1 < len(plan.times) else plan.duration_s
        start, end = edge(max(lo, t - 2)), min(edge(min(hi, t + 2)), plan.duration_s)
        view = min(views)
        if end - start < minimum:
            take = _dense_take(t, views, lookup, plan.duration_s, minimum)
            if take is None:
                continue
            view, start, end = take
            # Keep the exact minimum at the end of a short source. Moving
            # the start backwards can hide the first image in the summary.
            end = min(edge(end), plan.duration_s)
        options.append((t, best, views, view, start, end))

    if not options:
        return candidates
    duplicates, weak = _replaceable(candidates, shown, lookup, allow_coverage_shift)
    free = slots + len(duplicates)
    target = focus.target_duration_s if focus else plan.duration_s
    additions, retired = _fit_coverage(
        candidates, options, shown, lookup, weak, free, slots,
        plan_duration=plan.duration_s, rate=rate, fps=project_fps, minimum=minimum,
        duration_limit=min(max_segment_s, target) if max_segment_s is not None else target,
    )
    retired.update(duplicates[:max(0, len(additions) - slots)])
    ids = {c.candidate_id for c in candidates}
    next_id = len(candidates) + 1
    result = [c for c in candidates if c not in retired]
    for c in additions:
        while f"c{next_id:04d}" in ids:
            next_id += 1
        result.append(replace(c, candidate_id=f"c{next_id:04d}"))
        next_id += 1
    return tuple(result)
