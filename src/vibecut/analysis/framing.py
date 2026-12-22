"""Compare person framing on synchronous samples before and after the cut."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

from vibecut.analysis.focus import FocusSpec
from vibecut.analysis.plan import CandidateWindow, ModelSelection, Observation


def person_candidates(
    candidates: tuple[CandidateWindow, ...], observations: tuple[Observation, ...], *, max_candidates: int,
) -> tuple[CandidateWindow, ...]:
    """Offer other cameras at the same instant, never transfer a detection across views."""
    by_time = {}
    for sample in observations:
        by_time.setdefault(sample.time_rel, {})[sample.view_id] = sample.person_framing
    if not any("primary" in frame.values() for frame in by_time.values()):
        return candidates

    def primary_views(candidate):
        # Restrict alternatives to timestamps where the original view was also observed.
        frames = [frame for t, frame in by_time.items()
                  if candidate.start_rel <= t < candidate.end_rel and candidate.view_id in frame]
        clear = {view for frame in frames for view, role in frame.items() if role == "primary"}
        clear.difference_update(view for frame in frames for view, role in frame.items() if role == "partial")
        return sorted(clear, key=lambda view: (-sum(f.get(view) == "primary" for f in frames), view))

    options = [primary_views(c) for c in candidates]
    result = list(candidates)
    ids = {c.candidate_id for c in candidates}
    next_id = len(candidates) + 1
    # A coverage slot is the only guaranteed appearance of that direction.
    # Replace weak motion slots first, then exchange coverage views in pairs.
    weak = {i for i, c in enumerate(candidates) if c.view_id not in options[i]}
    motion = [i for i in sorted(weak) if candidates[i].origin == "motion"]
    coverage = {c.view_id: i for i, c in enumerate(candidates) if c.origin == "coverage"}
    # Rescue weak windows first. Offer another clear composition with spare
    # slots, without swapping out an already clear camera.
    strong = [i for i in range(len(candidates)) if i not in weak]
    for i in sorted(weak) + strong:
        original = candidates[i]
        if i not in weak and (i not in strong or len(result) >= max_candidates):
            continue
        for view in options[i]:
            if any(c.view_id == view and c.start_rel == original.start_rel and c.end_rel == original.end_rel
                   for c in result):
                continue
            alternative = replace(original, view_id=view, origin="coverage", score=0.3)
            if i in motion:
                result[i] = alternative
                motion.remove(i)
            elif len(result) < max_candidates:
                while f"c{next_id:04d}" in ids:
                    next_id += 1
                result.append(replace(alternative, candidate_id=f"c{next_id:04d}"))
                next_id += 1
            elif motion:
                slot = motion.pop()
                result[slot] = replace(alternative, candidate_id=result[slot].candidate_id)
                weak.remove(slot)
            elif original.origin == "coverage" and coverage.get(view) in weak:
                slot = coverage[view]
                other = result[slot]
                if not any(other.start_rel <= t < other.end_rel and original.view_id in frame
                           for t, frame in by_time.items()):
                    continue
                result[i] = alternative
                result[slot] = replace(other, view_id=original.view_id)
                weak.remove(slot)
            else:
                continue
            weak.discard(i)
            break
    return tuple(sorted(result, key=lambda c: (c.start_rel, c.view_id)))


def compare_person_moments(focus: FocusSpec, duration: Fraction) -> bool:
    """Avoid a recurrence preference for short sources or specific action requests."""
    return (focus.priority == "person" and duration > focus.target_duration_s
            and not (focus.action_weight or focus.include_terms or focus.exclude_terms))


def steady_person(sample: Observation) -> bool:
    return (sample.person_framing == "primary" and sample.quality == "good"
            and sample.motion_hint == "static")


def stable_person_spans(observations, max_gap: Fraction) -> dict[str, Fraction]:
    """Measure consecutive steady samples, without counting bursts as elapsed time.

    This context can rank a shot. It never extends a candidate or its evidence.
    """
    spans = {}
    run = []

    def finish():
        if len(run) > 1:
            span = run[-1].time_rel - run[0].time_rel
            spans.update((o.img_id, span) for o in run)
        run.clear()

    for sample in sorted(observations, key=lambda o: (o.view_id, o.time_rel)):
        steady = steady_person(sample)
        if run and (not steady or sample.view_id != run[-1].view_id
                    or sample.time_rel - run[-1].time_rel > max_gap):
            finish()
        if steady:
            run.append(sample)
    finish()
    return spans


def recurring_views(candidates, observations, separation: Fraction) -> set[str]:
    """Repeated framing is a weak prior, never evidence for a different cut."""
    times: dict[str, set[Fraction]] = {}
    for candidate in candidates:
        samples = [o for o in observations if o.view_id == candidate.view_id
                   and candidate.start_rel <= o.time_rel < candidate.end_rel]
        if any(o.person_framing == "partial" for o in samples):
            continue
        times.setdefault(candidate.view_id, set()).update(
            o.time_rel for o in samples if o.person_framing == "primary"
        )
    return {view for view, points in times.items() if points and max(points) - min(points) >= separation}


def person_samples(
    candidate: CandidateWindow, observations: dict[tuple[str, Fraction], Observation], top: list[Observation],
) -> list[Observation]:
    """Keep the original endpoint behavior for older observation batches."""
    samples = [o for (view, t), o in observations.items()
               if view == candidate.view_id and candidate.start_rel <= t < candidate.end_rel]
    if all(o.person_framing is None for o in samples):
        return top
    clear = sorted((o for o in samples if o.person_framing == "primary"), key=lambda o: o.time_rel)
    if len(clear) > 2:
        return [clear[0], clear[-1]]
    return clear


def valid_person_cut(
    anchor: CandidateWindow, start: Fraction, end: Fraction,
    refs: list[tuple[CandidateWindow, ModelSelection, str, Fraction]], observations: tuple[Observation, ...],
) -> bool:
    """Inspect the retained camera after trimming, overlap removal and evidence capping."""
    inside = {(o.img_id, o.time_rel): o.person_framing for o in observations
              if o.view_id == anchor.view_id and start <= o.time_rel < end}
    if not observations:
        return True
    if not inside or "partial" in inside.values():
        return False
    required = None if all(role is None for role in inside.values()) else "primary"
    return bool(refs) and all(
        c.view_id == anchor.view_id and c.source_id == anchor.source_id
        and (iid, time) in inside and inside[iid, time] == required
        for c, _, iid, time in refs
    )
