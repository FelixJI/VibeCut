"""Offer requested subjects without enlarging the model's candidate budget."""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction

from vibecut.analysis.candidates import candidate_observations
from vibecut.analysis.focus import FocusSpec
from vibecut.analysis.plan import CandidateWindow, Observation
from vibecut.analysis.sampling import SamplingPlan
from vibecut.analysis.subjects import subject_evidence


_QUALITY = {"good": 2, "acceptable": 1, "poor": 0}


def _window(plan: SamplingPlan, time: Fraction, fps: Fraction) -> tuple[Fraction, Fraction]:
    """Keep the proposed image between its neighbouring samples on the frame grid."""
    index = plan.times.index(time)
    left = (plan.times[index - 1] + time) / 2 if index else Fraction(0)
    right = (plan.times[index + 1] + time) / 2 if index + 1 < len(plan.times) else plan.duration_s
    start = math.ceil(max(left, time - 2) * fps) / fps
    end = math.ceil(min(right, time + 2) * fps) / fps
    return start, min(end, plan.duration_s)


def _cover(action, cameras, shown):
    """A longer interval is only a substitute if the same actual images are sent."""
    if not shown[action]:
        return None
    return next((c for c in cameras
                 if c.origin == "coverage" and c.source_id == action.source_id and c.view_id == action.view_id
                 and c.start_rel <= action.start_rel and action.end_rel <= c.end_rel
                 and all(o in shown[c] for o in shown[action])), None)


def _spare_view(camera, result, shown, counts, evidence):
    """A one-image camera may move only if every irreplaceable witness survives."""
    if camera.origin != "coverage" or len(shown[camera]) != 1:
        return False
    old = shown[camera][0]
    if counts[old.time_rel] <= 1:
        return False
    if old.motion_hint == "strong" or old.person_framing == "primary":
        if not any(old in shown[other] for other in result if other != camera):
            return False
    if old.img_id not in evidence:
        return True
    others = {topic for c in result if c != camera for o in shown[c]
              if o.time_rel == old.time_rel and o.img_id != old.img_id
              and _QUALITY[o.quality] >= _QUALITY[old.quality]
              for topic in evidence.get(o.img_id, ())}
    return evidence[old.img_id] <= others


def _replacement(chosen, base, result, protected, shown, counts, evidence):
    if chosen.quality != "good":
        return None
    # Moving the same camera retains the range of directions. Never move
    # a camera that is keeping an already retired action available.
    for camera in result:
        if (camera.view_id == chosen.view_id and camera in base and camera not in protected
                and _spare_view(camera, result, shown, counts, evidence)):
            return camera
    for action in result:
        if action.origin != "motion" or any(o.img_id in evidence for o in shown[action]):
            continue
        keeper = _cover(action, result, shown)
        if keeper is not None:
            protected.add(keeper)
            return action
    return None


def subject_candidates(
    candidates: tuple[CandidateWindow, ...], observations: list[Observation] | tuple[Observation, ...],
    plan: SamplingPlan, focus: FocusSpec, evidence: dict[str, set[str]], *,
    original_candidates: tuple[CandidateWindow, ...], max_candidates: int,
    verified_fps: Fraction, min_take_s: Fraction,
) -> tuple[CandidateWindow, ...]:
    """Prefer unrepresented subjects, then distinct instants, without choosing a clip."""
    if not evidence or not candidates or len(candidates) > max_candidates or focus.priority == "person":
        return candidates
    source = candidates[0].source_id
    if any(c.source_id != source for c in (*candidates, *original_candidates)):
        return candidates

    index = {(o.view_id, o.time_rel): o for o in observations}
    shown = {c: candidate_observations(c, index) for c in candidates}
    counts = Counter(o.time_rel for group in shown.values() for o in group)
    covered: dict[Fraction, set[str]] = {}
    for group in shown.values():
        for o in group:
            if o.img_id in evidence:
                covered.setdefault(o.time_rel, set()).update(evidence[o.img_id])

    # An earlier clarity adjustment can already have removed a redundant
    # action. Its surviving coverage is not another free slot.
    protected = set()
    for action in original_candidates:
        if action.origin != "motion" or action in shown:
            continue
        shown[action] = candidate_observations(action, index)
        keeper = _cover(action, candidates, shown)
        if keeper is None:
            return candidates
        protected.add(keeper)

    # Protect an already offered match even when a higher quality picture
    # exists at another time. Only the best images compete for new slots.
    supported = subject_evidence(focus, observations, best_only=False)
    options = (o for o in observations if o.img_id in evidence and o.time_rel in plan.times)
    pending = {o.img_id: o for o in sorted(options, key=lambda o: (o.time_rel, o.img_id))}
    result = list(candidates)
    reserved = {c.candidate_id for c in (*candidates, *original_candidates)}
    next_id = len(candidates) + 1
    # Offer roughly one four-second window per take and one alternative.
    # The selector still decides whether any of these images should be used.
    remaining = min(10, math.ceil(focus.target_duration_s / 4) + 1)

    def priority(o):
        distance = min((abs(o.time_rel - t) for t in covered), default=-abs(o.time_rel - plan.duration_s / 2))
        fresh = evidence[o.img_id] - covered.get(o.time_rel, set())
        return len(fresh - topics), len(fresh), distance, _QUALITY[o.quality]

    while pending and remaining:
        topics = set().union(*covered.values())
        # Re-rank only when coverage changes, even with a saturated budget.
        for chosen in sorted(pending.values(), key=priority, reverse=True):
            del pending[chosen.img_id]
            time = chosen.time_rel
            if evidence[chosen.img_id] <= covered.get(time, set()):
                continue
            start, end = _window(plan, time, Fraction(verified_fps))
            if end - start < min_take_s:
                continue
            while f"c{next_id:04d}" in reserved:
                next_id += 1
            window = CandidateWindow(f"c{next_id:04d}", source, start, end, chosen.view_id, "coverage", 0.3)
            if candidate_observations(window, index) != [chosen]:
                continue
            if len(result) == max_candidates:
                spare = _replacement(chosen, candidates, result, protected, shown, counts, supported)
                if spare is None:
                    continue
                result.remove(spare)
                counts.subtract(o.time_rel for o in shown[spare])
            counts[time] += 1
            result.append(window)
            shown[window] = [chosen]
            covered.setdefault(time, set()).update(evidence[chosen.img_id])
            next_id += 1
            remaining -= 1
            break
    return tuple(result)
