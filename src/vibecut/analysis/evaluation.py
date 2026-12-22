"""Local scoring of analysis rounds against pre-frozen labels (task #12, experiment A).

Pure, standard-library-only functions over the analysis-local data objects of
:mod:`vibecut.analysis.plan`; results are plain dicts with exact values.
Every interval is half-open ``[start, end)`` in exact ``Fraction`` seconds,
so boundary contact never counts.

Contract (conservative on purpose, so statistics never inflate):
* :class:`FrozenEvent` is keyed by ``(source_id, event_id)``.  One real event
  visible in several adjacent/seam views is one event with a view set and is
  counted once; the same id in another source is a different event.
* *sampled*: a successfully parsed :class:`~vibecut.analysis.plan.Observation`
  of the same round lies inside the event range (and in an admissible view when
  the label restricts views).  *selected*: additionally a selected segment of
  the same source cites evidence of a really observed image (same
  img_id/time/view) lying inside both the segment and the event.
* ``sampled/total`` and ``selected/sampled`` are exact counts; a zero
  denominator gives ``None``.  Empty plans and incomplete analyses are
  reported separately.
* :class:`SemanticLabel` (GAC2): a selected segment is *relevant* only when its
  whole duration is covered by relevant labels (and *irrelevant* only when
  wholly covered by irrelevant ones).  Anything else - unlabelled or only
  partially labelled - is reported as ``unlabelled``, never as negative.
* :class:`ReferenceCut` is positive-only and yields temporal coverage only;
  coverage is never turned into a relevance rate and time outside it is not a
  negative sample.
* :func:`compare_rounds` refuses rounds with different ``source_id``,
  ``asset_id`` or focus.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Optional

from vibecut.analysis.plan import AnalysisResult
from vibecut.core.contracts import ContractError, parse_frac

Interval = tuple[Fraction, Fraction]
POLARITIES = ("relevant", "irrelevant", "unknown")  # "unknown" is an explicit no-op


class EvaluationError(ValueError):
    """Invalid or contradictory scoring input (labels, reference cut or result)."""


# -- exact half-open interval helpers ------------------------------------------

def _merge(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Sorted disjoint union (empty intervals dropped)."""
    out: list[list[Fraction]] = []
    for start, end in sorted((Fraction(s), Fraction(e)) for s, e in intervals):
        if end <= start:
            continue
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return tuple((s, e) for s, e in out)


def _overlap(a: tuple[Interval, ...], b: tuple[Interval, ...]) -> Fraction:
    """Total length of the intersection of two sorted disjoint interval sequences."""
    total, i, j = Fraction(0), 0, 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            total += hi - lo
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _length(intervals: tuple[Interval, ...]) -> Fraction:
    return sum((end - start for start, end in intervals), Fraction(0))


def _ratio(numerator, denominator) -> Optional[Fraction]:
    """Exact ratio, or ``None`` for an explicit zero denominator."""
    return Fraction(numerator) / denominator if denominator else None


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise EvaluationError(f"{name} must be a non-empty string (got {value!r})")
    return value


def _time(value: object, name: str) -> Fraction:
    try:
        return parse_frac(value, name=name)
    except ContractError as exc:
        raise EvaluationError(str(exc)) from exc


def _window(start: object, end: object, name: str) -> Interval:
    start, end = _time(start, name), _time(end, name)
    if start < 0 or end <= start:
        raise EvaluationError(f"{name}: expected 0 <= start < end (got [{start}, {end}))")
    return start, end


# -- frozen inputs -----------------------------------------------------------------

@dataclass(frozen=True)
class FrozenEvent:
    """One pre-frozen real event: id, source, exact ``[start_rel, end_rel)`` range.

    ``views`` is the optional set of view ids in which the event is visible;
    ``None``/empty means any view.
    """

    event_id: str
    source_id: str
    start_rel: Fraction
    end_rel: Fraction
    views: Optional[frozenset[str]] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_id", _text(self.event_id, "event_id"))
        object.__setattr__(self, "source_id", _text(self.source_id, "source_id"))
        start, end = _window(self.start_rel, self.end_rel, f"event {self.event_id!r}")
        object.__setattr__(self, "start_rel", start)
        object.__setattr__(self, "end_rel", end)
        object.__setattr__(self, "views", frozenset(_text(v, "view id") for v in (self.views or ())))

    @property
    def key(self) -> tuple[str, str]:
        return (self.source_id, self.event_id)

    def matches(self, time_rel: Fraction, view_id: str) -> bool:
        return self.start_rel <= time_rel < self.end_rel and (not self.views or view_id in self.views)


@dataclass(frozen=True)
class SemanticLabel:
    """Pre-frozen person/scenery semantics of one source time range (relative to the frozen focus)."""

    source_id: str
    start_rel: Fraction
    end_rel: Fraction
    polarity: str  # "relevant" | "irrelevant" | "unknown" (explicit no-op)
    tag: str = ""  # e.g. "person" / "scenery"; not interpreted
    view_id: str | None = None  # None applies the label to all views

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", _text(self.source_id, "source_id"))
        start, end = _window(self.start_rel, self.end_rel, "semantic label")
        object.__setattr__(self, "start_rel", start)
        object.__setattr__(self, "end_rel", end)
        if self.view_id is not None:
            _text(self.view_id, "semantic label view_id")
        if self.polarity not in POLARITIES:
            raise EvaluationError(f"polarity must be one of {POLARITIES} (got {self.polarity!r})")


@dataclass(frozen=True)
class ReferenceCut:
    """Positive-only reference edit of one source (normalised to a disjoint union). Coverage only."""

    source_id: str
    intervals: tuple[Interval, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", _text(self.source_id, "source_id"))
        normalised = [_window(start, end, "reference interval") for start, end in self.intervals]
        if not normalised:
            raise EvaluationError("reference cut needs at least one interval")
        object.__setattr__(self, "intervals", _merge(normalised))


def _frozen_events(events: Iterable[FrozenEvent]) -> tuple[FrozenEvent, ...]:
    """One event per ``(source_id, event_id)``: same-range rows (one per seam view) collapse."""
    by_key: dict[tuple[str, str], FrozenEvent] = {}
    for event in events:
        previous = by_key.get(event.key)
        if previous is None:
            by_key[event.key] = event
            continue
        if (previous.start_rel, previous.end_rel) != (event.start_rel, event.end_rel):
            raise EvaluationError(
                f"event {event.event_id!r} of source {event.source_id!r} is frozen with two different time ranges")
        views = (previous.views | event.views) if previous.views and event.views else frozenset()
        by_key[event.key] = FrozenEvent(previous.event_id, previous.source_id, previous.start_rel, previous.end_rel, views)
    return tuple(by_key.values())


def _polarities(labels: Iterable[SemanticLabel], view_id: str | None) -> tuple[tuple[Interval, ...], tuple[Interval, ...]]:
    """Merged relevant / irrelevant intervals of one source; overlapping polarities are contradictory."""
    parts: dict[str, list[Interval]] = {"relevant": [], "irrelevant": []}
    for label in labels:
        if label.polarity != "unknown" and label.view_id in (None, view_id):
            parts[label.polarity].append((label.start_rel, label.end_rel))
    relevant, irrelevant = _merge(parts["relevant"]), _merge(parts["irrelevant"])
    if _overlap(relevant, irrelevant) > 0:
        raise EvaluationError(f"view {view_id!r}: relevant and irrelevant labels overlap in time")
    return relevant, irrelevant


def _prepare(result: AnalysisResult) -> tuple[str, tuple, dict, bool, bool]:
    """Validate one round -> (source_id, segments, img_id -> (time, view), incomplete, empty)."""
    source_id = _text(result.source_id, "result.source_id")
    observed: dict[str, tuple[Fraction, str]] = {}
    for o in result.observations:
        img_id, view_id = _text(o.img_id, "observation.img_id"), _text(o.view_id, "observation.view_id")
        time_rel = _time(o.time_rel, "observation.time_rel")
        if time_rel < 0:
            raise EvaluationError(f"observation {img_id!r}: negative time")
        if observed.setdefault(img_id, (time_rel, view_id)) != (time_rel, view_id):
            raise EvaluationError(f"img_id {img_id!r} is observed at two different (time, view) pairs")
    if result.status == "succeeded" and result.plan is None:
        raise EvaluationError("a succeeded analysis must carry a plan")
    segments = tuple(result.plan.segments) if result.plan is not None else ()
    for segment in segments:
        name = f"segment {segment.segment_id!r}"
        if segment.source_id != source_id:
            raise EvaluationError(f"{name}: source {segment.source_id!r} differs from the analysed source {source_id!r}")
        _window(segment.cut_in_rel, segment.cut_out_rel, name)
        for ref in segment.evidence:
            if ref.source_id and ref.source_id != source_id:
                raise EvaluationError(f"{name}: evidence cites another source {ref.source_id!r}")
            if ref.view_id != segment.view_id:
                raise EvaluationError(f"{name}: evidence view {ref.view_id!r} differs from the segment view {segment.view_id!r}")
    return source_id, segments, observed, result.status != "succeeded", result.plan is not None and not segments


# -- scoring -----------------------------------------------------------------------

def evaluate_round(result: AnalysisResult, events: Iterable[FrozenEvent]) -> dict:
    """``sampled/total`` and ``selected/sampled`` over the same-source frozen events.

    Events of other sources are ignored (``other_source_events``), so the same
    event id in another source can never be counted here.  ``*_keys`` are
    ``(source_id, event_id)`` pairs; ratios are ``None`` on a zero denominator.
    """
    source_id, segments, observed, incomplete, empty = _prepare(result)
    frozen = _frozen_events(events)
    same = [event for event in frozen if event.source_id == source_id]
    sampled = {event.key for event in same if any(event.matches(t, v) for t, v in observed.values())}
    selected, ungrounded = set(), 0
    for segment in segments:
        for ref in segment.evidence:
            time_rel = _time(ref.time_rel, "evidence.time_rel")
            grounded = observed.get(ref.img_id) == (time_rel, ref.view_id)
            if not grounded or not segment.cut_in_rel <= time_rel < segment.cut_out_rel:
                ungrounded += 1  # not a really observed image inside the selected segment
                continue
            selected.update(event.key for event in same if event.matches(time_rel, ref.view_id))
    return {
        "source_id": source_id, "asset_id": result.asset_id, "analysis_status": result.status,
        "plan_status": result.plan_status, "incomplete": incomplete, "empty": empty,
        "total_events": len(same), "sampled_events": len(sampled), "selected_events": len(selected),
        "sampled_ratio": _ratio(len(sampled), len(same)), "selected_ratio": _ratio(len(selected), len(sampled)),
        "sampled_keys": frozenset(sampled), "selected_keys": frozenset(selected),
        "selected_segments": len(segments), "ungrounded_evidence_refs": ungrounded,
        "other_source_events": len(frozen) - len(same),
    }


def relevance_rate(result: AnalysisResult, labels: Iterable[SemanticLabel]) -> dict:
    """GAC2 relevance over selected segments: ``relevant / selected`` plus the unlabelled count.

    Only complete determination counts: a segment merely touching a (short)
    label while the rest is unknown stays ``unlabelled`` - never relevant, never
    negative.
    """
    source_id, segments, _, incomplete, empty = _prepare(result)
    same_source = tuple(label for label in labels if label.source_id == source_id)
    views = {label.view_id for label in same_source} | {segment.view_id for segment in segments} | {None}
    polarities = {view_id: _polarities(same_source, view_id) for view_id in views}
    counts = {"relevant": 0, "irrelevant": 0, "unlabelled": 0}
    for segment in segments:
        relevant, irrelevant = polarities[segment.view_id]
        window = ((Fraction(segment.cut_in_rel), Fraction(segment.cut_out_rel)),)
        if _overlap(window, relevant) == window[0][1] - window[0][0]:
            counts["relevant"] += 1
        elif _overlap(window, irrelevant) == window[0][1] - window[0][0]:
            counts["irrelevant"] += 1
        else:
            counts["unlabelled"] += 1
    return {
        "source_id": source_id, "analysis_status": result.status, "incomplete": incomplete, "empty": empty,
        "selected_segments": len(segments), "relevant_segments": counts["relevant"],
        "irrelevant_segments": counts["irrelevant"], "unlabelled_segments": counts["unlabelled"],
        "rate": _ratio(counts["relevant"], len(segments)),
    }


def reference_coverage(result: AnalysisResult, reference: ReferenceCut) -> dict:
    """Temporal coverage of a same-source positive reference cut - coverage metrics only.

    There is intentionally no relevance field: ``selected_within_reference`` is a
    time overlap fraction, and selected time outside the reference is not a
    negative sample.
    """
    source_id, segments, _, incomplete, empty = _prepare(result)
    if reference.source_id != source_id:
        raise EvaluationError(f"reference cut of source {reference.source_id!r} is not same-source with {source_id!r}")
    selected = _merge((s.cut_in_rel, s.cut_out_rel) for s in segments)
    inside = _overlap(selected, reference.intervals)
    return {
        "source_id": source_id, "analysis_status": result.status, "incomplete": incomplete, "empty": empty,
        "selected_segments": len(segments),
        "reference_total_s": _length(reference.intervals), "reference_covered_s": inside,
        "reference_coverage": _ratio(inside, _length(reference.intervals)),
        "selected_total_s": _length(selected), "selected_within_reference_s": inside,
        "selected_within_reference": _ratio(inside, _length(selected)),
    }


def compare_rounds(
    events: Iterable[FrozenEvent],
    result_a: AnalysisResult,
    result_b: AnalysisResult,
    *,
    semantic_labels: Optional[Iterable[SemanticLabel]] = None,
    reference: Optional[ReferenceCut] = None,
) -> dict:
    """A/B of two rounds of the same source, asset and focus, as plain set differences.

    ``both_complete`` flags an incomplete round, in which case the differences
    must not be read as a sampling effect.  ``relevance_*`` / ``coverage_*`` are
    attached only when the optional frozen inputs are given. Older results
    without recorded view or model settings keep conditions_verified false.
    """
    for name in ("source_id", "asset_id", "focus"):
        if getattr(result_a, name) != getattr(result_b, name):
            raise EvaluationError(f"two rounds must share the same {name}")
    budget_a, budget_b = result_a.metering.budget, result_b.metering.budget
    for key in sorted(budget_a.keys() & budget_b.keys()):
        if budget_a[key] != budget_b[key]:
            raise EvaluationError(f"two rounds have different comparison conditions: {key}")
    model_a = (result_a.model_info or {}).get("id")
    model_b = (result_b.model_info or {}).get("id")
    if model_a and model_b and model_a != model_b:
        raise EvaluationError("two rounds used different models")
    conditions_verified = bool(model_a and model_b and budget_a == budget_b and {"observation_views", "selection_params"} <= budget_a.keys())
    events = tuple(events)  # consumed by both rounds; never drain a generator
    round_a, round_b = evaluate_round(result_a, events), evaluate_round(result_b, events)
    comparison = {
        "source_id": round_a["source_id"], "asset_id": result_a.asset_id,
        "round_a": round_a, "round_b": round_b,
        "both_complete": not (round_a["incomplete"] or round_b["incomplete"]),
        "conditions_verified": conditions_verified,
        "sampled_added": round_b["sampled_keys"] - round_a["sampled_keys"],
        "sampled_lost": round_a["sampled_keys"] - round_b["sampled_keys"],
        "selected_added": round_b["selected_keys"] - round_a["selected_keys"],
        "selected_lost": round_a["selected_keys"] - round_b["selected_keys"],
    }
    if semantic_labels is not None:
        labels = tuple(semantic_labels)
        comparison["relevance_a"] = relevance_rate(result_a, labels)
        comparison["relevance_b"] = relevance_rate(result_b, labels)
    if reference is not None:
        comparison["coverage_a"] = reference_coverage(result_a, reference)
        comparison["coverage_b"] = reference_coverage(result_b, reference)
    return comparison


__all__ = [
    "EvaluationError", "FrozenEvent", "ReferenceCut", "SemanticLabel",
    "compare_rounds", "evaluate_round", "reference_coverage", "relevance_rate",
]
