"""Local scoring of analysis rounds against pre-frozen labels (task #12, experiment A).

Synthetic analysis results only: no media, no model, no user data.  Each
assertion pins one clause of the contract in :mod:`vibecut.analysis.evaluation`.
"""
from dataclasses import replace
from fractions import Fraction

import pytest

from vibecut.analysis.evaluation import (
    EvaluationError,
    FrozenEvent,
    ReferenceCut,
    SemanticLabel,
    compare_rounds,
    evaluate_round,
    reference_coverage,
    relevance_rate,
)
from vibecut.analysis.plan import AnalysisResult, EvidenceRef, MeteringReport, Observation, SegmentDraft, SelectionPlan

F = Fraction
SRC, OTHER = "source-a", "source-b"
FOCUS = {"text": "人物", "priority": "person", "target_duration_s": "30/1"}


def obs(img_id, t, view):
    return Observation(img_id, F(t), view, ("person",), "scene", "good", "static")


def ref(t, view, img_id, source=SRC):
    return EvidenceRef("c0001", F(t), view, img_id=img_id, source_id=source)


def seg(sid, a, b, view, *evidence, source=SRC):
    return SegmentDraft(sid, source, F(a), F(b), view, "reason", tuple(evidence), 1.0, 1.0)


def make_result(observations=(), segments=(), *, source=SRC, status="succeeded", plan_status=None, focus=None,
                asset_id="asset-1"):
    if plan_status is None and status == "succeeded":
        plan_status = "complete" if segments else "empty"
    plan = None
    if plan_status is not None:
        total = sum((s.cut_out_rel - s.cut_in_rel for s in segments), F(0))
        plan = SelectionPlan(plan_status, tuple(segments), F(30), total)
    return AnalysisResult(status=status, plan_status=plan_status, source_id=source, asset_id=asset_id,
                          focus=FOCUS if focus is None else focus, plan=plan, candidates=(),
                          observations=tuple(observations), model_info=None, diagnostics=(),
                          metering=MeteringReport())


def test_cross_source_same_time_and_same_id_are_never_merged():
    events = [FrozenEvent("dance", SRC, F(10), F(12)), FrozenEvent("dance", OTHER, F(10), F(12))]
    observed = [obs("s00.eq+030", 11, "eq+030")]
    m = evaluate_round(make_result(observed, [seg("seg001", 9, 13, "eq+030", ref(11, "eq+030", "s00.eq+030"))]), events)
    assert (m["total_events"], m["sampled_events"], m["selected_events"], m["other_source_events"]) == (1, 1, 1, 1)
    assert m["selected_keys"] == {(SRC, "dance")}
    # the other source at the very same time: only its own event; no plan -> sampled but not selected
    other = evaluate_round(make_result(observed, source=OTHER), events)
    assert (other["total_events"], other["sampled_events"], other["selected_events"]) == (1, 1, 0)
    # a segment of this source citing evidence of another source is contradictory
    with pytest.raises(EvaluationError):
        evaluate_round(make_result(observed, [seg("seg001", 9, 13, "eq+030", ref(11, "eq+030", "s00.eq+030", OTHER))]), events)


def test_seam_event_seen_in_two_adjacent_views_counts_once():
    observations = [obs("s00.eq-030", 10, "eq-030"), obs("s00.eq+030", 10, "eq+030"), obs("s01.eq-030", 11, "eq-030")]
    segments = [seg("seg001", 9, 12, "eq-030", ref(10, "eq-030", "s00.eq-030"))]
    one_row = [FrozenEvent("jump", SRC, F(10), F(12), views=frozenset({"eq-030", "eq+030"}))]
    per_view = [FrozenEvent("jump", SRC, F(10), F(12), views={"eq-030"}),
                FrozenEvent("jump", SRC, F(10), F(12), views={"eq+030"})]
    for events in (one_row, per_view):
        m = evaluate_round(make_result(observations, segments), events)
        assert (m["total_events"], m["sampled_events"], m["selected_events"]) == (1, 1, 1)
        assert m["sampled_ratio"] == 1 and m["selected_ratio"] == 1
    # the seam neighbour alone is still the same single event
    m = evaluate_round(make_result(observations[:1]), per_view)
    assert (m["sampled_events"], m["selected_events"]) == (1, 0)


def test_boundary_contact_and_wrong_view_do_not_count():
    event = FrozenEvent("wave", SRC, F(10), F(12), views={"eq+030"})
    # observation exactly at end_rel: half-open, boundary contact is outside
    m = evaluate_round(make_result([obs("s05.eq+030", 12, "eq+030")]), [event])
    assert (m["total_events"], m["sampled_events"], m["selected_events"]) == (1, 0, 0)
    assert m["sampled_ratio"] == 0 and m["selected_ratio"] is None  # explicit zero denominator
    # right time, wrong view: neither sampling nor selection counts
    m = evaluate_round(make_result([obs("s04.eq-090", 11, "eq-090")],
                                   [seg("seg001", 10, 13, "eq-090", ref(11, "eq-090", "s04.eq-090"))]), [event])
    assert (m["sampled_events"], m["selected_events"], m["ungrounded_evidence_refs"]) == (0, 0, 0)
    # evidence exactly at the segment cut-out is outside the selected segment
    m = evaluate_round(make_result([obs("s04.eq+030", 11, "eq+030")],
                                   [seg("seg001", 10, 11, "eq+030", ref(11, "eq+030", "s04.eq+030"))]), [event])
    assert (m["sampled_events"], m["selected_events"], m["ungrounded_evidence_refs"]) == (1, 0, 1)
    # evidence exactly at the event end is grounded but outside the event
    m = evaluate_round(make_result([obs("s05.eq+030", 12, "eq+030")],
                                   [seg("seg001", 10, 13, "eq+030", ref(12, "eq+030", "s05.eq+030"))]), [event])
    assert (m["sampled_events"], m["selected_events"], m["ungrounded_evidence_refs"]) == (0, 0, 0)
    # start boundary is inclusive on both sides
    m = evaluate_round(make_result([obs("s04.eq+030", 10, "eq+030")],
                                   [seg("seg001", 10, 13, "eq+030", ref(10, "eq+030", "s04.eq+030"))]), [event])
    assert (m["sampled_events"], m["selected_events"]) == (1, 1)


def test_selected_needs_real_observed_evidence_inside_segment():
    events = [FrozenEvent("a", SRC, F(10), F(12)), FrozenEvent("b", SRC, F(20), F(22))]
    observations = [obs("s04.eq+030", 11, "eq+030")]
    # the segment covers both events but cites an image that was never observed
    m = evaluate_round(make_result(observations, [seg("seg001", 10, 23, "eq+030", ref(21, "eq+030", "ghost"))]), events)
    assert (m["total_events"], m["sampled_events"], m["selected_events"], m["ungrounded_evidence_refs"]) == (2, 1, 0, 1)
    # a real img_id cited with another time is not that image
    m = evaluate_round(make_result(observations, [seg("seg001", 10, 23, "eq+030", ref(21, "eq+030", "s04.eq+030"))]), events)
    assert (m["sampled_events"], m["selected_events"], m["ungrounded_evidence_refs"]) == (1, 0, 1)
    # really observed image inside both the segment and the event
    m = evaluate_round(make_result(observations, [seg("seg001", 10, 23, "eq+030", ref(11, "eq+030", "s04.eq+030"))]), events)
    assert (m["sampled_events"], m["selected_events"], m["total_events"]) == (1, 1, 2)
    assert m["sampled_ratio"] == F(1, 2) and m["selected_ratio"] == 1 and m["selected_keys"] == {(SRC, "a")}


def test_empty_incomplete_and_no_events_keep_explicit_zero_denominators():
    events = [FrozenEvent("a", SRC, F(10), F(12))]
    empty = evaluate_round(make_result(), events)
    assert empty["empty"] and not empty["incomplete"] and empty["plan_status"] == "empty"
    assert (empty["total_events"], empty["sampled_events"], empty["selected_events"]) == (1, 0, 0)
    assert empty["sampled_ratio"] == 0 and empty["selected_ratio"] is None
    failed = evaluate_round(make_result(status="failed"), events)
    assert failed["incomplete"] and not failed["empty"] and failed["analysis_status"] == "failed"
    assert (failed["total_events"], failed["sampled_events"], failed["selected_events"]) == (1, 0, 0)
    assert failed["sampled_ratio"] == 0 and failed["selected_ratio"] is None
    partial = evaluate_round(make_result([obs("s04.eq+030", 11, "eq+030")], status="partial"), events)
    assert partial["incomplete"] and partial["sampled_events"] == 1 and partial["selected_events"] == 0
    none = evaluate_round(make_result(), [])
    assert (none["total_events"], none["sampled_ratio"], none["selected_ratio"]) == (0, None, None)
    # succeeded without a plan is contradictory, not an empty result
    with pytest.raises(EvaluationError):
        evaluate_round(replace(make_result(), plan=None, plan_status=None), events)


def test_compare_rounds_requires_same_source_asset_focus_and_diffs_by_sets():
    events = [FrozenEvent("a", SRC, F(10), F(11)), FrozenEvent("b", SRC, F(20), F(21)), FrozenEvent("c", SRC, F(30), F(31))]
    round_a = make_result([obs("s0.a", 10, "eq+030"), obs("s0.b", 20, "eq+030")],
                          [seg("seg001", 9, 11, "eq+030", ref(10, "eq+030", "s0.a"))])
    round_b = make_result([obs("s1.b", 20, "eq-030"), obs("s1.c", 30, "eq-030")],
                          [seg("seg001", 19, 21, "eq-030", ref(20, "eq-030", "s1.b")),
                           seg("seg002", 29, 31, "eq-030", ref(30, "eq-030", "s1.c"))])
    cmp = compare_rounds(events, round_a, round_b)
    assert cmp["source_id"] == SRC and cmp["asset_id"] == "asset-1" and cmp["both_complete"]
    assert cmp["round_a"]["sampled_ratio"] == F(2, 3) and cmp["round_b"]["sampled_ratio"] == F(2, 3)
    assert cmp["round_a"]["selected_ratio"] == F(1, 2) and cmp["round_b"]["selected_ratio"] == 1
    assert cmp["sampled_lost"] == {(SRC, "a")} and cmp["sampled_added"] == {(SRC, "c")}
    assert cmp["selected_lost"] == {(SRC, "a")} and cmp["selected_added"] == {(SRC, "b"), (SRC, "c")}
    assert "relevance_a" not in cmp and "coverage_b" not in cmp
    # generator inputs are consumed by both rounds
    assert compare_rounds(iter(events), round_a, round_b)["round_b"]["total_events"] == 3
    for kwargs in ({"source": OTHER}, {"asset_id": "asset-2"}, {"focus": {"text": "风景", "priority": "scenery"}}):
        with pytest.raises(EvaluationError):
            compare_rounds(events, round_a, make_result(**kwargs))
    cmp = compare_rounds(events, round_a, make_result([obs("s1.b", 20, "eq-030")], status="partial"))
    assert not cmp["both_complete"] and cmp["round_b"]["incomplete"] and not cmp["round_b"]["empty"]


def test_comparison_requires_shared_model_view_and_budget():
    base = replace(make_result(), model_info={"id": "fixture"})
    assert not compare_rounds([], base, base)["conditions_verified"]
    base.metering.budget.update(observation_views=[{"view_id": "eq+030"}], max_model_requests=50)
    assert not compare_rounds([], base, base)["conditions_verified"]
    base.metering.budget["selection_params"] = {"max_segment_s": "2"}
    assert compare_rounds([], base, base)["conditions_verified"]
    with pytest.raises(EvaluationError, match="different models"):
        compare_rounds([], base, replace(base, model_info={"id": "other"}))
    for budget in ({"observation_views": [{"view_id": "eq-030"}]}, {"max_model_requests": 51},
                   {"selection_params": {"max_segment_s": "10"}}):
        other = replace(base, metering=MeteringReport(budget={**base.metering.budget, **budget}))
        with pytest.raises(EvaluationError, match="comparison conditions"):
            compare_rounds([], base, other)


def test_relevance_needs_complete_determination_and_reports_unlabelled():
    labels = [SemanticLabel(SRC, F(10), F(14), "relevant", "person"),
              SemanticLabel(SRC, F(20), F(24), "irrelevant", "crowd"),
              SemanticLabel(SRC, F(50), F(60), "unknown"),  # explicit no-op
              SemanticLabel(OTHER, F(0), F(5), "relevant")]  # other source: ignored
    segments = [seg("seg001", 10, 12, "eq+030"),  # wholly inside relevant
                seg("seg002", 20, 22, "eq+030"),  # wholly inside irrelevant
                seg("seg003", 40, 42, "eq+030"),  # no label at all
                seg("seg004", 12, 30, "eq+030"),  # touches both and unknown time
                seg("seg005", 11, 21, "eq+030")]  # long segment barely touching a short relevant label
    m = relevance_rate(make_result(segments=segments), labels)
    assert (m["selected_segments"], m["relevant_segments"], m["irrelevant_segments"], m["unlabelled_segments"]) == (5, 1, 1, 3)
    assert m["rate"] == F(1, 5)
    # overlapping relevant labels covering the whole segment still count once
    m = relevance_rate(make_result(segments=[seg("seg001", 10, 14, "eq+030")]),
                       labels + [SemanticLabel(SRC, F(12), F(14), "relevant")])
    assert (m["relevant_segments"], m["unlabelled_segments"]) == (1, 0)
    # boundary contact is not coverage
    m = relevance_rate(make_result(segments=[seg("seg001", 14, 16, "eq+030")]), labels)
    assert (m["relevant_segments"], m["unlabelled_segments"], m["rate"]) == (0, 1, 0)
    # nothing selected: explicit zero denominator, never 0 or 1
    assert relevance_rate(make_result(), labels)["rate"] is None
    assert relevance_rate(make_result(status="cancelled"), labels)["rate"] is None
    # same-source opposite polarities overlapping in time are contradictory
    with pytest.raises(EvaluationError):
        relevance_rate(make_result(), labels + [SemanticLabel(SRC, F(13), F(15), "irrelevant")])


def test_relevance_labels_apply_only_to_the_frozen_view():
    labels = [
        SemanticLabel(SRC, F(10), F(14), "relevant", view_id="eq+030"),
        SemanticLabel(SRC, F(10), F(14), "irrelevant", view_id="eq-030"),
    ]
    segments = [
        seg("seg001", 10, 11, "eq+030"),
        seg("seg002", 11, 12, "eq-030"),
        seg("seg003", 12, 13, "eq+090"),
    ]
    metrics = relevance_rate(make_result(segments=segments), labels)
    assert metrics["relevant_segments"] == 1
    assert metrics["irrelevant_segments"] == 1
    assert metrics["unlabelled_segments"] == 1


def test_reference_cut_coverage_only_is_never_a_relevance_rate():
    reference = ReferenceCut(SRC, [(F(20), F(24)), (F(10), F(14)), (F(13), F(15))])
    assert reference.intervals == ((F(10), F(15)), (F(20), F(24)))
    segments = [seg("seg001", 12, 16, "eq+030"), seg("seg002", 30, 40, "eq+030")]
    m = reference_coverage(make_result(segments=segments), reference)
    assert m["reference_total_s"] == 9 and m["reference_covered_s"] == 3  # [12,15) only; [30,40) adds nothing
    assert m["reference_coverage"] == F(1, 3)
    assert m["selected_total_s"] == 14 and m["selected_within_reference_s"] == 3 and m["selected_within_reference"] == F(3, 14)
    assert not any("relevant" in key or key in ("rate", "irrelevant_segments") for key in m)
    empty = reference_coverage(make_result(), reference)
    assert empty["reference_coverage"] == 0 and empty["selected_within_reference"] is None
    with pytest.raises(EvaluationError):
        reference_coverage(make_result(), ReferenceCut(OTHER, [(F(0), F(1))]))
    # attached to a comparison they stay separate metrics
    labels = [SemanticLabel(SRC, F(10), F(14), "relevant")]
    cmp = compare_rounds([FrozenEvent("a", SRC, F(12), F(13))], make_result(segments=segments), make_result(),
                         semantic_labels=labels, reference=reference)
    assert cmp["coverage_a"]["reference_covered_s"] == 3 and cmp["coverage_b"]["reference_covered_s"] == 0
    assert cmp["relevance_a"]["unlabelled_segments"] == 2 and cmp["relevance_b"]["rate"] is None


def test_invalid_or_contradictory_inputs_are_rejected():
    for bad in (lambda: FrozenEvent("", SRC, F(0), F(1)), lambda: FrozenEvent("a", "", F(0), F(1)),
                lambda: FrozenEvent("a", SRC, F(1), F(1)), lambda: FrozenEvent("a", SRC, F(-1), F(1)),
                lambda: FrozenEvent("a", SRC, "half", F(1)),
                lambda: SemanticLabel(SRC, F(0), F(1), "negative"),  # only the explicit tri-state
                lambda: ReferenceCut(SRC, []), lambda: ReferenceCut(SRC, [(F(1), F(0))]),
                lambda: evaluate_round(make_result(), [FrozenEvent("a", SRC, F(0), F(1)), FrozenEvent("a", SRC, F(2), F(3))]),
                lambda: evaluate_round(make_result([obs("x", 1, "v"), obs("x", 2, "v")]), []),
                lambda: evaluate_round(make_result(segments=[seg("seg001", 10, 12, "eq+030", ref(11, "eq-030", "x"))]), []),
                lambda: evaluate_round(make_result(segments=[seg("seg001", 10, 12, "eq+030", source=OTHER)]), [])):
        with pytest.raises(EvaluationError):
            bad()
