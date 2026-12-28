"""Selection algorithm: merge/dedupe, duration budget <=1s, short/empty plans."""

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vibecut.analysis.focus import parse_focus
from vibecut.analysis.plan import CandidateWindow, ModelSelection
from vibecut.analysis.select import SelectionParams, build_selection_plan
from vibecut.analysis.plan import to_edit_plan
from vibecut.core.contracts import CONTRACT_VERSION


_CANDIDATES = {}


def _cand(cid, start, end, view="eq+030", score=0.5, source_id="v1:abc"):
    _CANDIDATES[cid] = (Fraction(start), Fraction(end))
    return CandidateWindow(candidate_id=cid, source_id=source_id, start_rel=Fraction(start),
                           end_rel=Fraction(end), view_id=view, origin="motion", score=score)


def _sel(cid, relevance=0.9, confidence=0.9, reason="有人物活动", selected=True, **kw):
    event = kw.pop("event_time_s", None)
    kw.pop("bbox", None)
    start, end = _CANDIDATES[cid]
    time_rel = Fraction(str(event)) if event is not None else (start + end) / 2
    return ModelSelection(candidate_id=cid, selected=selected, relevance=relevance,
                          confidence=confidence, reason=reason, img_ids=(cid + ".image",), times_rel=(time_rel,), **kw)


def _focus(duration=30, text="人物优先"):
    return parse_focus(text, target_duration_s=Fraction(duration))


def test_merge_adjacent_and_dedupe_overlap():
    cands = (_cand("c1", 0, 5), _cand("c2", 4.5, 8), _cand("c3", 4.8, 8.2), _cand("c4", 20, 25))
    sels = (_sel("c1"), _sel("c2", 0.5), _sel("c3", 0.4), _sel("c4", 0.8))
    plan = build_selection_plan(cands, sels, _focus(duration=25), Fraction(60))
    spans = [(s.cut_in_rel, s.cut_out_rel) for s in plan.segments]
    for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
        assert e1 <= s2, "segments must never overlap"
    assert len(plan.segments) == 2  # c1+c2+c3 merged, c4 separate


def test_duration_tolerance_one_second():
    # 12s + 12s = 24s vs target 24.5s -> within 1s tolerance, complete
    cands = (_cand("c1", 0, 12), _cand("c2", 20, 32))
    plan = build_selection_plan(cands, (_sel("c1"), _sel("c2")), _focus(duration=24.5), Fraction(60))
    assert plan.status == "complete"
    assert abs(float(plan.total_duration_s) - 24.0) <= 1.0


def test_short_plan_explicit_no_padding():
    cands = (_cand("c1", 0, 6),)
    plan = build_selection_plan(cands, (_sel("c1"),), _focus(duration=30), Fraction(60))
    assert plan.status == "short"
    assert plan.total_duration_s == Fraction(6)
    assert plan.shortfall_reason and "不足" in plan.shortfall_reason
    assert len(plan.segments) == 1  # no fabrication, no loop padding


def test_zero_match_returns_empty_for_manual_review():
    cands = (_cand("c1", 0, 6),)
    plan = build_selection_plan(cands, (_sel("c1", selected=False),), _focus(duration=30), Fraction(60))
    assert plan.status == "empty"
    assert plan.segments == ()
    assert plan.shortfall_reason


def test_never_exceeds_max_segment_length():
    cands = (_cand("c1", 0, 60),)
    plan = build_selection_plan(cands, (_sel("c1"),), _focus(duration=30), Fraction(60),
                                SelectionParams(max_segment_s=Fraction(10)))
    assert plan.segments and all(s.duration_rel <= Fraction(10) for s in plan.segments)


def test_evidence_is_traceable():
    cands = (_cand("c1", 2, 7),)
    sel = _sel("c1", bbox=(0.2, 0.3, 0.4, 0.5), event_time_s=4.0)
    plan = build_selection_plan(cands, (sel,), _focus(duration=5), Fraction(60))
    seg = plan.segments[0]
    assert seg.evidence[0].candidate_id == "c1"
    assert seg.evidence[0].time_rel == Fraction(4)
    assert seg.evidence[0].view_id == "eq+030"
    assert seg.source_id == "v1:abc"


def test_direction_callback_populates_evidence():
    cands = (_cand("c1", 2, 7),)
    sel = _sel("c1", bbox=(0.25, 0.25, 0.5, 0.5))
    plan = build_selection_plan(cands, (sel,), _focus(duration=5), Fraction(60),
                                direction_of=lambda c, s: (123.0, 4.0))
    assert plan.segments[0].evidence[0].direction == (123.0, 4.0)


def test_to_edit_plan_automation_semantics():
    from vibecut.analysis.views import ViewSpec

    cands = (_cand("c1", 2, 7),)
    plan = build_selection_plan(cands, (_sel("c1"),), _focus(duration=5), Fraction(60))
    view = ViewSpec("eq+030", 30.0, 0.0)
    edit = to_edit_plan(plan.segments[0], view, Fraction(30000, 1001))
    assert edit.schema_version == CONTRACT_VERSION
    assert edit.cut_manual is False
    assert edit.camera.provenance == "derived"
    assert edit.cut_in_rel == plan.segments[0].cut_in_rel
    # static export (task #2) must refuse derived views: human confirms first
    with __import__("pytest").raises(Exception):
        _ = edit.camera.static_view



def test_trimmed_plan_keeps_actual_evidence_inside_retained_segment():
    cands = (_cand("early", 0, 4), _cand("late", 4, 60))
    sels = (_sel("early", relevance=1, event_time_s=0.123456789), _sel("late", relevance=0.2, event_time_s=50))
    plan = build_selection_plan(cands, sels, _focus(duration=2), Fraction(60))
    segment = plan.segments[0]
    assert [e.candidate_id for e in segment.evidence] == ["early"]
    assert segment.evidence[0].time_rel == Fraction("0.123456789")
    assert segment.cut_in_rel <= segment.evidence[0].time_rel < segment.cut_out_rel


def test_one_second_target_does_not_return_empty_when_material_exists():
    plan = build_selection_plan((_cand("c1", 0, 1),), (_sel("c1"),), _focus(duration=1), Fraction(1))
    assert plan.segments and plan.total_duration_s == 1



def test_adjacent_selected_windows_consume_remaining_material_to_target():
    candidates = (_cand("a", 0, 12), _cand("b", 12, 24), _cand("c", 24, 36))
    result = build_selection_plan(candidates, tuple(_sel(c.candidate_id) for c in candidates), _focus(30), Fraction(36))
    assert result.status == "complete"
    assert abs(result.total_duration_s - 30) <= 1
    assert all(s.duration_rel <= 15 and s.evidence for s in result.segments)
    for a, b in zip(result.segments, result.segments[1:]):
        assert a.cut_out_rel <= b.cut_in_rel
    assert all(s.cut_in_rel <= e.time_rel < s.cut_out_rel for s in result.segments for e in s.evidence)


def test_merge_never_fills_an_unobserved_gap():
    candidates = (_cand("a", 0, 12), _cand("b", 13, 25))
    result = build_selection_plan(candidates, (_sel("a"), _sel("b")), _focus(30), Fraction(25))
    assert result.total_duration_s == 24
    assert all(s.cut_out_rel <= 12 or s.cut_in_rel >= 13 for s in result.segments)



def test_adjacent_windows_with_different_views_keep_separate_camera_segments():
    candidates = (_cand("left", 0, 4, view="eq-150"), _cand("right", 4, 8, view="eq+30"))
    result = build_selection_plan(candidates, (_sel("left"), _sel("right")), _focus(8), Fraction(8))
    assert result.total_duration_s == 8
    assert [(s.cut_in_rel, s.cut_out_rel, s.view_id) for s in result.segments] == [
        (Fraction(0), Fraction(4), "eq-150"), (Fraction(4), Fraction(8), "eq+30")]
    assert all(e.view_id == s.view_id for s in result.segments for e in s.evidence)


# -- issue #18: the anchor (candidate + image) that decided a segment stays traceable


def test_merged_windows_keep_the_anchor_image_that_decided_the_segment():
    # five intersecting same-view windows merge; the highest-weight candidate
    # (c5) places the window and supplies the reason, yet the four earlier
    # images used to push its anchor out of the <=4 evidence entries
    cands = tuple(_cand(cid, start, start + 4) for cid, start in zip(("c1", "c2", "c3", "c4", "c5"), range(5)))
    sels = tuple(_sel(cid, relevance=0.5) for cid in ("c1", "c2", "c3", "c4")) + (
        _sel("c5", relevance=0.9, reason="c5 决定了这个片段"),)
    plan = build_selection_plan(cands, sels, _focus(duration=30), Fraction(60))
    assert len(plan.segments) == 1
    seg = plan.segments[0]
    assert (seg.cut_in_rel, seg.cut_out_rel) == (Fraction(0), Fraction(8))
    assert seg.reason == "c5 决定了这个片段" and seg.relevance == 0.9
    # original order kept, capped at 4; the anchor only displaces the last entry
    assert [(e.candidate_id, e.img_id, e.time_rel) for e in seg.evidence] == [
        ("c1", "c1.image", Fraction(2)), ("c2", "c2.image", Fraction(3)),
        ("c3", "c3.image", Fraction(4)), ("c5", "c5.image", Fraction(6))]
    assert all(seg.cut_in_rel <= e.time_rel < seg.cut_out_rel for e in seg.evidence)


def test_short_scenery_can_use_overlapping_same_view_across_interleaved_views():
    cands = (_cand("first", 0, 2), _cand("best", 0.75, 2.75, "eq-030"),
             _cand("last", 1.5, 3.5))
    sels = (_sel("first", 0.8), _sel("best", 1), _sel("last", 0.9))
    focus = parse_focus("风景", priority="scenery", target_duration_s=Fraction(4))
    plan = build_selection_plan(cands, sels, focus, Fraction(4))
    assert plan.status == "complete"
    assert plan.total_duration_s == Fraction(7, 2)
    segment, = plan.segments
    assert segment.view_id == "eq+030"
    assert [e.candidate_id for e in segment.evidence] == ["first", "last"]


def test_short_scenery_never_bridges_a_gap_or_a_change_of_source():
    focus = parse_focus("风景", priority="scenery", target_duration_s=Fraction(4))
    for last in (_cand("gap", 2.25, 3.5), _cand("other", 1.5, 3.5, source_id="v1:def")):
        cands = (_cand("first", 0, 2), _cand("best", 0.75, 2.75, "eq-030"), last)
        sels = (_sel("first", 0.8), _sel("best", 1), _sel(last.candidate_id, 0.9))
        plan = build_selection_plan(cands, sels, focus, Fraction(4))
        assert plan.status == "short"
        assert plan.total_duration_s == 2
