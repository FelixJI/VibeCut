"""Candidate directions and same-window evidence are part of the model boundary."""
from fractions import Fraction
from types import SimpleNamespace
import threading

from vibecut.analysis.candidates import discover_candidates
from vibecut.analysis.focus import parse_focus
from vibecut.analysis.plan import MeteringReport, ModelSelection, Observation
from vibecut.analysis.sampling import SamplingPlan, plan_sampling
from vibecut.analysis.service import AnalysisConfig, _select
from vibecut.analysis.views import ViewSpec
from vibecut.core.cache import Cache


def test_every_direction_including_poles_and_seam_is_selectable():
    sampling = plan_sampling(Fraction(120), samples=12)
    candidates = discover_candidates((), sampling, source_id="source")
    assert len(candidates) <= 24
    assert {c.view_id for c in candidates} == {v.view_id for v in sampling.views}
    for c in candidates:
        assert any(c.start_rel <= t < c.end_rel for t in sampling.times)
    assert any(c.view_id.startswith("p+") for c in candidates)
    assert any(c.view_id.startswith("p-") for c in candidates)
    assert {"eq-150", "eq+150"} <= {c.view_id for c in candidates}
    assert {int(c.start_rel * 3 / 120) for c in candidates} == {0, 1, 2}


def test_clustered_samples_preserve_coverage_across_time_for_each_pitch_ring():
    base = plan_sampling(Fraction(120), samples=12)
    times = tuple(map(Fraction, (1, 2, 3, 4, 5, 6, 15, 30, 50, 70, 90, 110)))
    plan = SamplingPlan(times, base.views, base.duration_s)
    candidates = discover_candidates((), plan, source_id="source", max_candidates=len(base.views))
    assert len(candidates) == len(base.views)
    for pitch in {view.pitch_deg for view in base.views}:
        view_ids = {view.view_id for view in base.views if view.pitch_deg == pitch}
        anchors = {time for c in candidates if c.view_id in view_ids
                   for time in times if c.start_rel <= time < c.end_rel}
        assert {int(t * 3 / plan.duration_s) for t in anchors} == {0, 1, 2}


def test_custom_camera_pitches_do_not_collapse_coverage_to_the_midpoint():
    views = tuple(ViewSpec(f"custom{i}", yaw_deg=i * 45, pitch_deg=i * 3) for i in range(8))
    plan = plan_sampling(Fraction(120), samples=12, views=views)
    candidates = discover_candidates((), plan, source_id="source")
    assert {c.view_id for c in candidates} == {v.view_id for v in views}
    assert {int(c.start_rel * 3 / plan.duration_s) for c in candidates} == {0, 1, 2}


def test_sparse_pitches_share_coverage_alongside_a_full_ring():
    ring = plan_sampling(Fraction(120), samples=12).views[:6]
    custom = tuple(ViewSpec(f"extra{i}", yaw_deg=i * 60, pitch_deg=10 + i) for i in range(3))
    plan = plan_sampling(Fraction(120), samples=12, views=ring + custom)
    candidates = discover_candidates((), plan, source_id="source")
    extra = [c for c in candidates if c.view_id in {v.view_id for v in custom}]
    assert {int(c.start_rel * 3 / plan.duration_s) for c in extra} == {0, 1, 2}


def test_selection_cannot_borrow_same_view_evidence_from_another_window(tmp_path):
    sampling = plan_sampling(Fraction(120), samples=12)
    candidates = discover_candidates((), sampling, source_id="source")
    candidate = candidates[0]
    t = next(t for t in sampling.times if candidate.start_rel <= t < candidate.end_rel)
    observations = [Observation("real", t, candidate.view_id, ("person",), "scene", "good", "static"),
                    Observation("late", Fraction(119), candidate.view_id, ("wrong",), "elsewhere", "good", "static")]
    class Client:
        model_id = "fixture"
        max_tokens = 2048

        def origin(self, endpoint):
            return {"endpoint": endpoint, "key": self.model_id, "variant": None}

        def select(self, focus, payload, windows, **kwargs):
            assert set(windows) == {candidate.candidate_id}
            assert len(payload) == 1
            assert payload[0]["observed"][0]["img_id"] == "real"
            assert payload[0]["observed"][0]["time_rel"] == f"{t.numerator}/{t.denominator}"
            assert "wrong" not in str(payload)
            return [ModelSelection(candidate.candidate_id, True, 1, 1, "person", img_ids=("real",), times_rel=(t,))], [], []
    source = SimpleNamespace(content_fingerprint="fixture", video=SimpleNamespace(fps=Fraction(30)))
    asset = SimpleNamespace(asset_id="fixture")
    result, _ = _select(source, asset, Cache(tmp_path), Client(), AnalysisConfig(), parse_focus("人物"),
                        candidates, observations, sampling, MeteringReport(), threading.Event(), None,
                        lambda stage, **data: None)
    assert result.segments[0].evidence[0].candidate_id == candidate.candidate_id
    assert result.segments[0].evidence[0].direction is not None
