"""Experiment A (issue #12): nominated, non-uniform sampling plans.

Synthetic inputs only. Covers the planner contract (8 fixed anchors from the
8-point baseline, hard-cut pairs, half-second peak merging, budget, gap fill,
on-grid validation, short clips), the shared nearest-actual-sample feature
binning of both groups vs the untouched default rule, cache identity
isolation, and the explicit ``sampling_plan`` path of ``service.analyze``
(validation against the verified source, frame-aligned candidate windows,
default flow unchanged, observations bound to the real sample times).
"""

import sys
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from conftest import make_luma_step_video, requires_ffmpeg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analysis_offline_server import OfflineLM, observe_payload

from vibecut.analysis import cachekeys, service
from vibecut.analysis.candidates import discover_candidates
from vibecut.analysis.features import SampleFeatures, SectorStats, compute_features, features_from_json
from vibecut.analysis.focus import parse_focus
from vibecut.analysis.sampling import (
    ChangeNomination,
    SamplingPlan,
    experiment_baseline,
    plan_sampling,
    plan_sampling_with_nominations,
)
from vibecut.analysis.views import default_view_set
from vibecut.core.cache import Cache

FPS = F(30)
DURATION = F(4)  # 120 displayed frames
ANCHORS = {7, 22, 37, 52, 67, 82, 97, 112}  # plan_sampling(samples=8) over 120 frames
CONTROL = set(range(5, 120, 10))  # plan_sampling(samples=12) over 120 frames
HALF_SECOND = F(1, 2)


def frames_of(plan: SamplingPlan) -> set[int]:
    return {int(t * FPS) for t in plan.times}


def nom(kind, frame, rank, source="synthetic"):
    return ChangeNomination(kind, F(frame) / FPS, rank, source)


# -- planner contract --------------------------------------------------------


def test_anchors_come_from_the_eight_point_plan_and_hard_cut_keeps_both_sides():
    plan = plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=[nom("hard-cut", 61, 0)])
    assert plan.feature_binning == "nearest-sample"
    frames = frames_of(plan)
    assert len(plan.times) == 12 and all(isinstance(t, F) for t in plan.times)
    assert ANCHORS <= frames and frames_of(plan_sampling(DURATION, samples=8, verified_fps=FPS)) == ANCHORS
    assert {60, 61} <= frames  # both sides of the cut, one frame apart, never merged
    assert not (CONTROL - ANCHORS) & frames  # nothing is borrowed from the 12-point control
    assert frames == ANCHORS | {60, 61} | {14, 29}  # shortfall filled from the two largest gaps
    assert plan.times == tuple(sorted(plan.times))


def test_anchor_serves_as_one_side_of_a_hard_cut():
    plan = plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=[nom("hard-cut", 53, 0)])
    assert {52, 53} <= frames_of(plan) and ANCHORS <= frames_of(plan) and len(plan.times) == 12


def test_adjacent_hard_cuts_are_exempt_from_half_second_merging():
    plan = plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=[
        nom("hard-cut", 16, 0), nom("hard-cut", 17, 1), nom("motion-peak", 40, 2),
    ])
    assert {15, 16, 17, 40} <= frames_of(plan) and len(plan.times) == 12


def test_budget_skips_unaffordable_cut_and_keeps_every_anchor():
    plan = plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=[
        nom("hard-cut", 31, 0), nom("hard-cut", 61, 1), nom("hard-cut", 91, 2),
    ])
    frames = frames_of(plan)
    assert {30, 31, 60, 61} <= frames and not {90, 91} & frames
    assert ANCHORS <= frames and len(frames) == 12


def test_peaks_clustered_within_half_a_second_merge_into_one_event():
    plan = plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=[
        nom("loudness-peak", 60, 0), nom("motion-peak", 70, 1), nom("loudness-peak", 75, 2),
        nom("motion-peak", 90, 3), nom("motion-peak", 52, 4),  # exactly an anchor: already observed
    ])
    frames = frames_of(plan)
    assert {60, 90} <= frames and not {70, 75} & frames and len(frames) == 12 and ANCHORS <= frames
    assert frames == ANCHORS | {60, 90} | {14, 29}
    # 16 frames = 0.533 s apart -> a different event
    apart = plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=[
        nom("motion-peak", 60, 0), nom("motion-peak", 76, 1),
    ])
    assert {60, 76} <= frames_of(apart)
    # a peak right after a cut belongs to that cut's event
    after_cut = plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=[
        nom("hard-cut", 61, 0), nom("loudness-peak", 70, 1),
    ])
    assert 70 not in frames_of(after_cut) and {60, 61} <= frames_of(after_cut)


def test_no_audio_track_or_no_nominations_fills_from_largest_gaps():
    plan = plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=[])
    assert frames_of(plan) == ANCHORS | {14, 29, 44, 59} and len(plan.times) == 12
    # a source without an audio track simply has no loudness nominations: same fill
    motion_only = plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=[nom("motion-peak", 60, 0)])
    assert frames_of(motion_only) == ANCHORS | {60} | {14, 29, 44}


def test_control_is_the_twelve_point_baseline_with_isolated_identity():
    control = experiment_baseline(DURATION, verified_fps=FPS)
    default = plan_sampling(DURATION, samples=12, verified_fps=FPS)
    assert control.times == default.times and control.feature_binning == "nearest-sample"
    assert list(default.identity()) == ["duration_s", "times", "views"]  # historical shape untouched
    assert control.identity()["feature_binning"] == "nearest-sample"
    keys = {cachekeys.cheap_features_key(source_fingerprint="fp", asset_id="a", tool_identity="t", sampling_identity=p.identity())
            for p in (default, control, plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=[]))}
    assert len(keys) == 3


@pytest.mark.parametrize("make, message", [
    (lambda: [ChangeNomination("motion-peak", F(1, 2) / FPS, 0, "a")], "off-grid"),
    (lambda: [ChangeNomination("motion-peak", DURATION, 0, "a")], "out-of-bounds"),
    (lambda: [ChangeNomination("motion-peak", F(5) / FPS, 1, "a"), ChangeNomination("motion-peak", F(6) / FPS, 1, "a")], "strictly increasing"),
    (lambda: [ChangeNomination("hard-cut", F(5) / FPS, 2, "a"), ChangeNomination("motion-peak", F(6) / FPS, 1, "a")], "strictly increasing"),
    (lambda: [ChangeNomination("zoom", F(5) / FPS, 0, "a")], "kind"),
    (lambda: [NS(kind="motion-peak", time=F(5) / FPS, rank=0, source="a")], "ChangeNomination"),
])
def test_invalid_nominations_are_rejected_never_snapped(make, message):
    with pytest.raises(ValueError, match=message):
        plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=make())


def test_short_clip_takes_every_available_frame():
    short = F(5) / FPS
    baseline = plan_sampling(short, samples=12, verified_fps=FPS)
    plan = plan_sampling_with_nominations(short, verified_fps=FPS, nominations=[nom("hard-cut", 3, 0)])
    assert frames_of(plan) == set(range(5)) and plan.times == baseline.times


def test_fractional_fps_stays_exact():
    fps = F(30000, 1001)
    duration = F(600) / fps
    plan = plan_sampling_with_nominations(duration, verified_fps=fps, nominations=[
        ChangeNomination("hard-cut", F(301) / fps, 0, "a"),
    ])
    idx = plan.frame_indices(fps)
    assert idx == tuple(sorted(set(idx))) and {300, 301} <= set(idx) and len(idx) == 12
    assert all((t * fps).denominator == 1 for t in plan.times)


# -- cheap features: shared nearest-sample rule vs untouched default ----------


def _raw(values):
    return b"".join(bytes([v]) * 6 for v in values)  # 6 px wide -> one column per sector


def _nearest_reference(times, frame_times):
    """Independent reference: nearest actual sample per frame, ties -> later."""
    counts = [0] * len(times)
    for t in frame_times:
        best = min(range(len(times)), key=lambda i: (abs(times[i] - t), -i))
        counts[best] += 1
    return counts


def test_nearest_sample_bins_follow_actual_sample_boundaries():
    plan = SamplingPlan(times=(F(0), F(1), F(5)), views=default_view_set(), duration_s=F(8),
                        feature_binning="nearest-sample")
    feats = compute_features(_raw([10 * i for i in range(8)]), 6, 1, plan, F(1))
    assert [f.sectors[0].frames for f in feats] == [1, 2, 5]  # midpoints 0.5 and 3 (tie -> later)
    assert [f.sectors[0].mean for f in feats] == [0.0, 15.0, 50.0]
    assert [f.time for f in feats] == [F(0), F(1), F(5)]


def test_uniform_plan_keeps_historical_equal_width_bins():
    plan = plan_sampling(F(8), samples=3)  # times 4/3, 4, 20/3 -> equal-width bins of 8/3
    assert plan.feature_binning == "uniform"
    feats = compute_features(_raw([10 * i for i in range(8)]), 6, 1, plan, F(1))
    assert [f.sectors[0].frames for f in feats] == [3, 3, 2]
    assert [f.sectors[0].mean for f in feats] == [10.0, 40.0, 65.0]


def test_an_empty_experimental_bin_cannot_create_motion():
    plan = SamplingPlan(times=(F(0), F(49, 100), F(1, 2), F(1)), views=default_view_set(),
                        duration_s=F(2), feature_binning="nearest-sample")
    features = compute_features(_raw([100] * 3), 6, 1, plan, F(2))
    assert [feature.sectors[0].frames for feature in features] == [1, 0, 1, 1]
    assert all(motion == 0 for feature in features for motion in feature.motion)


def test_hard_cut_pair_shows_the_step_between_adjacent_samples():
    raw = _raw([16] * 6 + [200] * 2)
    plan = SamplingPlan(times=(F(0), F(5), F(6), F(7)), views=default_view_set(), duration_s=F(8),
                        feature_binning="nearest-sample")
    feats = compute_features(raw, 6, 1, plan, F(1))
    assert [f.sectors[0].mean for f in feats] == [16.0, 16.0, 200.0, 200.0]
    assert feats[2].motion[0] > 0.7 and feats[1].motion[0] == 0.0


def test_both_groups_bin_decoded_frames_at_the_nearest_actual_sample():
    duration = F(90) / FPS  # the ffmpeg fixture below: 3 s, cut at frame 45, no audio track
    control = experiment_baseline(duration, verified_fps=FPS)
    experiment = plan_sampling_with_nominations(duration, verified_fps=FPS, nominations=[nom("hard-cut", 45, 0)])
    assert frames_of(experiment) == {5, 16, 22, 28, 39, 44, 45, 50, 61, 67, 73, 84}
    stream_fps = FPS  # 90 decoded frames: dense enough to expose the bin edges
    gray_frames = [F(i) / stream_fps for i in range(90)]
    raw = _raw([10 * (i % 7) for i in range(90)])
    for plan in (control, experiment):
        feats = compute_features(raw, 6, 1, plan, stream_fps)
        assert [f.time for f in feats] == list(plan.times)
        assert [f.sectors[0].frames for f in feats] == _nearest_reference(plan.times, gray_frames)
    # nearest-actual-sample midpoints vs the equal-width default rule: e.g. decoded frame 7
    # (7/30 s) sits right at the control's first midpoint, so it moves to sample 1 (tie -> later)
    # while the default rule keeps it in bin 0.
    default = plan_sampling(duration, samples=12, verified_fps=FPS)
    default_counts = [f.sectors[0].frames for f in compute_features(raw, 6, 1, default, stream_fps)]
    control_counts = [f.sectors[0].frames for f in compute_features(raw, 6, 1, control, stream_fps)]
    assert default_counts != control_counts and control_counts[0] == 7 and default_counts[0] == 8


# -- service: explicit precomputed plans -------------------------------------


def _stubbed_analyze(monkeypatch, tmp_path, *, plan, config=None, features=(), nb_frames=120, fps=FPS):
    """No media processes: isolate the plan gate from the rest of the flow."""
    import vibecut.analysis.extract as extract
    import vibecut.media.probe as probe

    probes, captured = [], {}
    monkeypatch.setattr(probe, "content_fingerprint", lambda path: "fp")
    monkeypatch.setattr(extract, "probe_asset_timing", lambda *a, **k: NS(fps=fps))
    monkeypatch.setattr(service, "_cheap_features", lambda *args: features)
    monkeypatch.setattr(service.ModelClient, "probe", lambda *a, **k: probes.append(1) or {"id": "fixture"})
    monkeypatch.setattr(service, "_observe", lambda *args, layout, marked: ([], None))

    def select(*args, subject_images):
        assert not subject_images
        captured["candidates"], captured["sampling"] = args[6], args[8]
        return None, []
    monkeypatch.setattr(service, "_select", select)
    source = NS(source_id="source", path="synthetic", content_fingerprint="fp", video=NS(nb_frames=nb_frames, fps=fps), audio=None)
    media = tmp_path / "asset.mp4"
    media.touch()
    asset = NS(path=str(media), source_id="source", kind="proxy", asset_id="asset",
               time_map=NS(asset_start_source_rel=F(0), fps=fps))
    result = service.analyze(source, asset, None, Cache(tmp_path), config or service.AnalysisConfig(max_model_requests=32),
                             parse_focus("red square"), sampling_plan=plan)
    return result, probes, captured


def test_explicit_plans_are_gated_against_verified_source_and_budgets(monkeypatch, tmp_path):
    views = default_view_set()
    for good in (experiment_baseline(DURATION, verified_fps=FPS),
                 plan_sampling_with_nominations(DURATION, verified_fps=FPS, nominations=[nom("hard-cut", 61, 0)])):
        result, probes, captured = _stubbed_analyze(monkeypatch, tmp_path, plan=good)
        assert result.status == "succeeded" and probes == [1]
        assert result.metering.budget["sampling_plan"] == "explicit"
        assert result.metering.budget["feature_binning"] == "nearest-sample"
        assert captured["sampling"] is good

    result, probes, _ = _stubbed_analyze(monkeypatch, tmp_path, plan=SamplingPlan(times=(F(1),), views=views, duration_s=DURATION + 1))
    assert result.status == "failed" and probes == [] and "duration" in result.diagnostics[0]["message"]

    polar = SamplingPlan(times=(F(1),), views=views[6:], duration_s=DURATION)
    result, probes, _ = _stubbed_analyze(monkeypatch, tmp_path, plan=polar)
    assert result.status == "failed" and probes == [] and "equatorial" in result.diagnostics[0]["message"]

    off_grid = SamplingPlan(times=(F(1), F(3) + F(1, 60)), views=views, duration_s=DURATION)  # 90.5 frames
    result, probes, _ = _stubbed_analyze(monkeypatch, tmp_path, plan=off_grid)
    assert result.status == "failed" and probes == [] and "frame grid" in result.diagnostics[0]["message"]

    over_samples = service.AnalysisConfig(samples=11, max_model_requests=32)
    result, probes, _ = _stubbed_analyze(monkeypatch, tmp_path, plan=good, config=over_samples)
    assert result.status == "failed" and probes == [] and "sample budget" in result.diagnostics[0]["message"]

    duplicate = SamplingPlan(times=(F(1),), views=views[:-1] + (views[0],), duration_s=DURATION)
    result, probes, _ = _stubbed_analyze(monkeypatch, tmp_path, plan=duplicate)
    assert result.status == "failed" and probes == [] and "unique view IDs" in result.diagnostics[0]["message"]

    tight = service.AnalysisConfig(max_model_requests=25)  # 12 samples x 2 batches + select + repair = 26
    result, probes, _ = _stubbed_analyze(monkeypatch, tmp_path, plan=experiment_baseline(DURATION, verified_fps=FPS), config=tight)
    assert result.status == "partial" and probes == [] and result.diagnostics[0]["code"] == "budget-exceeded"

    big = SamplingPlan(times=(F(1),), views=tuple(NS(view_id=v.view_id, width=4096, height=2160) for v in views), duration_s=DURATION)
    result, probes, _ = _stubbed_analyze(monkeypatch, tmp_path, plan=big)
    assert result.status == "failed" and probes == [] and "size budget" in result.diagnostics[0]["message"]


def _spiky_features(plan, fps, index=2):
    out = []
    for i, t in enumerate(plan.times):
        spike = 0.5 if i == index else 0.0
        out.append(SampleFeatures(i, t, tuple(SectorStats(128.0, 10.0, 1) for _ in range(6)), (spike,) * 6))
    return tuple(out)


def test_explicit_path_aligns_candidate_windows_to_displayed_frames_default_does_not(monkeypatch, tmp_path):
    import math
    fps = F(30000, 1001)  # whole-second windows are off-grid at a fractional frame rate
    nb_frames = 600  # 20.02 s
    plan = plan_sampling_with_nominations(F(nb_frames) / fps, verified_fps=fps, nominations=[])
    features = _spiky_features(plan, fps)
    result, _, captured = _stubbed_analyze(monkeypatch, tmp_path, plan=plan, features=features, nb_frames=nb_frames, fps=fps)
    assert result.status == "succeeded"
    raw = discover_candidates(features, captured["sampling"], source_id="source")
    assert any(c.origin == "motion" for c in raw) and any((c.end_rel * fps).denominator != 1 for c in raw)
    aligned = captured["candidates"]
    assert len(aligned) == len(raw) and [c.candidate_id for c in aligned] == [c.candidate_id for c in raw]
    for a, r in zip(aligned, raw):
        assert a.start_rel == F(math.ceil(r.start_rel * fps)) / fps and a.end_rel == F(math.ceil(r.end_rel * fps)) / fps
        assert (a.start_rel * fps).denominator == 1 and (a.end_rel * fps).denominator == 1
    # same samples stay inside every window: evidence binding is unchanged
    assert all([t for t in plan.times if r.start_rel <= t < r.end_rel] == [t for t in plan.times if a.start_rel <= t < a.end_rel]
               for a, r in zip(aligned, raw))
    assert result.candidates == aligned

    # default flow: identical candidates, no alignment, no extra budget keys
    default_plan = plan_sampling(F(nb_frames) / fps, samples=12, verified_fps=fps)
    default_features = _spiky_features(default_plan, fps)
    result, _, captured = _stubbed_analyze(monkeypatch, tmp_path, plan=None, features=default_features, nb_frames=nb_frames, fps=fps)
    assert result.status == "succeeded"
    assert captured["candidates"] == discover_candidates(default_features, captured["sampling"], source_id="source")
    assert any((c.end_rel * fps).denominator != 1 for c in captured["candidates"])
    assert "sampling_plan" not in result.metering.budget and "feature_binning" not in result.metering.budget
    assert result.metering.budget["effective_samples"] == 12
    assert list(captured["sampling"].identity()) == ["duration_s", "times", "views"]


@requires_ffmpeg
def test_explicit_nominated_plan_observes_cut_frames_on_source_without_audio(tools, tmp_path):
    src = make_luma_step_video(tools, tmp_path / "pano.mp4", width=640, height=320, fps=FPS, frames=90, step_frame=45)
    from vibecut.media.probe import probe_source
    from vibecut.media.proxy import ensure_proxy

    source = probe_source(src, tools, declared_projection="equirect")
    assert source.audio is None  # no audio track -> no loudness nominations can exist
    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(source, tools, cache)
    duration = F(source.video.nb_frames) / source.video.fps
    plan = plan_sampling_with_nominations(duration, verified_fps=source.video.fps, samples=2, anchors=1, nominations=[
        ChangeNomination("hard-cut", F(45) / FPS, 0, "synthetic-luma-step"),
    ])
    assert frames_of(plan) == {44, 45}

    lm = OfflineLM().start()
    try:
        views = default_view_set()
        chunks = [views[j:j + 8] for j in range(0, len(views), 8)]
        for i in range(len(plan.times)):
            for ch in chunks:
                lm.chat_script.append({"content": observe_payload([f"s{i:02d}." + v.view_id for v in ch])})
        lm.chat_script.append({"content": {"selections": []}})
        cfg = service.AnalysisConfig(samples=2, max_model_requests=8, model_timeout_s=10.0)
        result = service.analyze(source, asset, tools, cache, cfg, parse_focus("人物优先"),
                                 transport=service.LoopbackTransport(lm.base_url, request_timeout_s=10.0),
                                 sampling_plan=plan)
        lm.chat_script.append({"content": {"selections": []}})
        rebinned = service.analyze(
            source, asset, tools, cache, cfg, parse_focus("人物优先"),
            transport=service.LoopbackTransport(lm.base_url, request_timeout_s=10.0),
            sampling_plan=replace(plan, feature_binning="uniform"),
        )
    finally:
        lm.stop()
    assert result.status == "succeeded", result.diagnostics
    assert result.metering.budget["sampling_plan"] == "explicit"
    assert result.metering.budget["effective_samples"] == 2
    assert result.metering.budget["observation_views"] == [view.to_json() for view in plan.views]
    assert rebinned.status == "succeeded" and rebinned.observations == result.observations
    assert rebinned.metering.cache["observation_batches_hit"] == 4
    assert rebinned.metering.cache["cheap_features"] == "miss"
    assert {o.time_rel for o in result.observations} == set(plan.times)  # evidence bound to the real samples
    assert F(44) / FPS in {o.time_rel for o in result.observations} and F(45) / FPS in {o.time_rel for o in result.observations}
    assert len(result.observations) == len(plan.times) * 14
    assert any(c.origin == "motion" for c in result.candidates)
    assert all((c.start_rel * FPS).denominator == 1 and (c.end_rel * FPS).denominator == 1 for c in result.candidates)
    # Cheap features are binned at the *actual* sample boundaries: the decoded gray
    # frame at 1.5 s belongs to sample 45 (the cut), giving each side three frames.
    visual_id = cachekeys.visual_asset_id(asset)
    key = cachekeys.cheap_features_key(source_fingerprint=source.content_fingerprint, asset_id=visual_id,
                                       tool_identity=tools.identity(), sampling_identity=plan.identity())
    hit = cache.get(key)
    assert hit is not None and hit[0]["kind"] == "analysis-cheap-features"
    feats = {int(f.time * FPS): f for f in features_from_json(hit[0]["features"])}
    assert set(feats) == frames_of(plan) and sum(f.sectors[0].frames for f in feats.values()) == 6
    assert feats[44].sectors[0].frames == feats[45].sectors[0].frames == 3
    default_plan = plan_sampling(duration, samples=2, verified_fps=FPS)
    default_key = cachekeys.cheap_features_key(source_fingerprint=source.content_fingerprint, asset_id=visual_id,
                                               tool_identity=tools.identity(), sampling_identity=default_plan.identity())
    assert default_key != key and cache.get(default_key) is None  # never written through the default identity


def test_candidate_summary_uses_both_ends_of_a_clustered_sample_window():
    from vibecut.analysis.plan import CandidateWindow, Observation
    from vibecut.analysis.service import _candidate_observations

    candidate = CandidateWindow("c1", "src", F(0), F(10), "front", "motion", 0.8)
    observations = {}
    for t, view in [(F(10), "front"), (F(3), "side"), (F(8), "front"), (F(1, 5), "front"), (F(1, 10), "front")]:
        observations[view, t] = Observation(str(t), t, view, (), "scene", "good", "static")
    result = _candidate_observations(candidate, observations)
    assert [o.time_rel for o in result] == [F(1, 10), F(8)]
    single = {("front", F(8)): observations["front", F(8)]}
    assert _candidate_observations(candidate, single) == [observations["front", F(8)]]
    assert _candidate_observations(candidate, {}) == []
