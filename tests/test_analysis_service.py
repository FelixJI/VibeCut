"""End-to-end analysis over synthetic media + offline loopback model fixtures.

Covers: full-pipeline status, evidence traceability, AC7 cache separation
(hot run / changed focus / model requests), ai-unavailable path, cancellation
with partial cache retention, budget-bounded partial results. Synthetic
fixtures only (conftest generators); the "model" is the 127.0.0.1 fixture.
"""

import json
import sys
import threading
from fractions import Fraction
from pathlib import Path
from shutil import copy2, copyfile

import pytest
from conftest import make_luma_step_video, requires_ffmpeg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analysis_offline_server import OfflineLM, observe_payload, select_payload

from vibecut.analysis import AnalysisConfig, analyze, parse_focus
from vibecut.analysis.transport import LoopbackTransport
from vibecut.core.cache import Cache


@pytest.fixture()
def luma_source(tools, tmp_path):
    """3 s equirect luma-step source: motion event at ~1.5 s."""
    src = make_luma_step_video(tools, tmp_path / "pano.mp4", width=640, height=320,
                               fps=Fraction(30), frames=90, step_frame=45)
    from vibecut.media.probe import probe_source

    return probe_source(src, tools, declared_projection="equirect")


@pytest.fixture()
def lm():
    server = OfflineLM().start()
    yield server
    server.stop()


def _config(**over):
    cfg = AnalysisConfig(samples=3, max_model_requests=24, model_timeout_s=10.0)
    for k, v in over.items():
        object.__setattr__(cfg, k, v)
    return cfg


def _select_all(candidates):
    items = []
    times = (Fraction(1, 2), Fraction(3, 2), Fraction(5, 2))
    for c in candidates:
        index = next(i for i, t in enumerate(times) if c.start_rel <= t < c.end_rel)
        items.append({"candidate_id": c.candidate_id, "img_ids": [f"s{index:02d}.{c.view_id}"],
                      "relevance": 0.9, "confidence": 0.85, "reason": "检测到人物活动"})
    return select_payload(items)


def fill_observe_script(lm, samples: int, *, delay: float = 0.0) -> None:
    """Script observe responses exactly as the client batches them (8 imgs/request)."""
    views = _views()
    chunks = [views[j:j + 8] for j in range(0, len(views), 8)]
    for i in range(samples):
        for ch in chunks:
            lm.chat_script.append({"content": observe_payload([f"s{i:02d}." + v.view_id for v in ch]),
                                   **({"delay": delay} if delay else {})})


@requires_ffmpeg
def test_full_flow_with_offline_model(luma_source, lm, tools, tmp_path):
    cache = Cache(tmp_path / "cache")
    # pre-build the proxy through the real #2 pipeline so analysis reuses it
    from vibecut.media.proxy import ensure_proxy

    asset = ensure_proxy(luma_source, tools, cache)

    fill_observe_script(lm, 3)
    lm.chat_script.append({"content": {"selections": []}})

    focus = parse_focus("人物优先，剪出2秒")
    result = analyze(luma_source, asset, tools, cache, _config(), focus,
                     transport=LoopbackTransport(lm.base_url, request_timeout_s=10.0))
    assert result.status in ("succeeded", "partial")
    assert result.asset_id == asset.asset_id
    assert result.model_info["id"] == "qwen3.8-27b@q4_k_xl"
    assert result.candidates, "cheap candidates must exist for manual review"
    # observations arrived for every sampled view (prompt-independent)
    assert len(result.observations) == 3 * 14
    # metering records requests; images per request bounded
    obs_requests = [r for r in result.metering.requests if r["kind"] in ("observe", "retry")]
    assert all(r["images"] <= 8 for r in obs_requests)
    assert result.metering.request_count >= 7
    # empty selection -> empty plan with explicit reason (never fabricated)
    assert result.plan is not None and result.plan.status == "empty"


def _views():
    from vibecut.analysis.views import default_view_set

    return default_view_set()


@requires_ffmpeg
@pytest.mark.parametrize("corruption,reason", [("truncated", "ffprobe"), ("wrong_dimensions", "resolution")])
def test_invalid_cached_proxy_returns_analysis_failure(luma_source, tools, tmp_path, lm, corruption, reason):
    from vibecut.media.proxy import ensure_proxy

    cache = Cache(tmp_path / "cache")
    proxy = ensure_proxy(luma_source, tools, cache)
    if corruption == "truncated":
        Path(proxy.path).write_bytes(b"incomplete synthetic proxy")
    else:
        copyfile(luma_source.path, proxy.path)

    result = analyze(luma_source, None, tools, cache, _config(), parse_focus("人物"),
                     transport=LoopbackTransport(lm.base_url))
    assert result.status == "failed" and result.plan is None
    assert result.metering.requests == []
    diagnostic, = result.diagnostics
    assert diagnostic["stage"] == "extraction" and reason in diagnostic["message"]


@requires_ffmpeg
def test_variant_and_quantization_both_bind_observations_and_selection(
        luma_source, lm, tools, tmp_path, monkeypatch):
    cache = Cache(tmp_path / "cache")
    transport = LoopbackTransport(lm.base_url)
    row = {"key": "disk", "type": "llm", "capabilities": {"vision": True},
           "loaded_instances": [{"id": lm.model_id}], "variants": ["stable", "large"]}

    def inventory(path, **kwargs):
        assert path == "/api/v1/models"
        return 200, {"models": [row]}

    monkeypatch.setattr(transport, "get_json", inventory)
    # Identical observations must not hide a stale selection from another configuration.
    for variant, quant, expected in (("stable", "Q4_K_M", 3), ("stable", "Q8_0", 3),
                                     ("large", "Q8_0", 3), ("stable", "Q4_K_M", 0)):
        row.update(selected_variant=variant, quantization={"name": quant})
        if expected:
            fill_observe_script(lm, 1)
            lm.chat_script.append({"content": select_payload([])})
        start = len(lm.chat_calls)
        result = analyze(luma_source, None, tools, cache, _config(samples=1),
                         parse_focus("风景优先，剪出2秒"), transport=transport)
        assert result.status == "succeeded"
        assert len(lm.chat_calls) - start == result.metering.request_count == expected
        assert len(result.observations) == 14 and not lm.chat_script


@requires_ffmpeg
def test_hot_run_and_focus_change_cache_semantics(luma_source, lm, tools, tmp_path, monkeypatch):
    cache = Cache(tmp_path / "cache")
    from vibecut.media.proxy import ensure_proxy

    asset = ensure_proxy(luma_source, tools, cache)

    probes = []
    build = tools.identity()

    def probe(self, **opts):
        probes.append(opts.get("timeout_s"))
        return build

    monkeypatch.setattr(type(tools), "identity", probe)

    def fill_scripts():
        fill_observe_script(lm, 3)
        lm.chat_script.append({"content": {"selections": []}})

    tr = LoopbackTransport(lm.base_url, request_timeout_s=10.0)
    fill_scripts()
    r1 = analyze(luma_source, asset, tools, cache, _config(), parse_focus("人物优先"), transport=tr)
    cold_requests = len(lm.chat_calls)
    assert cold_requests == 7  # 6 observe (2 chunks x 3 samples) + 1 select

    # hot run: same source, same params -> zero model requests (AC7);
    # no script is queued: any model call would hit the default (invalid)
    # response and fail loudly instead of silently "passing".
    r2 = analyze(luma_source, asset, tools, cache, _config(), parse_focus("人物优先"), transport=tr)
    assert len(lm.chat_calls) == cold_requests
    assert r2.metering.cache["cheap_features"] == "hit"
    assert r2.metering.cache.get("observation_batches_hit", 0) == 6
    assert r2.metering.cache["selection"] == "hit"

    # changed focus: observations reused (hit), selection recomputed (miss -> 1 request)
    lm.chat_script.clear()  # r1 script fully consumed; nothing may be left over
    lm.chat_script.append({"content": {"selections": []}})
    r3 = analyze(luma_source, asset, tools, cache, _config(), parse_focus("风景优先，看日落"), transport=tr)
    assert len(lm.chat_calls) == cold_requests + 1
    assert r3.metering.cache.get("observation_batches_hit", 0) == 6
    assert r3.metering.cache["selection"] == "miss"
    assert r1.observations == r2.observations == r3.observations
    assert probes == [15.0, 15.0] * 3  # one build query per stage, even with six batches


@requires_ffmpeg
def test_tool_probe_failure_cancel_and_retry(luma_source, lm, tools, tmp_path, monkeypatch):
    from vibecut.media.ffmpeg import FFmpegMissingError
    from vibecut.media.proxy import ensure_proxy

    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(luma_source, tools, cache)
    config = _config(samples=1, ffmpeg_timeout_s=9.0)
    args = (luma_source, asset, tools, cache, config, parse_focus("风景优先"))
    transport = LoopbackTransport(lm.base_url)
    fill_observe_script(lm, 1)
    lm.chat_script.append({"content": {"selections": []}})
    warm = analyze(*args, transport=transport)
    assert warm.status == "succeeded" and len(warm.observations) == 14
    build = tools.identity()
    calls = []

    def probe(self, **opts):
        calls.append(opts)
        if len(calls) == fail_at:
            if action != "failure":
                stop.set()
            if action != "late-success":
                raise FFmpegMissingError("synthetic tool error")
        return build

    def no_write(*args, **kwargs):
        pytest.fail("failed or hot job must not replace cached entries")

    monkeypatch.setattr(type(tools), "identity", probe)
    monkeypatch.setattr(cache, "put_atomic", no_write)
    for fail_at in (1, 2):
        for action in ("failure", "cancel", "late-success"):
            calls.clear()
            stop = threading.Event()
            result = analyze(*args, transport=transport, cancel_event=stop)
            assert result.status == ("failed" if action == "failure" else "cancelled")
            assert result.plan is None and not result.observations
            assert result.metering.request_count == 0
            assert calls == [{"cancel_event": stop, "timeout_s": 9.0}] * fail_at
            if action == "failure":
                assert result.diagnostics[0]["stage"] == "extraction"
                assert "synthetic tool error" in result.diagnostics[0]["message"]
            else:
                assert result.diagnostics[0]["code"] == "cancelled"
            if fail_at == 1:
                assert "cheap_features" not in result.metering.cache
            else:
                assert result.metering.cache["observation_batches_hit"] == 0
                assert result.metering.cache["observation_batches_miss"] == 0

    calls.clear()
    fail_at = None
    retry = analyze(*args, transport=transport)
    assert retry.status == "succeeded" and retry.observations == warm.observations
    assert retry.plan == warm.plan and retry.metering.request_count == 0
    assert retry.metering.cache["observation_batches_hit"] == 2


@requires_ffmpeg
def test_version_process_failure_is_recoverable_even_during_proxy_setup(luma_source, lm, tools, tmp_path, monkeypatch):
    from subprocess import TimeoutExpired

    from vibecut.core.proc import ProcessError
    from vibecut.media.proxy import ensure_proxy

    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(luma_source, tools, cache)
    config = _config(ffmpeg_timeout_s=9.0)
    run = type(tools).run

    def fail_version(self, argv, **opts):
        if argv[-1] != "-version":
            return run(self, argv, **opts)
        assert opts["cancel_event"] is stop and 0 < opts["timeout_s"] <= 9
        probes.append(argv[0])
        if len(probes) < fail_at:
            return run(self, argv, **opts)
        if cancel:
            stop.set()
        raise error

    monkeypatch.setattr(type(tools), "run", fail_version)
    # Fail during proxy preparation, feature extraction, then the second
    # tool of the observation stage. Keep the real two-tool query intact.
    for supplied, fail_at in ((None, 1), (asset, 1), (asset, 4)):
        for error in (ProcessError("job failure"), TimeoutExpired("ffmpeg", 9), FileNotFoundError("gone")):
            for cancel in (False, True):
                stop = threading.Event()
                probes = []
                result = analyze(luma_source, supplied, tools, cache, config, parse_focus("风景"),
                                 cancel_event=stop, transport=LoopbackTransport(lm.base_url))
                assert result.status == ("cancelled" if cancel else "failed")
                assert result.plan is None and not result.observations
                # An observation-stage fault follows model discovery, but must never run inference.
                assert result.metering.request_count == 0 and not lm.chat_calls
                assert result.diagnostics[0]["code"] == ("cancelled" if cancel else "error")
                assert len(probes) == fail_at
                if fail_at == 4:
                    assert result.metering.cache["observation_batches_hit"] == 0
                    assert result.metering.cache["observation_batches_miss"] == 0
                else:
                    assert "cheap_features" not in result.metering.cache


def test_cancelled_observe_never_starts_tool_probe():
    from vibecut.analysis.errors import ModelCancelledError
    from vibecut.analysis.plan import MeteringReport
    from vibecut.analysis.sampling import plan_sampling
    from vibecut.analysis.service import _observe

    config = _config()
    sampling = plan_sampling(Fraction(3), samples=3, verified_fps=Fraction(30))
    stop = threading.Event()
    stop.set()
    metering = MeteringReport(budget=config.budget_json())
    with pytest.raises(ModelCancelledError):
        _observe(None, None, None, None, None, config, sampling, metering, stop, [], None,
                 lambda stage, **data: None)
    assert metering.cache["observation_batches_hit"] == metering.cache["observation_batches_miss"] == 0


@requires_ffmpeg
def test_missed_view_reuses_observations_but_not_empty_selection(luma_source, lm, tools, tmp_path):
    from vibecut.analysis.sampling import plan_sampling
    from vibecut.media.proxy import ensure_proxy

    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(luma_source, tools, cache)
    transport = LoopbackTransport(lm.base_url)
    config = _config(max_model_requests=8)
    focus = parse_focus("风景优先，剪出2秒")
    # This polar camera has only early coverage. Its last sample is the
    # only clear view, and no motion candidate can point at the pole.
    view = _views()[6]
    image = f"s02.{view.view_id}"
    fill_observe_script(lm, 3)
    for request in lm.chat_script:
        for o in request["content"]["observations"]:
            o["person_framing"] = "unknown"
            o["quality"] = "acceptable" if o["img_id"] == image else "poor"
    lm.chat_script.append({"content": {"selections": []}})
    control = plan_sampling(Fraction(3), samples=3, verified_fps=Fraction(30))
    args = (luma_source, asset, tools, cache, config)
    old = analyze(*args, focus, transport=transport, sampling_plan=control)
    assert "edge_windows_miss" not in old.metering.cache
    assert old.plan_status == "empty" and len(lm.chat_calls) == 7
    assert not any(c.view_id == view.view_id and c.end_rel > control.times[-1] for c in old.candidates)
    assert len(old.candidates) < config.max_candidates

    cid = f"c{len(old.candidates) + 1:04d}"
    lm.chat_script.append({"content": select_payload([
        dict(candidate_id=cid, img_ids=[image], relevance=0.9, confidence=0.9, reason="clear view"),
    ])})
    new = analyze(*args, focus, transport=transport)
    assert new.status == "succeeded" and new.observations == old.observations
    assert new.metering.cache["observation_batches_hit"] == 6
    assert new.metering.cache["selection"] == "miss" and new.metering.request_count == 1
    assert new.candidates[:-1] == old.candidates
    shot, = new.plan.segments
    evidence, = shot.evidence
    assert shot.cut_in_rel <= evidence.time_rel == control.times[-1] < shot.cut_out_rel
    assert (evidence.candidate_id, evidence.img_id, evidence.view_id) == (cid, image, view.view_id)
    assert evidence.direction == (view.yaw_deg, view.pitch_deg)

    hot = analyze(*args, focus, transport=transport)
    assert hot.plan == new.plan and hot.metering.cache["selection"] == "hit"
    assert hot.metering.request_count == 0 and len(lm.chat_calls) == 8
    # A batch with no clear person does not gain scenery candidates.
    people = analyze(*args, parse_focus("人物优先"), transport=transport)
    assert "edge_windows_miss" not in people.metering.cache
    assert people.candidates == old.candidates and people.plan_status == "empty"


@requires_ffmpeg
def test_clear_shot_edges_reuse_observations_but_refresh_selection(lm, tools, tmp_path, monkeypatch):
    from conftest import _encode_gray_video
    from vibecut.analysis import edges
    from vibecut.media.probe import probe_source
    from vibecut.media.proxy import ensure_proxy

    # Last sample at 12 s, but a four-second shot centred on it
    # would open with a second of black. Detail persists until EOF.
    stripes = (bytes(16) + bytes([235]) * 16) * 10 * 160
    frames = [bytes(len(stripes))] * 44 + [stripes] * 20
    raw = _encode_gray_video(tools, tmp_path / "late.mp4", frames, 320, 160, Fraction(4))
    source = probe_source(raw, tools, declared_projection="equirect")
    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(source, tools, cache)
    config = _config(samples=2, max_model_requests=6)
    args = (source, asset, tools, cache, config, parse_focus("风景优先，剪出4秒"))
    transport = LoopbackTransport(lm.base_url)
    image = f"s01.{_views()[6].view_id}"
    fill_observe_script(lm, 2)
    for request in lm.chat_script:
        for item in request["content"]["observations"]:
            item["quality"] = "good" if item["img_id"] == image else "poor"

    # Simulate the previous release, including its cached empty selection.
    lm.chat_script.append({"content": {"selections": []}})
    with monkeypatch.context() as patch:
        patch.setattr(edges, "refine_edges", lambda added, *args, **kwargs: added)
        old = analyze(*args, transport=transport)
    assert old.plan_status == "empty"
    before = old.candidates[-1]
    assert (before.start_rel, before.end_rel) == (10, 14)

    lm.chat_script.append({"content": select_payload([
        dict(candidate_id=before.candidate_id, img_ids=[image], relevance=0.95, confidence=0.9, reason="clear"),
    ])})
    new = analyze(*args, transport=transport)
    assert new.status == "succeeded" and new.observations == old.observations
    assert new.candidates[:-1] == old.candidates[:-1]
    assert (new.candidates[-1].start_rel, new.candidates[-1].end_rel) == (11, 15)
    assert new.metering.cache["observation_batches_hit"] == 4
    assert new.metering.cache["edge_frames_decoded"] == 36
    assert new.metering.cache["edge_black_frames"] == 4
    assert new.metering.request_count == 1 and new.metering.cache["selection"] == "miss"
    shot, = new.plan.segments
    assert (shot.cut_in_rel, shot.cut_out_rel, shot.evidence[0].img_id) == (11, 15, image)

    hot = analyze(*args, transport=transport)
    assert hot.plan == new.plan and hot.metering.request_count == 0
    assert hot.metering.cache["edge_windows_hit"] == 1 and hot.metering.cache["edge_frames_decoded"] == 0
    assert hot.metering.cache["edge_black_hit"] == 1
    assert hot.metering.cache["selection"] == "hit" and len(lm.chat_calls) == 6


@requires_ffmpeg
def test_zero_request_budget_reuses_complete_and_sparse_cache(luma_source, lm, tools, tmp_path, monkeypatch):
    from vibecut.analysis import extract
    from vibecut.media.proxy import ensure_proxy

    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(luma_source, tools, cache)
    transport = LoopbackTransport(lm.base_url)
    focus = parse_focus("人物优先")
    # The request budget also caps the sample count. Keep the sampling plan identical.
    fill_observe_script(lm, 1)
    lm.chat_script.append({"content": {"selections": []}})
    cold = analyze(luma_source, asset, tools, cache, _config(samples=1), focus, transport=transport)
    assert cold.status == "succeeded" and cold.plan is not None
    requests = len(lm.chat_calls)

    def unexpected_extract(*args, **kwargs):
        pytest.fail("exhausted budget should not extract a model input")

    monkeypatch.setattr(extract, "extract_perspective_batch", unexpected_extract)
    config = _config(samples=1, max_model_requests=0)
    hot = analyze(luma_source, asset, tools, cache, config, focus, transport=transport)
    assert hot.status == "succeeded" and hot.plan == cold.plan
    assert hot.observations == cold.observations
    assert hot.metering.request_count == 0 and hot.metering.cache["selection"] == "hit"

    # A new ffprobe build must invalidate both batches without consuming any budget.
    changed_build = tools.identity() + "\nffprobe build changed"
    with monkeypatch.context() as patch:
        patch.setattr(type(tools), "identity", lambda self, **opts: changed_build)
        changed = analyze(luma_source, asset, tools, cache, config, focus, transport=transport)
    assert changed.status == "partial" and not changed.observations
    assert changed.metering.cache["cheap_features"] == "miss"
    assert changed.metering.cache["observation_batches_miss"] == 2
    assert changed.metering.cache["observation_batches_hit"] == 0
    assert changed.metering.request_count == 0

    # Remove one early batch. Later cached batches still carry reviewable evidence.
    first_image = cold.observations[0].img_id
    for manifest in cache.root.glob("*.json"):
        rows = json.loads(manifest.read_text(encoding="utf-8")).get("observations", [])
        removed_ids = {row["img_id"] for row in rows}
        if first_image in removed_ids:
            manifest.unlink()
            break
    else:
        pytest.fail("first observation batch missing from cold cache")
    partial = analyze(luma_source, asset, tools, cache, config, focus, transport=transport)
    assert partial.status == "partial" and partial.plan is None
    assert partial.observations == tuple(o for o in cold.observations if o.img_id not in removed_ids)
    assert partial.metering.cache["observation_batches_hit"] == 1
    assert partial.metering.cache["observation_batches_miss"] == 1
    assert any(d["code"] == "budget-exceeded" for d in partial.diagnostics)
    assert partial.metering.request_count == 0 and len(lm.chat_calls) == requests


@requires_ffmpeg
def test_ai_unavailable_keeps_manual_path(luma_source, lm, tools, tmp_path):
    lm.model_state = "not-loaded"
    cache = Cache(tmp_path / "cache")
    from vibecut.media.proxy import ensure_proxy

    asset = ensure_proxy(luma_source, tools, cache)
    result = analyze(luma_source, asset, tools, cache, _config(), parse_focus("人物优先"),
                     transport=LoopbackTransport(lm.base_url, request_timeout_s=10.0))
    assert result.status == "ai-unavailable"
    assert result.plan is None  # ai-unavailable never fabricates segments
    assert result.candidates  # manual-review windows still delivered
    assert result.diagnostics[0]["code"] == "model-not-loaded"
    assert len(lm.chat_calls) == 0  # no inference attempted when not loaded


@requires_ffmpeg
def test_cancellation_mid_observation_retains_batches(luma_source, lm, tools, tmp_path, monkeypatch):
    cache = Cache(tmp_path / "cache")
    from vibecut.media.proxy import ensure_proxy

    asset = ensure_proxy(luma_source, tools, cache)
    # Cancel after two client-validated cache commits, not after a server send:
    # server send completion does not establish that the client accepted a batch.
    cancel = threading.Event()
    put_atomic = cache.put_atomic
    committed = 0

    def cancel_after_two(*args, **kwargs):
        nonlocal committed
        result = put_atomic(*args, **kwargs)
        if kwargs.get("meta", {}).get("kind") == "analysis-observation-batch":
            committed += 1
            if committed == 2:
                cancel.set()
        return result

    monkeypatch.setattr(cache, "put_atomic", cancel_after_two)
    fill_observe_script(lm, 3)
    result = analyze(luma_source, asset, tools, cache, _config(samples=3), parse_focus("人物优先"),
                     cancel_event=cancel,
                     transport=LoopbackTransport(lm.base_url, request_timeout_s=10.0))
    assert result.status == "cancelled"
    assert result.plan is None
    assert len(result.observations) == 14  # both confirmed batches survive cancellation
    # completed batches before cancellation are cached (confirmed work retained)
    assert result.metering.cache.get("observation_batches_miss", 0) >= 1

    # rerun without cancel: cached batches are hits, the remaining ones are
    # requested, then exactly one select; the leftover script entries align
    # with whatever the cancelled run actually consumed.
    calls_after_cancel = len(lm.chat_calls)
    lm.chat_script.append({"content": {"selections": []}})
    result2 = analyze(luma_source, asset, tools, cache, _config(samples=3), parse_focus("人物优先"),
                      transport=LoopbackTransport(lm.base_url, request_timeout_s=10.0))
    assert result2.status in ("succeeded", "partial")
    hits = result2.metering.cache.get("observation_batches_hit", 0)
    rerun_misses = result2.metering.cache.get("observation_batches_miss", 0)
    assert hits >= 1  # confirmed batches from the cancelled run were reused
    assert hits + rerun_misses == 6  # every batch accounted for exactly once
    assert len(lm.chat_calls) - calls_after_cancel == rerun_misses + 1  # + 1 select


@requires_ffmpeg
def test_request_budget_yields_partial_result(luma_source, lm, tools, tmp_path):
    cache = Cache(tmp_path / "cache")
    from vibecut.media.proxy import ensure_proxy

    asset = ensure_proxy(luma_source, tools, cache)
    fill_observe_script(lm, 3)
    lm.chat_script.append({"content": {"selections": []}})
    cfg = _config(max_model_requests=2)
    result = analyze(luma_source, asset, tools, cache, cfg, parse_focus("人物优先"),
                     transport=LoopbackTransport(lm.base_url, request_timeout_s=10.0))
    assert result.status == "partial"
    assert any(d["code"] == "budget-exceeded" for d in result.diagnostics)
    assert result.metering.request_count <= 2  # hard ceiling includes repairs


@requires_ffmpeg
def test_selection_plan_duration_and_evidence(luma_source, lm, tools, tmp_path):
    cache = Cache(tmp_path / "cache")
    from vibecut.media.proxy import ensure_proxy

    asset = ensure_proxy(luma_source, tools, cache)
    fill_observe_script(lm, 3)

    # cheap candidates first (no model) to script a matching selection
    cfg = _config()
    focus = parse_focus("人物优先，剪出3秒")
    lm.model_state = "not-loaded"
    draft = analyze(luma_source, asset, tools, cache, _config(), focus,
                    transport=LoopbackTransport(lm.base_url, request_timeout_s=10.0))
    assert draft.status == "ai-unavailable"
    lm.model_state = "loaded"
    # now script selection over the real candidate ids
    lm.chat_script.append({"content": _select_all(draft.candidates)})
    result = analyze(luma_source, asset, tools, cache, cfg, focus,
                     transport=LoopbackTransport(lm.base_url, request_timeout_s=10.0))
    assert result.plan is not None
    if result.plan.segments:
        seg = result.plan.segments[0]
        assert 0 <= seg.cut_in_rel < seg.cut_out_rel <= Fraction(3)
        for ev in seg.evidence:
            matching = [c for c in result.candidates if c.candidate_id == ev.candidate_id]
            assert matching, "evidence must reference real candidates"
            assert matching[0].view_id == ev.view_id
        total = float(result.plan.total_duration_s)
        assert total <= 3.0 + 1.0  # duration budget respected (<=1s tolerance)


@requires_ffmpeg
def test_missing_framing_cannot_seed_a_person_cut_or_a_cache_hit(luma_source, lm, tools, tmp_path):
    from vibecut.media.proxy import ensure_proxy

    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(luma_source, tools, cache)
    args = (luma_source, asset, tools, cache, _config(samples=1), parse_focus("人物优先，剪出2秒"))
    transport = LoopbackTransport(lm.base_url)
    ids = [f"s00.{v.view_id}" for v in _views()]
    first, second = [
        observe_payload(batch, scene="湖面", subjects=[], framing="unknown")
        for batch in (ids[:8], ids[8:])
    ]
    incomplete = observe_payload(ids[8:], scene="湖面", subjects=[], framing="unknown")
    del incomplete["observations"][-1]["person_framing"]
    lm.chat_script.extend({"content": batch} for batch in (first, incomplete, incomplete))
    failed = analyze(*args, transport=transport)
    assert failed.status == "failed" and failed.plan is None
    assert [o.img_id for o in failed.observations] == ids[:8]
    assert failed.metering.retry_count == 1
    assert [r["images"] for r in lm.chat_calls] == [8, 6, 6]

    lm.chat_script.extend({"content": batch} for batch in (incomplete, second))
    recovered = analyze(*args, transport=transport)
    assert recovered.status == "succeeded" and recovered.plan_status == "empty"
    assert recovered.metering.cache["observation_batches_hit"] == 1
    assert recovered.metering.retry_count == 1
    assert [o.img_id for o in recovered.observations] == ids
    assert all(o.person_framing == "unknown" for o in recovered.observations)
    assert any(d["code"] == "no-person-framing" for d in recovered.diagnostics)
    hot = analyze(*args, transport=transport)
    assert hot.plan == recovered.plan and hot.metering.request_count == 0
    assert hot.metering.cache["observation_batches_hit"] == 2
    assert [r["images"] for r in lm.chat_calls] == [8, 6, 6, 6, 6]


@requires_ffmpeg
@pytest.mark.parametrize("damage", ["missing-observations", "invalid-subject", "missing-framing"])
def test_observation_cache_repairs_only_invalid_batch(luma_source, lm, tools, tmp_path, damage):
    import json
    from vibecut.media.proxy import ensure_proxy

    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(luma_source, tools, cache)
    config, focus = _config(samples=1), parse_focus("人物优先")
    transport = LoopbackTransport(lm.base_url)
    fill_observe_script(lm, 1)
    lm.chat_script.append({"content": {"selections": []}})
    original = analyze(luma_source, asset, tools, cache, config, focus, transport=transport)
    assert original.status == "succeeded" and len(original.observations) == 14
    for path in cache.root.glob("*.json"):
        item = json.loads(path.read_text(encoding="utf-8"))
        if item.get("kind") != "analysis-observation-batch":
            continue
        rows = item["observations"]
        if rows[0]["img_id"] == original.observations[0].img_id:
            lm.chat_script.append({"content": observe_payload([row["img_id"] for row in rows])})
            if damage == "missing-observations":
                del item["observations"]
            elif damage == "missing-framing":
                del rows[0]["person_framing"]
            else:
                rows[0]["subjects"] = [""]
        else:
            rows[0].update(time_rel="999/1", view_id="wrong-view")
        path.write_text(json.dumps(item), encoding="utf-8")

    recovered = analyze(luma_source, asset, tools, cache, config, focus, transport=transport)
    assert recovered.status == "succeeded" and recovered.observations == original.observations
    assert recovered.metering.cache["observation_batches_hit"] == 1
    assert recovered.metering.cache["observation_batches_miss"] == 1
    assert recovered.metering.request_count == 1 and recovered.metering.cache["selection"] == "hit"
    hot = analyze(luma_source, asset, tools, cache, config, focus, transport=transport)
    assert hot.observations == original.observations and hot.metering.request_count == 0


@requires_ffmpeg
def test_rejected_model_text_never_leaks_into_results(luma_source, lm, tools, tmp_path):
    cache = Cache(tmp_path / "cache")
    from vibecut.media.proxy import ensure_proxy

    asset = ensure_proxy(luma_source, tools, cache)
    fill_observe_script(lm, 1)
    lm.chat_script.append({"content": select_payload([
        {"candidate_id": "cXXXX", "img_ids": ["unknown"], "relevance": 0.9, "confidence": 0.9,
         "reason": "see https://evil.example/x"},
    ])})
    result = analyze(luma_source, asset, tools, cache, _config(samples=1), parse_focus("人物优先"),
                     transport=LoopbackTransport(lm.base_url, request_timeout_s=10.0))
    import json

    blob = json.dumps(result.to_json(), ensure_ascii=False)
    assert "evil.example" not in blob  # rejected content never leaks into results
    assert any(d["code"] == "item-dropped" for d in result.diagnostics)


@requires_ffmpeg
def test_cancel_after_selection_discards_late_plan(luma_source, lm, tools, tmp_path, monkeypatch):
    import vibecut.analysis.service as service
    from vibecut.media.proxy import ensure_proxy
    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(luma_source, tools, cache)
    fill_observe_script(lm, 3)
    lm.chat_script.append({"content": {"selections": []}})
    cancel = threading.Event()
    select = service._select
    def late_selection(*args, **kwargs):
        result = select(*args, **kwargs)
        cancel.set()
        return result
    monkeypatch.setattr(service, "_select", late_selection)
    result = analyze(luma_source, asset, tools, cache, _config(), parse_focus("人物"), cancel_event=cancel,
                     transport=LoopbackTransport(lm.base_url, request_timeout_s=10))
    assert result.status == "cancelled"
    assert result.plan is None and result.plan_status is None
    assert result.observations  # confirmed evidence is retained



def test_cancel_during_proxy_preparation_is_not_reported_as_failure(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import vibecut.media.proxy as proxy
    from vibecut.render.static import ExportError
    cancel = threading.Event()
    cancel.set()
    def stopped(*args, **kwargs):
        raise ExportError("proxy cancelled")
    monkeypatch.setattr(proxy, "ensure_proxy", stopped)
    result = analyze(SimpleNamespace(source_id="source"), None, None, Cache(tmp_path), _config(),
                     parse_focus("人物"), cancel_event=cancel)
    assert result.status == "cancelled" and result.plan is None
    assert result.diagnostics[0]["code"] == "cancelled"


@requires_ffmpeg
@pytest.mark.parametrize("interrupt", [
    "changed", "restored", "cancel", "publish", "publish-error",
    "in-place", "proxy-replaced", "proxy-overwritten", "proxy-handoff",
])
def test_rejected_source_checks_do_not_affect_retries(lm, tools, tmp_path, monkeypatch, interrupt):
    from conftest import _encode_gray_video
    from vibecut.analysis import service
    from vibecut.media.probe import probe_source
    from vibecut.media.proxy import ensure_proxy

    stripes = (bytes(16) + bytes([235]) * 16) * 10 * 160
    frames = [bytes(len(stripes))] * 44 + [stripes] * 20
    raw = _encode_gray_video(tools, tmp_path / "original.mp4", frames, 320, 160, Fraction(4))
    replacement_frames = frames[:56] + [frames[0]] * 8 if interrupt == "proxy-handoff" else [stripes] * 64
    other = _encode_gray_video(tools, tmp_path / "other.mp4", replacement_frames, 320, 160, Fraction(4))
    backup = tmp_path / "backup.mp4"
    copy2(raw, backup)
    source = probe_source(raw, tools, declared_projection="equirect")
    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(source, tools, cache)
    args = (source, asset, tools, cache, _config(samples=2), parse_focus("风景优先，剪出4秒"))
    transport = LoopbackTransport(lm.base_url)
    fill_observe_script(lm, 2)
    for request in lm.chat_script:
        for item in request["content"]["observations"]:
            item["quality"] = "good" if item["img_id"] == f"s01.{_views()[6].view_id}" else "poor"
    lm.chat_script.extend([{"content": {"selections": []}}] * 2)
    cancel = threading.Event()
    observe, select = service._observe, service._select
    from vibecut.core import proc

    run = proc.run_bounded
    proxy = Path(asset.path)
    replacement = ensure_proxy(probe_source(other, tools, declared_projection="equirect"), tools, cache)
    swap = Path(replacement.path)
    parked = tmp_path / "parked.mp4"
    attempts = []
    proxy_copy = tmp_path / "backup-proxy.mp4"
    copy2(proxy, proxy_copy)

    def during_decode(argv, **kwargs):
        vf = argv[argv.index("-vf") + 1] if "-vf" in argv else ""
        # Change only the input seen by this child and restore it before
        # any caller can check the name, file size or modification time.
        if interrupt == "in-place" and "w=1920:h=1920" in vf:
            attempts.append("source")
            try:
                copy2(other, raw)
            except PermissionError:
                return run(argv, **kwargs)
            try:
                return run(argv, **kwargs)
            finally:
                copy2(backup, raw)
        if interrupt == "proxy-replaced" and "crop=352:352" in vf:
            attempts.append("proxy")
            try:
                proxy.rename(parked)
            except PermissionError:
                return run(argv, **kwargs)
            try:
                swap.rename(proxy)
                try:
                    return run(argv, **kwargs)
                finally:
                    proxy.rename(swap)
            finally:
                parked.rename(proxy)
        return run(argv, **kwargs)

    def substitute(*args, **kwargs):
        result = observe(*args, **kwargs)
        if interrupt in ("changed", "restored"):
            copyfile(other, raw)
        if interrupt == "proxy-overwritten":
            attempts.append("proxy")
            try:
                copy2(swap, proxy)
            except PermissionError:
                pass
        return result

    def after_selection(*args, **kwargs):
        result = select(*args, **kwargs)
        if interrupt == "cancel":
            cancel.set()
        elif interrupt == "restored":
            try:
                copy2(backup, raw)
            except PermissionError:
                pass
        return result

    publish = cache.put_atomic

    def during_publish(key, meta, *args, **kwargs):
        if interrupt.startswith("publish") and meta["kind"].startswith("source-view-black-"):
            cancel.set()
            if interrupt == "publish-error":
                raise OSError("interrupted write")
        return publish(key, meta, *args, **kwargs)

    # The source content check can take a long time on a panorama.
    # Simulate a proxy change after ensure_proxy returned to the service.
    from vibecut.media import probe
    fingerprint = probe.content_fingerprint

    def after_handoff(*args, **kwargs):
        if not attempts:
            attempts.append("handoff")
            try:
                copy2(swap, proxy)
            except PermissionError:
                pass
        return fingerprint(*args, **kwargs)

    with monkeypatch.context() as patch:
        if interrupt == "proxy-handoff":
            args = (source, None, *args[2:])
            patch.setattr(probe, "content_fingerprint", after_handoff)
        patch.setattr(proc, "run_bounded", during_decode)
        patch.setattr(cache, "put_atomic", during_publish)
        patch.setattr(service, "_observe", substitute)
        patch.setattr(service, "_select", after_selection)
        rejected = analyze(*args, transport=transport, cancel_event=cancel)
    # Both files must be writable again on every exit, including errors.
    copy2(backup, raw)
    copy2(proxy_copy, proxy)
    stopping = interrupt in ("cancel", "publish", "publish-error")
    assert cancel.is_set() == stopping
    if interrupt in ("in-place", "proxy-replaced", "proxy-overwritten", "proxy-handoff"):
        assert attempts
    if attempts and rejected.status == "succeeded":
        # A write or rename denied by an active reader leaves A intact.
        assert (rejected.candidates[-1].start_rel, rejected.candidates[-1].end_rel) == (11, 15)
    else:
        assert rejected.status == ("cancelled" if stopping else "failed")
        assert rejected.plan is None
        if not stopping:
            assert rejected.diagnostics[0]["code"] == "source-changed"

    retry = analyze(*args, transport=transport)
    assert retry.status == "succeeded" and retry.metering.cache["observation_batches_hit"] == 4
    # A complete, already verified entry committed during cancellation can be reused.
    if not interrupt.startswith("publish") and rejected.status != "succeeded":
        assert retry.metering.cache["edge_black_hit"] == 0
    assert (retry.candidates[-1].start_rel, retry.candidates[-1].end_rel) == (11, 15)
    hot = analyze(*args, transport=transport)
    assert hot.candidates == retry.candidates and hot.metering.cache["edge_frames_decoded"] == 0


@requires_ffmpeg
@pytest.mark.parametrize("fault", ["undrained", "damaged", "short-scan", "cancel"])
def test_failed_view_batch_never_reaches_model_and_retry_reuses_prior_batch(
        fault, luma_source, lm, tools, tmp_path, monkeypatch):
    from dataclasses import replace
    from vibecut.media.proxy import ensure_proxy

    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(luma_source, tools, cache)
    fill_observe_script(lm, 2)
    lm.chat_script.append({"content": {"selections": []}})
    produced = []
    cancel = threading.Event()
    run = type(tools).run

    def interrupt_second(self, argv, **options):
        result = run(self, argv, **options)
        if argv[-2:] != ("avi", "pipe:1"):
            return result
        assert result.returncode == 0 and result.pipes_drained
        produced.append(argv.count("-map"))
        if len(produced) == 2:
            if fault == "undrained":
                return replace(result, pipes_drained=False)
            if fault == "cancel":
                # Even a late stop must win. No temporary JPEG handle can
                # prevent directory cleanup on Windows.
                cancel.set()
                return replace(result, pipes_drained=False)
            # Return a length-consistent packet with both JPEG markers.
            # Even valid tables cannot make up for missing picture data.
            data = result.stdout_tail
            start = data.index(b"05dc", data.index(b"movi") + 4)
            size = int.from_bytes(data[start + 4:start + 8], "little")
            image = data[start + 8:start + 8 + size]
            assert len(image) > 64 and image.endswith(b"\xff\xd9")
            cut = 64
            if fault == "short-scan":
                size_field = image.index(b"\xff\xda") + 2
                start_scan = size_field + int.from_bytes(image[size_field:size_field + 2], "big")
                cut = start_scan + (len(image) - 2 - start_scan) * 3 // 4
            short = image[:cut] + image[-2:]
            packet = len(short).to_bytes(4, "little") + short + bytes(len(short) % 2)
            return replace(result, stdout_tail=data[:start + 4] + packet + data[start + 8 + size + size % 2:])
        return result

    def observe():
        return analyze(luma_source, asset, tools, cache, _config(samples=2), parse_focus("人物优先"),
                       transport=LoopbackTransport(lm.base_url, request_timeout_s=10.0), cancel_event=cancel)

    monkeypatch.setattr(type(tools), "run", interrupt_second)
    report = observe()
    assert report.status == ("cancelled" if fault == "cancel" else "failed")
    assert report.plan is None and len(report.observations) == 8
    assert produced == [8, 6]
    assert [r["images"] for r in lm.chat_calls] == [8]

    cancel.clear()
    resumed = observe()
    assert resumed.status in ("succeeded", "partial")
    assert len(resumed.observations) == 28 and resumed.observations[:8] == report.observations
    assert resumed.metering.cache["observation_batches_hit"] == 1
    assert produced == [8, 6, 6, 8, 6]
    assert [r["images"] for r in lm.chat_calls] == [8, 6, 8, 6, 0]


@requires_ffmpeg
def test_full_candidate_list_refines_only_the_new_view_before_reusing_its_selection(lm, tools, tmp_path):
    from conftest import _encode_gray_video
    from vibecut.analysis.sampling import plan_sampling
    from vibecut.media.probe import probe_source
    from vibecut.media.proxy import ensure_proxy

    # At 12 s the last detailed picture is still visible. The following
    # 59 frames of a centred four-second offer would be completely black.
    fps = Fraction(30)
    stripes = (bytes(16) + bytes([230]) * 16) * 10 * 160
    frames = [stripes] * 361 + [bytes(len(stripes))] * 359
    raw = _encode_gray_video(tools, tmp_path / "tail.mp4", frames, 320, 160, fps, crf=4)
    source = probe_source(raw, tools, declared_projection="equirect")
    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(source, tools, cache)
    image = "s01.p+180"
    fill_observe_script(lm, 3)
    for reply in lm.chat_script:
        for item in reply["content"]["observations"]:
            item.update(person_framing="absent", subjects=["stripes"],
                        quality="good" if item["img_id"] == image else "poor")
    args = (source, asset, tools, cache, _config(), parse_focus("风景优先，剪出4秒"))
    transport = LoopbackTransport(lm.base_url)
    # An explicit sampling plan retains the unmodified candidates.
    control = plan_sampling(Fraction(24), samples=3, verified_fps=fps)
    lm.chat_script.append({"content": {"selections": []}})
    base = analyze(*args, project_fps=fps, transport=transport, sampling_plan=control)
    assert base.plan_status == "empty" and len(base.candidates) == 24
    assert not any(c.view_id == "p+180" and c.start_rel <= 12 < c.end_rel for c in base.candidates)

    lm.chat_script.append({"content": select_payload([
        dict(candidate_id="c0025", img_ids=[image], relevance=0.97, confidence=0.91, reason="clear"),
    ])})
    new = analyze(*args, project_fps=fps, transport=transport)
    assert len(new.candidates) == 24 and len(set(base.candidates) & set(new.candidates)) == 23
    assert {c.view_id for c in base.candidates} == {c.view_id for c in new.candidates}
    assert new.observations == base.observations and new.metering.cache["observation_batches_hit"] == 6
    assert new.metering.cache["edge_windows_miss"] == 1 and new.metering.cache["edge_black_miss"] == 1
    assert new.metering.request_count == 1 and new.metering.cache["selection"] == "miss"
    take, = new.plan.segments
    assert (take.cut_in_rel, take.cut_out_rel) == (Fraction(241, 30), Fraction(361, 30))
    assert (take.evidence[0].img_id, take.evidence[0].time_rel) == (image, 12)
    hot = analyze(*args, project_fps=fps, transport=transport)
    assert hot.plan == new.plan and hot.metering.request_count == 0
    assert hot.metering.cache["edge_frames_decoded"] == 0 and hot.metering.cache["selection"] == "hit"
    assert [c["images"] for c in lm.chat_calls] == [8, 6] * 3 + [0, 0]


@requires_ffmpeg
def test_marked_tail_observed_first_and_resume_keeps_the_other_slots(luma_source, lm, tools, tmp_path, monkeypatch):
    from vibecut.media.proxy import ensure_proxy

    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(luma_source, tools, cache)
    transport = LoopbackTransport(lm.base_url)
    focus = parse_focus("沿途风景")
    fill_observe_script(lm, 3)
    lm.chat_script.append({"content": select_payload([])})
    cold = analyze(luma_source, asset, tools, cache, _config(), focus, transport=transport)
    assert cold.status == "succeeded" and len(cold.observations) == 42

    # The last frame displaces only the 2.5 s slot. Stopping immediately
    # after the first cache commit exposes the order of the actual requests.
    config = AnalysisConfig(samples=3, marked_times=(Fraction("2.99"),))
    for offset in (0, 8):
        ids = ["f89." + v.view_id for v in _views()[offset:offset+8]]
        lm.chat_script.append({"content": observe_payload(ids)})
    lm.chat_script.append({"content": select_payload([])})
    cancel = threading.Event()
    persist = cache.put_atomic

    def stop_after_save(*args, **kwargs):
        saved = persist(*args, **kwargs)
        if kwargs.get("meta", {}).get("kind") == "analysis-observation-batch":
            cancel.set()
        return saved

    with monkeypatch.context() as patch:
        patch.setattr(cache, "put_atomic", stop_after_save)
        partial = analyze(luma_source, asset, tools, cache, config, focus, transport=transport, cancel_event=cancel)
    assert partial.status == "cancelled" and len(partial.observations) == 8
    assert {o.time_rel for o in partial.observations} == {Fraction(89, 30)}

    fresh = analyze(luma_source, asset, tools, cache, config, focus, transport=transport)
    assert fresh.status == "succeeded" and len(fresh.observations) == 42
    assert fresh.observations[:28] == cold.observations[:28]
    assert fresh.observations[28:36] == partial.observations
    assert fresh.metering.cache["observation_batches_hit"] == 5
    assert fresh.metering.budget["marked_times"] == ["89/30"]
    assert [c["images"] for c in lm.chat_calls] == [8, 6] * 3 + [0, 8, 6, 0]


@requires_ffmpeg
def test_progress_counts_actual_batches_and_partial_work(luma_source, lm, tools, tmp_path):
    from vibecut.media.proxy import ensure_proxy

    cache = Cache(tmp_path / "cache")
    asset = ensure_proxy(luma_source, tools, cache)
    events = []

    def report(stage, **data):
        events.append((stage, data, len(lm.chat_calls)))

    cfg = _config(samples=1, max_images_per_request=5, max_model_requests=2)
    views = _views()
    for start in (0, 5):
        ids = [f"s00.{v.view_id}" for v in views[start:start + 5]]
        lm.chat_script.append({"content": observe_payload(ids)})
    result = analyze(luma_source, asset, tools, cache, cfg, parse_focus("风景优先"), on_progress=report,
                     transport=LoopbackTransport(lm.base_url))
    assert result.status == "partial" and len(result.observations) == 10
    assert [d["batches"] for stage, d, _ in events if stage == "features"] == [3]
    assert [(d["completed"], n) for stage, d, n in events if stage == "stored"] == [(1, 1), (2, 2)]
    end, = [d for stage, d, _ in events if stage == "observed"]
    assert end["limited"] and end["requests"] == 2 and end["completed"] == 2
    assert not {stage for stage, _, _ in events} & {"select-request", "selection-stored", "selection-hit"}
