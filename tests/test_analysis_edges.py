"""Localized edge checks for supplementary views, never for saved edits."""

from dataclasses import replace
from fractions import Fraction as F
from types import SimpleNamespace
import json
import threading
import time

import pytest
from conftest import _encode_gray_video, requires_ffmpeg

from vibecut.analysis.edges import refine_edges, signal_reader
from vibecut.analysis.errors import ExtractionError, ModelCancelledError
from vibecut.analysis.extract import AssetTiming, probe_asset_timing
from vibecut.analysis.plan import CandidateWindow, MeteringReport, Observation
from vibecut.analysis.sampling import SamplingPlan
from vibecut.analysis.views import ViewSpec, default_view_set
from vibecut.core.cache import Cache


VIEW = ViewSpec("seam", 180, 0)
PLAN = SamplingPlan((F(4), F(12), F(20)), default_view_set() + (VIEW,), F(24))
SHOT = CandidateWindow("c0020", "source", F(10), F(14), "seam", "coverage", 0.3)
IMAGE = Observation("s01.seam", F(12), "seam", (), "sail", "good", "static")


@pytest.mark.parametrize("inside,want", [
    ("B" * 12 + "D" * 36, (11, 15)),                         # move right
    ("D" * 36 + "B" * 12, (9, 13)),                          # move left
    ("B" * 12 + "D" * 24 + "B" * 12, (11, 13)),             # both ends
    ("B" * 3 + "D" * 45, (10, 14)),                          # short flash
    ("D" * 12 + "B" * 8 + "D" * 28, (10, 14)),              # inside
    ("B" * 24 + "D" * 8 + "B" * 16, (10, 14)),              # too little detail
    ("B" * 25 + "D" * 23, (10, 14)),                         # unverified anchor
    ("?" * 12 + "D" * 36, (10, 14)),                         # dark or tinted
    ("B" * 48, (10, 14)),                                     # no signal
])
def test_adjust_only_sustained_edges_of_the_observed_view(inside, want):
    def read(view, first, stop):
        assert view == VIEW and (first, stop) == (96, 192)
        return "D" * 24 + inside + "D" * 24

    other = replace(IMAGE, view_id="other", img_id="s01.other")
    result, = refine_edges((SHOT,), [other, IMAGE], PLAN, F(12), F(1), read)
    assert result == replace(SHOT, start_rel=F(want[0]), end_rel=F(want[1]))
    assert result.start_rel <= IMAGE.time_rel < result.end_rel


def test_no_extension_over_uncertain_picture_or_neighbour_midpoint():
    def read(view, first, stop):
        assert (first, stop) == (96, 174)
        return "D" * 24 + "B" * 12 + "D" * 39 + "?" + "D" * 2

    plan = replace(PLAN, times=(F(4), F(12), F(17)))
    result, = refine_edges((SHOT,), [IMAGE], plan, F(12), F(1), read)
    assert (result.start_rel, result.end_rel) == (F(11), F(57, 4))
    result, = refine_edges((SHOT,), [IMAGE], plan, F(12), F(1),
                           lambda *args: "D" * 24 + "B" * 12 + "D" * 42)
    assert result.end_rel == F(29, 2)


def test_dense_or_unverified_window_does_not_decode():
    def reject(*args):
        pytest.fail("cannot safely check this candidate")

    for plan, obs, shot in [
        (replace(PLAN, times=(F(11), F(12), F(20))), [IMAGE], SHOT),
        (PLAN, [replace(IMAGE, view_id="other")], SHOT),
        (PLAN, [replace(IMAGE, quality="poor")], SHOT),
        (PLAN, [IMAGE], replace(SHOT, start_rel=F(1001, 100))),
        (PLAN, [IMAGE], replace(SHOT, origin="motion")),
        (PLAN, [IMAGE], replace(SHOT, start_rel=F(12), end_rel=F(13))),
    ]:
        assert refine_edges((shot,), obs, plan, F(12), F(1), reject) == (shot,)


@pytest.mark.parametrize("rate,checks", [(12, 10), (120, 5), (240, 0)])
def test_budget_applies_even_when_all_windows_are_cached(rate, checks):
    calls = []
    def read(view, first, stop):
        calls.append(stop - first)
        return "D" * (stop - first)

    shots = tuple(replace(SHOT, candidate_id=f"c{i}") for i in range(16))
    assert refine_edges(shots, [IMAGE], PLAN, F(rate), F(1), read) == shots
    assert len(calls) == checks and sum(calls) <= 4800


def reader(path, timing, tools, cache, meter, *, event=None, deadline=None, build="test-build"):
    return signal_reader(
        SimpleNamespace(content_fingerprint="synthetic"), SimpleNamespace(asset_id="proxy", path=path),
        timing, tools, cache, lambda: build, meter, event or threading.Event(),
        time.monotonic() + 30 if deadline is None else deadline,
    )


@requires_ffmpeg
def test_local_view_matches_fractional_pts_and_protects_both_aspects(tools, tmp_path):
    width, height = 960, 480
    black = bytes(width * height)

    def patch(x, y, radius=12):
        frame = bytearray(black)
        for row in range(y - radius, y + radius + 1):
            for col in range(x - radius, x + radius + 1):
                frame[row * width + (col % width)] = 235
        return bytes(frame)

    # Same camera at the seam. A marker 38 degrees above centre is
    # portrait-only, one 38 degrees right is landscape-only.
    frames = [black, patch(0, 139), patch(101, 240), patch(0, 240),
              bytes([12]) * (width * height), patch(1, 239, 0), black]
    rate = F(30000, 1001)
    start = 72
    source = _encode_gray_video(tools, tmp_path / "seam.mp4", [black] * start + frames,
                                width, height, rate, crf=1, ts_offset=3.5)
    timing = probe_asset_timing(tools, source, expected_frames=start + len(frames), expected_fps=rate)
    assert timing.first_pts * timing.time_base > 3
    cache = Cache(tmp_path / "features")
    meter = MeteringReport()
    read = reader(source, timing, tools, cache, meter)
    stop = start + len(frames)
    states = read(VIEW, start, stop)
    assert states[:5] == "B??D?" and states[5] != "B" and states[6] == "B"
    assert meter.cache["edge_frames_decoded"] == len(frames)
    fresh = MeteringReport()
    assert reader(source, timing, tools, cache, fresh)(VIEW, start, stop) == states
    assert fresh.cache["edge_windows_hit"] == 1 and fresh.cache["edge_frames_decoded"] == 0

    # A valid JSON manifest with damaged states must be recomputed.
    manifest, = cache.root.glob("*.json")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["states"] = "X" * len(frames)
    manifest.write_text(json.dumps(record), encoding="utf-8")
    assert read(VIEW, start, stop) == states
    assert meter.cache["edge_windows_miss"] == 2
    assert read(replace(VIEW, yaw_deg=0), start, start + 4) == "BBBB"
    assert reader(source, timing, tools, cache, fresh, build="new")(VIEW, start, stop) == states
    assert fresh.cache["edge_windows_miss"] == 1


@pytest.mark.parametrize("failure", [
    "short", "timeout", "cancel", "decoder", "expired", "job",
    "cancel-short", "cancel-timeout", "cancel-error",
])
def test_failed_local_check_never_publishes_partial_states(tmp_path, monkeypatch, failure):
    from vibecut.core import proc

    event = threading.Event()
    timing = AssetTiming(0, F(1, 120), F(0), F(12))
    cache = Cache(tmp_path / "features")
    files = []

    def run(argv, *, cancel_event, timeout_s, stdout_file):
        assert cancel_event is event and 0 < timeout_s <= 30
        if failure == "expired":
            pytest.fail("already expired")
        files.append(stdout_file)
        if failure == "job":
            raise proc.ProcessError("cannot start")
        stdout_file.write(bytes(160 * 160 * 3 // 2 * (1 if failure.endswith("short") else 2)))
        if failure.startswith("cancel"):
            event.set()
        return SimpleNamespace(cancelled=False, timed_out=failure.endswith("timeout"),
                               returncode=2 if failure == "cancel-error" else 0,
                               stderr_tail=b"corrupt video" if failure == "decoder" else b"")

    monkeypatch.setattr(proc, "run_bounded", run)
    tools = SimpleNamespace(ffmpeg_argv=lambda *args: args)
    deadline = time.monotonic() - 1 if failure == "expired" else None
    read = reader("test.mp4", timing, tools, cache, MeteringReport(), event=event, deadline=deadline)
    with pytest.raises(ModelCancelledError if failure.startswith("cancel") else ExtractionError):
        read(VIEW, 0, 2)
    assert all(f.closed for f in files) and not list(cache.root.glob("*.json"))


def test_dim_grey_and_tinted_edges_are_not_empty(tmp_path, monkeypatch):
    from vibecut.core import proc

    # Keep extremely dim greys with no black point, even when the shot
    # is monochrome. A chroma cast is not a neutral recording gap either.
    area = 160 * 160
    neutral = bytes([128]) * (area // 2)
    frames = [bytes([16]) * area + neutral,
              bytes([18]) * area + neutral,
              bytes([16]) * area + bytes([127]) * (area // 4) + bytes([129]) * (area // 4),
              bytes([14, 22]) * (area // 2) + neutral]

    def run(argv, *, cancel_event, timeout_s, stdout_file):
        stdout_file.write(b"".join(frames))
        return SimpleNamespace(cancelled=False, timed_out=False, returncode=0, stderr_tail=b"")

    monkeypatch.setattr(proc, "run_bounded", run)
    timing = AssetTiming(0, F(1, 120), F(0), F(12))
    tools = SimpleNamespace(ffmpeg_argv=lambda *args: args)
    read = reader("test.mp4", timing, tools, Cache(tmp_path), MeteringReport())
    assert read(VIEW, 0, len(frames)) == "B???"


def test_rounding_to_verified_frame_grid_can_exceed_four_seconds():
    rate = F(121, 5)
    times = tuple(n / rate for n in (100, 300, 500))
    plan = replace(PLAN, times=times, duration_s=600 / rate)
    shot = replace(SHOT, start_rel=252 / rate, end_rel=349 / rate)
    image = replace(IMAGE, time_rel=times[1])

    def read(view, first, stop):
        assert (first, stop) == (204, 397)
        return "B" * 60 + "D" * 133

    result, = refine_edges((shot,), [image], plan, rate, F(1), read)
    assert (result.start_rel, result.end_rel) == (264 / rate, 361 / rate)


@requires_ffmpeg
def test_portrait_only_lights_in_a_high_latitude_view_are_not_a_gap(tools, tmp_path):
    from vibecut.media.probe import probe_source
    from vibecut.media.proxy import ensure_proxy

    # These two lights near the pole are visible above the landscape frame.
    # At 4 fps the first second of the proposed shot is entirely these lights.
    width, height = 960, 480
    point = bytearray(width * height)
    for x in (459, 500):
        point[34 * width + x] = 235
    stripes = (bytes(16) + bytes([235]) * 16) * (width * height // 32)
    raw = _encode_gray_video(tools, tmp_path / "lights.mp4", [bytes(point)] * 44 + [stripes] * 52,
                             width, height, F(4), crf=0)
    source = probe_source(raw, tools, declared_projection="equirect")
    cache = Cache(tmp_path / "features")
    proxy = ensure_proxy(source, tools, cache)
    timing = probe_asset_timing(tools, proxy.path, expected_fps=F(4), expected_frames=96)
    read = reader(proxy.path, timing, tools, cache, MeteringReport())
    light = replace(IMAGE, img_id="s01.p+180", view_id="p+180")
    original = replace(SHOT, view_id=light.view_id)
    result, = refine_edges((original,), [light], PLAN, F(4), F(1), read)
    assert result == original


@pytest.mark.parametrize("output_fps", [F(30000, 1001), F(25), F(30), F(60)])
def test_trailing_black_cannot_leave_the_only_evidence_unplayable(output_fps):
    from test_contracts import make_source
    from vibecut.analysis.draft import _whole_frames

    def read(view, first, stop):
        assert (first, stop) == (240, 480)
        # Picture 360 is the only observation, immediately before black.
        return "D" * 121 + "B" * 119

    rate = F(30)
    source = make_source(fps=rate)
    result, = refine_edges((SHOT,), [IMAGE], PLAN, rate, F(1), read, project_fps=output_fps)
    left, right = _whole_frames(result.start_rel, result.end_rel, output_fps, [IMAGE.time_rel], source)
    assert left <= IMAGE.time_rel < right and right - left >= 3
    # All output ticks must precede the first black picture.
    assert IMAGE.time_rel <= right - 1 / output_fps < F(361, 30)


def test_correction_does_not_pad_a_sustained_black_tail_for_a_slow_project():
    def read(*args):
        return "D" * 121 + "B" * 119

    result, = refine_edges((SHOT,), [IMAGE], PLAN, F(30), F(1), read, project_fps=F(2))
    assert result == SHOT


@pytest.mark.parametrize("fps", [F(0), F(-1), 29.97])
def test_invalid_project_rate_is_diagnosed_before_media_or_model_work(tmp_path, monkeypatch, fps):
    from test_contracts import make_source
    from vibecut.analysis import AnalysisConfig, parse_focus
    from vibecut.analysis.service import analyze
    from vibecut.media import proxy

    def unexpected(*args, **kwargs):
        pytest.fail("invalid project rate reached media preparation")

    monkeypatch.setattr(proxy, "ensure_proxy", unexpected)
    result = analyze(make_source(), None, None, Cache(tmp_path), AnalysisConfig(), parse_focus("风景"),
                     project_fps=fps)
    assert result.status == "failed" and result.diagnostics[0]["code"] == "invalid-project-fps"
    assert not result.observations and result.metering.request_count == 0
