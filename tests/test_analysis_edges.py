"""Localized edge checks for supplementary views, never for saved edits."""

from dataclasses import replace
from fractions import Fraction as F
from types import SimpleNamespace
import json
import threading
import time

import pytest
from conftest import _encode_gray_video, requires_ffmpeg

from vibecut.analysis.edge_inputs import EdgeInputs
from vibecut.analysis.edges import publish_source_checks, refine_edges, signal_reader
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
    def read(view, first, stop, *, full=False):
        if full:
            assert view == VIEW and 120 <= first < stop <= 168
            return "B" * (stop - first)
        assert view == VIEW and (first, stop) == (96, 192)
        return "D" * 24 + inside + "D" * 24

    other = replace(IMAGE, view_id="other", img_id="s01.other")
    result, = refine_edges((SHOT,), [other, IMAGE], PLAN, F(12), F(1), read)
    assert result == replace(SHOT, start_rel=F(want[0]), end_rel=F(want[1]))
    assert result.start_rel <= IMAGE.time_rel < result.end_rel


def test_no_extension_over_uncertain_picture_or_neighbour_midpoint():
    def read(view, first, stop, *, full=False):
        if full:
            assert (first, stop) == (120, 132)
            return "B" * (stop - first)
        assert (first, stop) == (96, 174)
        return "D" * 24 + "B" * 12 + "D" * 39 + "?" + "D" * 2

    plan = replace(PLAN, times=(F(4), F(12), F(17)))
    result, = refine_edges((SHOT,), [IMAGE], plan, F(12), F(1), read)
    assert (result.start_rel, result.end_rel) == (F(11), F(57, 4))

    def continuous(view, first, stop, *, full=False):
        if full:
            return read(view, first, stop, full=True)
        return "D" * 24 + "B" * 12 + "D" * 42

    result, = refine_edges((SHOT,), [IMAGE], plan, F(12), F(1), continuous)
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


@pytest.fixture()
def inputs():
    handles = EdgeInputs()
    try:
        yield handles
    finally:
        handles.close()


def reader(inputs, path, timing, tools, cache, meter, *, event=None, deadline=None, build="test-build"):
    from test_contracts import make_source

    source = make_source(start_pts=timing.first_pts, fps=timing.fps)
    source = replace(source, path=str(path), timeline_origin=timing.timeline_origin,
                     video=replace(source.video, time_base=timing.time_base))
    pending = {}
    cancel = event or threading.Event()
    extract = signal_reader(source, tools, cache, lambda: build, meter, cancel,
                            time.monotonic() + 30 if deadline is None else deadline,
                            pending=pending, inputs=inputs)

    def read(*args, **kwargs):
        states = extract(*args, **kwargs)
        publish_source_checks(pending, inputs, cache, cancel)
        pending.clear()
        return states

    return read


@requires_ffmpeg
def test_local_view_matches_fractional_pts_and_protects_both_aspects(inputs, tools, tmp_path):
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
    read = reader(inputs, source, timing, tools, cache, meter)
    stop = start + len(frames)
    states = read(VIEW, start, stop, full=True)
    assert states == "B?????B"
    assert meter.cache["edge_frames_decoded"] == len(frames)
    fresh = MeteringReport()
    assert reader(inputs, source, timing, tools, cache, fresh)(VIEW, start, stop, full=True) == states
    assert fresh.cache["edge_black_hit"] == 1 and fresh.cache["edge_frames_decoded"] == 0

    # A valid JSON manifest with damaged states must be recomputed.
    manifest, = cache.root.glob("*.json")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["states"] = "X" * len(frames)
    manifest.write_text(json.dumps(record), encoding="utf-8")
    assert read(VIEW, start, stop, full=True) == states
    assert meter.cache["edge_black_miss"] == 2
    assert read(replace(VIEW, yaw_deg=0), start, start + 4, full=True) == "BBBB"
    assert reader(inputs, source, timing, tools, cache, fresh, build="new")(VIEW, start, stop, full=True) == states
    assert fresh.cache["edge_black_miss"] == 1
    assert read(VIEW, start, stop)[3] == "D"


@pytest.mark.parametrize("failure", [
    "short", "timeout", "cancel", "decoder", "expired", "job",
    "cancel-short", "cancel-timeout", "cancel-error",
])
def test_failed_local_check_never_publishes_partial_states(inputs, tmp_path, monkeypatch, failure):
    from vibecut.core import proc

    event = threading.Event()
    timing = AssetTiming(0, F(1, 120), F(0), F(12))
    cache = Cache(tmp_path / "features")
    files = []

    def run(argv, *, cancel_event, timeout_s, stdout_file, stdin_file):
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
                               stderr_tail=b"corrupt video" if failure == "decoder" else b"", pipes_drained=True)

    monkeypatch.setattr(proc, "run_bounded", run)
    tools = SimpleNamespace(ffmpeg_argv=lambda *args: args)
    deadline = time.monotonic() - 1 if failure == "expired" else None
    raw = tmp_path / "test.mp4"
    raw.write_bytes(b"test media")
    read = reader(inputs, raw, timing, tools, cache, MeteringReport(), event=event, deadline=deadline)
    with pytest.raises(ModelCancelledError if failure.startswith("cancel") else ExtractionError):
        read(VIEW, 0, 2)
    assert all(f.closed for f in files) and not list(cache.root.glob("*.json"))


@pytest.mark.parametrize("depth", [8, 10])
def test_dim_grey_and_tinted_edges_are_not_empty(inputs, tmp_path, monkeypatch, depth):
    from test_contracts import make_source
    from vibecut.core import proc

    raw = tmp_path / "test.mp4"
    raw.write_bytes(b"test media")
    source = make_source(fps=F(30))
    source = replace(source, path=str(raw), color=replace(source.color, bit_depth=depth))
    scale = 1 << (depth - 8)
    y, c = 16 * scale, 128 * scale
    states = [(y, y, c, c), (y, y + 1, c, c), (y + 1, y + 1, c, c),
              (y, y, c - 1, c), (y, y, c, c + 1)]

    def run(argv, *, cancel_event, timeout_s, stdout_file, stdin_file):
        for n, (low, high, u, v) in enumerate(states):
            stdout_file.write(f"frame:{n} pts:{n * 512} pts_time:0\n".encode())
            for plane, a, b in (("Y", low, high), ("U", u, u), ("V", v, v)):
                stdout_file.write(f"lavfi.signalstats.{plane}MIN={a}\nlavfi.signalstats.{plane}MAX={b}\n".encode())
        return SimpleNamespace(cancelled=False, timed_out=False, returncode=0, stderr_tail=b"",
                               pipes_drained=True)

    monkeypatch.setattr(proc, "run_bounded", run)
    tools = SimpleNamespace(ffmpeg_argv=lambda *args: args)
    read = signal_reader(source, tools, Cache(tmp_path / "features"), lambda: "build", MeteringReport(),
                         threading.Event(), time.monotonic() + 30, pending={}, inputs=inputs)
    assert read(VIEW, 0, len(states), full=True) == "B????"


def test_rounding_to_verified_frame_grid_can_exceed_four_seconds():
    rate = F(121, 5)
    times = tuple(n / rate for n in (100, 300, 500))
    plan = replace(PLAN, times=times, duration_s=600 / rate)
    shot = replace(SHOT, start_rel=252 / rate, end_rel=349 / rate)
    image = replace(IMAGE, time_rel=times[1])

    def read(view, first, stop, *, full=False):
        if full:
            assert (first, stop) == (252, 264)
            return "B" * (stop - first)
        assert (first, stop) == (204, 397)
        return "B" * 60 + "D" * 133

    result, = refine_edges((shot,), [image], plan, rate, F(1), read)
    assert (result.start_rel, result.end_rel) == (264 / rate, 361 / rate)


@requires_ffmpeg
def test_portrait_only_lights_in_a_high_latitude_view_are_not_a_gap(inputs, tools, tmp_path):
    from vibecut.media.probe import probe_source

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
    read = signal_reader(source, tools, cache, lambda: "build", MeteringReport(),
                         threading.Event(), time.monotonic() + 30, pending={}, inputs=inputs)
    light = replace(IMAGE, img_id="s01.p+180", view_id="p+180")
    original = replace(SHOT, view_id=light.view_id)
    result, = refine_edges((original,), [light], PLAN, F(4), F(1), read)
    assert result == original


@pytest.mark.parametrize("output_fps,usable,count", [
    (F(30000, 1001), 121, 119), (F(25), 121, 100), (F(30), 121, 120), (F(60), 121, 240),
    (F(25), 118, 99),  # a shorter run still has 99 complete project frames
])
def test_trailing_black_cannot_leave_the_only_evidence_unplayable(output_fps, usable, count):
    from test_contracts import make_source
    from vibecut.analysis.draft import _whole_frames

    def read(view, first, stop, *, full=False):
        if full:
            assert (first, stop) == (361, 420)
            return "B" * (stop - first)
        assert (first, stop) == (240, 480)
        # Picture 360 is the only observation, immediately before black.
        return "?" * (121 - usable) + "D" * usable + "B" * 119

    rate = F(30)
    source = make_source(fps=rate)
    result, = refine_edges((SHOT,), [IMAGE], PLAN, rate, F(1), read, project_fps=output_fps)
    left, right = _whole_frames(result.start_rel, result.end_rel, output_fps, [IMAGE.time_rel], source)
    assert (right - left) * output_fps == count
    # Both a project preview and an offline --source-fps replay must
    # finish on picture 360, even when the project tick straddles black.
    assert IMAGE.time_rel <= right - 1 / output_fps < F(361, 30)
    _, replay_end = _whole_frames(result.start_rel, result.end_rel, rate, [IMAGE.time_rel], source)
    assert IMAGE.time_rel <= replay_end - 1 / rate < F(361, 30)


def test_correction_does_not_pad_a_sustained_black_tail_for_a_slow_project():
    def read(view, first, stop, *, full=False):
        if full:
            return "B" * (stop - first)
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


@requires_ffmpeg
def test_proxy_cannot_erase_portrait_lights_from_a_larger_source(inputs, tools, tmp_path):
    from vibecut.media.probe import probe_source

    # A genuine black section precedes dim lights in the last two frames
    # before the stripes. The proxy labels the entire prefix as black.
    width, height = 3840, 1920
    lights = bytearray(width * height)
    for x in (1424, 1775):
        lights[528 * width + x] = 50
    bars = bytearray(width * height)
    for y in range(920, 1000):
        bars[y * width + 1520:y * width + 1680] = (bytes(16) + bytes([235]) * 16) * 5
    frames = [bytes(width * height)] * 20 + [bytes(lights)] * 2 + [bytes(bars)] * 10
    rate = F(2)
    raw = _encode_gray_video(tools, tmp_path / "night.mp4", frames, width, height, rate, crf=0, ts_offset=2.5)
    source = probe_source(raw, tools, declared_projection="equirect")
    cache = Cache(tmp_path / "features")
    plan = SamplingPlan((F(4), F(12)), default_view_set(), F(16))
    shot = replace(SHOT, source_id=source.source_id, view_id="eq-30")
    observed = replace(IMAGE, img_id="s01.eq-30", view_id=shot.view_id)
    assert source.first_video_frame_seconds == F(5, 2)

    def adjust(meter):
        pending = {}
        cancel = threading.Event()
        read = signal_reader(source, tools, cache, lambda: "build", meter, cancel,
                             time.monotonic() + 60, pending=pending, inputs=inputs)
        adjusted = refine_edges((shot,), [observed], plan, rate, F(1), read)
        publish_source_checks(pending, inputs, cache, cancel)
        return adjusted

    meter = MeteringReport()
    assert adjust(meter) == (shot,)
    assert meter.cache["edge_black_frames"] == 2
    assert meter.cache["edge_frames_decoded"] == 18
    hot = MeteringReport()
    assert adjust(hot) == (shot,)
    assert hot.cache["edge_black_hit"] == 1 and hot.cache["edge_frames_decoded"] == 0


def test_original_can_veto_either_edge_without_partially_moving_the_window():
    checks = []

    def read(view, first, stop, *, full=False):
        if not full:
            return "B" * 36 + "D" * 24 + "B" * 36
        checks.append((first, stop))
        return "B" * (stop - first) if first < 156 else "?" + "B" * (stop - first - 1)

    assert refine_edges((SHOT,), [IMAGE], PLAN, F(12), F(1), read) == (SHOT,)
    assert checks == [(120, 132), (156, 168)]


def test_original_checks_share_the_total_frame_budget():
    cost = []

    def read(view, first, stop, *, full=False):
        cost.append(stop - first)
        if full:
            return "B" * (stop - first)
        return "B" * 228 + "D" * 380

    shots = tuple(replace(SHOT, candidate_id=f"c{i}") for i in range(10))
    result = refine_edges(shots, [IMAGE], PLAN, F(76), F(1), read)
    # Each complete check costs 608 centre and 76 full-size frames.
    # Seven fit into the 4,800-frame budget, leaving twelve frames.
    assert [c.start_rel for c in result] == [11] * 7 + [10] * 3
    assert sum(cost) <= 4800


@pytest.mark.parametrize("failure", ["truncated", "wrong-time", "cancelled", "bad-stat", "undrained"])
def test_never_cache_unverified_original_black(inputs, tmp_path, monkeypatch, failure):
    from test_contracts import make_source
    from vibecut.core import proc

    raw = tmp_path / "mock.mp4"
    raw.write_bytes(b"test media")
    source = replace(make_source(fps=F(30)), path=str(raw))
    assert source.video.start_pts is not None
    cache = Cache(tmp_path / "features")
    stop = threading.Event()

    def run(argv, *, cancel_event, timeout_s, stdout_file, stdin_file):
        pts = source.video.start_pts + int(failure == "wrong-time")
        record = f"frame:0    pts:{pts}    pts_time:0\n".encode()
        for plane, value in [("Y", 16), ("U", 128), ("V", 128)]:
            for key in ("MIN", "MAX"):
                record += f"lavfi.signalstats.{plane}{key}={value}\n".encode()
        if failure == "bad-stat":
            record = record.replace(b"YMIN=16", b"YMIN=unknown")
        if failure != "truncated":
            stdout_file.write(record)
        if failure == "cancelled":
            stop.set()
        return SimpleNamespace(cancelled=False, timed_out=False, returncode=0, stderr_tail=b"",
                               pipes_drained=failure != "undrained")

    monkeypatch.setattr(proc, "run_bounded", run)
    tools = SimpleNamespace(ffmpeg_argv=lambda *args: args)
    read = signal_reader(source, tools, cache, lambda: "build",
                         MeteringReport(), stop, time.monotonic() + 30, pending={}, inputs=inputs)
    with pytest.raises(ModelCancelledError if failure == "cancelled" else ExtractionError):
        read(VIEW, 0, 1, full=True)
    assert not list(cache.root.glob("*.json"))


@requires_ffmpeg
def test_horizontal_motion_cannot_extend_a_black_portrait_tail(inputs, tools, tmp_path):
    from vibecut.media.probe import probe_source

    # The object moves just outside the portrait edge. Proxy resampling
    # and peak spreading can still bleed into the shared centre.
    w, h = 3840, 1920

    def marker(x):
        frame = bytearray(w * h)
        for row in range(896, 1024):
            frame[row * w + x:row * w + x + 120] = bytes([235]) * 120
        return bytes(frame)

    frames = [bytes(w * h)] * 22 + [marker(1540)] * 6 + [marker(1914)] * 4
    raw = _encode_gray_video(tools, tmp_path / "moving.mp4", frames, w, h, F(2), crf=0, ts_offset=2.5)
    source = probe_source(raw, tools, declared_projection="equirect")
    cache = Cache(tmp_path / "features")
    plan = SamplingPlan((F(4), F(12)), default_view_set(), F(16))
    shot = replace(SHOT, source_id=source.source_id, view_id="eq-30")
    observed = replace(IMAGE, img_id="s01.eq-30", view_id=shot.view_id)
    read = signal_reader(source, tools, cache, lambda: "build", MeteringReport(),
                         threading.Event(), time.monotonic() + 60, pending={}, inputs=inputs)
    result, = refine_edges((shot,), [observed], plan, F(2), F(1), read)
    assert (result.start_rel, result.end_rel) == (11, 14)


def test_extra_display_time_cannot_hide_a_picture_after_the_anchor():
    def read(view, first, stop, *, full=False):
        if full:
            # The first picture after t=12 has lights only in portrait.
            return "".join("?" if n == 361 else "B" for n in range(first, stop))
        return "D" * 121 + "B" * 119

    assert refine_edges((SHOT,), [IMAGE], PLAN, F(30), F(1), read) == (SHOT,)


@requires_ffmpeg
def test_original_proof_reads_the_open_picture_even_if_the_path_is_replaced(inputs, tools, tmp_path, monkeypatch):
    from vibecut.core import proc
    from vibecut.media.probe import probe_source

    rate = F(4)
    bars = (bytes(16) + bytes([235]) * 16) * 10 * 160
    raw = _encode_gray_video(tools, tmp_path / "a.mp4", [bars] * 8, 320, 160, rate)
    other = _encode_gray_video(tools, tmp_path / "b.mp4", [bytes(len(bars))] * 8, 320, 160, rate)
    saved = tmp_path / "parked.mp4"
    source = probe_source(raw, tools, declared_projection="equirect")
    real = proc.run_bounded
    calls = []

    def during_read(argv, **kwargs):
        # Swap the name only during FFmpeg. Afterwards, any check of A
        # by name sees the original file and its original contents again.
        calls.append(True)
        try:
            raw.rename(saved)
        except PermissionError:
            # On Windows an active reader can deny the rename altogether.
            return real(argv, **kwargs)
        try:
            other.rename(raw)
            try:
                return real(argv, **kwargs)
            finally:
                raw.rename(other)
        finally:
            saved.rename(raw)

    monkeypatch.setattr(proc, "run_bounded", during_read)
    read = signal_reader(source, tools, Cache(tmp_path / "features"),
                         lambda: "build", MeteringReport(), threading.Event(), time.monotonic() + 30, pending={}, inputs=inputs)
    assert read(VIEW, 2, 6, full=True) == "????"
    assert read(VIEW, 2, 6) == "DDDD"
    assert len(calls) == 2


@requires_ffmpeg
def test_a_moving_light_just_above_black_is_not_a_gap(inputs, tools, tmp_path):
    from vibecut.media.probe import probe_source

    w, h = 960, 480
    rate = F(12)
    black = bytes(w * h)
    bars = (bytes(16) + bytes([235]) * 16) * (w * h // 32)
    frames = [black] * 120
    for x in range(176, 272, 8):
        frame = bytearray(black)
        for row in range(80, 112):
            frame[row * w + x:row * w + x + 32] = bytes([3]) * 32
        frames.append(bytes(frame))
    raw = _encode_gray_video(tools, tmp_path / "moving-light.mp4", frames + [bars] * 60, w, h,
                             rate, crf=0, ts_offset=2.5)
    source = probe_source(raw, tools, declared_projection="equirect")
    cache = Cache(tmp_path / "features")
    read = signal_reader(source, tools, cache, lambda: "build", MeteringReport(),
                         threading.Event(), time.monotonic() + 60, pending={}, inputs=inputs)
    plan = SamplingPlan((F(4), F(12)), default_view_set(), F(16))
    shot = replace(SHOT, source_id=source.source_id, view_id="p+090L")
    observed = replace(IMAGE, img_id="s01.p+090L", view_id=shot.view_id)
    assert refine_edges((shot,), [observed], plan, rate, F(1), read) == (shot,)


@requires_ffmpeg
@pytest.mark.parametrize("full,lit", [(False, "DD"), (True, "??")])
def test_cache_record_from_another_source_cannot_erase_detail(inputs, tools, tmp_path, full, lit):
    from vibecut.media.probe import probe_source

    bars = (bytes(16) + bytes([235]) * 16) * 10 * 160
    event = threading.Event()

    def check(name, frame, expected):
        path = _encode_gray_video(tools, tmp_path / f"{name}.mp4", [frame] * 4, 320, 160, F(2))
        source = probe_source(path, tools, declared_projection="equirect")
        cache = Cache(tmp_path / name)
        meter = MeteringReport()

        def read():
            pending = {}
            extract = signal_reader(source, tools, cache, lambda: "build", meter, event,
                                    time.monotonic() + 30, pending=pending, inputs=inputs)
            result = extract(VIEW, 1, 3, full=full)
            publish_source_checks(pending, inputs, cache, event)
            assert result == expected
            return meter.cache["edge_frames_decoded"]

        assert read() == 2
        record, = cache.root.glob("*.json")
        return record, read

    dark, _ = check("empty", bytes(len(bars)), "BB")
    detail, retry = check("striped", bars, lit)
    # Both records are complete, for the same clock, camera and tool.
    detail.write_bytes(dark.read_bytes())
    assert retry() == 2
    assert retry() == 0


@requires_ffmpeg
def test_source_views_match_the_display_rotation_used_for_observations(inputs, tools, tmp_path):
    from conftest import run_ffmpeg
    from vibecut.media.probe import probe_source

    width, height = 320, 160
    frame = bytearray(width * height)
    for y in range(116, 140):
        frame[y * width + 228:y * width + 252] = (bytes(3) + bytes([235]) * 3) * 4
    # The patch is at the antipodal side of the stored raster. A display
    # half-turn puts it into the observed high-latitude field of view.
    raw = _encode_gray_video(tools, tmp_path / "stored.mp4", [bytes(frame)] * 4, width, height, F(2), crf=0)
    turned = tmp_path / "display.mp4"
    result = run_ffmpeg(tools, ["-display_rotation:v:0", "180", "-i", str(raw), "-c", "copy", str(turned)])
    assert result.returncode == 0, result.stderr
    view = next(v for v in default_view_set() if v.view_id == "p+090L")
    cache = Cache(tmp_path / "features")
    for path, center, full in [(raw, "BB", "BB"), (turned, "DD", "??")]:
        source = probe_source(path, tools, declared_projection="equirect")
        read = signal_reader(source, tools, cache, lambda: "build", MeteringReport(),
                             threading.Event(), time.monotonic() + 30, pending={}, inputs=inputs)
        assert read(view, 1, 3) == center
        assert read(view, 1, 3, full=True) == full


@requires_ffmpeg
def test_mirrored_selection_keeps_its_last_visible_frames(inputs, tools, tmp_path):
    from conftest import decode_gray_frames, run_ffmpeg
    from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView
    from vibecut.core.sequence import BoundCameraPath, SequenceClip, SequencePlan
    from vibecut.media.probe import probe_source
    from vibecut.render.dynamic import render_sequence
    from vibecut.render.static import StaticRenderConfig

    # Different activity at opposite latitudes. The displayed northern
    # view is the stored southern one. The final two frames expose a
    # renderer that samples the right seconds but the wrong latitude.
    w, h = 960, 480
    frames = []
    for index in range(32):
        frame = bytearray(w * h)
        for start, y in [(20, 93), (22, 387)]:
            if start <= index < start + 8:
                for row in range(y - 36, y + 36):
                    frame[row * w + 192:row * w + 288] = (bytes(8) + bytes([235]) * 8) * 6
        frames.append(bytes(frame))
    raw = _encode_gray_video(tools, tmp_path / "raw.mp4", frames, w, h, F(2), crf=0, ts_offset=2.5)
    path = tmp_path / "mirror.mp4"
    mux = run_ffmpeg(tools, ["-copyts", "-display_vflip:v:0", "-i", str(raw), "-c", "copy", str(path)])
    assert mux.returncode == 0, mux.stderr
    source = probe_source(path, tools, declared_projection="equirect")
    view = next(v for v in default_view_set() if v.view_id == "p+090L")
    sample = SamplingPlan((F(4), F(12)), default_view_set(), F(16))
    shot = replace(SHOT, source_id=source.source_id, view_id=view.view_id)
    observation = replace(IMAGE, img_id="s01.p+090L", view_id=view.view_id)
    read = signal_reader(source, tools, Cache(tmp_path / "features"), lambda: "build", MeteringReport(),
                         threading.Event(), time.monotonic() + 30, pending={}, inputs=inputs)
    moved, = refine_edges((shot,), [observation], sample, F(2), F(1), read, project_fps=F(2))
    assert (moved.start_rel, moved.end_rel) == (11, 15)

    camera = CameraView(view.yaw_deg, view.pitch_deg, 0, view.vfov_deg())
    keys = ((moved.start_rel, camera), (moved.end_rel, camera))
    curve = CameraPath(CONTRACT_VERSION, keys, provenance="derived")
    bound = BoundCameraPath(source.source_id, "9:16", curve, schema_version=2)
    clip = SequenceClip(source.source_id, moved.start_rel, moved.end_rel, bound)
    plan = SequencePlan((clip,), F(2), "9:16", audio=False)
    output = tmp_path / "portrait.mp4"
    cfg = StaticRenderConfig(out_width=180, out_height=320, preview=True, backend="cpu")
    result = render_sequence(plan, {source.source_id: source}, tools, output, cfg)
    assert result.status == "succeeded", result.error
    pictures = decode_gray_frames(tools, output, 180, 320)
    assert len(pictures) == 8
    assert all(max(p) - min(p) > 150 for p in pictures)
