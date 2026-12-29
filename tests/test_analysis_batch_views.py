"""An observation batch reuses one displayed frame without sharing output files."""

from fractions import Fraction as F
from pathlib import Path
from subprocess import TimeoutExpired
from types import SimpleNamespace
import threading

import pytest
from conftest import requires_ffmpeg, run_ffmpeg

from vibecut.analysis import extract
from vibecut.analysis.errors import BudgetExhaustedError, ExtractionError, ModelCancelledError
from vibecut.analysis.views import ViewSpec
from vibecut.core.proc import ProcessError


@requires_ffmpeg
def test_batch_matches_individual_views_at_fractional_pts(tools, tmp_path):
    rate = F(30000, 1001)
    path = tmp_path / "colours.mp4"
    res = run_ffmpeg(tools, [
        "-f", "lavfi", "-i", f"testsrc2=size=640x320:rate={rate}", "-frames:v", "96",
        "-output_ts_offset", "1.5", "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        str(path),
    ])
    assert res.returncode == 0, res.stderr
    timing = extract.probe_asset_timing(tools, path, expected_frames=96, expected_fps=rate)
    assert timing.first_pts * timing.time_base > 1
    when = F(95) / rate
    # Case-insensitive file systems must not conflate identifiers. Verify
    # different sizes, a seam, both poles, and the last displayed PTS.
    views = (ViewSpec("a", 179, 0), ViewSpec("A", -170, 68, width=162, height=92),
             ViewSpec("北", 70, -75, width=160, height=240), ViewSpec("roll", 0, 0, roll_deg=16))
    expected = []
    for i, view in enumerate(views):
        folder = tmp_path / str(i)
        folder.mkdir()
        expected.append(extract.extract_perspective_jpeg(
            tools, path, when, view, folder, cancel_event=None, timing=timing,
        ).read_bytes())
    assert len(set(expected)) == len(views)

    calls = []

    class Recording:
        ffmpeg_argv = tools.ffmpeg_argv

        def run(self, argv, **options):
            calls.append(argv)
            return tools.run(argv, **options)

    actual = extract.extract_perspective_batch(Recording(), path, when, views, timing=timing, cancel_event=None)
    assert tuple(expected) == actual
    assert len(calls) == 1 and calls[0].count("-i") == 1
    assert all(not Path(name).exists() for name in calls[0] if name.endswith(".jpg"))
    assert extract.extract_perspective_batch(
        Recording(), path, when, views[1:2], timing=timing, cancel_event=None,
    ) == (expected[1],)
    with pytest.raises(ExtractionError, match="verified displayed frame"):
        extract.extract_perspective_batch(Recording(), path, when + F(1, 2) / rate, views,
                                          timing=timing, cancel_event=None)
    assert len(calls) == 2


TIMING = extract.AssetTiming(0, F(1, 30), F(0), F(30))
VIEWS = (ViewSpec("east", 90, 0), ViewSpec("west", -90, 0))


@pytest.mark.parametrize("failure", [
    "missing", "empty", "truncated", "exit", "stderr", "undrained", "timeout", "cancel",
    "late", "late-failure", "process", "io", "expired",
])
def test_incomplete_batch_never_returns_files(failure):
    event = threading.Event()
    paths = []

    class Tools:
        def ffmpeg_argv(self, *args):
            return args

        def run(self, argv, *, timeout_s, cancel_event):
            assert 0 < timeout_s <= 12 and cancel_event is event
            paths.extend(Path(a) for a in argv if a.endswith(".jpg"))
            assert len(paths) == 2 and not any(p.exists() for p in paths)
            paths[0].write_bytes(b"\xff\xd8\xfffirst\xff\xd9")
            if failure != "missing":
                paths[1].write_bytes({"empty": b"", "truncated": b"\xff\xd8\xffcut"}.get(failure, paths[0].read_bytes()))
            if failure in ("late", "late-failure"):
                event.set()
            if failure == "process":
                raise ProcessError("process stopped")
            if failure == "io":
                raise FileNotFoundError("tool disappeared")
            if failure == "expired":
                raise TimeoutExpired("ffmpeg", timeout_s)
            return SimpleNamespace(cancelled=failure == "cancel", timed_out=failure == "timeout",
                                   returncode=1 if failure in ("exit", "late-failure") else 0,
                                   pipes_drained=failure != "undrained",
                                   stderr_tail=b"error" if failure == "stderr" else b"")

    with pytest.raises(ModelCancelledError if failure in ("cancel", "late", "late-failure") else ExtractionError):
        extract.extract_perspective_batch(Tools(), "input", F(0), VIEWS, timing=TIMING,
                                          cancel_event=event, timeout_s=12)
    assert paths and all(not p.parent.exists() for p in paths)


def test_large_views_never_start_the_next_process_after_exhaustion():
    calls = []

    class Tools:
        def ffmpeg_argv(self, *args):
            return args

        def run(self, argv, **options):
            paths = [Path(a) for a in argv if a.endswith(".jpg")]
            calls.append(paths)
            for p in paths:
                p.write_bytes(b"\xff\xd8\xff" + bytes(60) + b"\xff\xd9")
            return SimpleNamespace(cancelled=False, timed_out=False, returncode=0,
                                   stderr_tail=b"", pipes_drained=True)

    views = tuple(ViewSpec(str(i), 0, 0, width=4096, height=4096) for i in range(8))
    event = threading.Event()
    event.set()
    with pytest.raises(ModelCancelledError):
        extract.extract_perspective_batch(Tools(), "input", F(0), views, timing=TIMING, cancel_event=event)
    assert not calls
    with pytest.raises(BudgetExhaustedError):
        extract.extract_perspective_batch(Tools(), "input", F(0), views, timing=TIMING,
                                          cancel_event=None, max_input_bytes=32)
    assert len(calls) == len(calls[0]) == 1 and not calls[0][0].exists()
