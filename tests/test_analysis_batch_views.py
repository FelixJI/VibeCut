"""An observation batch reuses one displayed frame without sharing output files."""

from fractions import Fraction as F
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
    assert not any(name.endswith(".jpg") for name in calls[0])
    with pytest.raises(BudgetExhaustedError):
        extract.extract_perspective_batch(tools, path, when, views, timing=timing, cancel_event=None,
                                          max_input_bytes=sum(4 * ((len(img) + 2) // 3) for img in actual) - 1)
    assert extract.extract_perspective_batch(
        Recording(), path, when, views[1:2], timing=timing, cancel_event=None,
    ) == (expected[1],)
    with pytest.raises(ExtractionError, match="verified displayed frame"):
        extract.extract_perspective_batch(Recording(), path, when + F(1, 2) / rate, views,
                                          timing=timing, cancel_event=None)
    assert len(calls) == 2


TIMING = extract.AssetTiming(0, F(1, 30), F(0), F(30))
VIEWS = (ViewSpec("east", 90, 0), ViewSpec("west", -90, 0))


def _packet(index, image):
    return f"{index:02d}dc".encode() + len(image).to_bytes(4, "little") + image + bytes(len(image) % 2)


@requires_ffmpeg
def test_packet_identity_and_integrity(tools, tmp_path):
    from vibecut.analysis.view_packets import read_views

    # Two valid but non-interchangeable JPEGs. Reorder the streams and
    # inject transport failures without relying on a particular encoder build.
    views = (ViewSpec("landscape", 90, 0, width=104, height=62),
             ViewSpec("portrait", -90, 0, width=66, height=94))
    images = []
    for view in views:
        path = tmp_path / f"{view.view_id}.jpg"
        result = run_ffmpeg(tools, [
            "-f", "lavfi", "-i", f"testsrc2=size={view.width}x{view.height}",
            "-frames:v", "1", "-q:v", "4", str(path),
        ])
        assert result.returncode == 0, result.stderr
        images.append(path.read_bytes())
    sentinel = b"\xff" * 4
    header = (b"RIFF" + sentinel + b"AVI LIST\x04\0\0\0hdrl"
              b"JUNK\x05\0\0\0movi!\0LIST" + sentinel + b"movi")
    first, second = (_packet(i, image) for i, image in enumerate(images))
    assert read_views(header + second + first, views) == tuple(images)

    def cancel():
        raise ModelCancelledError("stop while reading")

    with pytest.raises(ModelCancelledError):
        read_views(header + second + first, views, check=cancel)

    scan = images[1].index(b"\xff\xda") + 2
    end = scan + int.from_bytes(images[1][scan:scan + 2], "big")
    mid = (end + len(images[1]) - 2) // 2

    def without_table(marker):
        pos = images[1].index(marker) + 2
        size = int.from_bytes(images[1][pos:pos + 2], "big")
        return images[1][:pos] + b"\0\2" + images[1][pos + size:]

    for broken in (
        b"", header + first, header + first + first,
        header + first + _packet(2, images[1]), header + first + _packet(1, images[0]),
        header + first + _packet(1, b""), header + first + second[:-1],
        header + first + second + b"extra", header + first + _packet(1, images[1][:-2]),
        header + first + _packet(1, without_table(b"\xff\xdb")),
        header + first + _packet(1, without_table(b"\xff\xc4")),
        header + first + _packet(1, images[1][:end] + b"\xff\xd9"),
        header + first + _packet(1, images[1][:end + 1] + b"\xff\xd9"),
        header + first + _packet(1, images[1][:scan - 2] + b"\xff\xd9"),
        header + first + _packet(1, images[1][:-3] + b"\xff\xd9"),
        header + first + _packet(1, images[1][:mid] + bytes(len(images[1]) - mid - 2) + b"\xff\xd9"),
        header + first + _packet(1, images[1][:-2] + b"\0\xff\xd9"),
        header + first + _packet(1, images[1] + images[1]),
    ):
        with pytest.raises(ExtractionError):
            read_views(broken, views)


@pytest.mark.parametrize("failure", [
    "exit", "stderr", "saturated", "undrained", "timeout", "cancel",
    "late", "late-failure", "process", "io", "expired",
])
def test_incomplete_batch_never_returns_images(failure):
    event = threading.Event()

    class Tools:
        def ffmpeg_argv(self, *args):
            return args

        def run(self, argv, *, timeout_s, cancel_event, tail_limit):
            assert 0 < timeout_s <= 12 and cancel_event is event
            assert 0 < tail_limit <= 64_000_000
            if failure in ("late", "late-failure"):
                event.set()
            if failure == "process":
                raise ProcessError("process stopped")
            if failure == "io":
                raise FileNotFoundError("tool disappeared")
            if failure == "expired":
                raise TimeoutExpired("ffmpeg", timeout_s)
            if failure == "saturated":
                return SimpleNamespace(cancelled=False, timed_out=False, returncode=0, pipes_drained=True,
                                       stderr_tail=b" " * tail_limit, stdout_tail=b"")
            return SimpleNamespace(cancelled=failure == "cancel", timed_out=failure == "timeout",
                                   returncode=1 if failure in ("exit", "late-failure") else 0,
                                   pipes_drained=failure != "undrained",
                                   stderr_tail=b"error" if failure == "stderr" else b"")

    error = ModelCancelledError if failure in ("cancel", "late", "late-failure") else ExtractionError
    with pytest.raises(error, match="incomplete FFmpeg" if failure == "saturated" else None):
        extract.extract_perspective_batch(Tools(), "input", F(0), VIEWS, timing=TIMING,
                                          cancel_event=event, timeout_s=12, max_input_bytes=100_000)


def test_large_views_never_start_the_next_process_after_exhaustion():
    calls = []

    class Tools:
        def ffmpeg_argv(self, *args):
            return args

        def run(self, argv, **options):
            calls.append(argv.count("-map"))
            limit = options["tail_limit"]
            assert limit < 128 * 1024
            return SimpleNamespace(cancelled=False, timed_out=False, returncode=0,
                                   stdout_tail=bytes(limit), stderr_tail=b"", pipes_drained=True)

    views = tuple(ViewSpec(str(i), 0, 0, width=4096, height=4096) for i in range(8))
    event = threading.Event()
    event.set()
    with pytest.raises(ModelCancelledError):
        extract.extract_perspective_batch(Tools(), "input", F(0), views, timing=TIMING, cancel_event=event)
    assert not calls
    with pytest.raises(BudgetExhaustedError):
        extract.extract_perspective_batch(Tools(), "input", F(0), views, timing=TIMING,
                                          cancel_event=None, max_input_bytes=32)
    assert calls == [1]
