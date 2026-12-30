"""Projection checks use the selected source and the renderer's displayed ticks."""

import threading
import time
from dataclasses import replace
from fractions import Fraction as F

import pytest
from conftest import make_marker_equirect, requires_ffmpeg
from test_contracts import make_source

from vibecut.analysis.edge_inputs import EdgeInputs
from vibecut.analysis.errors import ExtractionError, ModelCancelledError
from vibecut.analysis.views import default_view_set
from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView
from vibecut.core.sequence import BoundCameraPath, SequenceClip
from vibecut.media.probe import probe_source


def shot(source, *, manual=False):
    view = next(v for v in default_view_set() if v.view_id == "eq-90")
    centre = CameraView(-90, 0, 0, view.vfov_deg())
    keys = ((F(0), centre), (F(2), centre))
    camera = CameraPath(CONTRACT_VERSION, keys, provenance="user" if manual else "derived")
    path = BoundCameraPath(source.source_id, "9:16", camera, schema_version=1 if manual else 2)
    return SequenceClip(source.source_id, F(0), F(2), path)


def choose(source, clip, tools, mode="auto", fps=F(30), event=None, limit=90):
    from vibecut.analysis.portrait_checks import portrait_camera

    inputs = EdgeInputs()
    try:
        result = portrait_camera(source, clip, fps, tools, inputs, mode=mode,
                                 deadline=time.monotonic() + limit, cancel_event=event)
        inputs.verify()
        return result
    finally:
        inputs.close()


def test_preserve_manual_and_unmeasured_views_without_opening_media():
    source = make_source()
    clip, lock = shot(source), shot(source, manual=True)
    centre = clip.path.camera.keys[0][1]
    for mode in ("center", "wide", "auto", "motion"):
        assert choose(source, lock, None, mode) == (centre, "locked")
    assert choose(source, clip, None, "center") == (centre, "center")
    assert choose(source, clip, None, "wide") == (replace(centre, h_fov_deg=90), "wide")
    assert choose(source, clip, None, fps=F(480)) == (centre, "limit")
    event = threading.Event()
    event.set()
    with pytest.raises(ModelCancelledError):
        choose(source, clip, None, event=event)
    with pytest.raises(ExtractionError, match="timed out"):
        choose(source, clip, None, limit=-1)


@requires_ffmpeg
def test_side_area_replaces_an_empty_vertical_view_at_fractional_rate(tools, tmp_path):
    rate = F(30000, 1001)
    path = make_marker_equirect(tools, tmp_path / "亮点.mp4", yaw_deg=-54, pitch_deg=0,
                                fps=rate, frames=60, span_deg=5)
    source = probe_source(path, tools, declared_projection="equirect")
    clip = shot(source)
    # The output clock has 48 ticks. Use the real source's fractional PTS.
    camera, reason = choose(source, clip, tools, fps=F(24))
    assert reason == "side" and camera.yaw_deg == pytest.approx(-54, abs=1)
    assert camera.pitch_deg == pytest.approx(0, abs=1)
    assert camera.h_fov_deg == clip.path.camera.keys[0][1].h_fov_deg
    assert clip.path.camera.keys[0][1].yaw_deg == -90


@requires_ffmpeg
def test_do_not_move_for_detail_in_the_original_vertical_view(tools, tmp_path):
    path = make_marker_equirect(tools, tmp_path / "middle.mp4", yaw_deg=-90, pitch_deg=0,
                                frames=60, span_deg=5)
    source = probe_source(path, tools, declared_projection="equirect")
    clip = shot(source)
    assert choose(source, clip, tools, "motion") == (clip.path.camera.keys[0][1], "unchanged")


@pytest.mark.parametrize("failure", ["short-read", "undrained", "late-cancel"])
def test_failed_measurement_never_becomes_a_framing_choice(tmp_path, monkeypatch, failure):
    from types import SimpleNamespace

    from vibecut.analysis import portrait_checks
    from vibecut.media.ffmpeg import FFmpegTools

    tools = FFmpegTools(tmp_path / "ffmpeg", tmp_path / "ffprobe")
    media = tmp_path / "panorama.mp4"
    media.write_bytes(b"synthetic input")
    source = replace(make_source(), path=str(media))
    clip = shot(source)
    event = threading.Event()

    def incomplete(argv, *, stdin_file, stdout_file, **kwargs):
        assert stdin_file.read() == media.read_bytes()
        if failure == "late-cancel":
            event.set()
            raise OSError("read interrupted")
        count = 60 * portrait_checks.SIDE**2 * 3
        stdout_file.write(bytes(count - (failure == "short-read")))
        return SimpleNamespace(returncode=0, timed_out=False, cancelled=False,
                               pipes_drained=failure != "undrained", stderr_tail=b"")

    monkeypatch.setattr(portrait_checks, "run_bounded", incomplete)
    with pytest.raises(ModelCancelledError if failure == "late-cancel" else ExtractionError):
        choose(source, clip, tools, event=event)
    assert media.read_bytes() == b"synthetic input"


@requires_ffmpeg
@pytest.mark.parametrize("offset,detail", [(0, False), (3, False), (3, True)])
def test_10bit_uniform_crop_is_not_confused_with_dither_or_a_real_one_code_change(
        tools, tmp_path, offset, detail):
    from conftest import run_ffmpeg

    # Constant 10-bit levels can dither when converting a square proposal
    # to 8-bit, even for neutral chroma. Only one source tick has detail.
    def level(value):
        return value.to_bytes(2, "little")

    width, height = 640, 320
    plain = level(64 + offset)
    luma = bytearray(plain * (width * height))
    for row in range(155, 165):
        start = (row * width + 219) * 2
        luma[start:start + 20] = level(940) * 10  # side patch around yaw -54°
    chroma = level(512 + offset) * (width * height // 2)
    frame = luma + chroma
    if detail:
        for row in range(159, 162):
            start = (row * width + 159) * 2
            luma[start:start + 6] = level(63 + offset) * 3
    raw = frame * 17 + luma + chroma + frame * 42
    path = tmp_path / "side.mp4"
    result = run_ffmpeg(tools, [
        "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", "640x320", "-r", "30",
        "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709", "-color_range", "tv", "-i", "-",
        "-c:v", "libx264", "-threads", "2", "-qp", "0", "-preset", "ultrafast", "-pix_fmt", "yuv420p10le",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709", "-colorspace", "bt709",
        "-color_range", "tv", str(path),
    ], stdin_data=raw)
    assert result.returncode == 0, result.stderr
    if detail:
        # Prove the single-code difference survived encoding and colour negotiation.
        check = run_ffmpeg(tools, [
            "-i", str(path), "-vf", r"select=eq(n\,17)", "-frames:v", "1",
            "-pix_fmt", "yuv420p10le", "-f", "rawvideo", "-",
        ])
        assert check.returncode == 0, check.stderr
        assert check.stdout == luma + chroma
    source = probe_source(path, tools, declared_projection="equirect")
    assert source.color.bit_depth == 10
    camera, reason = choose(source, shot(source), tools)
    assert reason == ("unchanged" if detail else "side")
    assert camera.yaw_deg == pytest.approx(-90 if detail else -54, abs=1)
