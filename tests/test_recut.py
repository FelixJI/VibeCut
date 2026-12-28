"""Edit and reopen shot lists, including frame-accurate changes to cached previews."""

from fractions import Fraction as F

import pytest
from conftest import (_encode_gray_video, audio_onset_seconds, make_marker_equirect, make_tone_audio, mux_av,
                      requires_ffmpeg, run_ffmpeg, run_ffprobe_json)
from test_analysis_sequence import analyze_two_views, check_two_views, cli

from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView
from vibecut.core.project import Project
from vibecut.core.sequence import BoundCameraPath, SequenceClip, SequencePlan
from vibecut.editing import recut_sequence
from vibecut.media.probe import probe_source
from vibecut.render.dynamic import render_sequence
from vibecut.render.static import StaticRenderConfig


def center_pixels(tools, path):
    result = run_ffmpeg(tools, ["-i", str(path), "-vf", "crop=8:8,format=gray",
                                "-pix_fmt", "gray", "-f", "rawvideo", "-"])
    assert result.returncode == 0, result.stderr
    return result.stdout[::64]


def check_recut(tools, path, size):
    video, audio = run_ffprobe_json(tools, path)["streams"]
    assert (video["width"], video["height"]) == size
    assert F(video["avg_frame_rate"]) == F(30000, 1001) and audio["codec_name"] == "aac"
    pixels = center_pixels(tools, path)
    assert len(pixels) == 109
    assert max(pixels[:55]) < 40 and min(pixels[55:]) > 200
    assert audio_onset_seconds(tools, path) == pytest.approx(0.5 - 3 * 1001 / 30000, abs=0.025)


@requires_ffmpeg
def test_recut_saved_analysis_reopen_confirm_and_restore_original(tools, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    marker = make_marker_equirect(tools, tmp_path / "marker.mp4", yaw_deg=-90, pitch_deg=0, span_deg=9, frames=120)
    tone = make_tone_audio(tools, tmp_path / "tone.m4a", seconds=4, onset_s=2.5)
    src = mux_av(tools, marker, tone, tmp_path / "pano.mp4", audio_offset_s=0)
    root = tmp_path / "project"
    project = root / "vibecut.project.json"
    analysis = tmp_path / "analysis.json"
    assert cli("init", root) == 0
    assert cli("add-source", root, src, "--projection", "equirect") == 0
    analyze_two_views(root, src, analysis)
    first = tmp_path / "first.mp4"
    assert cli("render-sequence", root, analysis, first, "--from-analysis", "--preview", "--cpu") == 0
    original = Project.load(project)
    job, = original.sequences
    analysis.unlink()  # Neither the analysis file nor its model is needed again.
    assert cli("shots", project, job[:8]) == 0
    details = capsys.readouterr().out
    assert "2  输出帧 [59, 118)" in details and src.name in details

    def recut(key, name, *options):
        return cli("recut", root, key, name, "--cpu", *options)

    saved = project.read_bytes()
    preview = tmp_path / "reordered.mp4"
    edits = ["--keep", "2", "1", "--trim", "1", "5", "0", "--trim", "2", "3", "1"]
    assert recut(job, preview, *edits) == 2 and "--accept-derived" in capsys.readouterr().err
    assert recut(job, preview, "--preview", "--keep", 1, "--trim", 2, 1, 1) == 2
    assert recut(job, first, *edits, "--preview") == 5
    assert project.read_bytes() == saved and not preview.exists()
    assert recut(job[:8], preview, *edits, "--preview") == 0
    assert "109 帧" in capsys.readouterr().out
    check_recut(tools, preview, (640, 360))
    edited = Project.load(project)
    edited_id, = edited.sequences.keys() - {job}
    assert edited.sequences[job] == original.sequences[job]
    assert edited.sequences[edited_id].schema_version == 2
    final = tmp_path / "final.mp4"
    assert recut(edited_id, final) == 2 and not final.exists()
    assert recut(edited_id, final, "--accept-derived") == 0
    check_recut(tools, final, (1920, 1080))
    capsys.readouterr()
    restored = tmp_path / "original.mp4"
    assert recut(job, restored, "--preview") == 0
    assert "cache-hit" in capsys.readouterr().out
    check_two_views(tools, restored, (640, 360))
    reopened = Project.load(project)
    assert len(reopened.sequences) == 4
    assert reopened.sequences.items() >= edited.sequences.items()
    assert [e.status for e in reopened.jobs] == ["queued", "running", "succeeded"] * 4

    before = project.read_bytes()
    src.write_bytes(b"replaced after edit")
    missing = tmp_path / "changed.mp4"
    assert recut(edited_id, missing, "--preview") == 5
    assert not missing.exists() and project.read_bytes() == before


@requires_ffmpeg
@pytest.mark.parametrize("rate,fps,origin", [
    (24, F(60), "derived"),
    (30, F(30000, 1001), "derived"),
    (60, F(30000, 1001), "user"),
])
def test_trim_keeps_displayed_frames_across_rate_changes(tools, tmp_path, rate, fps, origin):
    # Each adjacent pair has distinct luma. Resetting the video clock at
    # a trimmed cut-in would select a different picture or lose a frame.
    frames = [bytes([28 + 64 * (i % 4)]) * (160 * 80) for i in range(rate * 6)]
    src = _encode_gray_video(tools, tmp_path / "ticks.mp4", frames, 160, 80, F(rate), ts_offset=1.5)
    source = probe_source(src, tools, declared_projection="equirect")
    sid = source.source_id
    assert source.first_video_frame_seconds > 1
    count = int(fps * 5)
    start = F(1, rate)
    end = start + count / fps
    keys = ((start, CameraView()), (end, CameraView()))
    path = BoundCameraPath(sid, "16:9", CameraPath(CONTRACT_VERSION, keys, origin),
                           schema_version=2 if origin == "derived" else 1)
    plan = SequencePlan((SequenceClip(sid, start, end, path),), fps, audio=False)
    config = StaticRenderConfig(out_width=160, out_height=90, backend="cpu", preview=True)

    def pixels(version, name):
        out = tmp_path / f"{name}.mp4"
        reopened = SequencePlan.from_json(version.to_json())
        result = render_sequence(reopened, {sid: source}, tools, out, config)
        assert result.status == "succeeded", result.error
        return list(center_pixels(tools, out))

    before = pixels(plan, "full")
    assert len(before) == count
    once = recut_sequence(plan, trims=[(1, 1, 1)])
    twice = recut_sequence(once, trims=[(1, 1, 2)])
    assert pixels(once, "once") == pytest.approx(before[1:-1], abs=12)
    assert pixels(twice, "twice") == pytest.approx(before[2:-3], abs=12)
    for number in (0, 1, count - 1):
        edited = recut_sequence(plan, trims=[(1, number, count - number - 1)])
        assert pixels(edited, f"one-{number}") == pytest.approx([before[number]], abs=12)


@requires_ffmpeg
def test_recut_keeps_a_time_lapse_picture_already_on_screen(tools, tmp_path):
    # With three seconds per source picture a one-second seek margin
    # drops the first picture we need, or even lands after the last one.
    frames = [bytes([35 + 60 * (i % 4)]) * (160 * 80) for i in range(10)]
    src = _encode_gray_video(tools, tmp_path / "slow.mp4", frames, 160, 80, F(1, 3))
    source = probe_source(src, tools, declared_projection="equirect")
    sid = source.source_id
    camera = CameraPath(CONTRACT_VERSION, ((F(0), CameraView()), (F(30), CameraView())))
    clip = SequenceClip(sid, F(0), F(30), BoundCameraPath(sid, "16:9", camera))
    plan = SequencePlan((clip, clip), F(6), audio=False)
    edited = recut_sequence(plan, trims=[(1, 71, 107), (2, 176, 2)])
    out = tmp_path / "sparse.mp4"
    cfg = StaticRenderConfig(out_width=160, out_height=90, backend="cpu", preview=True)
    result = render_sequence(edited, {sid: source}, tools, out, cfg)
    assert result.status == "succeeded", result.error
    assert list(center_pixels(tools, out)) == pytest.approx([215, 35, 95, 95], abs=12)
