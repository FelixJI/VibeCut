"""Late camera shots seek in media time but cut audio and video at their original PTS."""

from fractions import Fraction as F

import pytest

from conftest import (_encode_gray_video, audio_onset_seconds, decode_gray_frames, make_tone_audio,
                      requires_ffmpeg, run_ffmpeg)
from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView
from vibecut.core.sequence import BoundCameraPath, SequenceClip, SequencePlan
from vibecut.media.probe import probe_source
from vibecut.render.dynamic import build_sequence_argv, render_sequence
from vibecut.render.static import StaticRenderConfig


@requires_ffmpeg
def test_independent_seeks_preserve_exact_frames_and_offset_audio(tools, tmp_path):
    fps = F(30000, 1001)
    # GOPs of 45 frames. None of the late cut-ins are keyframes. Bright frames
    # on both sides of boundaries expose early, late, and inclusive-end cuts.
    bright = {0, 6, 11, 13, 136, 137, 144, 155, 157, 189, 199, 206}
    frames = [bytes([220 if i in bright else 16]) * (160 * 80) for i in range(207)]
    video = _encode_gray_video(tools, tmp_path / "v.mp4", frames, 160, 80, fps,
                               ts_offset=3.25, extra_out=["-g", "45", "-sc_threshold", "0"])
    audio = make_tone_audio(tools, tmp_path / "a.m4a", seconds=10, onset_s=2 + float(144 / fps))
    av = tmp_path / "offset.mp4"
    mux = run_ffmpeg(tools, ["-copyts", "-i", str(video), "-itsoffset", "1.25", "-i", str(audio),
                             "-map", "0:v", "-map", "1:a", "-c", "copy", str(av)])
    assert mux.returncode == 0, mux.stderr
    source = probe_source(av, tools, declared_projection="equirect")
    assert source.timeline_origin > 1 and source.first_video_frame_seconds - source.timeline_origin > 1
    sid = source.source_id
    windows = [(137, 156), (0, 12), (189, 207)]
    clips = []
    for lo, hi in windows:
        left, right = lo / fps, hi / fps
        camera = CameraPath(CONTRACT_VERSION, ((left, CameraView()), (right, CameraView())))
        clips.append(SequenceClip(sid, left, right, BoundCameraPath(sid, "16:9", camera)))
    plan = SequencePlan(tuple(clips), fps)
    config = StaticRenderConfig(out_width=160, out_height=90, backend="cpu")
    out = tmp_path / "cuts.mp4"

    # A complete decode could produce the same pictures. Check the input seek
    # budget on both graph variants without demanding a GPU on CI.
    for hardware in (False, True):
        argv = build_sequence_argv({sid: source}, plan, config, out, tmp_path, nvdec=hardware, nvenc=hardware)
        offset = 0
        for clip in plan.clips:
            end = argv.index("-i", offset)
            options = argv[offset:end]
            seek = F(options[options.index("-ss") + 1]) if "-ss" in options else F(0)
            position = source.first_video_frame_seconds + clip.cut_in_rel - source.timeline_origin
            assert max(0, position - 2) <= seek <= position
            offset = end + 2

    result = render_sequence(plan, {sid: source}, tools, out, config)
    assert result.status == "succeeded", result.error
    decoded = decode_gray_frames(tools, out, 160, 90)
    assert [frame[45 * 160 + 80] > 100 for frame in decoded] == [
        i in bright for lo, hi in windows for i in range(lo, hi)
    ]
    assert audio_onset_seconds(tools, out) == pytest.approx(float(7 / fps), abs=0.080)
