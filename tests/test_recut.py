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
def test_assemble_offline_from_trimmed_versions_and_mute(tools, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    fps = F(5)
    levels = [20 + 15 * i for i in range(14)]
    frames = [bytes([v]) * (160 * 80) for v in levels]
    video = _encode_gray_video(tools, tmp_path / "gray.mp4", frames, 160, 80, fps)
    tone = make_tone_audio(tools, tmp_path / "signal.m4a", seconds=3, onset_s=0.1)
    src = mux_av(tools, video, tone, tmp_path / "旅行.mp4", audio_offset_s=0)
    source = probe_source(src, tools, declared_projection="equirect")
    project = Project.create(tmp_path / "剪辑")
    project.add_source(source)
    keys = ((F(0), CameraView()), (14 / fps, CameraView(90)))
    sid = source.source_id

    def version(start, kind, audio):
        path = BoundCameraPath(sid, "16:9", CameraPath(CONTRACT_VERSION, keys, kind),
                               schema_version=2 if kind == "derived" else 1)
        clip = SequenceClip(sid, start / fps, (start + 7) / fps, path)
        return recut_sequence(SequencePlan((clip,), fps, audio=audio), trims=[(1, 1, 1)])

    first, second = "0000aaaa00", "0000bbbb00"
    project.sequences[first] = version(0, "derived", False)
    project.sequences[second] = version(7, "user", True)
    project.save()
    before = project.path.read_bytes()
    output = tmp_path / "混剪.mp4"
    args = ["assemble", project.path, output, "--take", second[:8], 1, "--take", first, 1, "--cpu"]
    assert cli(*args, "--preview") == 2 and "--mute" in capsys.readouterr().err
    assert cli(*args, "--mute") == 2 and "--accept-derived" in capsys.readouterr().err
    assert not output.exists() and project.path.read_bytes() == before
    output.write_bytes(b"taken")
    assert cli(*args, "--mute", "--preview") == 5
    assert output.read_bytes() == b"taken" and project.path.read_bytes() == before
    assert cli(*args, "--mute", "--preview", "--unique-suffix") == 0
    new = tmp_path / "混剪-1.mp4"
    expected = levels[8:13] + levels[1:6]
    assert list(center_pixels(tools, new)) == pytest.approx(expected, abs=10)
    assert [s["codec_type"] for s in run_ffprobe_json(tools, new)["streams"]] == ["video"]
    saved = Project.load(project.path)
    job, = saved.sequences.keys() - project.sequences.keys()
    assert job in capsys.readouterr().out
    assert saved.sequences.items() >= project.sequences.items()
    assert not saved.sequences[job].audio
    final = tmp_path / "成片.mp4"
    assert cli("recut", project.path, job, final, "--trim", 2, 1, 0, "--accept-derived", "--cpu") == 0
    assert list(center_pixels(tools, final)) == pytest.approx(expected[:5] + expected[6:], abs=10)
    assert [s["codec_type"] for s in run_ffprobe_json(tools, final)["streams"]] == ["video"]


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


@requires_ffmpeg
@pytest.mark.parametrize("fps,origin,lengths", [
    (F(30), "user", [1, 1, 1, 1]),
    (F(30000, 1001), "derived", [1, 1, 1, 1, 6, 1, 1, 9]),
])
def test_join_retained_single_frames_without_audio(tools, tmp_path, fps, origin, lengths, monkeypatch):
    from vibecut.core.cache import Cache
    from vibecut.render import static

    # Single-frame segments have no second timestamp to tell concat
    # how far it should advance. Distinct levels expose a lost picture.
    levels = [15, 95, 180, 40, 110, 170, 65, 140][:len(lengths)]
    frames = [bytes([v]) * (160 * 80) for v in levels for _ in range(30)]
    src = _encode_gray_video(tools, tmp_path / "short.mp4", frames, 160, 80, fps)
    source = probe_source(src, tools, declared_projection="equirect")
    sid = source.source_id
    keys = ((F(0), CameraView()), (len(frames) / fps, CameraView()))
    camera = BoundCameraPath(sid, "16:9", CameraPath(CONTRACT_VERSION, keys, origin),
                             schema_version=2 if origin == "derived" else 1)
    clips = tuple(SequenceClip(sid, i * 30 / fps, (i + 1) * 30 / fps, camera) for i in range(len(levels)))
    original = SequencePlan(clips, fps, audio=False)
    expected = [v for v, n in zip(levels, lengths, strict=True) for _ in range(n)]
    edited = recut_sequence(original, trims=[(i + 1, 0, 30 - n) for i, n in enumerate(lengths)])
    cfg = StaticRenderConfig(out_width=160, out_height=90, backend="cpu", preview=True)
    cache = Cache(tmp_path / "cache")

    def render(plan, name):
        out = tmp_path / f"{name}.mp4"
        result = render_sequence(plan, {sid: source}, tools, out, cfg, cache=cache)
        assert result.status == "succeeded", result.error
        assert list(center_pixels(tools, out)) == pytest.approx(expected, abs=10)
        return result

    render(SequencePlan.from_json(edited.to_json()), "edited")
    if origin == "user":
        # Legacy manual versions could accept and cache a preview one
        # frame short. Keep that entry but never replay it after the fix.
        legacy = SequencePlan(tuple(SequenceClip(sid, c.cut_in_rel, c.cut_out_rel, camera)
                                    for c in edited.clips), fps, audio=False)
        with monkeypatch.context() as old:
            old.setattr(static, "render_config_identity", lambda config, version: {
                **config.identity(), "pipeline": "sequence-v1", "sequence": version.to_json(),
            })
            prior = render(legacy, "old-key")
        assert not any(name == "cache-hit" for name, _ in render(legacy, "fresh").events)
        assert cache.has(prior.cache_key)
        assert any(name == "cache-hit" for name, _ in render(legacy, "cached").events)


@requires_ffmpeg
@pytest.mark.parametrize("start, fps, offset", [
    (F(28, 25), F(25), 0),        # 1.12 / (1/25) can be slightly greater than 28
    (F(1, 100), F(30), 0),        # a cut between two coarse ticks
    (F(4, 25), F(25), 37.68),     # nonzero initial PTS
])
def test_recut_cannot_fill_the_previous_shot_with_the_next_picture(tools, tmp_path, start, fps, offset):
    levels = [20 + 52 * (i % 5) for i in range(75)]
    src = _encode_gray_video(tools, tmp_path / "ticks.mp4",
                             [bytes([y]) * (160 * 80) for y in levels], 160, 80, F(25),
                             ts_offset=offset, extra_out=["-video_track_timescale", "25"])
    source = probe_source(src, tools, declared_projection="equirect")
    assert source.video.time_base == F(1, 25)
    sid = source.source_id
    path = BoundCameraPath(sid, "16:9", CameraPath(CONTRACT_VERSION, ((F(0), CameraView()), (F(3), CameraView()))))
    clips = (SequenceClip(sid, start, start + 1, path), SequenceClip(sid, F(0), F(1), path))
    # The audio clock advances one full second even if video is short.
    # Check actual pictures, as the encoded total can still be correct.
    plan = SequencePlan(clips, fps, audio=True)
    cfg = StaticRenderConfig(out_width=160, out_height=90, backend="cpu", preview=True, crf=10)

    def expected(left):
        # Manual timing uses the nearer output tick for each new picture.
        indices = [i for i in range(len(levels)) if left <= F(i, 25) < left + 1]
        return [levels[max((i for i in indices if (F(i, 25) - left) * fps < n + F(1, 2)),
                           default=indices[0])] for n in range(int(fps))]

    def pixels(version, name):
        out = tmp_path / f"{name}.mp4"
        result = render_sequence(SequencePlan.from_json(version.to_json()), {sid: source}, tools, out, cfg)
        assert result.status == "succeeded", result.error
        return list(center_pixels(tools, out))

    first, second = expected(start), expected(F(0))
    before = pixels(plan, "both")
    after = pixels(recut_sequence(plan, trims=[(2, 1, 0)]), "changed-second")
    assert after[:int(fps)] == pytest.approx(before[:int(fps)], abs=10)
    assert before == pytest.approx(first + second, abs=10)
    assert after == pytest.approx(first + second[1:], abs=10)
    alone = recut_sequence(plan, keep=[1], trims=[(1, 1, 0)])
    assert pixels(alone, "first-only") == pytest.approx(first[1:], abs=10)


@requires_ffmpeg
def test_manual_window_without_a_picture_cannot_borrow_another_shot(tools, tmp_path):
    src = _encode_gray_video(tools, tmp_path / "sparse.mp4", [bytes([90]) * (160 * 80)] * 25, 160, 80, F(25),
                             extra_out=["-video_track_timescale", "25"])
    source = probe_source(src, tools, declared_projection="equirect")
    sid = source.source_id
    path = BoundCameraPath(sid, "16:9", CameraPath(CONTRACT_VERSION, ((F(0), CameraView()), (F(1), CameraView()))))
    clips = (SequenceClip(sid, F(1, 100), F(2, 100), path), SequenceClip(sid, F(0), F(1, 5), path))
    plan = SequencePlan(clips, F(100), audio=True)
    out = tmp_path / "invalid.mp4"
    cfg = StaticRenderConfig(out_width=160, out_height=90, backend="cpu", preview=True)
    result = render_sequence(plan, {sid: source}, tools, out, cfg)
    assert result.status == "failed" and not out.exists()


@requires_ffmpeg
def test_precise_manual_cuts_on_either_side_of_half_a_tick(tools, tmp_path):
    rate = F(30)
    levels = [25 + 48 * (i % 5) for i in range(60)]
    src = _encode_gray_video(tools, tmp_path / "fine.mp4",
                             [bytes([y]) * (160 * 80) for y in levels], 160, 80, rate)
    source = probe_source(src, tools, declared_projection="equirect")
    sid = source.source_id
    path = BoundCameraPath(sid, "16:9", CameraPath(CONTRACT_VERSION, ((F(0), CameraView()), (F(2), CameraView()))))
    half, delta = F(1, 60), F(1, 10**9)
    # Keeping the literal common denominator needs more than 31 bits.
    clips = tuple(SequenceClip(sid, t, t + 1, path) for t in (half - delta, half + delta))
    plan = SequencePlan(clips, rate, audio=False)
    edited = recut_sequence(plan, trims=[(1, 1, 0), (2, 1, 0)])
    out = tmp_path / "trim.mp4"
    cfg = StaticRenderConfig(out_width=160, out_height=90, backend="cpu", preview=True)
    result = render_sequence(edited, {sid: source}, tools, out, cfg)
    assert result.status == "succeeded", result.error
    assert list(center_pixels(tools, out)) == pytest.approx(levels[1:30] + levels[2:31], abs=10)


@requires_ffmpeg
def test_directed_pan_keeps_automatic_frames_audio_and_confirmation(tools, tmp_path, monkeypatch, capsys):
    from conftest import decode_gray_frames
    from vibecut.core.geometry import direction_to_equirect_px

    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    # A bright subject crosses the seam. Six background levels distinguish
    # the actual 30 fps source frames sampled on the 25 fps output clock.
    w, h = 384, 192
    frames = []
    for n in range(60):
        x, y = direction_to_equirect_px(168 + 24 * n / 60, 0, w, h)
        frame = bytearray([25 + 24 * (n % 6)]) * (w * h)
        for j in range(-4, 5):
            for i in range(-4, 5):
                frame[(int(y) + j) * w + (int(x) + i) % w] = 235
        frames.append(bytes(frame))

    raw = _encode_gray_video(tools, tmp_path / "seam.mp4", frames, w, h, F(30), crf=0)
    tone = make_tone_audio(tools, tmp_path / "tone.m4a", seconds=2, onset_s=.75)
    src = mux_av(tools, raw, tone, tmp_path / "source.mp4", audio_offset_s=0)
    source = probe_source(src, tools, declared_projection="equirect")
    sid = source.source_id
    camera = CameraPath(CONTRACT_VERSION, ((F(0), CameraView()), (F(2), CameraView())), "derived")
    bound = BoundCameraPath(sid, "16:9", camera, schema_version=2)
    plan = SequencePlan((SequenceClip(sid, F(0), F(2), bound),), F(25))
    job = "d" * 32
    project = Project.create(tmp_path / "proj", F(25))
    project.add_source(source)
    project.sequences[job] = plan
    project.save()
    preview = tmp_path / "pan.mp4"
    keys = ["--keyframe", 1, 0, 168, 0, 80, "--keyframe", 1, 49, -168, 0, 80]
    assert cli("recut", project.path, job, preview, *keys, "--preview", "--cpu") == 0
    decoded = decode_gray_frames(tools, preview, 640, 360)
    assert len(decoded) == 50
    for i, image in enumerate(decoded):
        assert image[0] == pytest.approx(25 + 24 * ((i * 30 // 25) % 6), abs=8)
        assert image[180 * 640 + 320] > 195
    assert audio_onset_seconds(tools, preview) == pytest.approx(.75, abs=.025)

    reopened = Project.load(project.path)
    ref = reopened.jobs[-1].job_id
    assert reopened.sequences[job] == plan
    edited = reopened.sequences[ref]
    final = tmp_path / "final.mp4"
    snapshot = project.path.read_bytes()
    assert cli("recut", project.path, ref, final, "--cpu") == 2
    assert "--accept-derived" in capsys.readouterr().err
    denied = render_sequence(edited, reopened.sources, tools, final)
    assert denied.status == "failed" and "acceptance" in denied.error
    assert project.path.read_bytes() == snapshot and not final.exists()
    assert cli("recut", project.path, ref, final, "--preview", "--cpu") == 0
    assert "cache-hit:" in capsys.readouterr().out
