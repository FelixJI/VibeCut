"""A verified local analysis can be rendered without the model or hand-editing JSON."""

import json
from fractions import Fraction as F

import pytest
from analysis_offline_server import OfflineLM, observe_payload
from conftest import (audio_onset_seconds, make_marker_equirect, make_tone_audio, mux_av, requires_ffmpeg,
                      run_ffmpeg, run_ffprobe_json)
from test_contracts import make_source

from vibecut.analysis.draft import sequence_from_analysis
from vibecut.analysis.views import default_view_set
from vibecut.cli import main
from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView, EditPlan, frac_str
from vibecut.core.project import Project


def cli(*args):
    return main(list(map(str, args)))


@pytest.fixture
def draft():
    source = make_source(start_pts=15360)
    sid = source.source_id
    image = dict(img_id="s00.eq-90", view_id="eq-90", time_rel="11/15")
    evidence = dict(**image, candidate_id="c0001", source_id=sid, direction_kind="view-center",
                    view_direction_yaw_pitch_deg=[-90, 0])
    shot = dict(segment_id="seg001", source_id=sid, view_id="eq-90", provenance="ai-draft",
                cut_in_rel="0/1", cut_out_rel="1/1", duration_rel="1/1", evidence=[evidence])
    candidate = dict(candidate_id="c0001", source_id=sid, view_id="eq-90", start_rel="0/1", end_rel="3/2")
    plan = dict(status="short", target_duration_s="4/1", total_duration_s="1/1", segments=[shot])
    data = dict(schema_version=2, source_id=sid, status="partial", plan_status="short", plan=plan,
                focus=dict(target_duration_s="4/1"), candidates=[candidate], observations=[image],
                metering=dict(budget=dict(effective_samples=2)))
    return data, {sid: source}


def test_partial_can_keep_last_evidence_without_padding_or_stepping_outside(draft):
    data, sources = draft
    # At 3/2 fps the sample at 11/15 lies too late in a 1 s shot to survive.
    with pytest.raises(ValueError, match="图像证据"):
        sequence_from_analysis(data, sources, F(3, 2))
    data["plan"]["segments"][0].update(cut_out_rel="7/5", duration_rel="7/5")
    data["plan"]["total_duration_s"] = "7/5"
    plan = sequence_from_analysis(data, sources, F(3, 2), "9:16")
    clip, = plan.clips
    assert (clip.cut_in_rel, clip.cut_out_rel) == (F(1, 15), F(7, 5))
    assert not plan.audio and plan.duration_rel * plan.project_fps == 2
    assert clip.path.schema_version == 2 and clip.path.camera.provenance == "derived"
    assert clip.path.evaluate(F(11, 15)) == CameraView(-90, 0, 0, default_view_set()[1].vfov_deg())


def test_replay_uses_the_marked_display_frame_instead_of_the_displaced_sample(draft):
    data, sources = draft
    budget = data["metering"]["budget"]
    budget["marked_times"] = ["1/2"]
    shot = data["plan"]["segments"][0]
    # Non-zero source PTS. Frame 15 replaces uniform sample s00 (frame 22).
    with pytest.raises(ValueError, match="观察图像"):
        sequence_from_analysis(data, sources, F(30))
    image, = data["observations"]
    image.update(img_id="f15.eq-90", time_rel="1/2", person_framing="absent",
                 subjects=["帆船"], scene="湖面", quality="good", motion_hint="slight")
    shot["evidence"][0].update(img_id=image["img_id"], time_rel=image["time_rel"])
    plan = sequence_from_analysis(data, sources, F(24), "9:16", use_source_fps=True)
    clip, = plan.clips
    assert plan.project_fps == 30 and clip.cut_in_rel <= F(1, 2) < clip.cut_out_rel
    assert clip.path.camera.provenance == "derived" and clip.path.evaluate(F(1, 2)).yaw_deg == -90

    for key, value in (("sampling_plan", "explicit"), ("observation_views", [])):
        budget[key] = value
        with pytest.raises(ValueError):
            sequence_from_analysis(data, sources, F(30))
        del budget[key]
    # Changing both references together must still fail against the verified source grid.
    image["time_rel"] = shot["evidence"][0]["time_rel"] = "8/15"
    with pytest.raises(ValueError, match="观察图像"):
        sequence_from_analysis(data, sources, F(30))


@pytest.mark.parametrize("marks", [
    [], "11/15", [True], ["11/15", "11/15"], ["67/30", "11/15"], ["11/15", "3/1"], ["111/150"],
])
def test_rejects_invalid_saved_marks_even_when_an_original_sample_still_fits(draft, marks):
    data, sources = draft
    data["metering"]["budget"]["marked_times"] = marks
    with pytest.raises(ValueError):
        sequence_from_analysis(data, sources, F(30))


@pytest.mark.parametrize(("priority", "roles", "eligible"), [
    ("scenery", ["absent"] * 3, {2, 6}),
    ("person", ["absent", "primary", "absent"], {4}),
    ("person", ["primary"] * 3, {2, 6}),
    ("person", ["absent", "unknown", "absent"], set()),
])
def test_marked_draft_only_accepts_images_offered_for_its_candidate(draft, priority, roles, eligible):
    data, sources = draft
    data["focus"]["priority"] = priority
    ref = data["plan"]["segments"][0]["evidence"][0]
    # Three marks in one view and one window. A middle image may be a
    # valid observation but unavailable as evidence for that candidate.
    times = [frac_str(F(frame, 30)) for frame in (2, 4, 6)]
    data["metering"]["budget"].update(effective_samples=3, marked_times=times)
    data["observations"] = [
        dict(img_id=f"f{frame}.eq-90", view_id="eq-90", time_rel=t,
             person_framing=role, subjects=[], scene="湖面", quality="good", motion_hint="static")
        for frame, t, role in zip((2, 4, 6), times, roles, strict=True)
    ]
    for frame, image in zip((2, 4, 6), data["observations"], strict=True):
        ref.update(img_id=image["img_id"], time_rel=image["time_rel"])
        if frame in eligible:
            assert sequence_from_analysis(data, sources, F(30)).duration_rel == 1
        else:
            with pytest.raises(ValueError, match="选片"):
                sequence_from_analysis(data, sources, F(30))


def test_marked_replay_cannot_replace_a_missing_anchor_with_a_secondary_frame(draft):
    data, sources = draft
    shot = data["plan"]["segments"][0]
    ref, = shot["evidence"]
    times = ["7/15", "29/30"]
    data["metering"]["budget"]["marked_times"] = times
    images = [dict(img_id=f"f{frame}.eq-90", view_id="eq-90", time_rel=t)
              for frame, t in zip((14, 29), times, strict=True)]
    data["observations"] = images
    shot["evidence"] = [dict(ref, **image) for image in reversed(images)]
    shot["anchor_img_id"] = images[-1]["img_id"]

    # The last source frame is lost at half rate. Only the other image fits.
    assert sequence_from_analysis(data, sources, F(15), use_source_fps=True).project_fps == 30
    with pytest.raises(ValueError, match="--source-fps"):
        sequence_from_analysis(data, sources, F(15))
    del shot["anchor_img_id"]
    with pytest.raises(ValueError, match="主图"):
        sequence_from_analysis(data, sources, F(15))


def test_adjacent_same_view_windows_are_allowed_but_a_gap_is_not(draft):
    data, sources = draft
    shot = data["plan"]["segments"][0]
    shot.update(cut_out_rel="3/1", duration_rel="3/1")
    data.update(plan_status="complete")
    data["plan"].update(total_duration_s="3/1", status="complete")
    image = dict(data["observations"][0], img_id="s01.eq-90", time_rel="67/30")
    data["observations"].append(image)
    data["candidates"].append(dict(data["candidates"][0], candidate_id="c0002", start_rel="3/2", end_rel="3/1"))
    shot["evidence"].append(dict(shot["evidence"][0], **image, candidate_id="c0002"))
    plan = sequence_from_analysis(data, sources, F(30))
    assert len(plan.clips) == 1 and plan.duration_rel == 3
    # The selector merges before cutting and only retains references in the cut.
    shot.update(cut_out_rel="2/1", duration_rel="2/1")
    shot["evidence"].pop()
    data["plan"].update(target_duration_s="2/1", total_duration_s="2/1")
    data["focus"]["target_duration_s"] = "2/1"
    assert sequence_from_analysis(data, sources, F(30)).duration_rel == 2
    data["candidates"][1]["start_rel"] = "46/30"
    with pytest.raises(ValueError, match="连续"):
        sequence_from_analysis(data, sources, F(30))


@pytest.mark.parametrize("field,bad", [
    ("schema_version", 1), ("status", "failed"), ("status", "ai-unavailable"), ("status", "cancelled"),
    ("source_id", "missing"), ("plan_status", "empty"), ("plan.segments", []),
    ("plan.total_duration_s", "2/1"), ("plan.target_duration_s", "3/1"),
    ("metering.budget.sampling_plan", "explicit"), ("metering.budget.observation_views", []),
    ("metering.budget.effective_samples", 3), ("observations.0.time_rel", "1/2"),
    ("candidates.0.start_rel", "4/5"), ("candidates.0.view_id", "eq+90"),
    ("candidates.0.source_id", "another"), ("candidates.0.end_rel", "4/1"),
    ("plan.segments.0.cut_in_rel", False), ("plan.segments.0.cut_out_rel", "1/0"),
    ("plan.segments.0.provenance", "user"), ("plan.segments.0.view_id", "custom"),
    ("plan.segments.0.evidence", []), ("plan.segments.0.evidence.0.source_id", "wrong"),
    ("plan.segments.0.evidence.0.img_id", []), ("plan.segments.0.evidence.0.time_rel", "1/1"),
    ("plan.segments.0.evidence.0.direction_kind", "subject"),
    ("plan.segments.0.evidence.0.view_direction_yaw_pitch_deg", [90, 0]),
    ("plan.segments.0.evidence.0.view_direction_yaw_pitch_deg", [-90, False]),
])
def test_rejects_unverified_analysis(draft, field, bad):
    data, sources = draft
    parent = data
    *keys, last = field.split(".")
    for key in keys:
        parent = parent[int(key) if key.isdecimal() else key]
    parent[last] = bad
    with pytest.raises(ValueError):
        sequence_from_analysis(data, sources, F(30))


def test_rejects_repeated_intervals_and_subframe_shots(draft):
    data, sources = draft
    with pytest.raises(ValueError, match="不足一帧"):
        sequence_from_analysis(data, sources, F(1, 2))
    segments = data["plan"]["segments"]
    segments.append(dict(segments[0], segment_id="seg002"))
    data["plan"]["total_duration_s"] = "2/1"
    with pytest.raises(ValueError, match="重叠"):
        sequence_from_analysis(data, sources, F(30))


def analyze_two_views(project, src, out):
    lm = OfflineLM().start()
    try:
        views = default_view_set()
        for i in range(2):
            for offset in range(0, len(views), 8):
                ids = [f"s{i:02d}.{v.view_id}" for v in views[offset:offset + 8]]
                lm.chat_script.append({"content": observe_payload(ids)})
        lm.chat_script.append({"content": {"selections": [
            {"candidate_id": cid, "img_ids": [image], "relevance": 0.98,
             "confidence": 0.95, "reason": "clear composition"}
            for cid, image in [("c0003", "s00.eq-90"), ("c0010", "s01.eq+90")]
        ]}})
        assert cli("analyze", project, src, "--samples", 2, "--projection", "equirect",
                   "--focus", "风景优先，剪出4秒", "--endpoint", lm.base_url, "--out", out) == 0
        assert len(lm.chat_calls) == 5
    finally:
        lm.stop()


def check_two_views(tools, out, dimensions):
    video, audio = run_ffprobe_json(tools, out)["streams"]
    assert (video["width"], video["height"]) == dimensions
    assert video["codec_name"] == "h264" and audio["codec_name"] == "aac"
    assert F(video["avg_frame_rate"]) == F(30000, 1001)
    assert abs(F(video["duration"]) - 118 * F(1001, 30000)) < F(1, 1000)
    # The first view faces the marker, the second faces away from it.
    result = run_ffmpeg(tools, ["-i", str(out), "-vf", "crop=8:8,format=gray",
                                "-pix_fmt", "gray", "-f", "rawvideo", "-"])
    assert result.returncode == 0, result.stderr
    assert len(result.stdout) == 118 * 64
    assert min(result.stdout[:59 * 64]) > 200 and max(result.stdout[59 * 64:]) < 40
    assert audio_onset_seconds(tools, out) == pytest.approx(59 * 1001 / 30000 + 0.5, abs=0.04)


@requires_ffmpeg
def test_analyze_once_render_both_aspects_and_confirm_final_without_model(tools, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    pano = make_marker_equirect(tools, tmp_path / "marker.mp4", yaw_deg=-90, pitch_deg=0, span_deg=9, frames=120)
    tone = make_tone_audio(tools, tmp_path / "tone.m4a", seconds=4, onset_s=2.5)
    src = mux_av(tools, pano, tone, tmp_path / "pano.mp4", audio_offset_s=0)
    root = tmp_path / "project"
    out = tmp_path / "analysis.json"
    assert cli("init", root) == 0
    assert cli("add-source", root, src, "--projection", "equirect") == 0
    project = Project.load(root / "vibecut.project.json")
    source_id, = project.sources
    manual = EditPlan(CONTRACT_VERSION, source_id, F(0), F(1), project.fps,
                      CameraPath(CONTRACT_VERSION, ((F(0), CameraView(12)),)))
    project.plans["locked"] = manual
    project.save()
    before = project.path.read_bytes()
    analyze_two_views(root, src, out)
    original = out.read_bytes()

    denied = tmp_path / "denied.mp4"
    assert cli("render-sequence", root, out, denied, "--preview") == 2
    assert "--from-analysis" in capsys.readouterr().err
    assert cli("render-sequence", root, out, denied, "--from-analysis") == 2
    assert "--accept-derived" in capsys.readouterr().err
    corrupt = json.loads(original)
    corrupt["plan"]["segments"][0]["evidence"][0]["img_id"] = "s01.eq+90"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(corrupt), encoding="utf-8")
    assert cli("render-sequence", root, bad, denied, "--from-analysis", "--preview") == 2
    assert project.path.read_bytes() == before and not denied.exists()

    for name, options, dimensions in [
        ("wide", ["--preview"], (640, 360)),
        ("tall", ["--preview", "--aspect", "9:16"], (360, 640)),
        ("final", ["--accept-derived", "--aspect", "9:16"], (1080, 1920)),
    ]:
        output = tmp_path / f"{name}.mp4"
        assert cli("render-sequence", root, out, output, "--from-analysis", "--cpu", *options) == 0
        assert "实际 3.937s，目标 4.000s，短缺 0.063s" in capsys.readouterr().out
        check_two_views(tools, output, dimensions)
    reopened = Project.load(project.path)
    assert reopened.plans == {"locked": manual}
    assert len(reopened.sequences) == 3 and all(len(seq.clips) == 2 for seq in reopened.sequences.values())
    assert len([e for e in reopened.jobs if e.status == "succeeded"]) == 3
    assert out.read_bytes() == original
    final = tmp_path / "final.mp4"
    saved = final.read_bytes()
    assert cli("render-sequence", root, out, final, "--from-analysis", "--accept-derived", "--cpu") == 5
    assert final.read_bytes() == saved


@requires_ffmpeg
def test_partial_silent_draft_requires_registered_unchanged_source(tools, tmp_path, monkeypatch, draft, capsys):
    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    src = make_marker_equirect(tools, tmp_path / "pano.mp4", yaw_deg=-90, pitch_deg=0, frames=90)
    project = Project.create(tmp_path / "project", fps=F(30))
    project.save()
    analysis = tmp_path / "analysis.json"
    preview = tmp_path / "preview.mp4"
    args = ["render-sequence", project.path, analysis, preview, "--preview", "--cpu"]
    data, sources = draft
    analysis.write_text(json.dumps(data), encoding="utf-8")
    before = project.path.read_bytes()
    assert cli(*args, "--from-analysis") == 2
    assert "add-source" in capsys.readouterr().err
    assert project.path.read_bytes() == before

    assert cli("add-source", project.path, src, "--projection", "equirect") == 0
    source_id, = Project.load(project.path).sources
    analysis.write_text(json.dumps(data).replace(next(iter(sources)), source_id), encoding="utf-8")
    before = project.path.read_bytes()
    original = src.read_bytes()
    src.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    assert cli(*args, "--from-analysis") == 5
    assert "SourceChangedError" in capsys.readouterr().err
    assert project.path.read_bytes() == before and not preview.exists()

    src.write_bytes(original)
    assert cli(*args, "--from-analysis") == 0
    summary = capsys.readouterr().out
    assert "分析 partial，选片 short" in summary and "短缺 3.000s" in summary
    video, = run_ffprobe_json(tools, preview)["streams"]
    assert video["codec_type"] == "video" and int(video["nb_frames"]) == 30
    plan, = Project.load(project.path).sequences.values()
    analysis.write_text(json.dumps(plan.to_json()), encoding="utf-8")
    for options in (("--aspect", "9:16"), ("--source-fps",)):
        assert cli(*args, *options) == 2
        assert "--from-analysis" in capsys.readouterr().err


@requires_ffmpeg
def test_one_missing_frame_cannot_publish_an_automatic_preview(tools, tmp_path, draft, monkeypatch):
    from vibecut.core.cache import Cache
    from vibecut.media.probe import probe_source
    from vibecut.render import dynamic
    from vibecut.render.static import StaticRenderConfig

    src = make_marker_equirect(tools, tmp_path / "pano.mp4", yaw_deg=-90, pitch_deg=0, frames=90)
    source = probe_source(src, tools, declared_projection="equirect")
    data, sources = draft
    data = json.loads(json.dumps(data).replace(next(iter(sources)), source.source_id))
    sources = {source.source_id: source}
    plan = sequence_from_analysis(data, sources, F(30))
    build = dynamic.build_sequence_argv

    def short_encode(*args, **kwargs):
        argv = build(*args, **kwargs)
        return (*argv[:-1], "-frames:v", "29", argv[-1])

    monkeypatch.setattr(dynamic, "build_sequence_argv", short_encode)
    out = tmp_path / "short.mp4"
    cache = Cache(tmp_path / "cache")
    cfg = StaticRenderConfig(out_width=160, out_height=90, preview=True)
    result = dynamic.render_sequence(plan, sources, tools, out, cfg, cache=cache)
    assert result.status == "failed" and "frame count" in result.error
    assert not out.exists() and not list(cache.root.glob("*.json"))


@requires_ffmpeg
def test_early_first_flash_requires_explicit_source_rate_before_registration(
        tools, tmp_path, draft, monkeypatch, capsys):
    from conftest import _encode_gray_video, decode_gray_frames

    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    levels = [16] * 125
    levels[6], levels[7], levels[39] = 255, 210, 150
    src = _encode_gray_video(tools, tmp_path / "flash.mp4", [bytes([v]) * (160 * 80) for v in levels],
                             160, 80, F(24), extra_out=["-video_track_timescale", "24"])
    project = Project.create(tmp_path / "project", fps=F(60))
    project.save()
    assert cli("add-source", project.path, src, "--projection", "equirect") == 0
    sid, = Project.load(project.path).sources
    data, sources = draft
    data = json.loads(json.dumps(data).replace(next(iter(sources)), sid))
    data["metering"]["budget"]["effective_samples"] = 8
    data["observations"][0]["time_rel"] = "7/24"
    data["observations"].append(dict(data["observations"][0], img_id="s02.eq-90", time_rel="13/8"))
    data["candidates"][0]["end_rel"] = "47/24"
    shot, = data["plan"]["segments"]
    shot.update(cut_in_rel="31/120", cut_out_rel="47/24", duration_rel="17/10")
    shot["evidence"] = [dict(shot["evidence"][0], **image) for image in reversed(data["observations"])]
    data["plan"]["total_duration_s"] = "17/10"
    analysis = tmp_path / "analysis.json"
    analysis.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "cut.mp4"
    args = ["render-sequence", project.path, analysis, out, "--from-analysis", "--cpu"]
    before = project.path.read_bytes()
    # First legal picture 7/24 is two 60 fps ticks after the requested cut.
    # Holding it from output time zero would show the first flash too early.
    assert cli(*args, "--preview") == 2
    assert "--source-fps" in capsys.readouterr().err
    assert cli(*args, "--source-fps") == 2
    assert "--accept-derived" in capsys.readouterr().err
    assert not out.exists() and project.path.read_bytes() == before

    assert cli(*args, "--preview", "--source-fps") == 0
    video, = run_ffprobe_json(tools, out)["streams"]
    assert F(video["avg_frame_rate"]) == 24 and int(video["nb_frames"]) == 40
    decoded = decode_gray_frames(tools, out, 640, 360)
    assert [i for i, f in enumerate(decoded) if f[180 * 640 + 320] > 95] == [0, 32]
    assert 180 < decoded[0][180 * 640 + 320] < 230  # never the preceding white picture
    reopened = Project.load(project.path)
    plan, = reopened.sequences.values()
    assert reopened.fps == 60 and plan.project_fps == 24
    assert (plan.clips[0].cut_in_rel, plan.clips[0].cut_out_rel) == (F(7, 24), F(47, 24))


@requires_ffmpeg
@pytest.mark.parametrize("rate,timescale,offset,start,end,sample,fps", [
    (60, 15360, 0, F(0), F(2), 1, F(30000, 1001)),        # sole flash skipped when downsampling
    (60, 15360, 0, F(1), F(2), 1, F(30000, 1001)),        # evidence is the first frame
    (30, 30, 0, F(1, 100), F(199, 100), 1, F(30000, 1001)),  # one tick per frame
    (30, 15360, 0, F(1, 50000), F(99999, 50000), 1, F(30000, 1001)),  # sub-tick in-point
    (24, 24, 0, F(1, 1000), F(2), 1, F(60)),            # unrepresentable: first input 2.44 ticks away
    (24, 24, 0, F(1, 40), F(2), 1, F(60)),              # first picture exactly one tick away
    (30, 30, 0, F(1, 1000), F(2), 1, F(25)),            # aligning by whole source frames overshoots
    (24, 24, 0, F(1009, 1000), F(149, 50), 2, F(30000, 1001)),  # coarse upsampling
    (25, 25, 37.68, F(4, 25), F(84, 25), 2, F(25)),       # offset PTS with roundoff
])
def test_evidence_survives_actual_resampling(tools, tmp_path, draft, rate, timescale, offset,
                                             start, end, sample, fps):
    import math

    from conftest import _encode_gray_video, decode_gray_frames
    from vibecut.media.probe import probe_source
    from vibecut.render.dynamic import render_sequence
    from vibecut.render.static import StaticRenderConfig

    # Only the observed frame is grey. Mark the previous, excluded picture white.
    levels = [16] * (4 * rate)
    levels[sample * rate] = 140
    if start:
        levels[math.ceil(start * rate) - 1] = 230
    src = _encode_gray_video(tools, tmp_path / "flash.mp4", [bytes([v]) * (160 * 80) for v in levels],
                             160, 80, F(rate), extra_out=["-video_track_timescale", str(timescale)],
                             ts_offset=offset)
    source = probe_source(src, tools, declared_projection="equirect")
    assert source.video.time_base == F(1, timescale)
    assert source.first_video_frame_seconds == F(str(offset))
    data, sources = draft
    data = json.loads(json.dumps(data).replace(next(iter(sources)), source.source_id))
    segment = data["plan"]["segments"][0]
    data["metering"]["budget"]["effective_samples"] = 2 if sample == 1 else 1
    data["observations"][0]["time_rel"] = segment["evidence"][0]["time_rel"] = frac_str(F(sample))
    segment.update(cut_in_rel=frac_str(start), cut_out_rel=frac_str(end), duration_rel=frac_str(end - start))
    data["plan"]["target_duration_s"] = data["focus"]["target_duration_s"] = "6/1"
    data["plan"]["total_duration_s"] = segment["duration_rel"]
    data["candidates"][0]["end_rel"] = "4/1"
    sources = {source.source_id: source}
    if (math.ceil(start * rate) / F(rate) - start) * fps > 1:
        with pytest.raises(ValueError, match="--source-fps"):
            sequence_from_analysis(data, sources, fps)
        fps = F(rate)
    plan = sequence_from_analysis(data, sources, fps)
    clip, = plan.clips
    assert math.ceil(clip.cut_in_rel * rate) / F(rate) - start <= 1 / fps
    assert start <= clip.cut_in_rel <= start + 1 / fps
    assert end - 1 / fps < clip.cut_out_rel <= end
    out = tmp_path / "flash-cut.mp4"
    config = StaticRenderConfig(out_width=160, out_height=90, backend="cpu", preview=True)
    result = render_sequence(plan, sources, tools, out, config)
    assert result.status == "succeeded", result.error
    decoded = decode_gray_frames(tools, out, 160, 90)
    assert len(decoded) == plan.duration_rel * fps
    center = [frame[45 * 160 + 80] for frame in decoded]
    assert max(center) < 190
    assert any(v > 95 for v in center)
    assert [v > 95 for v in center] == [
        sample <= clip.cut_in_rel + n / fps < sample + F(1, rate) for n in range(len(center))
    ]


@pytest.mark.parametrize("damage", [
    "wrong-frame", "wrong-view", "wrong-source", "duplicate", "duplicate-field", "unsafe", "unverified",
])
def test_saved_observations_require_unambiguous_photo_bindings(tmp_path, draft, damage):
    from types import SimpleNamespace

    from vibecut.analysis.picks import saved_observations

    data, sources = draft
    project = SimpleNamespace(sources=sources, assets=[])
    data["asset_id"] = "proxy"
    first, = data["observations"]
    first.update(subjects=["双桅帆船"], scene="湖面", quality="good", motion_hint="static")
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    saved = saved_observations(path, project)
    assert first["img_id"] in saved.selected
    if damage == "wrong-frame":
        first["time_rel"] = "0/1"
    elif damage == "wrong-view":
        first["view_id"] = "p+180"
    elif damage == "wrong-source":
        data["candidates"][0]["source_id"] = "other"
    elif damage == "duplicate":
        data["observations"].append(dict(first))
    elif damage == "unsafe":
        first["scene"] = "一段\x1b[31m说明"
    elif damage == "unverified":
        data["metering"]["budget"]["sampling_plan"] = "explicit"
    body = json.dumps(data)
    if damage == "duplicate-field":
        body = '{"source_id":"other",' + body[1:]
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        saved_observations(path, project)


@pytest.mark.parametrize("index", [0, 63, 96])
def test_pick_includes_the_selected_picture_at_the_ends_and_between(index):
    from vibecut.analysis.frames import displays_picture, fit_frame_window
    from vibecut.analysis.picks import picture_window

    rate = F(24000, 1001)
    at = index / rate
    duration = 97 / rate
    for fps in (rate, F(30), F(30000, 1001)):
        start, stop = picture_window(at, F(2), duration, fps, rate)
        assert 0 <= start < stop <= duration
        assert (stop - start) * fps == int(2 * fps)
        assert displays_picture(start, stop, fps, at, rate)
        assert fit_frame_window(start, stop, fps, [at], rate) == (start, stop)
    if index == 96:
        assert picture_window(at, F(2), duration, F(5), rate) is None


def _flash_observations(tools, tmp_path, monkeypatch, draft, rate, project_rate, count, index):
    from conftest import _encode_gray_video

    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    pictures = [bytes([235 if n == index else 16]) * (160 * 80) for n in range(count)]
    src = _encode_gray_video(tools, tmp_path / "flash.mp4", pictures, 160, 80, rate)
    root = tmp_path / "project"
    assert cli("init", root, "--fps", project_rate) == 0
    assert cli("add-source", root, src, "--projection", "equirect") == 0
    source_id, = Project.load(root / "vibecut.project.json").sources
    data, _ = draft
    data.update(status="succeeded", source_id=source_id, asset_id="proxy", plan_status="empty", candidates=[])
    data["plan"].update(status="empty", total_duration_s="0/1", segments=[])
    data["metering"]["budget"]["effective_samples"] = 1
    image, = data["observations"]
    image.update(time_rel=frac_str(index / rate), subjects=["白色标记"], scene="white\u3000flash\u2028高光",
                 quality="good", motion_hint="static")
    if index != count // 2:
        data["metering"]["budget"]["marked_times"] = [image["time_rel"]]
        image["img_id"] = f"f{index}.eq-90"
    file = tmp_path / "analysis.json"
    file.write_text(json.dumps(data), encoding="utf-8")
    return root, file


@requires_ffmpeg
@pytest.mark.parametrize("project_rate", [F(1, 5), F(1, 6)])
def test_pick_example_can_render_the_last_slow_frame(tools, tmp_path, monkeypatch, draft, capsys, project_rate):
    from conftest import decode_gray_frames

    root, file = _flash_observations(tools, tmp_path, monkeypatch, draft, F(1, 6), project_rate, 6, 5)
    assert cli("observations", root, file) == 0
    example = capsys.readouterr().out.split("PREVIEW.mp4 ")[1].split()
    out = tmp_path / "last.mp4"
    assert cli("render-sequence", root, file, out, *example, "--cpu") == 0
    frame, = decode_gray_frames(tools, out, 640, 360)
    assert frame[180 * 640 + 320] > 150


@requires_ffmpeg
def test_pick_preserves_a_flash_on_a_faster_project_clock(tools, tmp_path, monkeypatch, draft, capsys):
    from conftest import decode_gray_frames

    root, file = _flash_observations(tools, tmp_path, monkeypatch, draft, F(5), F(30000, 1001), 30, 15)
    assert cli("observations", root, file, "--find", "flash") == 0
    listing = capsys.readouterr().out
    assert "--pick s00.eq-90 4 --preview" in listing and "white\u3000flash\\u2028高光" in listing
    for size, count, visible in (("4", 119, 6), ("3/20", 4, 4)):
        out = tmp_path / f"take-{count}.mp4"
        assert cli("render-sequence", root, file, out, "--pick", "s00.eq-90", size, "--preview", "--cpu") == 0
        frames = decode_gray_frames(tools, out, 640, 360)
        assert len(frames) == count
        assert sum(f[180 * 640 + 320] > 150 for f in frames) == visible


@requires_ffmpeg
def test_an_empty_selection_can_recover_a_picture_without_adopting_its_text_as_camera(
    tools, tmp_path, monkeypatch, draft, capsys,
):
    from conftest import decode_gray_frames

    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    src = make_marker_equirect(tools, tmp_path / "pano.mp4", yaw_deg=-90, pitch_deg=0, frames=90)
    root = tmp_path / "project"
    assert cli("init", root, "--fps", 30) == 0
    assert cli("add-source", root, src, "--projection", "equirect") == 0
    state = root / "vibecut.project.json"
    source_id, = Project.load(state).sources
    data, _ = draft
    data.update(status="succeeded", source_id=source_id, asset_id="proxy", plan_status="empty")
    data["plan"].update(status="empty", total_duration_s="0/1", segments=[])
    data["candidates"][0]["source_id"] = source_id
    chosen, = data["observations"]
    chosen.update(subjects=["白色标记"], scene="向右转到正九十度", quality="good", motion_hint="static")
    second = dict(chosen, view_id="eq+90", img_id="s00.eq+90", subjects=[], scene="空旷")
    data["observations"].append(second)
    file = tmp_path / "空稿.json"
    file.write_text(json.dumps(data), encoding="utf-8")
    original = file.read_bytes()
    before = state.read_bytes()
    capsys.readouterr()
    assert cli("observations", root, file, "--find", "标记") == 0
    listing = capsys.readouterr().out
    assert "s00.eq-90" in listing and "s00.eq+90" not in listing
    assert "--pick s00.eq-90 3 --preview" in listing
    assert "未入选" in listing and "yaw -90" in listing and "原片帧 22" in listing
    preview = tmp_path / "picked.mp4"
    args = ("render-sequence", root, file, preview, "--cpu", "--aspect", "9:16")
    assert cli(*args, "--from-analysis", "--preview") == 2
    for name, length in (("s00.eq", "1"), ("s00.eq-90", "4"), ("s00.eq-90", "0.01")):
        assert cli(*args, "--pick", name, length, "--preview") == 2
    picks = ("--pick", "s00.eq-90", 1, "--pick", "s00.eq+90", 1)
    assert cli(*args, *picks) == 2
    assert not preview.exists() and state.read_bytes() == before
    assert cli(*args, *picks, "--preview", "--portrait-framing", "center") == 0
    saved = Project.load(state)
    actual, = saved.sequences.values()
    assert all(c.path.camera.provenance == "derived" for c in actual.clips)
    assert [c.path.evaluate(c.cut_in_rel).yaw_deg for c in actual.clips] == [-90, 90]
    frames = decode_gray_frames(tools, preview, 360, 640)
    assert len(frames) == 60
    assert all(max(f) > 150 for f in frames[:30])
    assert all(max(f) < 150 for f in frames[30:])
    assert file.read_bytes() == original
