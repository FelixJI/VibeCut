"""MP4 display coordinates on synthetic 2:1 panoramas."""

import shutil
from fractions import Fraction as F
from pathlib import Path

import pytest

from conftest import (
    _encode_gray_video, decode_gray_frames, make_marker_equirect, requires_ffmpeg,
    run_ffmpeg, run_ffprobe_json,
)
from vibecut.core.cache import Cache, normalized_key, render_key
from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView
from vibecut.core.sequence import BoundCameraPath, SequenceClip, SequencePlan
from vibecut.media import probe
from vibecut.media.probe import ArtifactValidationError, UnsupportedSourceError, probe_source, validate_output
from vibecut.media.proxy import ensure_proxy
from vibecut.render.dynamic import render_sequence
from vibecut.render.static import ExportError, StaticRenderConfig


def _remux(tools, src, dest, *orientation):
    result = run_ffmpeg(tools, ["-copyts", *orientation, "-i", str(src), "-c", "copy", str(dest)])
    assert result.returncode == 0, result.stderr
    return dest


def _aperture(original, path, width, height):
    import struct

    # Synthetic MP4 with its movie box after the samples. Adding the
    # clean aperture here keeps the offsets of the media bytes unchanged.
    data = bytearray(original.read_bytes())
    box = struct.pack(">I4s8i", 40, b"clap", width, 1, height, 1, 0, 1, 0, 1)
    offset = data.index(b"mdat")
    for kind in (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"avc1"):
        offset = data.index(kind, offset + 4)
        size = int.from_bytes(data[offset - 4:offset], "big")
        data[offset - 4:offset] = (size + len(box)).to_bytes(4, "big")
    end = offset - 4 + size
    data[end:end] = box
    path.write_bytes(data)
    return path


def _marker(tools, path, yaw, pitch):
    return make_marker_equirect(tools, path, yaw_deg=yaw, pitch_deg=pitch, span_deg=12,
                                fps=F(2), frames=2)


def _shot(source, *, aspect="16:9", automatic=False):
    view = CameraView(90, 35, 0, 80)
    path = CameraPath(CONTRACT_VERSION, ((F(0), view), (F(1), view)),
                      provenance="derived" if automatic else "user")
    sid = source.source_id
    return SequenceClip(sid, F(0), F(1), BoundCameraPath(sid, aspect, path, schema_version=2 if automatic else 1))


def _assert_marker(tools, dest, width, height, count):
    video, = run_ffprobe_json(tools, dest)["streams"]
    assert not any("displaymatrix" in side for side in video.get("side_data_list", ()))
    frames = decode_gray_frames(tools, dest, width, height)
    assert len(frames) == count
    assert all(frame[width * (height // 2) + width // 2] > 200 for frame in frames)


@requires_ffmpeg
@pytest.mark.parametrize("flags,yaw,pitch,aspect,preview", [
    (["-display_rotation:v:0", "180"], -90, -35, "16:9", True),
    (["-display_hflip:v:0"], -90, 35, "16:9", False),
    (["-display_vflip:v:0"], 90, -35, "9:16", False),
])
def test_sequence_uses_displayed_panoramic_coordinates(tools, tmp_path, flags, yaw, pitch, aspect, preview):
    stored = _marker(tools, tmp_path / "stored.mp4", yaw, pitch)
    src = _remux(tools, stored, tmp_path / "display.mp4", *flags)
    source = probe_source(src, tools, declared_projection="equirect")
    plan = SequencePlan((_shot(source, aspect=aspect, automatic=True),), F(2), aspect, audio=False)
    w, h = (160, 90) if aspect == "16:9" else (90, 160)
    cfg = StaticRenderConfig(out_width=w, out_height=h, preview=preview, backend="cpu")
    dest = tmp_path / "out.mp4"
    result = render_sequence(plan, {source.source_id: source}, tools, dest, cfg, accept_derived=True)
    assert result.status == "succeeded", result.error
    _assert_marker(tools, dest, w, h, 2)


@requires_ffmpeg
@pytest.mark.parametrize("angle", ["90", "270", "45", "0.5"])
def test_refuse_incompatible_display_geometry_at_ingest(tmp_path, tools, angle):
    stored = _marker(tools, tmp_path / "stored.mp4", 90, 35)
    src = _remux(tools, stored, tmp_path / "rotated.mp4", "-display_rotation:v:0", angle)
    with pytest.raises(UnsupportedSourceError, match="display"):
        probe_source(src, tools, declared_projection="equirect")


@requires_ffmpeg
def test_output_rejects_vertical_mirror_even_when_rotation_is_zero(tmp_path, tools):
    stored = _marker(tools, tmp_path / "stored.mp4", 90, 35)
    src = _remux(tools, stored, tmp_path / "artifact.mp4", "-display_vflip:v:0")
    video, = run_ffprobe_json(tools, src)["streams"]
    assert video["side_data_list"][0]["rotation"] == 0
    with pytest.raises(ArtifactValidationError, match="display"):
        validate_output(src, tools, expected_width=640, expected_height=320,
                        expected_fps=F(2), expected_duration_s=1, expect_audio=False)


@requires_ffmpeg
def test_reopened_incompatible_source_never_reaches_proxy_or_render(tmp_path, tools, monkeypatch):
    stored = _marker(tools, tmp_path / "stored.mp4", 90, 35)
    src = _remux(tools, stored, tmp_path / "rotated.mp4", "-display_rotation:v:0", "90")
    # Older projects kept only the encoded dimensions. Simulate that
    # source record without changing the file or its content fingerprint.
    with monkeypatch.context() as old:
        old.setattr(probe, "probe_display_transform", lambda *args, **kwargs: False)
        source = probe_source(src, tools, declared_projection="equirect")
    plan = SequencePlan((_shot(source),), F(2), audio=False)
    cfg = StaticRenderConfig(out_width=160, out_height=90, preview=True, backend="cpu")
    dest = tmp_path / "out.mp4"
    result = render_sequence(plan, {source.source_id: source}, tools, dest, cfg,
                             on_ready=lambda: pytest.fail("unsupported source passed preflight"))
    assert result.status == "failed" and "display" in result.error
    assert not dest.exists()
    with pytest.raises(ExportError, match="display"):
        ensure_proxy(source, tools, Cache(tmp_path / "cache"))


@requires_ffmpeg
def test_mixed_preview_does_not_replay_legacy_mirrored_second_shot(tmp_path, tools):
    clean = _marker(tools, tmp_path / "normal.mp4", 90, 35)
    stored = _marker(tools, tmp_path / "stored.mp4", 90, -35)
    mirror = _remux(tools, stored, tmp_path / "mirror.mp4", "-display_vflip:v:0")
    first, second = [probe_source(p, tools, declared_projection="equirect") for p in (clean, mirror)]
    sources = {s.source_id: s for s in (first, second)}
    plan = SequencePlan((_shot(first), _shot(second)), F(2), audio=False)
    cfg = StaticRenderConfig(out_width=160, out_height=90, preview=True, backend="cpu")
    cache = Cache(tmp_path / "cache")
    # The first input had no matrix. A legacy preview can be structurally
    # valid with no rotation tags and yet show black for the second shot.
    legacy = _encode_gray_video(tools, tmp_path / "legacy.mp4",
                                [bytes([235]) * 14400] * 2 + [bytes(14400)] * 2, 160, 90, F(2))
    identity = tools.identity()
    keys = [normalized_key(source_fingerprint=s.content_fingerprint, source_projection=s.projection,
                           tool_identity=identity, kind="none", color=s.color.to_json(),
                           config={"space": "canonical-equirect-mono",
                                   "stabilization_provenance": s.stabilization_provenance})
            for s in sources.values()]
    key = render_key(normalized="|".join(keys), config_identity={
        **cfg.identity(), "pipeline": "sequence-v3", "sequence": plan.to_json(),
    })
    cache.put_atomic(key, meta={"kind": "render-manifest"},
                     payload_writer=lambda path: shutil.copyfile(legacy, path))
    for name, hit in (("fresh.mp4", False), ("repeat.mp4", True)):
        dest = tmp_path / name
        result = render_sequence(plan, sources, tools, dest, cfg, cache=cache)
        assert result.status == "succeeded", result.error
        assert any(name == "cache-hit" for name, _ in result.events) == hit
        _assert_marker(tools, dest, 160, 90, 4)
    assert cache.has(key)


@requires_ffmpeg
@pytest.mark.parametrize("also_in_container", [False, True])
def test_frame_only_or_repeated_orientation_stops_before_editing(tmp_path, tools, also_in_container):
    stored = _marker(tools, tmp_path / "stored.mp4", 90, -35)
    src = tmp_path / "orientation.mp4"
    options = ["-display_vflip:v:0"] if also_in_container else []
    result = run_ffmpeg(tools, [*options, "-i", str(stored), "-c", "copy", "-bsf:v",
                                "h264_metadata=display_orientation=insert:flip=vertical", str(src)])
    assert result.returncode == 0, result.stderr
    # A frame-only marker need not survive a seek. Applying it twice
    # together with the stream transform is ambiguous even at time zero.
    with pytest.raises(UnsupportedSourceError, match="display"):
        probe_source(src, tools, declared_projection="equirect")


def _limit_display_fields(tools, patch, fields, *, level="frame", outputs_only=False):
    """Run real ffprobe, requesting only part of its display side data."""
    argv = type(tools).ffprobe_argv

    def limited(self, *args):
        if outputs_only and "-show_format" not in args:
            return argv(self, *args)
        prefix = f"{level}_side_data="
        return argv(self, *(arg.replace(prefix + "side_data_type,displaymatrix,rotation,", prefix + fields)
                            for arg in args))

    patch.setattr(type(tools), "ffprobe_argv", limited)


@requires_ffmpeg
@pytest.mark.parametrize("where,fields", [
    ("stream", "side_data_type,"), ("frame", "side_data_type,"), ("frame", "side_data_type,displaymatrix,"),
    ("master", "side_data_type,"), ("stream", ""), ("frame", ""), ("master", ""),
])
def test_missing_display_fields_are_inconclusive(tools, tmp_path, monkeypatch, where, fields):
    from vibecut.analysis.errors import ExtractionError
    from vibecut.analysis.extract import probe_asset_timing

    message = "incomplete display matrix" if fields else "incomplete display side data"
    raw = _marker(tools, tmp_path / "input.mp4", 90, 45)
    path = tmp_path / "mirror.mp4"
    if where == "stream":
        _remux(tools, raw, path, "-display_vflip:v:0")
        _limit_display_fields(tools, monkeypatch, fields, level="stream")
    else:
        result = run_ffmpeg(tools, ["-i", str(raw), "-c", "copy", "-bsf:v",
                                    "h264_metadata=display_orientation=insert:flip=vertical", str(path)])
        assert result.returncode == 0, result.stderr
        _limit_display_fields(tools, monkeypatch, fields)
    if where == "master":
        with pytest.raises(ExtractionError, match=message) as exc:
            probe_asset_timing(tools, path, expected_fps=F(2), expected_frames=2)
        assert exc.value.stage == "asset-geometry"
    else:
        with pytest.raises(probe.ProbeError, match=message):
            probe_source(path, tools, declared_projection="equirect")


@requires_ffmpeg
@pytest.mark.parametrize("audio,transform", [(False, "mirror"), (True, "mirror"), (False, "crop")])
def test_transformed_cache_hit_fails_before_commit_and_can_retry(tools, tmp_path, audio, transform, monkeypatch):
    from conftest import make_tone_audio, mux_av

    src = _marker(tools, tmp_path / "source.mp4", 90, 45)
    if audio:
        tone = make_tone_audio(tools, tmp_path / "tone.m4a", seconds=1, onset_s=0.5)
        src = mux_av(tools, src, tone, tmp_path / "av.mp4", audio_offset_s=0)
    source = probe_source(src, tools, declared_projection="equirect")
    plan = SequencePlan((_shot(source),), F(2), audio=audio)
    cfg = StaticRenderConfig(out_width=160, out_height=90, preview=True, backend="cpu")
    cache = Cache(tmp_path / "cache")

    def preview(name):
        return render_sequence(plan, {source.source_id: source}, tools, name, cfg, cache=cache)

    original = tmp_path / "first.mp4"
    first = preview(original)
    assert first.status == "succeeded", first.error
    # AAC priming can put an audio packet before the first video packet.
    remuxed = tmp_path / "remuxed.mp4"
    flags = ["-bsf:v", "h264_metadata=display_orientation=insert:flip=vertical"] if transform == "mirror" else []
    res = run_ffmpeg(tools, ["-i", str(original), "-map", "0", "-c", "copy", *flags, str(remuxed)])
    assert res.returncode == 0, res.stderr
    bad = _aperture(remuxed, tmp_path / "cropped.mp4", 80, 90) if transform == "crop" else remuxed
    key = first.cache_key
    meta, _ = cache.get(key)
    cache.put_atomic(key, meta=meta, payload_writer=lambda path: shutil.copyfile(bad, path))
    dest = tmp_path / "retry.mp4"
    if transform == "mirror":
        # Neither an unlabelled record nor the type alone confirms the
        # transform. Don't publish it or evict an unverified generation.
        for fields in ("", "side_data_type,rotation," if audio else "side_data_type,"):
            with monkeypatch.context() as limited:
                _limit_display_fields(tools, limited, fields, outputs_only=True)
                attempt = preview(dest)
            assert attempt.status == "failed" and "incomplete display" in attempt.error
            assert "cache-hit" in dict(attempt.events) and "cache-corrupt" not in dict(attempt.events)
            assert not dest.exists() and cache.has(key)
    hit = preview(dest)
    assert hit.status == "failed" and "display" in hit.error
    events = [name for name, _ in hit.events]
    assert "cache-hit" in events and "cache-corrupt" in events and "committed" not in events
    assert not dest.exists() and not cache.has(key)
    assert preview(dest).status == "succeeded"
    assert decode_gray_frames(tools, dest, 160, 90) == decode_gray_frames(tools, original, 160, 90)


@requires_ffmpeg
@pytest.mark.parametrize("geometry", ["stretch", "crop", "offset", "overscan"])
def test_reject_invalid_geometry_on_ingest_reopen_and_output(tools, tmp_path, monkeypatch, geometry):
    from vibecut.analysis.errors import ExtractionError
    from vibecut.analysis.extract import probe_asset_timing

    stored = _marker(tools, tmp_path / "stored.mp4", 90, 35)
    if geometry == "crop":
        # Still 2:1 after the crop, but not the complete sphere.
        src = _aperture(stored, tmp_path / "cropped.mp4", 320, 160)
    elif geometry in ("offset", "overscan"):
        # Same 2:1 aspect. Either the origin moves inside one macroblock
        # or whole macroblocks disappear from the right and bottom.
        crop = ("crop_left=4:crop_right=4:crop_top=2:crop_bottom=2" if geometry == "offset"
                else "crop_right=320:crop_bottom=160")
        src = tmp_path / "cropped.mp4"
        res = run_ffmpeg(tools, ["-i", str(stored), "-c", "copy", "-bsf:v", "h264_metadata=" + crop, str(src)])
        assert res.returncode == 0, res.stderr
    else:
        src = tmp_path / "stretched.mp4"
        res = run_ffmpeg(tools, ["-i", str(stored), "-c", "copy", "-aspect", "4:1", str(src)])
        assert res.returncode == 0, res.stderr
    with pytest.raises(ExtractionError) as failure:
        probe_asset_timing(tools, src, expected_fps=F(2), expected_frames=2)
    assert failure.value.stage == "asset-geometry"
    with pytest.raises(UnsupportedSourceError, match="pixel"):
        probe_source(src, tools, declared_projection="equirect")
    with pytest.raises(ArtifactValidationError, match="pixel"):
        validate_output(src, tools, expected_width=640, expected_height=320,
                        expected_fps=F(2), expected_duration_s=1, expect_audio=False)

    with monkeypatch.context() as old:
        old.setattr(probe, "probe_display_transform", lambda *args, **kwargs: False)
        source = probe_source(src, tools, declared_projection="equirect")
    with pytest.raises(ExportError, match="pixel"):
        ensure_proxy(source, tools, Cache(tmp_path / "cache"))
    plan = SequencePlan((_shot(source),), F(2), audio=False)
    cfg = StaticRenderConfig(out_width=160, out_height=90, preview=True, backend="cpu")
    dest = tmp_path / "output.mp4"
    result = render_sequence(plan, {source.source_id: source}, tools, dest, cfg)
    assert result.status == "failed" and "pixel" in result.error
    assert not dest.exists()


@requires_ffmpeg
@pytest.mark.parametrize("timeout", [False, True])
def test_preflight_process_failure_records_a_failed_job(tools, tmp_path, monkeypatch, timeout):
    import json
    import subprocess

    from vibecut import cli
    from vibecut.core.proc import ProcessError
    from vibecut.core.project import Project

    src = _marker(tools, tmp_path / "source.mp4", 90, 35)
    source = probe_source(src, tools, declared_projection="equirect")
    project = Project.create(tmp_path / "project")
    project.add_source(source)
    project.save()
    plan = SequencePlan((_shot(source),), F(2), audio=False)
    draft = tmp_path / "draft.json"
    draft.write_text(json.dumps(plan.to_json()), encoding="utf-8")
    dest = tmp_path / "preview.mp4"
    real = type(tools).run

    def interrupt(self, argv, **kwargs):
        if "-show_frames" in argv:
            if timeout:
                raise subprocess.TimeoutExpired("ffprobe", 3)
            raise ProcessError("failed to assign child to job")
        return real(self, argv, **kwargs)

    monkeypatch.setattr(type(tools), "run", interrupt)
    assert cli.main(["render-sequence", str(project.path.parent), str(draft), str(dest),
                     "--preview", "--cpu"]) == 4
    reopened = Project.load(project.path)
    assert [job.status for job in reopened.jobs] == ["queued", "running", "failed"]
    assert not dest.exists()


@requires_ffmpeg
@pytest.mark.parametrize("bad", [
    "mirror", "frame", "stretch", "flat", "codec-crop", "edge-crop", "resized",
    "other-key", "other-source", "loose", "unpublished",
])
def test_reopened_proxy_cannot_change_the_analysis_or_tracking_view(tools, tmp_path, bad):
    from dataclasses import replace

    from vibecut.analysis import AnalysisConfig, analyze, parse_focus
    from vibecut.analysis.errors import ExtractionError
    from vibecut.analysis.views import ViewSpec
    from vibecut.director.service import track_subject

    source = probe_source(_marker(tools, tmp_path / "source.mp4", 90, 35), tools,
                          declared_projection="equirect")
    cache = Cache(tmp_path / "cache")
    proxy = ensure_proxy(source, tools, cache, width=320, height=160)
    path = tmp_path / "substitute.mp4"
    if bad in ("other-key", "other-source"):
        other = probe_source(_marker(tools, tmp_path / "other.mp4", -90, 0), tools,
                             declared_projection="equirect")
        alt = ensure_proxy(other, tools, cache, width=160, height=80)
        path = alt.path
        if bad == "other-source":
            proxy = replace(proxy, asset_id=alt.asset_id)
    elif bad == "loose":
        _encode_gray_video(tools, path, [bytes(160 * 80)] * 2, 160, 80, F(2))
    elif bad == "unpublished":
        # A filename from the same family does not make a temporary
        # generation the file committed by the producer.
        path = Path(proxy.path).with_name(Path(proxy.path).name.split(".")[0] + ".payload-unpublished.bin")
        shutil.copyfile(proxy.path, path)
    elif bad == "flat":
        _encode_gray_video(tools, path, [bytes(320 * 180)] * 2, 320, 180, F(2))
    elif bad == "resized":
        # Even a complete 2:1 substitute can disagree with the registered
        # proxy size. Keep the original synthetic producer manifest.
        _encode_gray_video(tools, path, [bytes(160 * 80)] * 2, 160, 80, F(2))
    else:
        before = ["-display_hflip:v:0"] if bad == "mirror" else []
        crop = "h264_metadata=crop_left=64:crop_right=96:crop_top=40:crop_bottom=40"
        after = {"mirror": [], "stretch": ["-aspect", "4:1"], "codec-crop": ["-bsf:v", crop],
                 "edge-crop": ["-bsf:v", "h264_metadata=crop_right=12:crop_bottom=6"],
                 "frame": ["-bsf:v", "h264_metadata=display_orientation=insert:flip=vertical"]}[bad]
        result = run_ffmpeg(tools, [*before, "-i", proxy.path, "-c", "copy", *after, str(path)])
        assert result.returncode == 0, result.stderr
    if bad in ("mirror", "frame", "stretch", "flat", "codec-crop", "edge-crop", "resized"):
        # Exercise geometry with the original published path and record intact.
        shutil.copyfile(path, proxy.path)
        path = proxy.path
    asset = replace(proxy, path=str(path))

    class NoModel:
        def get_json(self, *args, **kwargs):
            pytest.fail("invalid proxy reached the model")

    report = analyze(source, asset, tools, cache, AnalysisConfig(samples=1), parse_focus("看风景"),
                     transport=NoModel())
    assert report.status == "failed" and report.plan is None
    assert report.diagnostics[0]["stage"] == "asset-geometry"
    assert not report.candidates and not report.observations and not report.metering.requests
    with pytest.raises(ExtractionError) as failure:
        track_subject(source, asset, tools, start=F(0), end=F(1),
                      view=ViewSpec("high", 90, 35, width=192, height=108), seed_bbox=(0.4, 0.4, 0.6, 0.6))
    assert failure.value.stage == "asset-geometry"


@requires_ffmpeg
def test_leading_audio_does_not_hide_the_canonical_picture(tools, tmp_path):
    from conftest import make_tone_audio
    from vibecut.analysis.errors import ExtractionError
    from vibecut.analysis.extract import probe_asset_timing

    # The first packets are all AAC. Video is stream 1, half a second
    # after the container origin. Preserve both clocks when reading it.
    video = make_marker_equirect(tools, tmp_path / "marker.mp4", yaw_deg=-90, pitch_deg=0,
                                 span_deg=12, fps=F(10), frames=15)
    audio = make_tone_audio(tools, tmp_path / "tone.m4a", seconds=2, onset_s=1)
    master = tmp_path / "master.mp4"
    result = run_ffmpeg(tools, ["-i", str(audio), "-itsoffset", "0.5", "-i", str(video),
                                "-map", "0:a", "-map", "1:v", "-c", "copy", str(master)])
    assert result.returncode == 0, result.stderr

    def timing(path):
        return probe_asset_timing(tools, path, expected_fps=F(10), expected_frames=15)

    checked = timing(master)
    assert checked.timeline_origin == 0
    assert checked.first_pts * checked.time_base == F(1, 2)
    for variant, flags in [
        ("mirrored", ["-bsf:v", "h264_metadata=display_orientation=insert:flip=vertical"]),
        ("two-videos", ["-map", "0:v"]),
    ]:
        other = tmp_path / f"{variant}.mp4"
        result = run_ffmpeg(tools, ["-i", str(master), "-map", "0", "-c", "copy", *flags, str(other)])
        assert result.returncode == 0, result.stderr
        with pytest.raises(ExtractionError) as failure:
            timing(other)
        assert failure.value.stage == "asset-geometry"


def test_only_complete_zero_crop_is_a_noop():
    side = dict(side_data_type="Frame Cropping", crop_left=0, crop_right=0, crop_top=0, crop_bottom=0)
    assert probe._display_axes({"side_data_list": [side]}) is None
    del side["crop_bottom"]
    with pytest.raises(probe.ProbeError, match="incomplete display crop"):
        probe._display_axes({"side_data_list": [side]})


@requires_ffmpeg
def test_encoder_padding_keeps_the_whole_panorama(tools, tmp_path):
    from vibecut.analysis.extract import probe_asset_timing

    # AVC encodes these pictures as 656x336, padding on the right and below.
    src = make_marker_equirect(tools, tmp_path / "padded.mp4", width=644, height=322,
                               yaw_deg=90, pitch_deg=0, frames=2, fps=F(2))
    source = probe_source(src, tools, declared_projection="equirect")
    assert (source.video.width, source.video.height) == (644, 322)
    proxy = ensure_proxy(source, tools, Cache(tmp_path / "cache"), width=644, height=322)
    timing = probe_asset_timing(tools, proxy.path, expected_fps=F(2), expected_frames=2,
                                proxy=proxy)
    assert timing.first_pts == 0
    frames = decode_gray_frames(tools, proxy.path, 644, 322)
    assert len(frames) == 2 and all(f[161 * 644 + 483] > 160 for f in frames)


def _hevc_marker(tools, tmp_path, width, ctu, minimum):
    raw = make_marker_equirect(tools, tmp_path / "input.mp4", width=width, height=width // 2,
                                yaw_deg=90, pitch_deg=0, span_deg=12, frames=3, fps=F(2))
    src = tmp_path / "panorama.mp4"
    result = run_ffmpeg(tools, [
        "-i", str(raw), "-c:v", "libx265", "-preset", "ultrafast", "-tag:v", "hvc1",
        "-x265-params", f"ctu={ctu}:min-cu-size={minimum}:pools=1:frame-threads=1", str(src),
    ])
    assert result.returncode == 0, result.stderr
    return src


@requires_ffmpeg
@pytest.mark.parametrize("ctu, right", [(16, 16), (16, 32), (32, 32)])
def test_hevc_crop_loses_whole_coding_trees(tools, tmp_path, ctu, right):
    from vibecut.analysis.errors import ExtractionError
    from vibecut.analysis.extract import probe_asset_timing

    # Both dimensions still describe a 2:1 panorama. Using a fixed 64-pixel
    # threshold would accept the missing columns and shift the +90° view.
    full = _hevc_marker(tools, tmp_path, 960, ctu, 8)
    cropped = tmp_path / "cropped.mp4"
    result = run_ffmpeg(tools, [
        "-i", str(full), "-c:v", "copy", "-bsf:v",
        f"hevc_metadata=crop_right={right}:crop_bottom={right // 2}", str(cropped),
    ])
    assert result.returncode == 0, result.stderr
    with pytest.raises(UnsupportedSourceError, match="crop"):
        probe_source(cropped, tools, declared_projection="equirect")
    with pytest.raises(ExtractionError) as failure:
        probe_asset_timing(tools, cropped, expected_fps=F(2), expected_frames=3)
    assert failure.value.stage == "asset-geometry"


@requires_ffmpeg
@pytest.mark.parametrize("ctu, minimum", [(16, 8), (32, 16), (64, 32)])
def test_hevc_encoder_padding_preserves_the_visible_view(tools, tmp_path, ctu, minimum):
    from vibecut.analysis.extract import probe_asset_timing

    # The 32-pixel minimum produces a coded 928x480 for the same 900x450
    # image. Rejecting *all* padding over 15 pixels breaks this input.
    full = _hevc_marker(tools, tmp_path, 900, ctu, minimum)
    source = probe_source(full, tools, declared_projection="equirect")
    assert (source.video.width, source.video.height) == (900, 450)
    timing = probe_asset_timing(tools, full, expected_fps=F(2), expected_frames=3)
    assert timing.first_pts == 0
    frames = decode_gray_frames(tools, full, 900, 450)
    assert len(frames) == 3 and all(f[225 * 900 + 675] > 160 for f in frames)


@requires_ffmpeg
def test_hevc_large_margin_requires_complete_header_evidence(tools, tmp_path, monkeypatch):
    from dataclasses import replace

    src = _hevc_marker(tools, tmp_path, 900, 64, 32)
    run = probe.run_bounded
    trace = None

    def capture(argv, **kwargs):
        nonlocal trace
        result = run(argv, **kwargs)
        if "trace_headers" in argv:
            trace = result
        return result

    monkeypatch.setattr(probe, "run_bounded", capture)
    assert not probe.probe_display_transform(src, tools, 0, timeout_s=10, cancel_event=None)
    assert trace is not None
    for failure, error in [
        (replace(trace, pipes_drained=False), probe.ProbeError),
        (replace(trace, stderr_tail=b""), probe.ProbeError),
        (replace(trace, stderr_tail=trace.stderr_tail + trace.stderr_tail.replace(
            b"log2_diff_max_min_luma_coding_block_size", b"unknown")), probe.ProbeError),
        (replace(trace, timed_out=True), probe.ProbeTimeoutError),
        (replace(trace, cancelled=True), probe.ProbeCancelledError),
    ]:
        monkeypatch.setattr(probe, "run_bounded", lambda *a, **kw: failure)
        with pytest.raises(error):
            probe.probe_display_transform(src, tools, 0, timeout_s=10, cancel_event=None)


@requires_ffmpeg
def test_missing_codec_does_not_establish_a_display_crop(tools, tmp_path, monkeypatch):
    raw = make_marker_equirect(tools, tmp_path / "input.mp4", width=712, height=356,
                                yaw_deg=90, pitch_deg=0, span_deg=12, frames=4, fps=F(4))
    src = tmp_path / "padded.mp4"
    result = run_ffmpeg(tools, ["-i", str(raw), "-c:v", "libx264", "-x264-params",
                                "fake-interlaced=1", str(src)])
    assert result.returncode == 0, result.stderr
    argv = type(tools).ffprobe_argv

    def missing_codec(self, *args):
        return argv(self, *(s.replace("codec_type,codec_name,width", "codec_type,width") for s in args))

    monkeypatch.setattr(type(tools), "ffprobe_argv", missing_codec)
    with pytest.raises(probe.ProbeIncompleteError, match="codec"):
        probe_source(src, tools, declared_projection="equirect")


@requires_ffmpeg
@pytest.mark.parametrize("coding", ["fake-interlaced", "tff", "bff", "crop"])
def test_avc_bottom_margin_uses_the_encoded_row_height(tools, tmp_path, coding):
    from vibecut.analysis.errors import ExtractionError
    from vibecut.analysis.extract import probe_asset_timing

    # The fake-interlaced picture and the cropped progressive picture
    # both report progressive, coded 720x384, displayed 712x356.
    cropped = coding == "crop"
    raw = make_marker_equirect(tools, tmp_path / "input.mp4", width=720 if cropped else 712,
                                height=384 if cropped else 356, yaw_deg=90, pitch_deg=0,
                                span_deg=12, frames=4, fps=F(4))
    src = tmp_path / "panorama.mp4"
    options = (["-c:v", "copy", "-bsf:v", "h264_metadata=crop_right=8:crop_bottom=28"]
               if cropped else ["-c:v", "libx264", "-x264-params", f"{coding}=1"])
    result = run_ffmpeg(tools, ["-i", str(raw), *options, str(src)])
    assert result.returncode == 0, result.stderr

    if cropped:
        with pytest.raises(UnsupportedSourceError, match="crop"):
            probe_source(src, tools, declared_projection="equirect")
        with pytest.raises(ExtractionError) as failure:
            probe_asset_timing(tools, src, expected_fps=F(4), expected_frames=4)
        assert failure.value.stage == "asset-geometry"
        return

    source = probe_source(src, tools, declared_projection="equirect")
    assert (source.video.width, source.video.height) == (712, 356)
    timing = probe_asset_timing(tools, src, expected_fps=F(4), expected_frames=4)
    assert timing.first_pts == 0
    frames = decode_gray_frames(tools, src, 712, 356)
    assert len(frames) == 4 and all(f[178 * 712 + 534] > 160 for f in frames)


@requires_ffmpeg
@pytest.mark.parametrize("where", ["source", "master", "cached-output"])
def test_incomplete_display_probe_cannot_approve_media(tools, tmp_path, monkeypatch, where):
    from dataclasses import replace

    from vibecut.analysis.errors import ExtractionError
    from vibecut.analysis.extract import probe_asset_timing

    src = _marker(tools, tmp_path / "source.mp4", 90, 35)
    run = type(tools).run

    def incomplete(self, argv, **kwargs):
        result = run(self, argv, **kwargs)
        if "-show_frames" in argv and (where != "cached-output" or "-show_format" in argv):
            assert result.returncode == 0 and result.stdout_tail and not result.stderr_tail
            return replace(result, pipes_drained=False)
        return result

    if where == "source":
        monkeypatch.setattr(type(tools), "run", incomplete)
        with pytest.raises(probe.ProbeError, match="incomplete"):
            probe_source(src, tools, declared_projection="equirect")
        return
    if where == "master":
        monkeypatch.setattr(type(tools), "run", incomplete)
        with pytest.raises(ExtractionError, match="incomplete"):
            probe_asset_timing(tools, src, expected_fps=F(2), expected_frames=2)
        return

    source = probe_source(src, tools, declared_projection="equirect")
    plan = SequencePlan((_shot(source),), F(2), audio=False)
    cfg = StaticRenderConfig(out_width=160, out_height=90, preview=True, backend="cpu")
    cache = Cache(tmp_path / "cache")

    def preview(name):
        return render_sequence(plan, {source.source_id: source}, tools, name, cfg, cache=cache)

    first = preview(tmp_path / "first.mp4")
    assert first.status == "succeeded", first.error
    dest = tmp_path / "retry.mp4"
    with monkeypatch.context() as active:
        active.setattr(type(tools), "run", incomplete)
        hit = preview(dest)
    assert hit.status == "failed" and "incomplete" in hit.error
    assert "cache-hit" in dict(hit.events)
    assert not dest.exists() and cache.has(first.cache_key)
    retry = preview(dest)
    assert retry.status == "succeeded" and "cache-hit" in dict(retry.events)
    _assert_marker(tools, dest, 160, 90, 2)


@requires_ffmpeg
@pytest.mark.parametrize("field,reason", [
    ("crop_bottom", "codec crop offsets"), ("height", "uncropped frame dimensions"),
])
def test_missing_coded_window_explains_unverified_geometry(tools, tmp_path, monkeypatch, field, reason):
    from vibecut.analysis.errors import ExtractionError
    from vibecut.analysis.extract import probe_asset_timing

    path = _marker(tools, tmp_path / "scene.mp4", 90, 45)
    argv = type(tools).ffprobe_argv

    def partial_frame(self, *args):
        reduced = ",".join(name for name in probe._DISPLAY_FRAME_FIELDS.split(",") if name != field)
        return argv(self, *(arg.replace("frame=" + probe._DISPLAY_FRAME_FIELDS, "frame=" + reduced)
                            for arg in args))

    monkeypatch.setattr(type(tools), "ffprobe_argv", partial_frame)
    with pytest.raises(ExtractionError, match=reason) as err:
        probe_asset_timing(tools, path, expected_fps=F(2), expected_frames=2)
    assert err.value.stage == "asset-geometry"
    with pytest.raises(probe.ProbeIncompleteError, match=reason):
        probe_source(path, tools, declared_projection="equirect")


def test_side_data_type_distinguishes_unrelated_sei_from_an_unidentified_record():
    sei = {"side_data_type": "H.26[45] User Data Unregistered SEI message"}
    assert probe._display_axes({"side_data_list": [sei]}) is None
    for name in (None, "", "  ", 0):
        with pytest.raises(probe.ProbeIncompleteError, match="incomplete display side data"):
            probe._display_axes({"side_data_list": [sei, {"side_data_type": name}]})


@requires_ffmpeg
@pytest.mark.parametrize("metadata,reason", [
    (None, None),
    ("crop_bottom=0:crop_top=6", "display crop"),
    ("display_orientation=insert:flip=vertical", "frame-level display"),
])
def test_preroll_does_not_hide_the_coded_panorama(tools, tmp_path, metadata, reason):
    # The first keyframe is needed to decode the other pictures but the
    # edit list discards it. All three files report the same 628x314 view.
    raw = make_marker_equirect(tools, tmp_path / "raw.mp4", width=628, height=314,
                               fps=F(8), frames=12, yaw_deg=90, pitch_deg=0, span_deg=3)
    src = tmp_path / "cut.mp4"
    bsf = ["-bsf:v", "h264_metadata=" + metadata] if metadata else []
    result = run_ffmpeg(tools, ["-ss", "0.125", "-i", str(raw), "-c", "copy", *bsf, str(src)])
    assert result.returncode == 0, result.stderr
    if reason:
        with pytest.raises(UnsupportedSourceError, match=reason):
            probe_source(src, tools, declared_projection="equirect")
        return

    source = probe_source(src, tools, declared_projection="equirect")
    assert (source.video.width, source.video.height) == (628, 314)
    assert source.video.first_frame_seconds() == source.timeline_origin == 0
    assert (source.video.fps, source.video.nb_frames) == (F(8), 11)
    proxy = ensure_proxy(source, tools, Cache(tmp_path / "cache"), width=628, height=314)
    frames = decode_gray_frames(tools, proxy.path, 628, 314)
    assert len(frames) == 11 and all(f[157 * 628 + 471] > 160 for f in frames)


@requires_ffmpeg
def test_no_picture_cannot_prove_a_coded_margin_is_padding(tools, tmp_path, monkeypatch):
    path = make_marker_equirect(tools, tmp_path / "padded.mp4", width=628, height=314,
                                fps=F(8), frames=12, yaw_deg=90, pitch_deg=0)
    read = probe._ffprobe_json

    def no_picture(*args, **kwargs):
        report = read(*args, **kwargs)
        report["frames"] = []
        return report

    monkeypatch.setattr(probe, "_ffprobe_json", no_picture)
    with pytest.raises(probe.ProbeIncompleteError, match="source frame"):
        probe_source(path, tools, declared_projection="equirect")


@requires_ffmpeg
@pytest.mark.parametrize("repeat", [False, True])
def test_preroll_must_not_repeat_the_container_matrix(tools, tmp_path, repeat):
    raw = make_marker_equirect(tools, tmp_path / "raw.mp4", yaw_deg=90, pitch_deg=-35,
                               fps=F(8), frames=16, span_deg=12)
    bsf = ["-bsf:v", "h264_metadata=display_orientation=insert:flip=vertical"] if repeat else []
    src = tmp_path / "mirrored.mp4"
    result = run_ffmpeg(tools, [
        "-ss", "0.125", "-display_vflip:v:0", "-i", str(raw), "-c", "copy", *bsf, str(src),
    ])
    assert result.returncode == 0, result.stderr
    if repeat:
        with pytest.raises(UnsupportedSourceError, match="frame-level display"):
            probe_source(src, tools, declared_projection="equirect")
        return

    source = probe_source(src, tools, declared_projection="equirect")
    assert (source.video.first_frame_seconds(), source.video.nb_frames) == (0, 15)


def _edited_gops(tools, tmp_path, orientations, *, skip=9):
    """Skip one whole GOP and decode the next keyframe only as preroll."""
    import struct

    raw = make_marker_equirect(tools, tmp_path / "raw.mp4", width=960, height=480,
                               yaw_deg=90, pitch_deg=-55, span_deg=14, fps=F(8), frames=8)
    # P = plain, M = a vertical display mirror on that GOP's keyframe.
    gops = {}
    for name in set(orientations):
        extra = ["-bsf:v", "h264_metadata=display_orientation=insert:flip=vertical"] if name == "M" else []
        res = run_ffmpeg(tools, [
            "-i", str(raw), "-c:v", "libx264", "-g", "8", "-bf", "0", *extra, "-f", "h264", "-",
        ])
        assert res.returncode == 0 and res.stdout, res.stderr
        gops[name] = res.stdout

    src = tmp_path / (orientations + ".mp4")
    res = run_ffmpeg(tools, [
        "-framerate", "8", "-f", "h264", "-i", "-", "-c", "copy", str(src),
    ], stdin_data=b"".join(gops[name] for name in orientations))
    assert res.returncode == 0, res.stderr

    # Change only the version-0 edit and its durations. Re-encoding or
    # remuxing a cut would remove the very first GOP from the file.
    movie = bytearray(src.read_bytes())
    mvhd, mdhd, tkhd, elst = (movie.index(name) for name in (b"mvhd", b"mdhd", b"tkhd", b"elst"))
    assert all(movie[pos + 4] == 0 for pos in (mvhd, mdhd, tkhd, elst))
    movie_scale, = struct.unpack_from(">I", movie, mvhd + 16)
    media_scale, = struct.unpack_from(">I", movie, mdhd + 16)
    assert movie_scale % 8 == media_scale % 8 == 0
    duration = (8 * len(orientations) - skip) * movie_scale // 8
    struct.pack_into(">I", movie, mvhd + 20, duration)
    struct.pack_into(">I", movie, tkhd + 24, duration)
    struct.pack_into(">Ii", movie, elst + 12, duration, skip * media_scale // 8)
    src.write_bytes(movie)
    return src


@requires_ffmpeg
@pytest.mark.parametrize("orientations", ["MPPPP", "PMMMM"])
def test_source_uses_the_edited_preroll_not_the_first_gop(tools, tmp_path, orientations):
    src = _edited_gops(tools, tmp_path, orientations)
    if orientations == "PMMMM":
        with pytest.raises(UnsupportedSourceError, match="frame-level display"):
            probe_source(src, tools, declared_projection="equirect")
        return

    source = probe_source(src, tools, declared_projection="equirect")
    assert (source.video.first_frame_seconds(), source.video.nb_frames) == (0, 31)


@requires_ffmpeg
@pytest.mark.parametrize("orientations", ["MPPPP", "PMMMM"])
@pytest.mark.parametrize("skip", [9, 14])
def test_normalized_video_checks_preroll_with_or_without_visible_frames(tools, tmp_path, orientations, skip):
    from vibecut.analysis.errors import ExtractionError
    from vibecut.analysis.extract import probe_asset_timing

    # Skip an entire GOP, then one or six frames. In the latter case
    # all four video packets in the geometry probe are decoder preroll.
    src = _edited_gops(tools, tmp_path, orientations, skip=skip)
    count = 40 - skip
    if orientations == "PMMMM":
        with pytest.raises(ExtractionError, match="display transform") as err:
            probe_asset_timing(tools, src, expected_fps=F(8), expected_frames=count)
        assert err.value.stage == "asset-geometry"
        return

    timing = probe_asset_timing(tools, src, expected_fps=F(8), expected_frames=count)
    assert timing.first_pts == timing.timeline_origin == 0


@requires_ffmpeg
@pytest.mark.parametrize("seconds,mirror,reason", [
    ("0.125", True, "display"),
    ("0.125", False, "frame count"),
    ("0.750", False, "duration"),
])
def test_preroll_in_cached_preview_is_not_published(tools, tmp_path, monkeypatch, seconds, mirror, reason):
    src = make_marker_equirect(tools, tmp_path / "panorama.mp4", yaw_deg=90, pitch_deg=35,
                               fps=F(8), frames=8)
    source = probe_source(src, tools, declared_projection="equirect")
    plan = SequencePlan((_shot(source),), F(8), audio=False)
    cfg = StaticRenderConfig(out_width=160, out_height=90, preview=True, backend="cpu")
    cache = Cache(tmp_path / "cache")

    def preview(name):
        return render_sequence(plan, {source.source_id: source}, tools, name, cfg, cache=cache)

    original = tmp_path / "first.mp4"
    first = preview(original)
    assert first.status == "succeeded", first.error
    # A copy cut keeps eight encoded samples. For the longer edit the
    # first four packets are all preroll, with only two pictures left.
    bad = tmp_path / "bad.mp4"
    bsf = ["-bsf:v", "h264_metadata=display_orientation=insert:flip=vertical"] if mirror else []
    result = run_ffmpeg(tools, ["-ss", seconds, "-i", str(original), "-c", "copy", *bsf, str(bad)])
    assert result.returncode == 0, result.stderr
    meta, _ = cache.get(first.cache_key)
    cache.put_atomic(first.cache_key, meta=meta, payload_writer=lambda p: shutil.copyfile(bad, p))
    dest = tmp_path / "retry.mp4"
    if mirror:
        from dataclasses import replace

        run = type(tools).run
        packets = []

        def incomplete(self, argv, **kwargs):
            res = run(self, argv, **kwargs)
            if "h264_mp4toannexb" in argv:
                packets.append(Path(argv[-1]))
                return replace(res, pipes_drained=False)
            return res

        with monkeypatch.context() as limited:
            limited.setattr(type(tools), "run", incomplete)
            attempt = preview(dest)
        assert attempt.status == "failed" and "cache-corrupt" not in dict(attempt.events)
        assert packets and all(not path.exists() for path in packets)
        assert cache.has(first.cache_key) and not dest.exists()

    hit = preview(dest)
    assert hit.status == "failed" and reason in hit.error
    assert "cache-corrupt" in dict(hit.events) and not dest.exists()
    assert preview(dest).status == "succeeded"
    assert decode_gray_frames(tools, dest, 160, 90) == decode_gray_frames(tools, original, 160, 90)
