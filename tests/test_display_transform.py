"""MP4 display coordinates on synthetic 2:1 panoramas."""

import shutil
from fractions import Fraction as F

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
    read = probe._ffprobe_json

    def old_reader(*args, **kwargs):
        data = read(*args, **kwargs)
        data["streams"][0].pop("side_data_list")
        data.pop("frames", None)
        return data

    with monkeypatch.context() as old:
        old.setattr(probe, "_ffprobe_json", old_reader)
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
