"""The vertical preview, saved shot and offline recut use one actual camera."""
import pytest

from analysis_offline_server import OfflineLM
from conftest import (audio_onset_seconds, make_marker_equirect, make_tone_audio, mux_av,
                      requires_ffmpeg, run_ffprobe_json)
from test_analysis_service import fill_observe_script
from test_autocut import focus_args, recommend, run
from test_recut import center_pixels

from vibecut import cli
from vibecut.core.project import PROJECT_FILENAME, Project


@pytest.mark.parametrize("command,flags", [
    ("autocut", ("--focus", "风景")), ("render-sequence", ("--from-analysis",)),
    ("render-sequence", ("--aspect", "9:16")),
])
def test_framing_options_require_a_new_portrait_before_any_work(tmp_path, monkeypatch, capsys, command, flags):
    monkeypatch.setattr(cli, "_resolve_tools", lambda: pytest.fail("resolved tools"))
    project = tmp_path / "untouched"
    assert run(command, project, "input", "out.mp4", "--portrait-framing", "wide", *flags) == 2
    message = capsys.readouterr().err
    assert "--portrait-framing" in message and "9:16" in message
    assert not project.exists()


@requires_ffmpeg
def test_portrait_preview_saves_actual_view_and_can_reopen_without_measurement(
        tools, tmp_path, monkeypatch, capsys):
    import _thread

    from vibecut.analysis import portrait_checks
    from vibecut.analysis.errors import ExtractionError

    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    pano = make_marker_equirect(tools, tmp_path / "pano.mp4", yaw_deg=-54, pitch_deg=0, span_deg=5, frames=120)
    tone = make_tone_audio(tools, tmp_path / "tone.m4a", seconds=4, onset_s=2.5)
    source = mux_av(tools, pano, tone, tmp_path / "source.mp4", audio_offset_s=0)
    root = tmp_path / "trip"
    project = root / PROJECT_FILENAME
    preview = root / "preview.mp4"
    draft = preview.with_suffix(".analysis.json")
    lm = OfflineLM().start()
    try:
        fill_observe_script(lm, 2)
        recommend(lm)
        assert run("autocut", root, source, preview, "--aspect", "9:16", *focus_args(lm)) == 0
        assert [c["images"] for c in lm.chat_calls] == [8, 6, 8, 6, 0]
    finally:
        lm.stop()

    report = capsys.readouterr().out
    assert "侧边" in report and "--portrait-framing center" in report
    saved = Project.load(project)
    job, = saved.sequences
    sequence = saved.sequences[job]
    first, second = sequence.clips
    assert first.path.camera.provenance == "derived"
    assert all(view.yaw_deg == pytest.approx(-54, abs=1) for _, view in first.path.camera.keys)
    assert second.path.camera.keys[0][1].yaw_deg == 90
    pixels = center_pixels(tools, preview)
    assert len(pixels) == 120 and min(pixels[:60]) > 200 and max(pixels[60:]) < 40
    assert audio_onset_seconds(tools, preview) == pytest.approx(2.5, abs=0.04)
    original = draft.read_bytes()

    def replay(path, *options):
        return run("render-sequence", root, draft, path, "--from-analysis", "--preview", "--cpu",
                   "--aspect", "9:16", *options)

    centred = root / "center.mp4"
    assert replay(centred, "--portrait-framing", "center") == 0
    assert "cache-hit:" not in capsys.readouterr().out
    assert max(center_pixels(tools, centred)) < 40
    state = Project.load(project)
    old = state.sequences[state.jobs[-1].job_id]
    assert old.clips[0].path.camera.keys[0][1].yaw_deg == -90
    assert [(c.cut_in_rel, c.cut_out_rel) for c in old.clips] == [(c.cut_in_rel, c.cut_out_rel) for c in sequence.clips]
    assert replay(root / "again.mp4") == 0
    assert "cache-hit:" in capsys.readouterr().out
    state = Project.load(project)
    assert state.sequences[state.jobs[-1].job_id] == sequence

    attempts = []

    def stop(*args, **options):
        attempts.append(options["mode"])
        _thread.interrupt_main()
        assert options["cancel_event"].is_set()
        raise ExtractionError("measurement interrupted")

    monkeypatch.setattr(portrait_checks, "portrait_camera", stop)
    before = project.read_bytes()
    interrupted = root / "interrupted.mp4"
    assert replay(interrupted, "--portrait-framing", "motion") == 4
    assert "cancelled" in capsys.readouterr().err
    assert project.read_bytes() == before and not interrupted.exists()
    # Approval and export use the saved camera. Never re-evaluate a version.
    final = root / "confirmed.mp4"
    assert run("recut", root, job, final, "--cpu") == 2
    assert not final.exists()
    assert run("recut", root, job, final, "--cpu", "--accept-derived") == 0
    assert attempts == ["motion"]
    video, audio = run_ffprobe_json(tools, final)["streams"]
    assert (video["width"], video["height"], int(video["nb_frames"])) == (1080, 1920, 120)
    assert audio["codec_name"] == "aac" and audio_onset_seconds(tools, final) == pytest.approx(2.5, abs=0.04)
    assert min(center_pixels(tools, final)[:60]) > 200
    current = Project.load(project)
    assert current.sequences[job] == current.sequences[current.jobs[-1].job_id] == sequence
    assert draft.read_bytes() == original


@pytest.mark.parametrize("fault", ["source", "different-input", "collision", "cancel"])
def test_changed_inputs_during_framing_never_register_a_camera(tmp_path, monkeypatch, fault):
    from dataclasses import replace
    from fractions import Fraction
    from threading import Event

    from test_analysis_portrait_checks import shot
    from test_contracts import make_source
    from vibecut.analysis import portrait_checks
    from vibecut.analysis.edge_inputs import EdgeInputs
    from vibecut.analysis.errors import SourceUnavailableError
    from vibecut.core.sequence import SequencePlan
    from vibecut.media import probe
    from vibecut.render import static

    media = tmp_path / "source.mp4"
    media.write_bytes(b"synthetic source")
    output = tmp_path / "new.mp4"
    source = replace(make_source(), path=str(media))
    clip = shot(source)
    plan = SequencePlan((clip,), Fraction(30), "9:16", audio=False)
    stop = Event()
    opened = []
    monkeypatch.setattr(static, "probe_display_transform", lambda *a, **kw: None)
    def validate(stream, **options):
        return source.content_fingerprint if stream.read() == b"synthetic source" else "unregistered"

    monkeypatch.setattr(probe, "stream_fingerprint", validate)
    if fault == "different-input":
        # A correct original at the path must not vouch for a different
        # open file used by a local measurement.
        other = tmp_path / "other.mp4"
        other.write_bytes(b"different pictures")
        rewind = EdgeInputs.rewind
        monkeypatch.setattr(EdgeInputs, "rewind", lambda self, path: rewind(self, other))

    def inspect(src, clip, fps, tools, inputs, **options):
        opened.append(inputs.rewind(src.path))
        if fault == "collision":
            with output.open("xb") as fh:
                fh.write(b"other application")
        elif fault == "cancel":
            stop.set()
        return replace(clip.path.camera.keys[0][1], yaw_deg=-54), "side"

    def changed(self):
        raise SourceUnavailableError("source changed")

    monkeypatch.setattr(portrait_checks, "portrait_camera", inspect)
    if fault == "source":
        monkeypatch.setattr(EdgeInputs, "verify", changed)

    request = static.PortraitRequest("auto", lambda *a: pytest.fail("registered an interrupted shot"))
    config = static.StaticRenderConfig(out_width=360, out_height=640, preview=True)
    result = static.render_static(plan, {source.source_id: source}, None, output, config,
                                  portrait=request, cancel_event=stop)
    if fault == "different-input":
        assert not opened and result.error.startswith("SourceChangedError")
        assert not output.exists()
        return
    assert len(opened) == 1 and opened[0].closed
    assert result.status == ("cancelled" if fault == "cancel" else "failed")
    if fault == "collision":
        assert output.read_bytes() == b"other application" and result.error.startswith("OutputExistsError")
    else:
        assert not output.exists()
    if fault == "source":
        assert result.error.startswith("SourceChangedError")
