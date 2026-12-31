"""Interrupt a real, readiness-signalling child at the source, output or cache probe boundary."""

import subprocess
import sys
import threading
import time
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

import pytest
from conftest import expire_process_timeout_when_ready, make_marker_equirect, requires_ffmpeg

from vibecut.core.cache import Cache
from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView, EditPlan
from vibecut.core.sequence import BoundCameraPath, SequenceClip, SequencePlan
from vibecut.media.ffmpeg import FFmpegTools
from vibecut.media.probe import probe_source
import vibecut.render.static as renderer
from vibecut.render.dynamic import render_sequence
from vibecut.render.static import StaticRenderConfig, render_static

TIMEOUT_S = 6
BLOCK_S = 30  # how long the controlled child would sleep if it were never interrupted
KINDS = ("static", "preview")  # the shared export path serves both


def static_plan(source):
    end = F(source.video.nb_frames) / source.video.fps
    return EditPlan(schema_version=CONTRACT_VERSION, source_id=source.source_id, cut_in_rel=F(0), cut_out_rel=end,
                    project_fps=F(30), audio=False,
                    camera=CameraPath(schema_version=CONTRACT_VERSION, keys=((F(0), CameraView()),)))


def preview_plan(source):
    end = F(source.video.nb_frames) / source.video.fps
    camera = BoundCameraPath(source.source_id, "16:9",
                             CameraPath(CONTRACT_VERSION, ((F(0), CameraView()), (end, CameraView()))), ())
    return SequencePlan((SequenceClip(source.source_id, F(0), end, camera),), F(30), "16:9", False)


def config_for(kind):
    return StaticRenderConfig(out_width=320, out_height=180, preview=kind == "preview", timeout_s=TIMEOUT_S)


def export(kind, source, tools, out, config, **kwargs):
    if kind == "preview":  # the dynamic entry delegates to the same render_static transaction
        return render_sequence(preview_plan(source), {source.source_id: source}, tools, out, config, **kwargs)
    return render_static(static_plan(source), source, tools, out, config, **kwargs)


def blocking_probe(monkeypatch, ready, *, selector="-show_format"):
    """The selected ffprobe metadata run signals readiness, then blocks."""
    real = FFmpegTools.ffprobe_argv
    script = (f"from pathlib import Path; import time; ready = Path({str(ready)!r})\n"
              "tmp = ready.with_suffix('.tmp')\n"
              "tmp.write_text(str(time.monotonic()))\n"
              "tmp.replace(ready)\n"
              f"time.sleep({BLOCK_S})")

    def ffprobe_argv(self, *args):
        if selector in args:
            return (sys.executable, "-c", script)
        return real(self, *args)

    real_run = FFmpegTools.run
    results = []

    def record_probe(self, argv, **kwargs):
        result = real_run(self, argv, **kwargs)
        if tuple(argv) == (sys.executable, "-c", script):
            results.append(result)
        return result

    monkeypatch.setattr(FFmpegTools, "ffprobe_argv", ffprobe_argv)
    monkeypatch.setattr(FFmpegTools, "run", record_probe)
    return results


def owned_children(monkeypatch, ready, cancel_on_ready):
    """Every child the export spawns; in cancel mode the event is set once the blocked probe is ready."""
    children = []
    popen = subprocess.Popen

    def spawn(*args, **kwargs):
        child = popen(*args, **kwargs)
        children.append(child)
        poll = child.poll

        def ready_poll():
            if cancel_on_ready is not None and ready.exists():
                cancel_on_ready.set()  # the real blocked process has announced readiness
            return poll()

        child.poll = ready_poll
        return child

    monkeypatch.setattr(subprocess, "Popen", spawn)
    return children


def validation_calls(monkeypatch):
    """Record (path, cancel_event, timeout_s) of every real validate_output invocation."""
    calls = []
    real = renderer.validate_output

    def validate(path, tools, **kwargs):
        calls.append((Path(path), kwargs.get("cancel_event"), kwargs.get("timeout_s")))
        return real(path, tools, **kwargs)

    monkeypatch.setattr(renderer, "validate_output", validate)
    return calls


def assert_interrupted_after_readiness(children, ready, results, mode):
    """The blocked probe was reached, killed promptly (never left to finish) and each owned child waited for."""
    assert ready.exists(), "the export never reached its blocked probe"
    assert children and all(child.returncode is not None for child in children), "an owned child was not waited for"
    blocked = children[-1]
    assert sys.executable in blocked.args and blocked.returncode != 0, "the blocked probe must be killed, never complete"
    # A late cancellation check can mask a child actually killed by its timeout.
    assert len(results) == 1
    assert results[0].cancelled == (mode == "cancel")
    assert results[0].timed_out == (mode == "timeout")
    assert results[0].pipes_drained
    announced = float(ready.read_text())
    assert time.monotonic() - announced < 10, "the blocked probe was not interrupted promptly"


@requires_ffmpeg
@pytest.mark.parametrize("mode", ["cancel", "timeout"])
def test_source_display_check_is_interruptible_before_render(tools, tmp_path, monkeypatch, mode):
    src = make_marker_equirect(tools, tmp_path / "source.mp4", yaw_deg=0, pitch_deg=0, frames=6)
    source = probe_source(src, tools, declared_projection="equirect")
    ready = tmp_path / "probe-ready"
    cancel = threading.Event()
    if mode == "timeout":
        expire_process_timeout_when_ready(monkeypatch, ready, TIMEOUT_S)
    results = blocking_probe(monkeypatch, ready, selector="-select_streams")
    children = owned_children(monkeypatch, ready, cancel if mode == "cancel" else None)
    out = tmp_path / "out.mp4"
    result = export("preview", source, tools, out, config_for("preview"), cancel_event=cancel,
                    on_ready=lambda: pytest.fail("render started without knowing the display geometry"))
    assert result.status == ("cancelled" if mode == "cancel" else "failed")
    assert not out.exists() and not list(tmp_path.glob("*.partial"))
    assert_interrupted_after_readiness(children, ready, results, mode)


@requires_ffmpeg
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mode", ["cancel", "timeout"])
def test_blocked_output_probe_is_interrupted_reaped_and_never_committed(tools, tmp_path, monkeypatch, kind, mode):
    src = make_marker_equirect(tools, tmp_path / "source.mp4", yaw_deg=0, pitch_deg=0, frames=6)
    source = probe_source(src, tools, declared_projection="equirect")
    before = src.read_bytes()
    existing = tmp_path / "existing.mp4"
    existing.write_bytes(b"previous valid artifact")
    cache = Cache(tmp_path / "cache")
    cancel = threading.Event()
    ready = tmp_path / "probe-ready"
    if mode == "timeout":
        expire_process_timeout_when_ready(monkeypatch, ready, TIMEOUT_S)  # the stage deadline expires once the probe is ready
    calls = validation_calls(monkeypatch)
    probe_results = blocking_probe(monkeypatch, ready)
    children = owned_children(monkeypatch, ready, cancel if mode == "cancel" else None)
    out = tmp_path / "out.mp4"
    result = export(kind, source, tools, out, config_for(kind), cache=cache, cancel_event=cancel)
    # The interruption landed INSIDE the output validation: the real render had exited, nothing was accepted.
    assert [n for n, _ in result.events if n in ("process-exit", "validated", "decoded", "committed")] == ["process-exit"]
    assert len(calls) == 1 and calls[0][0].parent == tmp_path and calls[0][0].suffix == ".partial"
    assert calls[0][1:] == (cancel, TIMEOUT_S), "the job's own controls must reach the output probe"
    if mode == "cancel":
        assert result.status == "cancelled" and "cancelled during output validation" in result.error
        assert result.events[-1][0] == "cancelled"
    else:
        assert result.status == "failed"
        assert result.error.startswith(f"ArtifactProcessError: output validation timed out after {TIMEOUT_S}s")
        assert result.events[-1][0] == "failed"
    assert result.artifact is None
    assert_interrupted_after_readiness(children, ready, probe_results, mode)
    # No commit; own temporary artifacts cleaned; sources, existing outputs and caches untouched.
    assert not out.exists() and not list(tmp_path.glob("*.partial")) and not list(tmp_path.glob(".vibecut-camera-*"))
    assert src.read_bytes() == before and existing.read_bytes() == b"previous valid artifact"
    assert not cache.root.exists() or not list(cache.root.iterdir()), "nothing is published for a non-success"


@requires_ffmpeg
@pytest.mark.parametrize("mode", ["cancel", "timeout"])
def test_blocked_cached_payload_recheck_gets_same_controls_and_is_never_corruption(tools, tmp_path, monkeypatch, mode):
    src = make_marker_equirect(tools, tmp_path / "source.mp4", yaw_deg=0, pitch_deg=0, frames=6)
    source = probe_source(src, tools, declared_projection="equirect")
    config = config_for("preview")
    cache = Cache(tmp_path / "cache")
    first = export("preview", source, tools, tmp_path / "first.mp4", config, cache=cache)
    assert first.status == "succeeded", first.error
    first_bytes = (tmp_path / "first.mp4").read_bytes()
    payload = cache.get(first.cache_key)[1]
    assert payload is not None and payload.is_file()
    snapshot = {p.name: p.read_bytes() for p in cache.root.iterdir()}
    cancel = threading.Event()
    ready = tmp_path / "probe-ready"
    if mode == "timeout":
        expire_process_timeout_when_ready(monkeypatch, ready, TIMEOUT_S)
    calls = validation_calls(monkeypatch)
    probe_results = blocking_probe(monkeypatch, ready)
    children = owned_children(monkeypatch, ready, cancel if mode == "cancel" else None)
    real_run = FFmpegTools.run

    def failing_remux(self, argv, **kwargs):
        # An output-side remux failure (neither a cancellation nor a deadline) asks the cache to re-check.
        res = real_run(self, argv, **kwargs)
        return replace(res, returncode=1, stderr_tail=b"injected output-side remux failure") if "copy" in argv else res

    monkeypatch.setattr(FFmpegTools, "run", failing_remux)
    out = tmp_path / "second.mp4"
    second = export("preview", source, tools, out, config, cache=cache, cancel_event=cancel)
    assert [n for n, _ in second.events if n.startswith("cache-")] == ["cache-hit", "cache-unverified"], second.events
    assert not [n for n, _ in second.events if n in ("validated", "decoded", "committed")]
    assert calls == [(payload, cancel, TIMEOUT_S)], "the cached-payload re-check must get the same controls"
    detail = [note for name, note in second.events if name == "cache-unverified"][0]
    assert ("cancelled" if mode == "cancel" else "timed out") in detail and "corrupt" not in detail
    assert second.artifact is None and second.status == ("cancelled" if mode == "cancel" else "failed")
    assert_interrupted_after_readiness(children, ready, probe_results, mode)
    # A deadline or a cancellation is no evidence: the valid entry, its payload and the first output all stay.
    assert {p.name: p.read_bytes() for p in cache.root.iterdir()} == snapshot
    assert payload.is_file() and not out.exists()
    assert not list(tmp_path.glob("*.partial")) and not list(tmp_path.glob(".vibecut-camera-*"))
    assert (tmp_path / "first.mp4").read_bytes() == first_bytes


@requires_ffmpeg
@pytest.mark.parametrize("kind", KINDS)
def test_export_succeeds_only_after_bounded_validation_decode_and_no_clobber_commit(tools, tmp_path, monkeypatch, kind):
    src = make_marker_equirect(tools, tmp_path / "source.mp4", yaw_deg=0, pitch_deg=0, frames=6)
    source = probe_source(src, tools, declared_projection="equirect")
    cancel = threading.Event()
    calls = validation_calls(monkeypatch)
    out = tmp_path / "out.mp4"
    result = export(kind, source, tools, out, config_for(kind), cancel_event=cancel)
    assert result.status == "succeeded" and result.artifact == out, result.error
    names = [n for n, _ in result.events]
    assert [n for n in names if n in ("process-exit", "validated", "decoded", "committed")] == [
        "process-exit", "validated", "decoded", "committed"]
    assert names[-1] == "committed", "success is published only once the validated file is committed"
    assert len(calls) == 1 and calls[0][1:] == (cancel, TIMEOUT_S) and calls[0][0].suffix == ".partial"
    assert out.is_file() and not list(tmp_path.glob("*.partial")) and not list(tmp_path.glob(".vibecut-camera-*"))
    # The same transaction still refuses to replace the published output.
    original = out.read_bytes()
    again = export(kind, source, tools, out, config_for(kind))
    assert again.status == "failed" and "OutputExistsError" in again.error
    assert out.read_bytes() == original and len(calls) == 1
