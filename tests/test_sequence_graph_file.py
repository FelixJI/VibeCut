"""Long sequence commands must keep the same media, timing and publication checks."""

import errno
import threading
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

import pytest

from conftest import decode_gray_frames, make_luma_step_video, requires_ffmpeg
from test_sequence import sequence
from vibecut.core.output_paths import OutputDirectory
from vibecut.core.proc import ProcResult
from vibecut.media.probe import probe_source
from vibecut.render import dynamic
from vibecut.render.static import ArtifactProcessError, StaticRenderConfig


def _result(command, error=b""):
    return ProcResult(command, int(bool(error)), False, False, False, True, 0, b"", error)


@requires_ffmpeg
def test_long_command_keeps_the_cut_and_cpu_fallback(tools, tmp_path, monkeypatch):
    directory = tmp_path / "湖边 '清晨', 图[1]"
    directory.mkdir()
    src = make_luma_step_video(tools, directory / "全景 片.mp4", width=320, height=160,
                               fps=F(10), frames=10, step_frame=5)
    source = probe_source(src, tools, declared_projection="equirect")
    shot = sequence(source, audio=False).clips[0]
    plan = replace(sequence(source, audio=False), clips=(
        replace(shot, cut_in_rel=F(1, 2)), replace(shot, cut_out_rel=F(1, 2)),
    ))
    out = directory / "先亮后暗.mp4"
    config = StaticRenderConfig(out_width=160, out_height=90, backend="auto")
    original = type(tools).run
    attempted = []
    graphs = []

    def constrained(self, command, **options):
        if "-filter_complex" in command:
            graphs.append(command[command.index("-filter_complex") + 1])
            raise OSError(errno.E2BIG, "argument list too long")
        for option in ("-/filter_complex", "-filter_complex_script"):
            if option not in command:
                continue
            script = Path(command[command.index(option) + 1])
            assert script.read_bytes() == graphs[-1].encode("utf-8")
            if "h264_nvenc" in command:
                attempted.append(script)
                partial = b"partial hardware output"
                Path(command[-1]).write_bytes(partial)
                assert command[command.index("-progress") + 1] == "pipe:1"
                report = f"total_size={len(partial)}\nprogress=end\n".encode()
                return replace(_result(command, b"hardware failed"), stdout_tail=report)
            assert script != attempted[0]
        return original(self, command, **options)

    monkeypatch.setattr(dynamic, "probe_backends", lambda *args: (True, True, []))
    monkeypatch.setattr(type(tools), "run", constrained)
    result = dynamic.render_sequence(plan, {source.source_id: source}, tools, out, config)
    assert result.status == "succeeded", result.error
    assert len(graphs) == 2 and len(attempted) == 1
    frames = decode_gray_frames(tools, out, 160, 90)
    assert [frame[45 * 160 + 80] > 110 for frame in frames] == [True] * 5 + [False] * 5
    assert not list(directory.glob(".vibecut-camera-*")) and not list(directory.glob("*.partial"))


@requires_ffmpeg
@pytest.mark.parametrize("when", ["launch", "modern", "legacy", "incomplete", "missing", "wrong-size"])
def test_rejected_command_never_adopts_another_writers_partial(tools, tmp_path, monkeypatch, when):
    src = make_luma_step_video(tools, tmp_path / "input.mp4", width=320, height=160,
                               fps=F(10), frames=10, step_frame=5)
    source = probe_source(src, tools, declared_projection="equirect")
    plan = sequence(source, audio=False)
    out = tmp_path / "preview.mp4"
    real_run = type(tools).run
    attempts = []

    last = {"incomplete": "legacy", "missing": "modern", "wrong-size": "modern"}.get(when, when)

    def refused(self, command, **options):
        if "-filter_complex" in command:
            attempts.append("launch")
            if when == "launch":
                Path(command[-1]).write_bytes(b"other work")
            raise OSError(errno.E2BIG, "command too long")
        for option, step in (("-/filter_complex", "modern"), ("-filter_complex_script", "legacy")):
            if option in command:
                attempts.append(step)
                if step == last:
                    Path(command[-1]).write_bytes(b"other work")
                result = _result(command, f"Unrecognized option '{option[1:]}'.\n".encode())
                if when == "incomplete" and step == "legacy":
                    return replace(result, stderr_tail=b"Unrecognized option 'filter", pipes_drained=False)
                if when == "missing":
                    return _result(command, b"Error reading the value for option 'filter_complex' from file")
                if when == "wrong-size":
                    return replace(_result(command, b"failed"), stdout_tail=b"total_size=9\nprogress=end\n")
                return result
        return real_run(self, command, **options)

    monkeypatch.setattr(type(tools), "run", refused)
    config = StaticRenderConfig(out_width=160, out_height=90, backend="cpu")
    result = dynamic.render_sequence(plan, {source.source_id: source}, tools, out, config)
    assert result.status == "failed" and "OutputExistsError" in result.error
    assert not out.exists() and not result.artifact
    assert attempts[-1] == last and attempts.count(last) == 1
    assert [f.read_bytes() for f in tmp_path.glob("*.partial")] == [b"other work"]
    assert not list(tmp_path.glob(".vibecut-camera-*"))


def test_only_an_unsupported_option_allows_an_older_file_syntax(tmp_path):
    folder = OutputDirectory(tmp_path)
    cmd = ("ffmpeg", "-i", "a b.mp4", "-filter_complex", "滤镜", "-map", "[v]")
    attempts = []
    unsupported = b"Unrecognized option '/filter_complex'.\r\nError splitting the argument list: Option not found\r\n"

    def launch(command):
        if command == cmd:
            failure = OSError("command too long")
            failure.winerror = 206
            raise failure
        attempts.append(command)
        assert command[:3] == cmd[:3] and command[-2:] == cmd[-2:]
        assert Path(command[4]).read_text(encoding="utf-8") == "滤镜"
        if command[3] == "-/filter_complex":
            return replace(_result(command, error), pipes_drained=drained)
        return _result(command)

    for error, drained in ((b"decoder error", True), (unsupported, False), (unsupported, True)):
        attempts.clear()
        result = dynamic.run_sequence_command(cmd, folder, launch, None)
        if error == unsupported and drained:
            assert result.returncode == 0
            assert [c[3] for c in attempts] == ["-/filter_complex", "-filter_complex_script"]
        else:
            assert result.stderr_tail == error and len(attempts) == 1


@pytest.mark.parametrize("problem", ["permissions", "cancel", "too-long"])
def test_file_retry_is_bounded_and_does_not_hide_other_errors(tmp_path, problem):
    folder = OutputDirectory(tmp_path)
    cancel = threading.Event()
    attempted = []

    def blocked(command):
        attempted.append(command)
        if problem == "permissions":
            raise PermissionError("cannot start process")
        if problem == "cancel":
            cancel.set()
        raise OSError(errno.E2BIG, "argument list too long")

    expected = PermissionError if problem == "permissions" else ArtifactProcessError
    message = {"permissions": "cannot start", "cancel": "cancelled", "too-long": "--keep"}[problem]
    with pytest.raises(expected, match=message):
        dynamic.run_sequence_command(("ffmpeg", "-filter_complex", "graph"), folder, blocked, cancel)
    assert len(attempted) == (2 if problem == "too-long" else 1)
    if len(attempted) == 1:
        assert not list(tmp_path.iterdir())
