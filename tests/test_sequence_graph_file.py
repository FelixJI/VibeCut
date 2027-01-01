"""Long sequence commands must keep the same media, timing and publication checks."""

import errno
import os
import subprocess
import threading
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

import pytest

from conftest import decode_gray_frames, make_luma_step_video, requires_ffmpeg
from test_sequence import sequence
from vibecut.core.cache import Cache
from vibecut.core.output_paths import OutputDirectory, OutputSnapshot
from vibecut.core.proc import ProcResult
from vibecut.media.probe import probe_source
from vibecut.render import dynamic, static
from vibecut.render.static import ArtifactProcessError, StaticRenderConfig


def _result(command, error=b""):
    return ProcResult(command, int(bool(error)), False, False, False, True, 0, b"", error)


@requires_ffmpeg
@pytest.mark.parametrize("interference", [
    None, "empty-init", "during-poll", "after-failure", "before-drain", "restore-time", "shorter-cpu",
])
def test_long_command_keeps_the_cut_and_cpu_fallback(tools, tmp_path, monkeypatch, interference):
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

    def rewrite():
        # Write to the reserved name. On POSIX the encoder writes to a
        # separate private file, leaving this name empty.
        temp, = directory.glob("*.partial")
        before = temp.stat()
        with temp.open("r+b") as stream:
            stream.write(b"other work")
        modified = before.st_mtime_ns + (0 if interference == "restore-time" else 2_000_000_000)
        os.utime(temp, ns=(before.st_atime_ns, modified))
        if os.name == "nt":
            assert before.st_size == temp.stat().st_size

    def constrained(self, command, **options):
        if "-filter_complex" in command:
            graphs.append(command[command.index("-filter_complex") + 1])
            if interference == "shorter-cpu" and "h264_nvenc" not in command:
                # Removing hardware flags can put this retry below the OS limit.
                result = original(self, command, **options)
                assert result.returncode == 0
                rewrite()
                return replace(result, pipes_drained=False)
            raise OSError(errno.E2BIG, "argument list too long")
        for option in ("-/filter_complex", "-filter_complex_script"):
            if option not in command:
                continue
            script = Path(command[command.index(option) + 1])
            assert script.read_bytes() == graphs[-1].encode("utf-8")
            if "h264_nvenc" in command:
                attempted.append(script)
                # Use a real writer on CPU-only hosts. Its bytes and progress
                # are genuine even though the backend failure is injected.
                assert command[command.index("-progress") + 1] == "pipe:1"
                bad_preset = ("-preset", "invalidsetting") if interference == "empty-init" else ()
                args = tools.ffmpeg_argv("-progress", "pipe:1", "-f", "lavfi", "-i",
                                         "color=s=160x90:d=0.2", "-c:v", "libx264", *bad_preset,
                                         "-f", "mp4", "-y", command[-1])
                poll = subprocess.Popen.poll
                changed = False

                def after_exit(child):
                    nonlocal changed
                    rc = poll(child)
                    if rc is not None and not changed:
                        rewrite()
                        changed = True
                    return rc

                with monkeypatch.context() as patch:
                    if interference == "during-poll":
                        patch.setattr(subprocess.Popen, "poll", after_exit)
                    encoded = original(self, args, **options)
                if bad_preset:
                    assert encoded.returncode != 0 and encoded.pipes_drained
                    if os.name == "nt":
                        assert b"total_size=0" in encoded.stdout_tail and b"progress=end" in encoded.stdout_tail
                    return encoded
                assert encoded.returncode == 0 and encoded.pipes_drained
                if interference == "during-poll":
                    assert changed
                elif interference and interference != "shorter-cpu":
                    rewrite()
                if interference == "before-drain":
                    return replace(encoded, pipes_drained=False)
                return replace(encoded, returncode=1, stderr_tail=b"hardware failed")
            assert script != attempted[0]
        return original(self, command, **options)

    monkeypatch.setattr(dynamic, "probe_backends", lambda *args: (True, True, []))
    monkeypatch.setattr(type(tools), "run", constrained)
    result = dynamic.render_sequence(plan, {source.source_id: source}, tools, out, config)
    if interference not in (None, "empty-init"):
        assert result.status == "failed" and "OutputExistsError" in result.error
        assert not out.exists() and not result.artifact
        assert len(graphs) == (2 if interference == "shorter-cpu" else 1) and len(attempted) == 1
        remaining, = directory.glob("*.partial")
        assert remaining.read_bytes().startswith(b"other work")
        assert not list(directory.glob(".vibecut-camera-*"))
        return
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
                temp, = tmp_path.glob("*.partial")
                if step == last:
                    temp.write_bytes(b"other work")
                result = _result(command, f"Unrecognized option '{option[1:]}'.\n".encode())
                if when == "incomplete" and step == "legacy":
                    return replace(result, stderr_tail=b"Unrecognized option 'filter", pipes_drained=False)
                if when == "missing":
                    return _result(command, b"Error reading the value for option 'filter_complex' from file")
                if when == "wrong-size":
                    return replace(_result(command, b"failed"), stdout_tail=b"total_size=9\nprogress=end\n",
                                   output_at_exit=OutputSnapshot.capture(temp))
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


@requires_ffmpeg
@pytest.mark.skipif(os.name != "posix", reason="POSIX uses a private encoder output")
@pytest.mark.parametrize("action", ["cancel", "interfere", "unique"])
def test_long_retry_keeps_the_video_unnamed_until_commit(tools, tmp_path, monkeypatch, action):
    src = make_luma_step_video(tools, tmp_path / "input.mp4", width=320, height=160,
                               fps=F(10), frames=10, step_frame=5)
    source = probe_source(src, tools, declared_projection="equirect")
    plan = sequence(source, audio=False)
    sources = {source.source_id: source}
    cache = Cache(tmp_path / "cache")
    out = tmp_path / "preview.mp4"
    config = StaticRenderConfig(out_width=160, out_height=90, backend="cpu", preview=True)
    run = type(tools).run
    validate = static.validate_output
    cancel = threading.Event()
    observed = []

    def constrained(self, command, **options):
        if "-filter_complex" in command:
            raise OSError(errno.E2BIG, "command too long")
        return run(self, command, **options)

    def during_validation(path, *args, **kwargs):
        result = validate(path, *args, **kwargs)
        reserved, = tmp_path.glob("*.partial")
        assert path.stat().st_nlink == 0 and path.stat().st_size > 0
        assert reserved.stat().st_size == 0
        observed.append(path)
        if action == "unique":
            out.write_bytes(b"prior export")
        else:
            reserved.write_bytes(b"other work")
            if action == "cancel":
                cancel.set()
                raise static.ProbeCancelledError("cancelled during validation")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(type(tools), "run", constrained)
        patch.setattr(static, "validate_output", during_validation)
        result = dynamic.render_sequence(plan, sources, tools, out, config, cache=cache,
                                         on_exists="unique", cancel_event=cancel)
    assert len(observed) == 1 and not observed[0].exists(), result.error
    assert not list(tmp_path.glob(".vibecut-camera-*"))
    if action != "unique":
        assert result.status == ("cancelled" if action == "cancel" else "failed")
        assert not result.artifact and not out.exists()
        assert not cache.root.exists() or not list(cache.root.iterdir())
        assert [p.read_bytes() for p in tmp_path.glob("*.partial")] == [b"other work"]
        return
    assert result.status == "succeeded" and result.artifact == tmp_path / "preview-1.mp4"
    assert out.read_bytes() == b"prior export" and not list(tmp_path.glob("*.partial"))
    assert len(decode_gray_frames(tools, result.artifact, 160, 90)) == 10
    hot = dynamic.render_sequence(plan, sources, tools, tmp_path / "hot.mp4", config, cache=cache)
    assert hot.status == "succeeded" and any(name == "cache-hit" for name, _ in hot.events)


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
