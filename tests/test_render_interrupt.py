"""Interrupt only a local CLI call on test-generated media."""

import _thread
import os
import signal
from pathlib import Path

import pytest
from conftest import make_marker_equirect, requires_ffmpeg, run_ffprobe_json
from test_analysis_sequence import cli
from test_sequence import sequence

from vibecut.core.cache import Cache
from vibecut.core.jobs import new_job_id
from vibecut.core.project import Project, StaleRevisionError
from vibecut.media.probe import probe_source
from vibecut.render import static

pytestmark = requires_ffmpeg


@pytest.fixture
def saved(tmp_path, tools, monkeypatch):
    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    src = make_marker_equirect(tools, tmp_path / "scene.mp4", yaw_deg=0, pitch_deg=0, frames=12)
    source = probe_source(src, tools, declared_projection="equirect")
    project = Project.create(tmp_path / "project", fps=source.video.fps)
    job = new_job_id()
    with project.exclusive_lock():
        project.add_source(source)
        project.sequences[job] = sequence(source, audio=False)
        project.save()
    return project.path, src, job


def _history(path, *expected):
    project = Project.load(path)
    assert [e.status for e in project.jobs] == [
        status for outcome in expected for status in ("queued", "running", outcome)
    ]
    for offset in range(0, len(project.jobs), 3):
        group = project.jobs[offset:offset + 3]
        assert len({e.job_id for e in group}) == 1
        assert all(e.artifact is None for e in group if e.status != "succeeded")
    return project


@pytest.mark.parametrize("static_view", [False, True])
def test_cancel_before_publication_and_retry_same_name(saved, tools, tmp_path, monkeypatch, static_view):
    project, src, job = saved
    dest = tmp_path / "out.mp4"
    args = (("export", project, src, dest, "--projection", "equirect") if static_view else
            ("recut", project, job, dest, "--preview", "--cpu"))
    previous = signal.getsignal(signal.SIGINT)
    validate = static.validate_output

    def interrupt(*args, **kwargs):
        checked = validate(*args, **kwargs)
        _thread.interrupt_main()
        return checked

    with monkeypatch.context() as patch:
        patch.setattr(static, "validate_output", interrupt)
        assert cli(*args) == 4
    assert signal.getsignal(signal.SIGINT) is previous
    assert not dest.exists() and not list(tmp_path.glob("*.partial"))
    assert not list((project.parent / ".vibecut-cache").glob("*.json"))
    _history(project, "cancelled")
    assert cli(*args) == 0
    reopened = _history(project, "cancelled", "succeeded")
    assert Path(reopened.jobs[-1].artifact) == dest
    assert int(run_ffprobe_json(tools, dest)["streams"][0]["nb_frames"]) == 12


@pytest.mark.parametrize("numbered", [False, True])
def test_cancel_during_last_destination_check(saved, tmp_path, monkeypatch, numbered):
    project, _, job = saved
    dest = tmp_path / "preview.mp4"
    options = []
    if numbered:
        dest.write_bytes(b"previous")
        options = ["--unique-suffix"]

    reserve = static._reserved_outputs
    check = static._check_output_folder
    commit = static.commit_artifact
    attempts = []

    def interrupt_reserve(*args):
        result = reserve(*args)
        if not numbered and list(tmp_path.glob("*.partial")):
            _thread.interrupt_main()
        return result

    def try_commit(tmp, path):
        attempts.append(path)
        return commit(tmp, path)

    def interrupt_retry(folder):
        check(folder)
        if numbered and attempts == [dest]:
            _thread.interrupt_main()

    monkeypatch.setattr(static, "_reserved_outputs", interrupt_reserve)
    monkeypatch.setattr(static, "commit_artifact", try_commit)
    monkeypatch.setattr(static, "_check_output_folder", interrupt_retry)
    assert cli("recut", project, job, dest, "--preview", "--cpu", *options) == 4
    _history(project, "cancelled")
    assert not list(tmp_path.glob("*.partial")) and not (tmp_path / "preview-1.mp4").exists()
    if numbered:
        assert attempts == [dest] and dest.read_bytes() == b"previous"
    else:
        assert not attempts and not dest.exists()


@pytest.mark.parametrize("moment", ["link", "cache", "copy"])
def test_interrupt_after_commit_records_actual_suffix(saved, tools, tmp_path, monkeypatch, moment, capsys):
    project, _, job = saved
    dest = tmp_path / "preview.mp4"
    dest.write_bytes(b"previous version")
    actual = tmp_path / "preview-1.mp4"
    link = os.link
    reached = []

    def just_published(tmp, path):
        link(tmp, path)
        if path == actual:
            reached.append(path)
            _thread.interrupt_main()

    publish = Cache.put_atomic

    def interrupt_cache(self, key, meta, **kwargs):
        reached.append(Path(meta["artifact"]))
        if moment == "cache":
            raise KeyboardInterrupt
        _thread.interrupt_main()
        return publish(self, key, meta, **kwargs)

    if moment == "link":
        monkeypatch.setattr(os, "link", just_published)
    else:
        monkeypatch.setattr(Cache, "put_atomic", interrupt_cache)
    assert cli("recut", project, job, dest, "--unique-suffix", "--preview", "--cpu") == 0
    assert reached == [actual]
    assert not list((project.parent / ".vibecut-cache").glob("*"))
    assert dest.read_bytes() == b"previous version"
    assert not list(tmp_path.glob("*.partial"))
    assert int(run_ffprobe_json(tools, actual)["streams"][0]["nb_frames"]) == 12
    done = _history(project, "succeeded").jobs[-1]
    assert Path(done.artifact) == actual
    capsys.readouterr()
    assert cli("shots", project, done.job_id) == 0
    assert actual.name in capsys.readouterr().out


def test_interruption_cannot_claim_another_writers_file(saved, tmp_path, monkeypatch):
    project, _, job = saved
    dest = tmp_path / "preview.mp4"
    link = os.link

    def collision(tmp, path):
        path.write_bytes(b"other writer")
        _thread.interrupt_main()
        link(tmp, path)

    monkeypatch.setattr(os, "link", collision)
    assert cli("recut", project, job, dest, "--preview", "--cpu") == 4
    assert dest.read_bytes() == b"other writer"
    assert not list(tmp_path.glob("*.partial"))
    _history(project, "cancelled")


def test_interrupt_before_recut_registration_keeps_the_original_revision(saved, tmp_path, monkeypatch):
    project, _, job = saved
    original = project.read_bytes()
    dest = tmp_path / "preview.mp4"
    fingerprint = static.content_fingerprint
    completed = []

    def interrupted(path, **kwargs):
        _thread.interrupt_main()
        completed.append(fingerprint(path, **kwargs))
        return completed[-1]

    monkeypatch.setattr(static, "content_fingerprint", interrupted)
    assert cli("recut", project, job, dest, "--preview", "--cpu") == 4
    assert not completed and not dest.exists()
    assert project.read_bytes() == original


def test_interrupted_cache_and_stale_save_report_the_file_without_success(saved, tmp_path, monkeypatch, capsys):
    project, _, job = saved
    dest = tmp_path / "ready.mp4"
    save = Project.save

    def stale(self):
        if self.jobs and self.jobs[-1].status == "succeeded":
            raise StaleRevisionError("newer revision")
        return save(self)

    def interrupt_cache(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(Project, "save", stale)
    monkeypatch.setattr(Cache, "put_atomic", interrupt_cache)
    assert cli("recut", project, job, dest, "--preview", "--cpu") == 4
    report = capsys.readouterr()
    assert "newer revision" in report.err and str(dest) in report.err
    assert "succeeded:" not in report.out
    assert dest.is_file() and not Project.load(project).jobs


def test_closed_recut_summary_stops_before_registering_a_job(saved, tmp_path, monkeypatch, capsys):
    import io
    import sys

    project, _, job = saved
    before = project.read_bytes()
    dest = tmp_path / "never-started.mp4"
    with monkeypatch.context() as patch:
        stream = io.StringIO()
        stream.close()
        patch.setattr(sys, "stdout", stream)
        assert cli("recut", project, job, dest, "--preview", "--cpu") == 4
    assert "I/O failed" in capsys.readouterr().err
    assert not dest.exists() and project.read_bytes() == before


@pytest.mark.parametrize("closed_file", [False, True])
def test_closed_stdout_cannot_erase_a_published_version(saved, tmp_path, monkeypatch, capsys, closed_file):
    import io
    import sys

    project, _, job = saved
    dest = tmp_path / "ready.mp4"

    class ClosedAfterRender(io.StringIO):
        def write(self, data):
            if dest.exists():
                if not closed_file:
                    raise BrokenPipeError("no reader")
                self.close()
            return super().write(data)

    with monkeypatch.context() as patch:
        stream = ClosedAfterRender()
        patch.setattr(sys, "stdout", stream)
        assert cli("recut", project, job, dest, "--preview", "--cpu") == 4
        assert sys.stdout is stream
    assert dest.exists() and str(dest) in capsys.readouterr().err
    assert Path(_history(project, "succeeded").jobs[-1].artifact) == dest


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("unbuffered", [False, True])
def test_real_command_reports_committed_file_when_stdout_has_no_reader(
        saved, tools, tmp_path, monkeypatch, unbuffered, combined):
    import json
    import subprocess
    import sys

    project, _, job = saved
    dest = tmp_path / "preview.mp4"
    draft = tmp_path / "saved.json"
    draft.write_text(json.dumps(Project.load(project).sequences[job].to_json()), encoding="utf-8")
    # Force both defaults even when the parent test runner uses -u.
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    args = [sys.executable, *(["-u"] if unbuffered else []), "-m", "vibecut.cli",
            "render-sequence", str(project), str(draft), str(dest), "--preview", "--cpu"]
    reader, writer = os.pipe()
    os.close(reader)
    try:
        stderr = subprocess.STDOUT if combined else subprocess.PIPE
        result = subprocess.run(args, stdout=writer, stderr=stderr, encoding="utf-8", timeout=60)
    finally:
        os.close(writer)
    assert result.returncode == 4, result.stderr
    if not combined:
        assert "output committed:" in result.stderr and str(dest) in result.stderr
    assert Path(_history(project, "succeeded").jobs[-1].artifact) == dest
    assert int(run_ffprobe_json(tools, dest)["streams"][0]["nb_frames"]) == 12


@pytest.mark.parametrize("encoding", ["ascii", "gbk"])
def test_limited_console_encoding_preserves_actual_name(saved, tmp_path, monkeypatch, encoding):
    import subprocess
    import sys

    project, _, job = saved
    dest = tmp_path / "旅行📷.mp4"
    dest.write_bytes(b"occupied")
    actual = tmp_path / "旅行📷-1.mp4"
    monkeypatch.setenv("PYTHONIOENCODING", f"{encoding}:strict")

    def command(*args):
        result = subprocess.run([sys.executable, "-m", "vibecut.cli", *map(str, args)],
                                capture_output=True, timeout=60)
        assert result.returncode == 0, result.stderr
        return result.stdout

    output = command("recut", project, job, dest, "--preview", "--cpu", "--unique-suffix")
    assert str(actual).encode(encoding, "backslashreplace") in output
    assert actual.name.encode(encoding, "backslashreplace") in command("shots", project)
    assert dest.read_bytes() == b"occupied"
    assert actual.is_file() and Path(_history(project, "succeeded").jobs[-1].artifact) == actual


@pytest.mark.parametrize("encoding", ["ascii", "gbk", "utf-8"])
def test_redirected_json_preserves_the_source_path(saved, tmp_path, monkeypatch, encoding):
    import json
    import subprocess
    import sys

    _, src, _ = saved
    video = tmp_path / "旅行_é📷.mp4"
    video.write_bytes(src.read_bytes())
    monkeypatch.setenv("PYTHONIOENCODING", f"{encoding}:strict")
    result = subprocess.run(
        [sys.executable, "-m", "vibecut.cli", "inspect", str(video), "--projection", "equirect", "--json"],
        capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    report = result.stdout.decode(encoding)
    assert Path(json.loads(report)["path"]) == video
    if encoding == "utf-8":
        assert video.name in report
