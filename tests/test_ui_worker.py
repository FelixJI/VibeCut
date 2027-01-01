"""The optional desktop worker must be usable without Qt or an installed SDK."""

import json
import subprocess
import sys

import pytest
from test_analysis_sequence import draft

from vibecut.core.project import PROJECT_FILENAME, Project, ProjectError


def test_child_checks_the_open_project_and_preserves_a_newer_revision(tmp_path):
    root = tmp_path / "旅行 工程"
    root.mkdir()
    project = Project.create(root)
    project.save()
    previous = project.revision
    project.save()
    snapshot = project.path.read_bytes()
    # No media or model is required to reject a job from an obsolete window.
    result = subprocess.run([
        sys.executable, "-B", "-X", "utf8", "-m", "vibecut.ui.worker", project.project_id, str(previous),
        "recut", str(root), "saved", str(root / "export.mp4"),
    ], input="", capture_output=True, encoding="utf-8", timeout=15)
    assert result.returncode == 5, result.stderr
    assert "重新打开" in result.stderr
    assert (root / PROJECT_FILENAME).read_bytes() == snapshot
    assert not (root / "export.mp4").exists()


def test_child_can_start_a_project_without_qt(tmp_path):
    root = tmp_path / "旅途"
    result = subprocess.run([
        sys.executable, "-B", "-X", "utf8", "-m", "vibecut.ui.worker", "-", "0",
        "init", str(root), "--fps", "25",
    ], input="", capture_output=True, encoding="utf-8", timeout=15)
    assert result.returncode == 0, result.stderr
    assert Project.load(root / PROJECT_FILENAME).fps == 25


@pytest.mark.parametrize("change", ["saved", "moved"])
def test_child_rechecks_the_project_when_the_command_begins(tmp_path, monkeypatch, capsys, change):
    from vibecut import cli
    from vibecut.ui import worker

    doc = Project.create(tmp_path)
    doc.save()
    src = tmp_path / "source.mp4"
    src.touch()
    output = tmp_path / "draft.mp4"
    other = tmp_path / "moved.json"

    def resolve():
        # Between the initial window check and the read used for the job.
        if change == "saved":
            doc.save()
        else:
            doc.path.rename(other)
        return object()

    def probe(*args, **kwargs):
        pytest.fail("a stale job must stop before inspecting the source")

    monkeypatch.setattr(worker, "_listen", lambda fd: None)
    monkeypatch.setattr(cli, "_resolve_tools", resolve)
    monkeypatch.setattr(cli, "_probe_or_exit", probe)
    with src.open("rb") as stream:
        monkeypatch.setattr(sys, "stdin", stream)
        result = worker.main([doc.project_id, str(doc.revision), "autocut", str(tmp_path),
                              str(src), str(output), "--focus", "风景"])
    assert result == cli.EXIT_CONFLICT and "重新打开" in capsys.readouterr().err
    assert not output.exists() and not output.with_suffix(".analysis.json").exists()
    if change == "saved":
        assert Project.load(doc.path).revision == doc.revision
    else:
        assert other.is_file() and not doc.path.exists()


@pytest.mark.parametrize("substitution", ["different-cut", "opposite-view"])
def test_reframe_rejects_another_valid_edit_of_the_same_source(tmp_path, draft, substitution):
    from vibecut.analysis.draft import sequence_from_analysis
    from vibecut.ui.library import Version, read_for_reframe, selection

    data, sources = draft
    data["focus"]["text"] = "沿途风景"
    segment, = data["plan"]["segments"]
    segment.update(confidence=.02, reason="远景")
    project = Project.create(tmp_path)
    project.sources.update(sources)
    plan = sequence_from_analysis(data, sources, project.fps)
    project.sequences["first"] = plan
    version = Version("first", plan, tmp_path / "draft.mp4", "succeeded")
    path = tmp_path / "draft.analysis.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    shown = selection(project, version)
    assert "2%" in shown.reasons[1]
    assert read_for_reframe("first", shown.view_ids, project, path) == data

    if substitution == "different-cut":
        segment.update(cut_in_rel="1/5", duration_rel="4/5")
        data["plan"]["total_duration_s"] = "4/5"
    else:
        ref, = segment["evidence"]
        ref["view_direction_yaw_pitch_deg"] = [90, 0]
        for row in (ref, segment, data["observations"][0], data["candidates"][0]):
            row["view_id"] = "eq+90"
            if "img_id" in row:
                row["img_id"] = "s00.eq+90"
    assert sequence_from_analysis(data, sources, project.fps) != plan
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ProjectError, match="重新打开"):
        read_for_reframe("first", shown.view_ids, project, path)
