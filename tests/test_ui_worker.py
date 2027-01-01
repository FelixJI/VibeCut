"""The optional desktop worker must be usable without Qt or an installed SDK."""

import json
import subprocess
import sys

import pytest
from test_analysis_sequence import draft

from vibecut.core.project import PROJECT_FILENAME, Project, ProjectError


@pytest.mark.parametrize("setting,value", [
    ("QT_D3D_ADAPTER_INDEX", "0"),
    ("QT_FFMPEG_DECODING_HW_DEVICE_TYPES", "d3d11va"),
    ("QT_MEDIA_BACKEND", "windows"),
])
def test_explicit_qt_settings_keep_the_users_playback_path(monkeypatch, setting, value):
    from vibecut.ui import __main__ as desktop

    monkeypatch.setattr(desktop, "_software_adapter", lambda: pytest.fail("unexpected device probe"))
    env = {setting: value}
    desktop._configure_windows_preview(env)
    assert env == {setting: value}


@pytest.mark.parametrize("index", [None, 0, 2])
def test_software_preview_needs_an_available_adapter(monkeypatch, index):
    from vibecut.ui import __main__ as desktop

    monkeypatch.setattr(desktop, "_software_adapter", lambda: index)
    env = {}
    desktop._configure_windows_preview(env)
    if index is None:
        assert not env
    else:
        assert env == {"QT_D3D_ADAPTER_INDEX": str(index), "QT_FFMPEG_DECODING_HW_DEVICE_TYPES": ","}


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
    assert selection(project, version) is None  # opening the project afresh


@pytest.mark.parametrize("mode", ["side", "motion", "wide"])
def test_reopen_recognizes_only_the_original_view_of_an_automatic_portrait(tmp_path, draft, mode):
    from dataclasses import replace
    from test_analysis_portrait import RIGHT, WEST, _drift, image
    from vibecut.analysis.draft import sequence_from_analysis
    from vibecut.analysis.portrait import motion_proposal, side_proposal
    from vibecut.ui.library import Version, selection

    data, sources = draft
    data["focus"]["text"] = "远景"
    project = Project.create(tmp_path)
    project.sources.update(sources)
    plan = sequence_from_analysis(data, sources, project.fps, "9:16")
    clip, = plan.clips
    if mode == "side":
        held = side_proposal(WEST, image(RIGHT) * 3, frames=3)
    elif mode == "motion":
        held = motion_proposal(WEST, b"".join(_drift(i) for i in range(17)), frames=17)
    else:
        held = replace(clip.path.camera.keys[0][1], h_fov_deg=90)
    assert held is not None
    camera = replace(clip.path.camera, keys=tuple((t, held) for t, _ in clip.path.camera.keys))
    shot = replace(clip, path=replace(clip.path, camera=camera))
    project.sequences["first"] = replace(plan, clips=(shot,))
    project.save()
    doc = Project.load(project.path)
    version = Version("first", doc.sequences["first"], tmp_path / "draft.mp4", "succeeded")
    path = tmp_path / "draft.analysis.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert selection(doc, version).view_ids == ("eq-90",)

    # The shifted subject can be visible from a neighbouring view too.
    segment, = data["plan"]["segments"]
    ref, = segment["evidence"]
    ref["view_direction_yaw_pitch_deg"] = [-30, 0]
    for row in (ref, segment, data["observations"][0], data["candidates"][0]):
        row["view_id"] = "eq-30"
        if "img_id" in row:
            row["img_id"] = "s00.eq-30"
    assert sequence_from_analysis(data, sources, project.fps, "9:16") != plan
    path.write_text(json.dumps(data), encoding="utf-8")
    assert selection(doc, version) is None
