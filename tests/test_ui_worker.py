"""The optional desktop worker must be usable without Qt or an installed SDK."""

import subprocess
import sys

from vibecut.core.project import PROJECT_FILENAME, Project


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
    ], input=b"", capture_output=True, encoding="utf-8", timeout=15)
    assert result.returncode == 5, result.stderr
    assert "重新打开" in result.stderr
    assert (root / PROJECT_FILENAME).read_bytes() == snapshot
    assert not (root / "export.mp4").exists()


def test_child_can_start_a_project_without_qt(tmp_path):
    root = tmp_path / "旅途"
    result = subprocess.run([
        sys.executable, "-B", "-X", "utf8", "-m", "vibecut.ui.worker", "-", "0",
        "init", str(root), "--fps", "25",
    ], input=b"", capture_output=True, encoding="utf-8", timeout=15)
    assert result.returncode == 0, result.stderr
    assert Project.load(root / PROJECT_FILENAME).fps == 25
