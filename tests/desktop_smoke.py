"""Optional Windows desktop check. Run explicitly with PySide6 and FFmpeg installed.

Drive a real hidden window, player, worker and CLI. Only the file chooser
answers, confirmation answers and loopback model responses are scripted.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from analysis_offline_server import OfflineLM
from conftest import audio_onset_seconds, make_marker_equirect, make_tone_audio, mux_av, run_ffprobe_json
from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton
from test_analysis_service import fill_observe_script
from test_autocut import recommend

from vibecut.analysis.draft import sequence_from_analysis
from vibecut.core.project import PROJECT_FILENAME, Project
from vibecut.ui.__main__ import create_application
from vibecut.ui.window import Editor


def wait_for(editor, ready, limit=60):
    deadline = time.monotonic() + limit
    # Check the deadline first. A blocked callback can deliver a correct
    # image long after the window stopped responding.
    while time.monotonic() < deadline:
        if ready():
            return
        QTest.qWait(25)
    pytest.fail(editor.log.toPlainText()[-600:])


def click(button):
    assert button.isEnabled(), button.text()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


def run(editor, button, code=0):
    finished = []

    def done(status, message):
        finished.append(status)

    editor.runner.completed.connect(done)
    try:
        click(button)
        assert editor.runner.busy and not editor.open.isEnabled() and not editor.new.isEnabled()
        wait_for(editor, lambda: finished and not editor.runner.busy)
        assert finished == [code], editor.log.toPlainText()[-600:]
    finally:
        editor.runner.completed.disconnect(done)


def choose(editor, button, method, path, code=0):
    result = str(path) if method == "getExistingDirectory" else (str(path), "")
    with patch.object(QFileDialog, method, return_value=result):
        run(editor, button, code)


@pytest.fixture
def editor(tmp_path):
    app = QApplication.instance() or create_application()
    window = Editor()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    app.processEvents()
    try:
        root = tmp_path / "剪辑 工程"
        root.mkdir()
        choose(window, window.new, "getExistingDirectory", root)
        yield window
    finally:
        if window.runner.busy:
            window.runner.cancel()
            wait_for(window, lambda: not window.runner.busy, 12)
        with patch.object(window, "_ask", return_value=True):
            window.close()
        # The tests don't run QApplication.exec(). Drop each closed editor
        # and its multimedia children before pytest tears down the fixture.
        window.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def picture(editor, frame, width, bright):
    preview = editor.preview
    wait_for(editor, lambda: preview.frame == frame, 10)
    image = preview.picture.image
    assert image.width() == width
    red = image.pixelColor(width // 2, image.height() // 2).red()
    assert red > 180 if bright else red < 30


def configure(editor, model):
    pane = editor.input
    pane.brief.setPlainText("风景优先，剪出4秒")
    pane.duration.setValue(4)
    pane.samples.setValue(2)
    pane.endpoint.setText(model.base_url)
    pane.cpu.setChecked(True)


def test_import_preview_compare_reopen_and_export(editor, tmp_path, tools):
    pane = editor.input
    marker = make_marker_equirect(tools, tmp_path / "marker.mp4", yaw_deg=-90, pitch_deg=0, span_deg=9, frames=120)
    tone = make_tone_audio(tools, tmp_path / "tone.m4a", seconds=4, onset_s=2.5)
    source = mux_av(tools, marker, tone, tmp_path / "原片 1.mp4", audio_offset_s=0)
    choose(editor, pane.standard, "getOpenFileName", source)
    model = OfflineLM().start()
    try:
        fill_observe_script(model, 2)
        recommend(model)
        configure(editor, model)
        run(editor, pane.autocut)
        assert [row["images"] for row in model.chat_calls] == [8, 6, 8, 6, 0]
        assert editor.analysis.reasons and editor.shots.items.count() == 2
        assert "模型自评置信度" in editor.shots.detail.text()
    finally:
        model.stop()

    first, original = editor.version.key, editor.version.path
    before = original.read_bytes()
    picture(editor, 0, 640, True)
    click(editor.preview.play)
    wait_for(editor, lambda: editor.preview.frame >= 12, 8)
    editor.preview.pause()

    # Importing a new panorama must not reset the requested inputs to
    # those from the old preview, or reuse its analysis for the new source.
    second = make_marker_equirect(tools, tmp_path / "原片 2.mp4", yaw_deg=90, pitch_deg=0, frames=120)
    pane.brief.setPlainText("只看第二条")
    pane.duration.setValue(3)
    pane.aspect.setCurrentIndex(pane.aspect.findData("9:16"))
    choose(editor, pane.standard, "getOpenFileName", second)
    assert Path(editor.source.path) == second and editor.version.key == first
    assert pane.brief.toPlainText() == "只看第二条" and pane.duration.value() == 3
    assert pane.aspect.currentData() == "9:16" and not pane.other.isEnabled()
    other_id = editor.source.source_id
    pane.source.setCurrentIndex(pane.source.findData(editor.analysis.source_id))
    assert Path(editor.source.path) == source

    # A valid analysis can be restored independently of the open project.
    # Changing aspect must still use the same original and cut windows.
    path = editor.analysis.path
    contents = path.read_bytes()
    swapped = contents.replace(editor.analysis.source_id.encode(), other_id.encode())
    alternate = sequence_from_analysis(json.loads(swapped), editor.project.sources, editor.project.fps)
    assert alternate.clips[0].source_id == other_id
    snapshot = editor.project.path.read_bytes()
    path.write_bytes(swapped)
    try:
        run(editor, pane.other, 5)
        assert "重新打开" in editor.info.text() and editor.version.key == first
        assert editor.project.path.read_bytes() == snapshot
    finally:
        path.write_bytes(contents)

    run(editor, pane.other)
    portrait = editor.version.path
    picture(editor, 0, 360, True)
    editor.history.setCurrentIndex(1)
    editor.history.setCurrentIndex(0)
    picture(editor, 0, 360, True)
    assert editor.version.path == portrait
    for tick in (59, 60, 61, 75, 119, 0, 1, 2):
        editor.preview.seek(tick)
        picture(editor, tick, 360, tick < 60)
        assert editor.shots.items.currentRow() == tick // 60
        assert editor.shots.frame.value() == tick % 60 + 1

    editor.history.setCurrentIndex(1)
    picture(editor, 0, 640, True)
    assert editor.version.key == first
    editor.shots.items.setCurrentRow(1)
    editor.shots.head.setValue(3)
    editor.shots.items.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert editor.shots.dirty and not editor.export.isEnabled()
    save, = [b for b in editor.shots.findChildren(QPushButton) if b.text() == "保存为新预览"]
    # A late save must not consume the pending edit. Resume only after
    # explicitly re-reading the same source and saved shot version.
    current = Project.load(editor.project.path)
    current.save()
    snapshot = current.path.read_bytes()
    intended = editor.shots.options()
    run(editor, save, 5)
    assert current.path.read_bytes() == snapshot
    assert editor.reload.isVisible() and editor.shots.dirty
    click(editor.reload)
    assert editor.project.revision == current.revision and not editor.reload.isVisible()
    assert editor.version.key == first and editor.shots.options() == intended
    run(editor, save)
    trimmed = editor.version
    assert not editor.shots.dirty and editor.history.count() == 3
    with patch.object(QFileDialog, "getExistingDirectory", return_value=str(editor.root)):
        click(editor.open)
    picture(editor, 0, 640, False)
    assert editor.version.key == trimmed.key
    final = tmp_path / "成片.mp4"
    with patch.object(editor, "_ask", return_value=False):
        click(editor.export)
        assert not editor.runner.busy
    with patch.object(editor, "_ask", return_value=True):
        choose(editor, editor.export, "getSaveFileName", final)
    picture(editor, 0, 1920, False)
    for path, count, cue in ((original, 120, 2.5), (portrait, 120, 2.5), (trimmed.path, 57, .4), (final, 57, .4)):
        video, audio = run_ffprobe_json(tools, path)["streams"]
        assert int(video["nb_frames"]) == count and audio["codec_name"] == "aac"
        assert audio_onset_seconds(tools, path) == pytest.approx(cue, abs=.02)
    saved = Project.load(editor.root / PROJECT_FILENAME)
    assert saved.sequences[first].aspect == "16:9" and saved.sequences[trimmed.key] == editor.version.plan
    assert original.read_bytes() == before and not list(tmp_path.rglob("*.partial"))


def test_failed_import_and_cancel_do_not_lose_the_project(editor, tmp_path, tools):
    pane = editor.input
    project = editor.root / PROJECT_FILENAME
    before = project.read_bytes()
    with patch.object(QFileDialog, "getOpenFileName", return_value=("", "")):
        click(pane.x6)
    assert "SDK" in editor.info.text()
    damaged = tmp_path / "cancelled.mp4"
    damaged.write_bytes(b"not a movie")
    choose(editor, pane.standard, "getOpenFileName", damaged, 4)
    assert "文件可读性" in editor.info.text()
    assert project.read_bytes() == before
    source = make_marker_equirect(tools, tmp_path / "source.mp4", yaw_deg=-90, pitch_deg=0, frames=120)
    choose(editor, pane.standard, "getOpenFileName", source)
    model = OfflineLM().start()
    try:
        configure(editor, model)
        model.chat_script.append({"delay": 15, "raw": "{}"})
        click(pane.autocut)
        wait_for(editor, lambda: bool(model.chat_calls))
        assert not pane.autocut.isEnabled() and not editor.open.isEnabled()
        started = time.monotonic()
        click(editor.stop)
        assert time.monotonic() - started < 1 and "正在取消" in editor.info.text()
        wait_for(editor, lambda: not editor.runner.busy, 10)
        assert "取消" in editor.info.text() and not Project.load(project).sequences
        assert not list(tmp_path.rglob("*.partial"))
        fill_observe_script(model, 2)
        recommend(model)
        run(editor, pane.autocut)
    finally:
        model.stop()
    picture(editor, 0, 640, True)
    preview = editor.version.path
    saved = preview.read_bytes()
    with patch.object(editor, "_ask", return_value=True):
        choose(editor, editor.export, "getSaveFileName", preview, 5)
        assert "同名文件" in editor.info.text() and preview.read_bytes() == saved
        Project.load(project).save()
        modified = project.read_bytes()
        output = tmp_path / "stale.mp4"
        choose(editor, editor.export, "getSaveFileName", output, 5)
        assert "重新打开" in editor.info.text() and not output.exists()
        assert project.read_bytes() == modified


def test_job_finishing_in_the_close_dialog_still_closes_the_window(editor, tmp_path):
    other = tmp_path / "新工程"
    other.mkdir()

    def finish_during_dialog(*args):
        wait_for(editor, lambda: not editor.runner.busy)
        return True

    with patch.object(QFileDialog, "getExistingDirectory", return_value=str(other)):
        click(editor.new)
    assert editor.runner.busy
    with patch.object(editor, "_ask", side_effect=finish_during_dialog):
        assert editor.close()
    assert not editor.isVisible() and editor.pending is None
    assert editor.root == other


def test_cancel_during_import_does_not_blame_the_file(editor, tmp_path, tools):
    source = make_marker_equirect(tools, tmp_path / "valid.mp4", yaw_deg=0, pitch_deg=0, frames=120)
    snapshot = editor.project.path.read_bytes()
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(source), "")):
        click(editor.input.standard)
    click(editor.stop)
    wait_for(editor, lambda: not editor.runner.busy, 10)
    assert "已取消" in editor.info.text()
    assert editor.project.path.read_bytes() == snapshot and not list(tmp_path.rglob("*.partial"))


def test_hdr_and_model_timeout_leave_a_retry_path(editor, tmp_path, tools):
    from conftest import run_ffmpeg

    pane = editor.input
    hdr = tmp_path / "hdr.mp4"
    result = run_ffmpeg(tools, [
        "-f", "lavfi", "-i", "color=black:size=384x192:rate=30:duration=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p10le",
        "-vf", "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=tv",
        str(hdr),
    ])
    assert result.returncode == 0
    assert run_ffprobe_json(tools, hdr)["streams"][0]["color_transfer"] == "smpte2084"
    before = editor.project.path.read_bytes()
    choose(editor, pane.standard, "getOpenFileName", hdr, 2)
    assert "HDR" in editor.info.text() and editor.project.path.read_bytes() == before

    src = make_marker_equirect(tools, tmp_path / "standard.mp4", yaw_deg=-90, pitch_deg=0, frames=120)
    choose(editor, pane.standard, "getOpenFileName", src)
    model = OfflineLM().start()
    try:
        configure(editor, model)
        model.chat_script.extend([{"delay": 4, "raw": "{}"}] * 3)
        draft = editor.root / "试剪.mp4"
        args = [*pane.options(), "--timeout", "0.7", "--model-budget", "1.5"]
        with patch.object(editor, "_draft", return_value=draft), patch.object(pane, "options", return_value=args):
            run(editor, pane.autocut, 4)
        assert "超时" in editor.info.text() and not draft.exists() and model.chat_calls
        diagnostic = draft.with_suffix(".analysis.json")
        record = diagnostic.read_bytes()
        assert not Project.load(editor.project.path).sequences
    finally:
        model.stop()

    model = OfflineLM().start()
    try:
        configure(editor, model)
        fill_observe_script(model, 2)
        recommend(model)
        run(editor, pane.autocut)
        assert editor.version.path.is_file() and diagnostic.read_bytes() == record
    finally:
        model.stop()
