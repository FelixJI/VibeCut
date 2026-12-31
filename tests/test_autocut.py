"""From one local focus request to an editable preview and offline recovery."""
import json
import os
from fractions import Fraction as F

import pytest
from analysis_offline_server import OfflineLM, select_payload
from conftest import (audio_onset_seconds, make_marker_equirect, make_tone_audio, mux_av,
                      requires_ffmpeg, run_ffprobe_json)
from test_analysis_service import fill_observe_script
from test_recut import center_pixels

from vibecut import cli
from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView, EditPlan
from vibecut.core.project import PROJECT_FILENAME, Project


def run(*args):
    return cli.main(list(map(str, args)))


def focus_args(lm):
    return ["--focus", "风景优先，剪出4秒", "--samples", 2, "--projection", "equirect",
            "--endpoint", lm.base_url, "--cpu"]


def recommend(lm):
    lm.chat_script.append({"content": select_payload([
        dict(candidate_id=cid, img_ids=[image], relevance=0.98, confidence=0.95, reason="clear")
        for cid, image in [("c0003", "s00.eq-90"), ("c0010", "s01.eq+90")]
    ])})


@pytest.mark.parametrize("launcher", ["vibecut", "uv run vibecut"])
def test_help_examples_keep_launcher_without_changing_usage_errors(launcher, monkeypatch, capsys, tmp_path):
    if launcher == "vibecut":
        monkeypatch.delenv("UV", raising=False)
    else:
        monkeypatch.setenv("UV", "local-launcher-path")
    with pytest.raises(SystemExit) as shown:
        run("--help")
    assert shown.value.code == 0
    help_text = capsys.readouterr().out
    assert any(line.strip().startswith(f"{launcher} autocut ") for line in help_text.splitlines())
    assert "local-launcher-path" not in help_text

    with pytest.raises(SystemExit) as invalid:
        run("init", tmp_path / "trip", "--fps", "1/0")
    assert invalid.value.code == 2
    assert capsys.readouterr().err.startswith("usage: vibecut init ")


@requires_ffmpeg
def test_one_step_preview_reopens_reuses_and_reedits_without_a_model(tools, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    pano = make_marker_equirect(tools, tmp_path / "marker.mp4", yaw_deg=-90, pitch_deg=0, span_deg=9, frames=120)
    tone = make_tone_audio(tools, tmp_path / "tone.m4a", seconds=4, onset_s=2.5)
    src = mux_av(tools, pano, tone, tmp_path / "旅行 原片.mp4", audio_offset_s=0)
    root = tmp_path / "新 工程"
    dest = root / "预览 竖版.mp4"
    draft = dest.with_suffix(".analysis.json")
    lm = OfflineLM().start()
    try:
        fill_observe_script(lm, 2)
        recommend(lm)
        args = ["autocut", root, src, dest, "--aspect", "9:16", *focus_args(lm)]
        assert run(*args) == 0
        report = capsys.readouterr().out
        assert [c["images"] for c in lm.chat_calls] == [8, 6, 8, 6, 0]
        doc = json.loads(draft.read_text(encoding="utf-8"))
        assert doc["plan_status"] == "complete" and len(doc["plan"]["segments"]) == 2
        saved = Project.load(root / PROJECT_FILENAME)
        sid, = saved.sources
        job, = saved.sequences
        sequence = saved.sequences[job]
        assert saved.jobs[-1].status == "succeeded"
        assert sequence.aspect == "9:16" and sequence.duration_rel == 4 and sequence.project_fps == 30
        assert all(word in report for word in (str(draft), job[:8], "9:16", "30 fps", "recut"))
        v, a = run_ffprobe_json(tools, dest)["streams"]
        assert (v["width"], v["height"], int(v["nb_frames"])) == (360, 640, 120)
        assert a["codec_name"] == "aac" and audio_onset_seconds(tools, dest) == pytest.approx(2.5, abs=0.04)
        pixels = center_pixels(tools, dest)
        assert min(pixels[:60]) > 200 and max(pixels[60:]) < 40
        automatic = draft.read_bytes()
        manual = EditPlan(CONTRACT_VERSION, sid, F(0), F(1), saved.fps,
                          CameraPath(CONTRACT_VERSION, ((F(0), CameraView(12)),)))
        saved.plans["locked"] = manual
        saved.save()
        before = saved.path.read_bytes()
        assert run(*args) == 5
        assert saved.path.read_bytes() == before and draft.read_bytes() == automatic

        # Both final names fit a directory entry. Temp suffixes must still fit.
        repeat = tmp_path / ("另一版" + "x" * 226 + ".mp4")
        assert run("autocut", saved.path, src, repeat, *focus_args(lm)) == 0
        assert len(lm.chat_calls) == 5
        meter = json.loads(repeat.with_suffix(".analysis.json").read_text(encoding="utf-8"))["metering"]
        assert meter["request_count"] == 0 and meter["cache"]["observation_batches_hit"] == 4
        assert meter["cache"]["selection"] == "hit"

        # Another application wins the output name while selection runs.
        # The saved analysis should suffice for a retry without the model.
        busy = tmp_path / "busy.mp4"
        recommend(lm)
        publish = cli._write_result_noclobber

        def competing_output(*args, **kwargs):
            with busy.open("xb") as f:
                f.write(b"other output")
            return publish(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(cli, "_write_result_noclobber", competing_output)
            assert run("autocut", root, src, busy, *focus_args(lm), "--target-duration", 3) == 5
        assert busy.read_bytes() == b"other output" and len(lm.chat_calls) == 6
        recovery = busy.with_suffix(".analysis.json")
        retry_data = json.loads(recovery.read_text(encoding="utf-8"))
        assert retry_data["metering"]["cache"]["observation_batches_hit"] == 4
        assert retry_data["metering"]["request_count"] == 1 and retry_data["plan"]["segments"]
    finally:
        lm.stop()
    current = Project.load(saved.path)
    assert current.plans["locked"] == manual and current.sequences[job] == sequence
    assert len(current.sequences) == 2 and current.sequences[current.jobs[-1].job_id].aspect == "16:9"
    recovered = tmp_path / "retry.mp4"
    assert run("render-sequence", root, recovery, recovered, "--from-analysis", "--preview", "--cpu") == 0
    assert recovered.is_file() and busy.read_bytes() == b"other output"
    assert run("shots", root, job[:8]) == 0
    edited = tmp_path / "edit.mp4"
    assert run("recut", root, job[:8], edited, "--keep", 1, "--cpu") == 2
    assert not edited.exists()
    assert run("recut", root, job[:8], edited, "--keep", 1, "--preview", "--cpu") == 0
    assert len(center_pixels(tools, edited)) == 60 and draft.read_bytes() == automatic


@requires_ffmpeg
def test_reopen_registered_proxy_in_another_working_directory(tmp_path, tools, monkeypatch):
    import shutil
    from dataclasses import replace
    from pathlib import Path

    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "旅行 工程"
    src = make_marker_equirect(tools, tmp_path / "原片.mp4", yaw_deg=-90, pitch_deg=0,
                               span_deg=9, fps=F(5), frames=20)
    assert run("init", root.name, "--fps", 5) == 0
    register = ("add-source", root.name, src, "--projection", "equirect", "--make-proxy")
    assert run(*register) == 0
    proxy, = Project.load(root / PROJECT_FILENAME).assets
    actual = Path(proxy.path).absolute()
    assert run(*register) == 0
    project = Project.load(root / PROJECT_FILENAME)
    warm, = project.assets

    # Earlier CLI versions saved the caller's relative path on cache hits.
    relative = actual.relative_to(tmp_path)
    project.assets = [replace(proxy, path=str(relative))]
    project.save()
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    lm = OfflineLM().start()
    try:
        fill_observe_script(lm, 2)
        recommend(lm)
        dest = other / "preview.mp4"
        assert run("autocut", root, src, dest, *focus_args(lm)) == 0
        assert len(center_pixels(tools, dest)) == 20 and len(lm.chat_calls) == 5
        assert Project.load(project.path).assets == project.assets
        assert Path(warm.path).samefile(actual) and warm.asset_id == proxy.asset_id

        # Even a full cache copy here must not substitute for the project's missing proxy.
        shutil.copytree(actual.parent, relative.parent)
        actual.rename(tmp_path / "offline.bin")
        failed = other / "missing.mp4"
        assert run("autocut", project.path, src, failed, *focus_args(lm)) == 4
        assert not failed.exists() and len(lm.chat_calls) == 5
    finally:
        lm.stop()


@requires_ffmpeg
def test_offline_example_avoids_missing_media_even_after_a_race(tmp_path, tools, monkeypatch, capsys):
    import shlex
    from dataclasses import replace
    from pathlib import Path
    from vibecut.render import static

    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    root = tmp_path / "trip"
    dest = tmp_path / "draft.mp4"
    original = make_marker_equirect(tools, tmp_path / "draft-1.mp4", yaw_deg=0, pitch_deg=0, frames=30)
    src = make_marker_equirect(tools, tmp_path / "new.mp4", yaw_deg=-90, pitch_deg=0, frames=120)
    assert run("init", root, "--fps", 30) == 0
    assert run("add-source", root, original, "--projection", "equirect", "--make-proxy") == 0
    saved = Project.load(root / PROJECT_FILENAME)
    proxy, = saved.assets
    # A missing asset also needs its containing directory back.
    folder = tmp_path / "draft-3.mp4"
    saved.assets = [replace(proxy, path=str(folder / "proxy.mp4"))]
    saved.save()
    away = original.rename(tmp_path / "away.mp4")
    lm = OfflineLM().start()
    try:
        fill_observe_script(lm, 2)
        recommend(lm)
        assert run("autocut", root, src, dest, *focus_args(lm)) == 0
        report = capsys.readouterr().out
    finally:
        lm.stop()

    recut = next(line for line in report.splitlines() if line.startswith("重剪预览"))
    args = shlex.split(recut.split(" vibecut ", 1)[1])
    assert args[0] == "recut" and "--unique-suffix" in args
    claimed = tmp_path / "draft-2.mp4"
    commit = static.commit_artifact

    def compete(tmp, path):
        if path == claimed:
            with path.open("xb") as file:
                file.write(b"other job")
        return commit(tmp, path)

    with monkeypatch.context() as patch:
        patch.setattr(static, "commit_artifact", compete)
        assert run(*args) == 0
    assert not original.exists() and not folder.exists()
    assert claimed.read_bytes() == b"other job"
    actual = tmp_path / "draft-4.mp4"
    reopened = Project.load(saved.path)
    assert Path(reopened.jobs[-1].artifact) == actual and len(center_pixels(tools, actual)) == 120

    before = saved.path.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(static, "content_fingerprint", lambda *a, **kw: pytest.fail("read source despite conflict"))
        for conflict in (original, original / "child.mp4", folder, folder / "proxy.mp4"):
            assert run("recut", root, args[2], conflict, "--preview", "--cpu") == 5
        patch.setattr(static, "_MAX_UNIQUE_SUFFIX", 3)
        assert run(*args) == 5  # all names are occupied or reserved
    assert not original.exists() and not folder.exists() and saved.path.read_bytes() == before
    away.rename(original)
    assert run("add-source", root, original, "--projection", "equirect") == 0
    assert len(Project.load(saved.path).sources) == 2


@pytest.mark.parametrize("command, model", [("autocut", ""), ("autocut", "  "), ("analyze", "")])
def test_explicit_blank_model_never_uses_the_default(command, model, tmp_path, monkeypatch, capsys):
    def unexpected():
        pytest.fail("an invalid explicit model must stop before media work")

    monkeypatch.setattr(cli, "_resolve_tools", unexpected)
    args = [command, tmp_path / "project", tmp_path / "in.mp4"]
    if command == "autocut":
        args.append(tmp_path / "out.mp4")
    assert run(*args, "--focus", "风景", f"--model={model}") == 2
    assert "--model" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("case,exit_code", [
    ("source", 5), ("existing", 5), ("analysis", 5), ("type", 2),
    ("endpoint", 2), ("directory", 5), ("project", 5), ("ancestor", 5),
    ("parent", 5), ("missing_file", 2), ("record", 5), ("invalid_time", 2),
])
def test_refuse_conflicts_and_invalid_inputs_before_probe(tmp_path, monkeypatch, case, exit_code):
    source = tmp_path / "in.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "out.mp4"
    root = tmp_path / "project"
    extra = []
    if case == "source":
        output = source
    elif case == "existing":
        output.write_bytes(b"previous")
    elif case == "analysis":
        output.with_suffix(".analysis.json").write_bytes(b"saved analysis")
    elif case == "type":
        output = output.with_suffix(".avi")
    elif case == "endpoint":
        extra = ["--endpoint", "https://example.invalid"]
    elif case == "directory":
        output.mkdir()
    elif case == "project":
        root = output
    elif case == "ancestor":
        root = output / "subfolder"
    elif case == "parent":
        output = source / "draft.mp4"
    elif case == "missing_file":
        root = tmp_path / "missing.json"
    elif case == "record":
        root = output.with_suffix(".analysis.json") / "nested"
    elif case == "invalid_time":
        extra = ["--render-timeout", "inf"]

    def unexpected(*args, **kwargs):
        pytest.fail("obvious collisions must not start the media pipeline")

    monkeypatch.setattr(cli, "_probe_or_exit", unexpected)
    monkeypatch.setattr(cli, "_resolve_tools", object)
    files = {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    assert run("autocut", root, source, output, "--focus", "风景", *extra) == exit_code
    assert {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == files
    assert not root.exists()


@pytest.mark.parametrize("case", ["source", "alias", "destination_parent"])
def test_project_lock_conflicts_do_not_start_media_work(tmp_path, monkeypatch, capsys, case):
    import os

    root = tmp_path / "project"
    root.mkdir()
    saved = Project.create(root)
    src = tmp_path / "in.mp4"
    src.write_bytes(b"panorama")
    out = tmp_path / "out.mp4"
    if case == "destination_parent":
        out = saved.lock_path / out.name
    else:
        os.link(src, saved.lock_path)
        if case == "source":
            src = saved.lock_path

    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(cli, "_probe_or_exit", lambda *args: pytest.fail("probed despite a lock conflict"))
    assert run("autocut", root, src, out, "--focus", "风景") == 5
    assert "工程锁" in capsys.readouterr().err
    assert src.read_bytes() == b"panorama" and not saved.path.exists()
    assert not out.exists() and not out.with_suffix(".analysis.json").exists()
    if case == "destination_parent":
        assert not saved.lock_path.exists()


@pytest.mark.parametrize("spelling", ["hardlink", "long"])
def test_replaced_source_cannot_be_registered_again_by_another_name(tmp_path, monkeypatch, capsys, spelling):
    from dataclasses import replace
    from pathlib import Path
    from test_contracts import make_source
    from vibecut.core.project import ProjectError

    original = tmp_path / "active.mp4"
    original.write_bytes(b"new picture")
    if spelling == "long":
        if os.name != "nt":
            pytest.skip("Windows long path prefix")
        alias = Path("\\\\?\\" + str(original))
    else:
        alias = tmp_path / "other.mp4"
        os.link(original, alias)
    assert original.samefile(alias)
    saved = Project.create(tmp_path / "project")
    registered = replace(make_source(), path=str(original))
    saved.add_source(registered)
    saved.save()
    before = saved.path.read_bytes()
    replacement = replace(registered, path=str(alias), source_id="v1:" + "cd" * 8, content_fingerprint="cd" * 32)
    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(cli, "_probe_or_exit", lambda *args: (replacement, 0))
    monkeypatch.setattr("vibecut.analysis.service.analyze", lambda *a, **k: pytest.fail("analyzed a changed source"))
    out = tmp_path / "edits" / "new.mp4"
    for command in (["autocut", saved.path, alias, out, "--focus", "风景"],
                    ["analyze", saved.path, alias, "--focus", "风景"],
                    ["add-source", saved.path, alias]):
        assert run(*command) == 5
        assert "changed since ingest" in capsys.readouterr().err
        assert saved.path.read_bytes() == before and not out.parent.exists()

    # An alternate spelling of one location is not a move to a different filename.
    unchanged = replace(registered, path=str(alias))
    if spelling == "long":
        saved.add_source(unchanged)
    else:
        with pytest.raises(ProjectError, match="relocation"):
            saved.add_source(unchanged)
    assert saved.sources == {registered.source_id: registered}


@pytest.mark.skipif(os.name != "nt", reason="Windows filename rules")
def test_invalid_windows_names_stop_before_opening_the_project(tmp_path, monkeypatch):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"source")
    root = tmp_path / "project"
    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(cli, "_probe_or_exit", lambda *args: pytest.fail("probed before checking filenames"))
    for name in ("湖边 | 骑行.mp4", "日落?.mp4", "NUL.mp4", "x" * 242 + ".mp4"):
        assert run("autocut", root, src, tmp_path / name, "--focus", "风景") == 5
        assert not root.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows extended paths")
@pytest.mark.parametrize("entry", ["preview", "analysis", "record", "output"])
def test_extended_parent_steps_leave_both_names_free_for_retry(tmp_path, monkeypatch, entry):
    from pathlib import Path

    src = tmp_path / "in.mp4"
    src.write_bytes(b"source")
    out = tmp_path / "draft.mp4"
    draft = out.with_suffix(".analysis.json")
    project = tmp_path / "saved"
    root = draft if entry == "analysis" else out
    bad = Path("\\\\?\\" + str(root)) / ".." / "saved"
    if entry == "record":
        bad /= PROJECT_FILENAME
    if entry == "output":
        bad = project
        out_arg = Path("\\\\?\\" + str(draft)) / ".." / out.name
    else:
        out_arg = out
    probes = []
    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(cli, "_probe_or_exit", lambda path, *_: (probes.append(path), 4))

    assert run("autocut", bad, src, out_arg, "--focus", "风景") == 5
    assert not probes and list(tmp_path.iterdir()) == [src]
    assert run("autocut", project, src, out, "--focus", "风景") == 4
    assert probes == [src] and not out.exists() and not draft.exists()


@pytest.mark.parametrize("name", ["draft.mp4", "draft.analysis.json"])
def test_project_parent_steps_do_not_create_unused_output_directories(tmp_path, monkeypatch, name):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"source")
    out = tmp_path / "draft.mp4"
    project = tmp_path / name / ".." / "saved"
    probes = []
    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(cli, "_probe_or_exit", lambda path, *_: (probes.append(path), 4))

    assert run("autocut", project, src, out, "--focus", "风景") == 4
    assert probes == [src]
    assert {p.name for p in tmp_path.iterdir()} == {src.name, "saved"}


def test_output_location_rules_keep_legal_names_across_platforms():
    from pathlib import PurePosixPath, PureWindowsPath

    from vibecut.core.output_paths import location_key, output_name_error

    for plain, extended in ((r"D:\trip", r"\\?\D:\trip"),
                            (r"\\server\share\trip", r"\\?\UNC\server\share\trip")):
        normal = PureWindowsPath(plain, "原片.mp4")
        alias = PureWindowsPath(extended, "原片.mp4")
        assert not output_name_error(alias)
        assert output_name_error(alias / ".." / "saved")
        assert location_key(alias) == location_key(normal)
        assert not output_name_error(normal.parent / ".." / "备选 v2.1" / ".draft.mp4")
        for part in ('clip.mp4:preview.mp4', 'a|b', 'foo?', 'a\tb', 'nul.mov', 'Com¹', 'LPT3.txt'):
            assert output_name_error(normal.parent / part / "draft.mp4")
        assert not output_name_error(normal.parent / "comfort" / "auxiliary.mp4")
    for title in ("旅:风景.mp4", "9:00.mp4", "?:标题.mp4"):
        assert output_name_error(PureWindowsPath(title))
    assert not output_name_error(PureWindowsPath("D:风景.mp4"))
    unix = PurePosixPath("/mnt/trip/scene. /take:2.mp4")
    assert not output_name_error(unix)
    assert location_key(unix) == unix and location_key(unix) != PurePosixPath("/mnt/trip/scene/take:2.mp4")


@pytest.mark.skipif(os.name != "nt", reason="Windows directory creation aliases")
@pytest.mark.parametrize("command", ["autocut", "recut"])
def test_windows_output_alias_cannot_occupy_missing_original(tmp_path, monkeypatch, command):
    from dataclasses import replace
    from pathlib import Path
    from test_contracts import make_source
    from test_sequence import sequence
    from vibecut.render import static

    source = tmp_path / "pano.mp4"
    source.write_bytes(b"active")
    away = tmp_path / "away.mp4"
    project = Project.create(tmp_path / "saved")
    active = replace(make_source(), path=str(source))
    project.add_source(active)
    project.add_source(replace(make_source(), source_id="v1:" + "cd" * 8,
                               content_fingerprint="cd" * 32, path=str(away)))
    project.sequences["original"] = sequence(active, audio=False)
    project.save()
    before = project.path.read_bytes()

    def unexpected_read(*args, **kwargs):
        pytest.fail("started media work despite a directory alias")

    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(cli, "_probe_or_exit", unexpected_read)
    monkeypatch.setattr(static, "content_fingerprint", unexpected_read)
    for directory in (tmp_path / "away.mp4.", tmp_path / "away.mp4 ", Path("\\\\?\\" + str(away))):
        destination = directory / "new" / "preview.mp4"
        if command == "autocut":
            assert run(command, project.path, source, destination, "--focus", "风景") == 5
        else:
            assert run(command, project.path, "original", destination, "--preview", "--unique-suffix") == 5
        assert not away.exists() and project.path.read_bytes() == before


@pytest.mark.parametrize("sidecar", [False, True])
def test_autocut_rechecks_names_before_sending_images(tmp_path, monkeypatch, sidecar):
    from dataclasses import replace
    from test_contracts import make_source
    from vibecut.analysis import service

    root = tmp_path / "project"
    src = tmp_path / "in.mp4"
    src.write_bytes(b"input")
    out = tmp_path / "draft.mp4"
    other = out.with_suffix(".analysis.json") if sidecar else out

    def probe(*args):
        other.write_bytes(b"another job")
        return replace(make_source(), path=str(src)), 0

    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(cli, "_probe_or_exit", probe)
    monkeypatch.setattr(service, "analyze", lambda *a, **kw: pytest.fail("started despite a known conflict"))
    assert run("autocut", root, src, out, "--focus", "风景") == 5
    assert other.read_bytes() == b"another job" and not (root / PROJECT_FILENAME).exists()


def _directory_link(link, target):
    if os.name == "nt":
        # Exercise real junctions without requiring symbolic-link privileges.
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def _dangling_directory_link(link, target):
    target.mkdir()
    _directory_link(link, target)
    target.rename(link.with_name(link.name + ".moved"))
    assert os.path.lexists(link) and not link.exists()


@pytest.mark.parametrize("stage", ["probe", "analysis", "publish", "temporary", "resolve", "cleanup", "preview"])
def test_redirected_output_folder_cannot_block_restoring_a_source(tmp_path, monkeypatch, stage):
    from dataclasses import replace
    from test_contracts import make_source
    from vibecut.analysis import service
    from vibecut.analysis.plan import AnalysisResult, MeteringReport

    src = tmp_path / "in.mp4"
    src.write_bytes(b"input")
    source = replace(make_source(), path=str(src))
    dest = tmp_path / "export"
    dest.mkdir()
    moved = tmp_path / "export-old"
    archive = tmp_path / "archive"
    archive.mkdir()
    folder = dest / "new" if stage == "probe" else dest
    out = folder / "draft.mp4"
    reserved = archive / ("new" if stage == "probe" else "draft.analysis.json")
    project = Project.create(tmp_path / "project")
    project.add_source(replace(make_source(), path=str(reserved / "original.mp4"),
                               source_id="v1:" + "cd" * 8, content_fingerprint="cd" * 32))
    project.save()

    def redirect(when):
        if when == stage:
            dest.rename(moved)
            _directory_link(dest, archive)

    def probe(*args):
        redirect("probe")
        return source, 0

    def analyze(*args, **kwargs):
        assert stage != "probe", "started analysis after the folder changed"
        redirect("analysis")
        return AnalysisResult(status="failed", plan_status=None, source_id=source.source_id, asset_id="proxy",
                              focus={}, plan=None, candidates=(), observations=(), model_info=None,
                              diagnostics=(), metering=MeteringReport())

    publish = cli._write_result_noclobber

    def race(*args, **kwargs):
        redirect("publish")
        saved = publish(*args, **kwargs)
        redirect("preview")
        return saved

    check = Project.check_revision

    def before_commit(self):
        check(self)
        if stage == "temporary" and (files := list(dest.glob("*.tmp"))):
            redirect("temporary")
            (archive / files[0].name).write_bytes(b"other work")

    media = cli._project_media_paths

    def offline_paths(current):
        paths = media(current)
        if stage in ("resolve", "cleanup") and not moved.exists() and (files := list(dest.glob("*.tmp"))):
            if (dest / "draft.analysis.json").exists() == (stage == "cleanup"):
                redirect(stage)
                (archive / files[0].name).write_bytes(b"other work")
        return paths

    monkeypatch.setattr(cli, "_project_media_paths", offline_paths)
    monkeypatch.setattr(Project, "check_revision", before_commit)
    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(cli, "_probe_or_exit", probe)
    monkeypatch.setattr(service.ModelClient, "probe", lambda self, **kwargs: {"id": "fixture"})
    monkeypatch.setattr(service, "analyze", analyze)
    monkeypatch.setattr(cli, "_write_result_noclobber", race)
    assert run("autocut", project.path, src, out, "--focus", "风景") == 5
    assert dest.samefile(archive)
    if stage in ("temporary", "resolve", "cleanup"):
        assert [p.read_bytes() for p in archive.iterdir()] == [b"other work"]
    else:
        assert not list(archive.iterdir())
    assert not Project.load(project.path).jobs
    assert (moved / "draft.analysis.json").exists() == (stage in ("preview", "cleanup"))
    reserved.mkdir()
    (reserved / "original.mp4").write_bytes(b"restored")


@requires_ffmpeg
def test_autocut_keeps_analysis_and_preview_in_the_same_folder(tmp_path, tools, monkeypatch):
    from vibecut.render import dynamic

    src = make_marker_equirect(tools, tmp_path / "in.mp4", yaw_deg=-90, pitch_deg=0, frames=120)
    root = tmp_path / "project"
    folder = tmp_path / "previews"
    moved = tmp_path / "original"
    out = folder / "draft.mp4"
    draft = out.with_suffix(".analysis.json")
    render = dynamic.render_sequence

    def switch(*args, **kwargs):
        assert draft.is_file() and not out.exists()
        folder.rename(moved)
        folder.mkdir()
        return render(*args, **kwargs)

    monkeypatch.setattr(cli, "_resolve_tools", lambda: tools)
    lm = OfflineLM().start()
    try:
        fill_observe_script(lm, 2)
        recommend(lm)
        with monkeypatch.context() as patch:
            patch.setattr(dynamic, "render_sequence", switch)
            assert run("autocut", root, src, out, *focus_args(lm)) == 5
    finally:
        lm.stop()
    assert not list(folder.iterdir()) and not Project.load(root / PROJECT_FILENAME).jobs
    original = moved / draft.name
    assert original.is_file()
    assert run("render-sequence", root, original, out, "--from-analysis", "--preview", "--cpu") == 0
    assert out.is_file()


@pytest.mark.parametrize("after_link", [False, True])
def test_analysis_never_publishes_or_removes_a_replaced_temporary(tmp_path, after_link):
    from vibecut.core.project import ProjectError

    out = tmp_path / "preview.analysis.json"
    archive = tmp_path / "original"
    payload = {"status": "complete"}

    def replace_entry():
        if out.exists() == after_link and not archive.exists() and (entries := list(tmp_path.glob("*.tmp"))):
            temporary, = entries
            temporary.rename(archive)
            temporary.write_bytes(b"other work")

    def save():
        return cli._write_result_noclobber(out, payload, before_publish=replace_entry, check_output=replace_entry)

    if after_link:
        assert save()
        assert json.loads(out.read_bytes()) == payload
    else:
        with pytest.raises(ProjectError):
            save()
        assert not out.exists()
    assert json.loads(archive.read_bytes()) == payload
    assert [p.read_bytes() for p in tmp_path.glob("*.tmp")] == [b"other work"]


def _preview_project(tmp_path, tools):
    from test_sequence import sequence
    from vibecut.media.probe import probe_source

    src = make_marker_equirect(tools, tmp_path / "in.mp4", yaw_deg=0, pitch_deg=0, frames=15)
    active = probe_source(src, tools, declared_projection="equirect")
    project = Project.create(tmp_path / "project")
    project.add_source(active)
    project.sequences["original"] = sequence(active, audio=False)
    project.save()
    return project


@requires_ffmpeg
@pytest.mark.parametrize("stage", ["encode", "commit", "rewrite", "numbered", "cache", "final"])
def test_recut_keeps_replaced_temporary_out_of_encode_commit_and_cache(tmp_path, tools, monkeypatch, stage):
    from vibecut.render import dynamic, static

    project = _preview_project(tmp_path, tools)
    out = tmp_path / "preview.mp4"
    other = tmp_path / "other"
    other.write_bytes(b"other work")
    archived = tmp_path / "archived"

    def swap(when):
        if when != stage or archived.exists():
            return
        temporary, = tmp_path.glob("*.partial")
        if stage == "rewrite":
            temporary.write_bytes(b"other work")
            return
        path = out if stage == "final" else temporary
        path.rename(archived)
        os.link(other, path)

    build = dynamic.build_sequence_argv
    reserve = static._reserved_outputs
    publish = static.commit_artifact
    put = static.Cache.put_atomic

    def prepare(*args, **kwargs):
        result = build(*args, **kwargs)
        swap("encode")
        return result

    def before_commit(*args, **kwargs):
        if list(tmp_path.glob("*.partial")):
            swap("commit")
            swap("rewrite")
        return reserve(*args, **kwargs)

    def collide(tmp, final):
        if stage == "numbered" and final == out:
            out.write_bytes(b"older preview")
            swap("numbered")
        return publish(tmp, final)

    def cache(*args, **kwargs):
        swap("cache")
        swap("final")
        return put(*args, **kwargs)

    monkeypatch.setattr(cli, "_resolve_tools", lambda: tools)
    with monkeypatch.context() as patch:
        patch.setattr(dynamic, "build_sequence_argv", prepare)
        patch.setattr(static, "_reserved_outputs", before_commit)
        patch.setattr(static, "commit_artifact", collide)
        patch.setattr(static.Cache, "put_atomic", cache)
        rc = run("recut", project.path, "original", out, "--preview", "--cpu", "--unique-suffix")
    assert rc == (0 if stage == "cache" else 5)
    assert other.read_bytes() == b"other work"
    assert not list((project.path.parent / ".vibecut-cache").glob("*.json"))
    if stage == "final":
        assert out.samefile(other)
    else:
        assert [p.read_bytes() for p in tmp_path.glob("*.partial")] == [b"other work"]
        if stage == "cache":
            assert int(run_ffprobe_json(tools, out)["streams"][0]["nb_frames"]) == 15
        elif stage == "numbered":
            assert out.read_bytes() == b"older preview" and not (tmp_path / "preview-1.mp4").exists()
        else:
            assert not out.exists()
    assert Project.load(project.path).jobs[-1].status == ("succeeded" if stage == "cache" else "failed")
    if stage == "cache":
        assert run("recut", project.path, "original", tmp_path / "retry.mp4", "--preview", "--cpu") == 0


@requires_ffmpeg
@pytest.mark.parametrize("stage", ["source", "encode", "commit", "linked", "cache"])
def test_recut_rechecks_output_directory_before_registration_and_commit(tmp_path, tools, monkeypatch, stage):
    from vibecut.render import dynamic, static

    project = _preview_project(tmp_path, tools)
    dest = tmp_path / "export"
    dest.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    out = (dest / "new" if stage == "source" else dest) / "preview.mp4"
    fingerprint = static.content_fingerprint

    def swap(when):
        if when != stage or (tmp_path / "moved").exists():
            return
        if when == "source":
            dest.rename(tmp_path / "moved")
            _directory_link(dest, other)
            return
        # A replacement folder at the same path is not ours either.
        temporary = next(dest.glob("*.partial"), dest / ".other.partial")
        camera, = dest.glob(".vibecut-camera-*")
        dest.rename(tmp_path / "moved")
        dest.mkdir()
        temporary.write_bytes(b"other work")
        if when == "cache":
            out.write_bytes(b"unrelated backup")
        camera.mkdir()
        (camera / "keep").write_bytes(b"other settings")

    def move(*args, **kwargs):
        result = fingerprint(*args, **kwargs)
        swap("commit" if list(dest.glob("*.partial")) else "source")
        return result

    build = dynamic.build_sequence_argv

    def prepare(*args, **kwargs):
        result = build(*args, **kwargs)
        swap("encode")
        return result

    link = os.link

    def publish(tmp, final):
        link(tmp, final)
        if final == out:
            swap("linked")

    cache = static.Cache.put_atomic

    def save_preview(*args, **kwargs):
        swap("cache")
        return cache(*args, **kwargs)

    monkeypatch.setattr(static.Cache, "put_atomic", save_preview)
    monkeypatch.setattr(os, "link", publish)
    monkeypatch.setattr(dynamic, "build_sequence_argv", prepare)
    monkeypatch.setattr(static, "content_fingerprint", move)
    monkeypatch.setattr(cli, "_resolve_tools", lambda: tools)
    assert run("recut", project.path, "original", out, "--preview", "--cpu", "--unique-suffix") == 5
    if stage == "cache":
        assert out.read_bytes() == b"unrelated backup"
    else:
        assert not out.exists()
    assert not list(other.iterdir())
    saved = Project.load(project.path)
    if stage != "source":
        assert saved.jobs[-1].status == "failed"
        assert [p.read_bytes() for p in dest.glob("*.partial")] == [b"other work"]
        assert [p.read_bytes() for p in dest.glob("*/keep")] == [b"other settings"]
        if stage in ("linked", "cache"):
            assert (tmp_path / "moved" / out.name).is_file()
            assert "已提交" in saved.jobs[-1].error
            assert not list((project.path.parent / ".vibecut-cache").glob("*.json"))
    else:
        assert not saved.jobs and list(saved.sequences) == ["original"]


@pytest.mark.parametrize("case", ["output", "analysis", "parent", "record", "lock"])
def test_autocut_refuses_dangling_directory_entries_before_probe(tmp_path, monkeypatch, case):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"input")
    root = tmp_path / "trip"
    root.mkdir()
    path = root / PROJECT_FILENAME
    target = tmp_path / "offline"
    out = tmp_path / "out.mp4"
    link = {"output": out, "analysis": out.with_suffix(".analysis.json"), "parent": tmp_path / "dest",
            "record": path, "lock": Project.create(root).lock_path}[case]
    _dangling_directory_link(link, target)
    if case == "parent":
        out = link / "new" / out.name
    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(cli, "_probe_or_exit", lambda *a: pytest.fail("probed despite an occupied path"))
    assert run("autocut", root, src, out, "--focus", "风景") == 5
    assert os.path.lexists(link) and not target.exists() and not path.is_file()


@requires_ffmpeg
def test_link_arriving_after_analysis_cannot_redirect_preview_or_its_numbered_retry(tmp_path, tools, monkeypatch):
    from pathlib import Path

    root = tmp_path / "trip"
    src = make_marker_equirect(tools, tmp_path / "in.mp4", yaw_deg=-90, pitch_deg=0, frames=120)
    out = tmp_path / "draft.mp4"
    draft = out.with_suffix(".analysis.json")
    target = tmp_path / "offline"
    occupied = tmp_path / "draft-1.mp4"
    publish = cli._write_result_noclobber

    def compete(*args, **kwargs):
        saved = publish(*args, **kwargs)
        assert saved and draft.is_file()
        _dangling_directory_link(out, target)
        return saved

    monkeypatch.setattr(cli, "_resolve_tools", lambda: tools)
    monkeypatch.setattr(cli, "_write_result_noclobber", compete)
    lm = OfflineLM().start()
    try:
        fill_observe_script(lm, 2)
        recommend(lm)
        assert run("autocut", root, src, out, *focus_args(lm)) == 5
    finally:
        lm.stop()
    project = Project.load(root / PROJECT_FILENAME)
    assert not project.sequences and not project.jobs and not target.exists()
    _dangling_directory_link(occupied, target)
    assert run("render-sequence", root, draft, out, "--from-analysis", "--preview", "--cpu", "--unique-suffix") == 0
    actual = tmp_path / "draft-2.mp4"
    assert Path(Project.load(project.path).jobs[-1].artifact) == actual
    assert len(center_pixels(tools, actual)) == 120
    assert os.path.lexists(out) and os.path.lexists(occupied) and not target.exists()


@pytest.mark.parametrize("conflict", ["same", "child", "parent", "analysis"])
def test_missing_registered_source_is_never_replaced_by_preview(tmp_path, monkeypatch, capsys, conflict):
    from dataclasses import replace
    from test_contracts import make_source

    src = tmp_path / "new.mp4"
    src.write_bytes(b"another source")
    out = tmp_path / "missing.mp4"
    saved = Project.create(tmp_path / "saved")
    registered = out
    if conflict == "child":
        out = registered / "draft.mp4"
    elif conflict == "parent":
        registered = out / "recording.mp4"
    elif conflict == "analysis":
        registered = out.with_suffix(".analysis.json") / "recording.mp4"
    saved.add_source(replace(make_source(), path=str(registered)))
    saved.save()
    before = saved.path.read_bytes()
    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(cli, "_probe_or_exit", lambda *a: pytest.fail("known source conflict"))
    assert run("autocut", saved.path, src, out, "--focus", "人物") == 5
    assert "工程素材" in capsys.readouterr().err and not out.exists()
    assert not registered.exists()
    assert saved.path.read_bytes() == before


@requires_ffmpeg
def test_unsupported_panorama_stops_before_model_or_new_project(tmp_path, tools, monkeypatch):
    from vibecut.analysis import service

    src = make_marker_equirect(tools, tmp_path / "unknown.mp4", yaw_deg=0, pitch_deg=0, frames=5)
    raw = src.read_bytes()
    root = tmp_path / "project"
    target = tmp_path / "target.mp4"
    monkeypatch.setattr(cli, "_resolve_tools", lambda: tools)
    monkeypatch.setattr(service, "analyze", lambda *a, **kw: pytest.fail("unsupported source reached analysis"))
    assert run("autocut", root, src, target, "--focus", "风景") != 0
    assert not (root / PROJECT_FILENAME).exists()
    assert not target.exists() and not target.with_suffix(".analysis.json").exists()
    assert src.read_bytes() == raw


@pytest.mark.parametrize("status", ["empty", "cancelled", "ai-unavailable", "failed", "late", "existing"])
def test_autocut_never_publishes_a_false_preview(tmp_path, monkeypatch, capsys, status):
    from dataclasses import replace
    from test_contracts import make_source
    from vibecut.analysis import service
    from vibecut.analysis.plan import AnalysisResult, MeteringReport, SelectionPlan
    from vibecut.core.project import ProjectLockedError

    src = tmp_path / "in.mp4"
    src.write_bytes(b"owned fixture")
    root = tmp_path / "project"
    out = tmp_path / "out.mp4"
    draft = out.with_suffix(".analysis.json")
    path = root / PROJECT_FILENAME
    source = replace(make_source(), path=str(src))
    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(cli, "_probe_or_exit", lambda *args: (source, 0))

    def analyze(*args, **kwargs):
        saved = Project.load(path)
        assert saved.sources[source.source_id] == source
        with pytest.raises(ProjectLockedError), saved.exclusive_lock(timeout_s=0):
            pytest.fail("a competing project task got the lock")
        if status == "existing":
            draft.write_bytes(b"competing writer")
        plan = SelectionPlan("empty", (), F(3), F(0), "no selection") if status == "empty" else None
        return AnalysisResult(status="succeeded" if plan else "failed" if status in ("late", "existing") else status,
                              plan_status="empty" if plan else None, source_id=source.source_id, asset_id="proxy",
                              focus={}, plan=plan, candidates=(), observations=(), model_info=None,
                              diagnostics=({"stage": "select", "message": "no selection"},), metering=MeteringReport())

    monkeypatch.setattr(service.ModelClient, "probe", lambda self, **kwargs: {"id": "fixture"})
    monkeypatch.setattr(service, "analyze", analyze)
    if status == "late":
        publish = cli._write_result_noclobber

        def late(*args, **kwargs):
            old = json.loads(path.read_text(encoding="utf-8"))
            old["revision"] += 1
            path.write_text(json.dumps(old), encoding="utf-8")
            return publish(*args, **kwargs)

        monkeypatch.setattr(cli, "_write_result_noclobber", late)
    assert run("autocut", root, src, out, "--focus", "人物优先") == (5 if status in ("late", "existing") else 4)
    assert not out.exists() and not Project.load(path).sequences
    summary = capsys.readouterr().out
    assert "预览版本" not in summary
    if status == "empty":
        assert "succeeded" not in summary and "没有可预览的选片" in summary
    if status == "late":
        assert not draft.exists()
    elif status == "existing":
        assert draft.read_bytes() == b"competing writer"
    else:
        assert json.loads(draft.read_text(encoding="utf-8"))["status"] == ("succeeded" if status == "empty" else status)


@requires_ffmpeg
def test_one_fps_autocut_keeps_the_selected_frame_and_sound_after_reopen(tools, tmp_path):
    from conftest import _encode_gray_video

    # The high-scoring picture only exists at 2s. A one-second window
    # centred on it would start halfway through the preceding picture.
    black = bytes([16]) * (640 * 320)
    flash = bytes([235]) * len(black)
    pano = _encode_gray_video(tools, tmp_path / "flash.mp4", [black, black, flash, black], 640, 320, F(1))
    tone = make_tone_audio(tools, tmp_path / "cue.m4a", seconds=4, onset_s=2.15)
    src = mux_av(tools, pano, tone, tmp_path / "slow.mp4", audio_offset_s=0)
    root = tmp_path / "project"
    preview = tmp_path / "preview.mp4"
    lm = OfflineLM().start()
    try:
        fill_observe_script(lm, 1)
        lm.chat_script.append({"content": select_payload([
            dict(candidate_id="c0001", img_ids=["s00.eq+150"], relevance=.98, confidence=.95, reason="flash"),
        ])})
        assert run("autocut", root, src, preview, "--focus", "风景优先，剪出1秒", "--samples", 1,
                   "--projection", "equirect", "--endpoint", lm.base_url, "--cpu") == 0
        assert len(lm.chat_calls) == 3
    finally:
        lm.stop()
    draft = preview.with_suffix(".analysis.json")
    shot, = json.loads(draft.read_bytes())["plan"]["segments"]
    assert F(shot["cut_in_rel"]) == 2 and F(shot["cut_out_rel"]) == 3
    assert shot["evidence"][0]["time_rel"] == "2/1"
    other = tmp_path / "tall.mp4"
    assert run("render-sequence", root, draft, other, "--from-analysis", "--aspect", "9:16",
               "--preview", "--cpu") == 0
    for file in (preview, other):
        pixels = center_pixels(tools, file)
        assert len(pixels) == 1 and pixels[0] > 200
        assert audio_onset_seconds(tools, file) == pytest.approx(.15, abs=.03)


@requires_ffmpeg
def test_coverage_replans_the_same_recommendations_and_distinguishes_missing_evidence(tools, tmp_path, capsys):
    src = make_marker_equirect(tools, tmp_path / "whole.mp4", yaw_deg=-90, pitch_deg=0, span_deg=9, frames=120)
    root = tmp_path / "旅行"
    first = tmp_path / "initial.mp4"
    lm = OfflineLM().start()
    try:
        fill_observe_script(lm, 2)
        recommend(lm)
        args = ["--focus", "风景优先，首中尾各选一段，剪出4秒", "--samples", 2,
                "--projection", "equirect", "--endpoint", lm.base_url]
        assert run("autocut", root, src, first, "--cpu", *args) == 0
        assert "首中尾覆盖 2/3" in capsys.readouterr().out
        draft = first.with_suffix(".analysis.json")
        original = draft.read_bytes()
        data = json.loads(original)
        detail, = (d for d in data["diagnostics"] if d["stage"] == "coverage")
        assert data["plan_status"] == "complete" and detail["status"] == "partial"
        assert detail["missing"] == ["中段"] and "没有中段的图像证据" in detail["message"]
        assert [row["time_rel"] for row in detail["matches"]] == ["1/1", "3/1"]
        assert data["metering"]["request_count"] == 5
        for mode in ("focus", "2"):
            assert run("analyze", root, src, *args, "--coverage", mode, "--json") == 0
            replay = json.loads(capsys.readouterr().out)
            assert replay["metering"]["request_count"] == 0
            assert replay["metering"]["cache"]["selection"] == "hit"
            reports = [d for d in replay["diagnostics"] if d["stage"] == "coverage"]
            if mode == "focus":
                assert not reports
            else:
                assert len(reports) == 1 and reports[0]["covered"] == 2 and reports[0]["status"] == "complete"
        assert len(lm.chat_calls) == 5 and draft.read_bytes() == original
    finally:
        lm.stop()
    assert len(center_pixels(tools, first)) == 120


@requires_ffmpeg
def test_marked_image_drives_preview_and_replay_without_a_second_model_call(tools, tmp_path, monkeypatch, capsys):
    from analysis_offline_server import observe_payload
    from vibecut.analysis.views import default_view_set

    monkeypatch.setenv("VIBECUT_FFMPEG", str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE", str(tools.ffprobe))
    source = make_marker_equirect(tools, tmp_path / "pano.mp4", yaw_deg=-90, pitch_deg=0, span_deg=9, frames=120)
    root = tmp_path / "trip"
    preview = tmp_path / "marked.mp4"
    report = preview.with_suffix(".analysis.json")
    lm = OfflineLM().start()
    try:
        args = ("autocut", root, source, preview, *focus_args(lm), "--target-duration", 2)
        for marks in [("4",), ("01:61",), ("0", "1", "2")]:
            assert run(*args, *[value for t in marks for value in ("--at", t)]) == 2
            assert "--at" in capsys.readouterr().err
        assert not (root / PROJECT_FILENAME).exists() and not preview.exists() and not report.exists()
        assert not lm.chat_calls

        for slot in ("f45", "s01"):
            for start in (0, 8):
                ids = [slot + "." + v.view_id for v in default_view_set()[start:start+8]]
                lm.chat_script.append({"content": observe_payload(ids)})
        lm.chat_script.append({"content": select_payload([
            dict(candidate_id="c0003", img_ids=["f45.eq-90"], relevance=0.98, confidence=0.95, reason="clear"),
        ])})
        assert run(*args, "--at", "00:01.51", "--at", "3/2") == 0
        line, = [s for s in capsys.readouterr().out.splitlines() if s.startswith("标记原片帧")]
        assert "3/2 秒" in line and "14/14" in line and "已作选片依据" in line
        saved = report.read_bytes()
        data = json.loads(saved)
        assert data["metering"]["budget"]["marked_times"] == ["3/2"]
        assert data["plan"]["segments"][0]["evidence"][0]["img_id"] == "f45.eq-90"
        assert [c["images"] for c in lm.chat_calls] == [8, 6, 8, 6, 0]
    finally:
        lm.stop()
    portrait = tmp_path / "portrait.mp4"
    assert run("render-sequence", root, report, portrait, "--from-analysis", "--aspect", "9:16",
               "--preview", "--cpu") == 0
    assert saved == report.read_bytes()
    for path in (preview, portrait):
        pixels = list(center_pixels(tools, path))
        assert len(pixels) == 60 and min(pixels) > 180


def test_check_model_never_starts_media_or_loads_and_only_falls_back_on_404(monkeypatch, capsys):
    from vibecut.analysis.transport import LoopbackTransport

    def unexpected(*args, **kwargs):
        pytest.fail("model inventory must not touch a project, media tools or chat")

    calls = []
    status = 404

    def listing(self, path, **kwargs):
        calls.append(path)
        if path != "/v1/models":
            return status, {}
        return 200, {"data": [{"id": "camera"}]}

    monkeypatch.setattr(cli, "_resolve_tools", unexpected)
    monkeypatch.setattr(Project, "load", unexpected)
    monkeypatch.setattr(Project, "create", unexpected)
    monkeypatch.setattr(LoopbackTransport, "post_json", unexpected)
    monkeypatch.setattr(LoopbackTransport, "get_json", listing)
    assert run("check-model", "--json") == 4
    report = json.loads(capsys.readouterr().out)
    assert report["code"] == "model-choice-required" and report["probe_count"] == 3
    assert report["models"] == [{"id": "camera", "state": None, "vision": None}]
    assert calls == ["/api/v1/models", "/api/v0/models", "/v1/models"]
    assert run("check-model", "--model", "camera", "--json") == 0
    info = json.loads(capsys.readouterr().out)["model"]
    assert info["id"] == "camera" and info["state"] is None and info["vision"] is None
    calls.clear()
    status = 401
    assert run("check-model", "--json") == 4
    assert json.loads(capsys.readouterr().out)["code"] == "probe-error"
    assert calls == ["/api/v1/models"]
    assert run("check-model", "--endpoint", "https://example.invalid") == 2
    assert calls == ["/api/v1/models"]


def test_output_appearing_during_model_listing_does_not_register_the_source(tmp_path, monkeypatch):
    from dataclasses import replace
    from test_contracts import make_source
    from vibecut.analysis import service
    from vibecut.analysis.transport import LoopbackTransport

    src = tmp_path / "clip.mp4"
    src.write_bytes(b"fixture")
    out = tmp_path / "draft.mp4"
    existing = out.with_suffix(".analysis.json")
    project = Project.create(tmp_path / "editor")
    project.save()
    before = project.path.read_bytes()
    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(cli, "_probe_or_exit", lambda *args: (replace(make_source(), path=str(src)), 0))

    def listing(self, path, **kwargs):
        existing.write_bytes(b"other work")
        return 200, {"models": [{"key": "disk", "type": "llm", "capabilities": {"vision": True},
                                "loaded_instances": [{"id": "instance"}]}]}

    monkeypatch.setattr(LoopbackTransport, "get_json", listing)
    monkeypatch.setattr(service, "analyze", lambda *a, **kw: pytest.fail("conflicting output"))
    assert run("autocut", project.path, src, out, "--focus", "风景") == 5
    assert existing.read_bytes() == b"other work" and not out.exists()
    assert project.path.read_bytes() == before


@requires_ffmpeg
def test_autocut_checks_instance_before_proxy_reuses_name_and_keeps_cache_origins_separate(
    tmp_path, tools, monkeypatch, capsys,
):
    from vibecut.analysis import service
    from vibecut.media import proxy

    src = make_marker_equirect(tools, tmp_path / "marker.mp4", yaw_deg=-90, pitch_deg=0, span_deg=9, frames=120)
    root = tmp_path / "editor"
    dest = tmp_path / "output" / "test.mp4"
    a = OfflineLM(model_id="camera").start()
    b = OfflineLM(model_id="camera").start()
    try:
        with monkeypatch.context() as mp:
            def stop(*args, **kwargs):
                pytest.fail("should not start media preparation")

            mp.setattr(proxy, "ensure_proxy", stop)
            mp.setattr(service, "_cheap_features", stop)
            args = ["autocut", root, src, dest, *focus_args(a)]
            assert run(*args, "--model", "missing") == 4
            assert "model-not-found" in capsys.readouterr().err
            a.model_state = "not-loaded"
            assert run(*args, "--model", "camera") == 4
            assert "model-not-loaded" in capsys.readouterr().err
            assert not a.chat_calls and not (root / PROJECT_FILENAME).exists()
            assert not dest.parent.exists() and not (root / ".vibecut-cache").exists()

        def preview(lm, target, expected, *options):
            start = len(lm.chat_calls)
            if expected:
                fill_observe_script(lm, 2)
                recommend(lm)
            assert run("autocut", root, src, target, *focus_args(lm), *options) == 0
            data = json.loads(target.with_suffix(".analysis.json").read_bytes())
            meter = data["metering"]
            assert meter["probe_count"] == 2  # newer API absent, legacy inventory succeeds
            assert len(lm.chat_calls) - start == meter["request_count"] == expected
            assert data["model"]["id"] == "camera"
            assert all(chat["model"] == "camera" for chat in lm.chat_calls)
            assert int(run_ffprobe_json(tools, target)["streams"][0]["nb_frames"]) == 120
            return meter["cache"]

        a.model_state = "loaded"
        preview(a, dest, 5)
        other = preview(b, tmp_path / "other.mp4", 5, "--model", "camera")
        assert other["cheap_features"] == "hit" and other["selection"] == "miss"
        repeat = preview(a, tmp_path / "same.mp4", 0, "--model", "camera")
        assert repeat["observation_batches_hit"] == 4 and repeat["selection"] == "hit"
    finally:
        a.stop()
        b.stop()


@pytest.mark.parametrize("fill", [False, True])
def test_progress_returns_when_stderr_pipe_has_no_reader_capacity(fill):
    import subprocess
    import sys

    script = """
import os
import sys
from vibecut.cli import _AnalysisProgress

fd = sys.stderr.fileno()
if sys.argv[1] == "full":
    os.set_blocking(fd, False)
    try:
        while os.write(fd, b"x" * 4096):
            pass
    except BlockingIOError:
        pass
    os.set_blocking(fd, True)
with _AnalysisProgress() as notify:
    if notify:
        notify("features", planned=14, samples=14, batches=28, requests=0)
        for i in range(1, 29):
            notify("stored", completed=i, hits=0, requests=i)
        notify("selection-stopped", requests=29)
assert os.get_blocking(fd)
"""
    # Drain only after exit. A blocking write would deadlock a caller waiting for stdout.
    args = [sys.executable, "-c", script, "full" if fill else "empty"]
    with subprocess.Popen(args, stderr=subprocess.PIPE, env=dict(os.environ, PYTHONIOENCODING="utf-8")) as proc:
        try:
            assert proc.wait(timeout=10) == 0
        finally:
            _, log = proc.communicate(timeout=10)
    if not fill:
        assert "观察 1/28 批" in log.decode() and "推理 29 次" in log.decode()


@pytest.mark.skipif(os.name != "nt", reason="Windows nonblocking pipe short writes")
def test_stalled_progress_pipe_stays_decodable():
    import _winapi
    import msvcrt
    import subprocess
    import sys

    script = """
from vibecut.cli import _AnalysisProgress

with _AnalysisProgress() as notify:
    notify("asset", requests=0)
    notify("features", planned=2, samples=2, batches=4, requests=0, limit=32, budget=900, timeout=300)
    notify("observe", completed=0, hits=0, requests=0)
    notify("stored", completed=1, hits=0, requests=1)
"""
    read, write = _winapi.CreatePipe(None, 256)
    with os.fdopen(msvcrt.open_osfhandle(read, os.O_RDONLY | os.O_BINARY), "rb") as reader:
        with os.fdopen(msvcrt.open_osfhandle(write, os.O_WRONLY | os.O_BINARY), "wb") as writer:
            subprocess.run([sys.executable, "-c", script], stderr=writer, timeout=10,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"), check=True)
        text = reader.read().decode("utf-8")
    assert "准备全景代理" in text and text.endswith("\n")


@pytest.mark.skipif(os.name != "nt", reason="Windows pipe with a short read pending")
def test_progress_handles_continuous_short_reads():
    import _winapi
    import msvcrt
    import subprocess
    import sys
    import threading

    script = """
from vibecut.cli import _AnalysisProgress

with _AnalysisProgress() as notify:
    notify("features", planned=2, samples=2, batches=4, requests=0, limit=32, budget=900, timeout=300)
    notify("stored", completed=1, hits=0, requests=1)
    notify.write("error: " + "分析记录已存在" * 16)
"""
    read, write = _winapi.CreatePipe(None, 128)
    with os.fdopen(msvcrt.open_osfhandle(read, os.O_RDONLY | os.O_BINARY), "rb", buffering=0) as reader:
        with os.fdopen(msvcrt.open_osfhandle(write, os.O_WRONLY | os.O_BINARY), "wb") as writer:
            parts = []

            def drain():
                parts.extend(iter(lambda: reader.read(8), b""))

            consumer = threading.Thread(target=drain, daemon=True)
            consumer.start()
            subprocess.run([sys.executable, "-c", script], stderr=writer, timeout=10,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"), check=True)
        consumer.join(timeout=5)
        assert not consumer.is_alive()
    text = b"".join(parts).decode("utf-8")
    assert "观察 1/4 批" in text
    assert text.endswith("error: " + "分析记录已存在" * 16)


def test_progress_does_not_make_merged_stdout_nonblocking():
    import subprocess
    import sys

    script = """
import os
import sys
from vibecut.cli import _AnalysisProgress

fd = sys.stdout.fileno()
assert os.get_blocking(fd)
with _AnalysisProgress() as report:
    report("asset", requests=0)
    assert os.get_blocking(fd)
    print("x" * 131072, flush=True)
assert os.get_blocking(fd)
"""
    result = subprocess.run([sys.executable, "-c", script], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=15)
    assert result.returncode == 0, result.stdout[-512:]
    assert result.stdout.rstrip().endswith(b"x" * 131072)


@requires_ffmpeg
def test_failed_selection_releases_lock_before_caller_drains_diagnostics(tools, tmp_path):
    import subprocess
    import sys

    src = make_marker_equirect(tools, tmp_path / "panorama.mp4", yaw_deg=-90, pitch_deg=0,
                               span_deg=9, frames=120)
    root, target = tmp_path / "work", tmp_path / "preview.mp4"
    lm = OfflineLM().start()
    try:
        fill_observe_script(lm, 1)
        bad = dict(candidate_id="other", img_ids=["s00.eq-90"], relevance=0.8, confidence=0.8, reason="test")
        for _ in range(2):
            lm.chat_script.append({"content": select_payload([bad] * 14)})
        # The progress and final diagnostics together exceed a Windows pipe.
        args = [sys.executable, "-m", "vibecut.cli", "autocut", root, src, target,
                "--projection", "equirect", "--cpu", "--focus", "风景优先，剪出4秒",
                "--endpoint", lm.base_url, "--samples", "1"]
        with subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                              env=dict(os.environ, PYTHONIOENCODING="utf-8")) as proc:
            try:
                assert proc.wait(timeout=35) == 4
            finally:
                proc.communicate(timeout=35)
        data = json.loads(target.with_suffix(".analysis.json").read_bytes())
        assert data["status"] == "failed" and len(data["diagnostics"]) >= 28
        assert [r["images"] for r in lm.chat_calls] == [8, 6, 0, 0]
        locked = Project.load(root / PROJECT_FILENAME)
        with locked.exclusive_lock(timeout_s=0):
            assert not target.exists() and not locked.jobs
    finally:
        lm.stop()


@requires_ffmpeg
def test_interrupted_selection_reports_all_attempts_and_resumes(tools, tmp_path, monkeypatch, capsys):
    from vibecut.analysis.transport import LoopbackTransport

    src = make_marker_equirect(tools, tmp_path / "panorama.mp4", yaw_deg=-90, pitch_deg=0,
                               span_deg=9, frames=120)
    root, target = tmp_path / "work", tmp_path / "preview.mp4"
    lm = OfflineLM().start()
    post = LoopbackTransport.post_json

    def interrupt(self, *args, **kwargs):
        reply = post(self, *args, **kwargs)
        if lm.chat_calls[-1]["images"] == 0:
            raise KeyboardInterrupt
        return reply

    try:
        args = ("autocut", root, src, target, *focus_args(lm))
        fill_observe_script(lm, 2)
        with monkeypatch.context() as mp:
            mp.setattr(LoopbackTransport, "post_json", interrupt)
            for requests in (5, 1):
                recommend(lm)
                before = len(lm.chat_calls)
                assert run(*args) == 4
                log = capsys.readouterr().err
                assert len(lm.chat_calls) - before == requests
                assert f"推理 {requests} 次" in log and "cancelled" in log
                assert "已保存选片缓存" not in log
                assert not target.exists() and not target.with_suffix(".analysis.json").exists()
        recommend(lm)
        assert run(*args) == 0
        assert [r["images"] for r in lm.chat_calls] == [8, 6, 8, 6, 0, 0, 0]
    finally:
        lm.stop()


@requires_ffmpeg
def test_no_budget_without_cache_cannot_offer_saved_batches(tools, tmp_path, capsys):
    src = make_marker_equirect(tools, tmp_path / "panorama.mp4", yaw_deg=-90, pitch_deg=0,
                               span_deg=9, frames=120)
    lm = OfflineLM().start()
    try:
        target = tmp_path / "preview.mp4"
        assert run("autocut", tmp_path / "work", src, target, *focus_args(lm), "--max-requests", 0) == 4
        err = capsys.readouterr().err
        assert "没有可用的观察" in err and "观察 0/2 批" in err
        assert not lm.chat_calls and not target.exists()
    finally:
        lm.stop()


@requires_ffmpeg
def test_progress_during_autocut_and_resume_is_separate_from_json(tools, tmp_path, monkeypatch, capsys):
    import copy
    import sys

    source = make_marker_equirect(tools, tmp_path / "panorama.mp4", yaw_deg=-90, pitch_deg=0,
                                  span_deg=9, frames=120)
    root, preview = tmp_path / "work", tmp_path / "preview.mp4"
    draft = preview.with_suffix(".analysis.json")
    lm = OfflineLM().start()
    events = []

    class Sink:
        mode = "interrupt"

        def write(self, line):
            if line.startswith("["):
                events.append((len(lm.chat_calls), line))
                if self.mode == "interrupt" and "观察已保存" in line:
                    raise KeyboardInterrupt
                if self.mode == "broken":
                    raise BrokenPipeError
            return len(line)

        def flush(self):
            pass

    sink = Sink()
    try:
        fill_observe_script(lm, 2)
        recommend(lm)
        invalid = copy.deepcopy(lm.chat_script[1])
        invalid["content"]["observations"][0]["scene"] = "长" * 61
        lm.chat_script.insert(1, invalid)
        args = ("autocut", root, source, preview, *focus_args(lm))
        reopen = ("analyze", root, source, *focus_args(lm)[:-1])
        with monkeypatch.context() as context:
            context.setattr(sys, "stderr", sink)
            assert run(*args) == 4
            assert len(lm.chat_calls) == 1 and "观察 1/4 批" in events[-1][1]
            assert not preview.exists() and not draft.exists() and not Project.load(root / PROJECT_FILENAME).jobs
            events.clear()
            sink.mode = "normal"
            assert run(*args) == 0
            assert [c["images"] for c in lm.chat_calls] == [8, 6, 6, 8, 6, 0]
            assert any(i == 3 and "观察 2/4 批，复用 1，推理 2 次" in line for i, line in events)
            assert any(i == 5 and "观察 4/4 批，复用 1，推理 4 次" in line for i, line in events)
            assert any(i == 6 and "已保存选片缓存" in line for i, line in events)
            assert not any(str(tmp_path) in line for _, line in events)
            events.clear()
            assert run(*reopen) == 0
            assert any("观察 4/4 批，复用 4，推理 0 次" in line for _, line in events)
            events.clear()
            sink.mode = "broken"
            assert run(*reopen) == 0
            assert len(events) == 1

        capsys.readouterr()
        assert run(*reopen, "--json") == 0
        captured = capsys.readouterr()
        assert json.loads(captured.out)["plan"] == json.loads(draft.read_bytes())["plan"]
        assert not captured.err
        assert len(lm.chat_calls) == 6 and preview.is_file()
    finally:
        lm.stop()
