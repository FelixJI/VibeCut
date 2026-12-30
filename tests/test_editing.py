"""Non-destructive changes to saved sequences, using original shot numbers."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView
from vibecut.core.sequence import BoundCameraPath, SequenceClip, SequencePlan
from vibecut.editing import assemble_sequence, recut_sequence, resolve_sequence


@pytest.fixture
def original():
    fps = F(30000, 1001)

    def clip(source, start, kind):
        # The camera has an explicit jump, followed by a moving shot.
        t = F(start)
        keys = ((t, CameraView(-45)), (t + 10 / fps, CameraView(15)),
                (t + 60 / fps, CameraView(65)))
        path = BoundCameraPath(source, "9:16", CameraPath(CONTRACT_VERSION, keys, kind),
                               cuts=(keys[1][0],), schema_version=2 if kind == "derived" else 1)
        return SequenceClip(source, t, keys[-1][0], path)

    return SequencePlan((clip("a", 2, "user"), clip("b", 1, "user"), clip("a", 5, "derived")),
                        fps, "9:16", audio=False)


def test_resolve_full_id_or_unique_prefix_never_guesses(original):
    first, second = "01234567a" + "1" * 23, "01234567b" + "2" * 23
    saved = {first: original, second: recut_sequence(original, keep=[2])}
    assert resolve_sequence(saved, second) == (second, saved[second])
    assert resolve_sequence(saved, first[:9]) == (first, original)
    assert resolve_sequence({first[:8]: original, second: saved[second]}, first[:8]) == (first[:8], original)
    for choices, ref in ((saved, first[:8]), ({first: original}, first[:7]), (saved, ""),
                         (saved, "ffffffff"), ({}, first)):
        with pytest.raises(ValueError):
            resolve_sequence(choices, ref)


def test_assemble_preserves_each_saved_window_and_accepts_explicit_repeats(original):
    first, second = "01234567a", "01234567b"
    trimmed = recut_sequence(original, keep=[3, 2], trims=[(3, 7, 2)])
    saved = {first: original, second: trimmed}
    before = [p.to_json() for p in saved.values()]
    mix = assemble_sequence(saved, [(second, 1), (first, 2), (second, 1)])

    assert mix.clips == (trimmed.clips[0], original.clips[1], trimmed.clips[0])
    assert mix.clips[0].path.camera.provenance == "derived"
    assert mix.clips[1].path.camera.provenance == "user"
    assert mix.schema_version == 2 and not mix.audio
    assert mix.duration_rel * mix.project_fps == 162
    reopened = SequencePlan.from_json(mix.to_json())
    again = recut_sequence(reopened, keep=[3, 1], trims=[(3, 1, 0)])
    assert again.clips[0].sampling_window == (original.clips[2].cut_in_rel, original.clips[2].cut_out_rel)
    assert again.clips[0].cut_in_rel == original.clips[2].cut_in_rel + 8 / mix.project_fps
    assert again.clips[1] == trimmed.clips[0]
    assert assemble_sequence(saved, [(second, 2)]).schema_version == 1
    assert [p.to_json() for p in saved.values()] == before


def test_assemble_resolves_each_version_without_guessing(original):
    trimmed = recut_sequence(original, keep=[2])
    short = "01234567"
    saved = {short + "ab": original, short + "cd": trimmed}
    with pytest.raises(ValueError, match="多个版本"):
        assemble_sequence(saved, [(short + "a", 1), (short, 1)])
    assert assemble_sequence(saved, [(short + "c", 1)]) == trimmed
    saved[short] = original
    assert assemble_sequence(saved, [(short, 3)]).clips == original.clips[2:]
    for bad in ([], [("missing0", 1)], [(short + "c", 2)], [(short, False)], [(short, True)],
                [(short, 1.0)], [(short, 0)], [(short, -1)]):
        with pytest.raises(ValueError):
            assemble_sequence(saved, bad)


def test_assemble_requires_compatible_output_and_never_restores_muted_audio(original):
    audio = replace(original, audio=True)
    other_aspect = replace(
        original, aspect="16:9",
        clips=tuple(replace(c, path=replace(c.path, aspect="16:9")) for c in original.clips),
    )
    other_rate = replace(original, project_fps=2 * original.project_fps)
    takes = [("first", 1), ("next", 2)]
    for plan, error in [(other_aspect, "画幅"), (other_rate, "帧率")]:
        with pytest.raises(ValueError, match=error):
            assemble_sequence({"first": original, "next": plan}, takes, mute=True)
    for a, b in [(original, audio), (audio, original)]:
        saved = {"first": a, "next": b}
        with pytest.raises(ValueError, match="--mute"):
            assemble_sequence(saved, takes)
        assert not assemble_sequence(saved, takes, mute=True).audio
    sound = {"first": audio, "next": audio}
    assert assemble_sequence(sound, takes).audio
    assert not assemble_sequence(sound, takes, mute=True).audio


def test_assemble_reports_which_take_needs_fixing(original, tmp_path, capsys, monkeypatch):
    from vibecut import cli
    from vibecut.core.project import Project

    monkeypatch.setattr(cli, "_resolve_tools", object)
    project = Project.create(tmp_path / "rough")
    project.sequences["abcdef01a"] = original
    project.sequences["abcdef01b"] = original
    project.save()
    saved = project.path.read_bytes()
    output = tmp_path / "mix.mp4"
    for ref, shot, detail in [("abcdef01", "1", "多个版本"), ("abcdef01b", "1_2", "镜头编号"),
                              ("abcdef01b", "4", "1 到 3"), ("bad00000", "1", "未找到")]:
        assert cli.main(["assemble", str(project.path), str(output), "--preview",
                         "--take", "abcdef01a", "2", "--take", ref, shot]) == 2
        error = capsys.readouterr().err
        assert "第 2 个 --take" in error and detail in error
    assert not output.exists() and project.path.read_bytes() == saved


def test_original_shot_numbers_survive_reorder_and_frame_trims(original):
    before = original.to_json()
    edited = recut_sequence(original, keep=[3, 1], trims=[(1, 10, 5), (3, 1, 0)])
    fps = original.project_fps
    assert (edited.project_fps, edited.aspect, edited.audio) == (fps, "9:16", False)
    third, first = edited.clips
    assert third.path == original.clips[2].path and first.path == original.clips[0].path
    assert third.cut_in_rel == 5 + 1 / fps and third.cut_out_rel == 5 + 60 / fps
    assert first.cut_in_rel == 2 + 10 / fps and first.cut_out_rel == 2 + 55 / fps
    assert first.path.evaluate(first.cut_in_rel).yaw_deg == 15
    assert first.path.evaluate(first.cut_in_rel + 1 / fps).yaw_deg == pytest.approx(16)
    assert edited.duration_rel * fps == 104
    assert original.to_json() == before
    assert SequencePlan.from_json(edited.to_json()) == edited


def test_keep_all_by_default_and_single_frame_remaining(original):
    assert recut_sequence(original) == original
    edited = recut_sequence(original, trims=[(2, 58, 1)])
    assert edited.clips[::2] == original.clips[::2]
    assert edited.clips[1].source_id == "b"
    assert edited.clips[1].duration_rel == 1 / original.project_fps


@pytest.mark.parametrize("keep, trims", [
    ([], None), ([0], None), ([-1], None), ([4], None), ([1, 1], None),
    ([True], None), ([1.5], None), ([2], [(1, 0, 1)]),
    (None, [(1, 59, 1)]), (None, [(1, 60, 1)]), (None, [(1, -1, 0)]),
    (None, [(1, 0, -1)]), (None, [(1, 0.0, 1)]), (None, [(3, 1, True)]),
    (None, [(False, 1, 1)]), (None, [(0, 1, 1)]), (None, [(4, 1, 1)]),
    (None, [(1, 1, 0), (1, 0, 1)]),
])
def test_refuse_invalid_or_conflicting_edits(original, keep, trims):
    before = original.to_json()
    with pytest.raises(ValueError):
        recut_sequence(original, keep=keep, trims=trims)
    assert original.to_json() == before


def test_second_edit_reopens_the_original_video_sampling_window(original):
    before = original.to_json()
    assert before["schema_version"] == 1 and all("sampling_window" not in c for c in before["clips"])
    assert recut_sequence(original, keep=[2, 1], trims=[(1, 0, 0)]).schema_version == 1
    once = recut_sequence(original, keep=[2, 1], trims=[(1, 4, 7)])
    assert once.schema_version == 2
    twice = recut_sequence(SequencePlan.from_json(once.to_json()), trims=[(2, 3, 2)])
    assert twice == recut_sequence(original, keep=[2, 1], trims=[(1, 7, 9)])
    assert twice.clips[1].sampling_window == (original.clips[0].cut_in_rel, original.clips[0].cut_out_rel)
    assert SequencePlan.from_json(twice.to_json()) == twice
    assert recut_sequence(twice, keep=[1]) == recut_sequence(original, keep=[2])
    assert original.to_json() == before


@pytest.mark.parametrize("invalid", [None, [], ["2/1"], ["2/1", "6/1"], ["0/1", "3/1"],
                                     ["2/1", "3/1"], ["3/1", "2/1"], "invalid"])
def test_cannot_silently_misread_an_edited_window(original, invalid):
    saved = recut_sequence(original, keep=[1], trims=[(1, 1, 1)]).to_json()
    with pytest.raises(ValueError):
        SequencePlan.from_json(dict(saved, schema_version=1))
    saved["clips"][0]["sampling_window"] = invalid
    with pytest.raises(ValueError):
        SequencePlan.from_json(saved)


def test_shots_lists_original_numbers_without_model_render_or_source_files(original, tmp_path, capsys, monkeypatch):
    from vibecut import cli
    from vibecut.core.jobs import make_event
    from vibecut.core.project import Project

    def no_tools():
        pytest.fail("listing saved versions cannot require a media tool")

    monkeypatch.setattr(cli, "_resolve_tools", no_tools)
    project = Project.create(tmp_path / "cuts")
    project.save()

    def shots(*args):
        return cli.main(["shots", str(project.path), *args])

    assert shots() == 0 and "还没有" in capsys.readouterr().out
    first, second = "cccccccc0" + "a" * 23, "cccccccc1" + "b" * 23
    project.sequences[first] = original
    project.sequences[second] = recut_sequence(original, keep=[1], trims=[(1, 10, 2)])
    project.add_job_event(make_event(second, project.revision, "failed", error="test"))
    project.save()
    before = project.path.read_bytes()
    assert shots() == 0
    text = capsys.readouterr().out
    assert first in text and second in text and "failed" in text and "3 段" in text
    assert text.index(second) < text.index(first)  # newest event first, even with a sorted project file
    assert "30000/1001" in text and "9:16" in text and "静音" in text
    assert shots(first[:8]) == 2 and "多个" in capsys.readouterr().err
    assert shots("dddddddd") == 2 and "未找到" in capsys.readouterr().err
    assert shots(first[:9]) == 0
    details = capsys.readouterr().out
    assert "1  输出帧 [0, 60)" in details and "3  输出帧 [120, 180)" in details
    assert "手动" in details and "自动" in details and "yaw -45" in details
    assert shots(second) == 0
    edited = capsys.readouterr().out
    assert "输出帧 [0, 48)" in edited and "yaw 15" in edited
    assert project.path.read_bytes() == before


@pytest.mark.parametrize("change", ["missing", "renamed", "extra", "plan-extra"])
def test_reopen_refuses_unrecognised_edits_in_one_of_several_shots(original, tmp_path, change):
    import json
    from vibecut.core.project import Project, ProjectFormatError

    project = Project.create(tmp_path / "multi")
    edited = recut_sequence(original, trims=[(1, 1, 1), (3, 1, 1)])
    project.sequences["a" * 32] = edited
    project.save()
    assert Project.load(project.path).sequences == project.sequences
    saved = json.loads(project.path.read_text(encoding="utf-8"))
    plan = saved["sequences"]["a" * 32]
    first = plan["clips"][0]
    if change == "missing":
        del first["sampling_window"]
    elif change == "renamed":
        first["sampling_window_v3"] = first.pop("sampling_window")
    elif change == "extra":
        first["sampling_window_v3"] = first["sampling_window"]
    else:
        plan["sampling_windows_v3"] = []
    project.path.write_text(json.dumps(saved), encoding="utf-8")
    before = project.path.read_bytes()
    with pytest.raises(ProjectFormatError):
        Project.load(project.path)
    assert project.path.read_bytes() == before


@pytest.mark.parametrize("clips", [["bad"], [[]], "bad", {"shot": {}}])
def test_invalid_legacy_shots_fail_before_registration(tmp_path, monkeypatch, capsys, clips):
    import json
    from vibecut import cli
    from vibecut.core.project import Project

    project = Project.create(tmp_path / "project")
    project.save()
    before = project.path.read_bytes()
    draft = tmp_path / "shots.json"
    output = tmp_path / "preview.mp4"
    draft.write_text(json.dumps(dict(schema_version=1, clips=clips, project_fps="30/1",
                                     aspect="16:9", audio=False)), encoding="utf-8")
    monkeypatch.setattr(cli, "_resolve_tools", object)
    assert cli.main(["render-sequence", str(project.path), str(draft), str(output), "--preview"]) == 2
    assert capsys.readouterr().err and not output.exists()
    assert project.path.read_bytes() == before


@pytest.mark.parametrize("location", ["plan", "shot", "path", "camera", "key", "tracking", "observation"])
def test_legacy_project_cannot_silently_discard_misplaced_frame_edits(original, tmp_path, location):
    import json
    from vibecut.core.project import Project, ProjectFormatError

    project = Project.create(tmp_path / "project")
    project.sequences["a" * 32] = recut_sequence(original, keep=[1], trims=[(1, 1, 1)])
    project.save()
    saved = json.loads(project.path.read_text(encoding="utf-8"))
    plan = saved["sequences"]["a" * 32]
    plan["schema_version"] = 1
    shot = plan["clips"][0]
    bounds = shot.pop("sampling_window")
    camera = shot["path"]["camera"]
    if location == "tracking":
        plan["tracking"] = bounds
    elif location == "observation":
        plan["tracking"] = {"observations": [{"sampling_window": bounds}]}
    else:
        target = {"plan": plan, "shot": shot, "path": shot["path"], "camera": camera,
                  "key": camera["keys"][0][1]}[location]
        target["sampling_window_v3" if location == "shot" else "sampling_window"] = bounds
    project.path.write_text(json.dumps(saved), encoding="utf-8")
    before = project.path.read_bytes()
    with pytest.raises(ProjectFormatError):
        Project.load(project.path)
    assert project.path.read_bytes() == before


def test_legacy_default_audio_and_tracking_report_remain_readable(original):
    legacy = original.to_json()
    legacy.pop("audio")
    legacy["tracking"] = {"observations": [], "visible_samples": 0}
    legacy["clips"][0]["path"]["camera"].pop("provenance")
    restored = SequencePlan.from_json(legacy)
    assert restored.audio and restored.clips == original.clips


@pytest.mark.parametrize("binding", [["a"], {"id": "a"}, 1, "  "])
def test_matching_invalid_ids_do_not_reach_shots_or_recut(original, tmp_path, monkeypatch, binding):
    import json
    from vibecut import cli
    from vibecut.core.project import Project

    project = Project.create(tmp_path / "invalid")
    project.sequences["a" * 32] = original
    project.save()
    saved = json.loads(project.path.read_bytes())
    first = saved["sequences"]["a" * 32]["clips"][0]
    first["source_id"] = first["path"]["asset_id"] = binding
    project.path.write_text(json.dumps(saved), encoding="utf-8")
    before = project.path.read_bytes()
    monkeypatch.setattr(cli, "_resolve_tools", object)
    output = tmp_path / "recut.mp4"
    for command, extra in [("shots", []), ("recut", [str(output), "--preview"])]:
        with pytest.raises(SystemExit) as error:
            cli.main([command, str(project.path), "aaaaaaaa", *extra])
        assert error.value.code == 2
    assert not output.exists() and project.path.read_bytes() == before


@pytest.mark.parametrize("edited", [False, True])
def test_invalid_hard_cut_list_cannot_change_a_held_direction(original, edited):
    plan = recut_sequence(original, trims=[(1, 1, 1)]) if edited else original
    saved = plan.to_json()
    when = F(2) + 5 / plan.project_fps
    assert SequencePlan.from_json(saved).clips[0].path.evaluate(when).yaw_deg == -45
    camera = saved["clips"][0]["path"]
    camera["cuts_v2"] = camera.pop("cuts")
    with pytest.raises(ValueError):
        SequencePlan.from_json(saved)
    del camera["cuts_v2"]
    camera["cuts"] = {}
    with pytest.raises(ValueError):
        SequencePlan.from_json(saved)
    camera["cuts"] = []
    continuous = SequencePlan.from_json(saved)
    assert continuous.clips[0].path.evaluate(when).yaw_deg == -15
    del camera["cuts"]
    assert SequencePlan.from_json(saved) == continuous


def test_existing_report_stays_with_its_original_version_only(original, tmp_path):
    import json
    from vibecut.core.project import Project
    from vibecut.render.static import StaticRenderConfig, render_config_identity

    project = Project.create(tmp_path / "report")
    first = "a" * 32
    project.sequences[first] = recut_sequence(original, keep=[3])
    project.save()
    data = json.loads(project.path.read_bytes())
    old = data["sequences"][first]
    old["tracking"] = {
        "algorithm": "template-follow-v1", "visible_samples": 1,
        "observations": [{"time": "5", "yaw": -45, "pitch": 0, "confidence": 1, "status": "seed"}],
    }
    project.path.write_text(json.dumps(data), encoding="utf-8")

    reopened = Project.load(project.path)
    plan = reopened.sequences[first]
    config = StaticRenderConfig(preview=True)
    assert render_config_identity(config, plan) == render_config_identity(config, project.sequences[first])
    second = "b" * 32
    edited = recut_sequence(plan, trims=[(1, 1, 1)])
    reopened.sequences[second] = edited
    reopened.save()
    records = json.loads(project.path.read_bytes())["sequences"]
    assert records[first] == old
    assert records[second] == edited.to_json()
    latest = Project.load(project.path)
    assert latest.sequences == reopened.sequences
    latest.sequences[first] = edited
    assert "tracking" not in latest.to_payload()["sequences"][first]


@pytest.mark.parametrize("command", ["shots", "recut"])
def test_unprintable_saved_duration_is_a_usage_error(original, tmp_path, monkeypatch, capsys, command):
    import json
    from vibecut import cli
    from vibecut.core.project import Project

    project = Project.create(tmp_path / "too-long")
    project.sequences["a" * 32] = recut_sequence(original, keep=[2])
    project.save()
    data = json.loads(project.path.read_bytes())
    draft = data["sequences"]["a" * 32]
    draft["project_fps"] = "30/1"
    clip = draft["clips"][0]
    clip["cut_out_rel"] = clip["path"]["camera"]["keys"][-1][0] = "1e310"
    project.path.write_text(json.dumps(data), encoding="utf-8")
    snapshot = project.path.read_bytes()
    output = tmp_path / "preview.mp4"
    monkeypatch.setattr(cli, "_resolve_tools", object)
    extra = [str(output), "--preview"] if command == "recut" else []
    assert cli.main([command, str(project.path), "aaaaaaaa", *extra]) == 2
    assert "时长" in capsys.readouterr().err
    assert not output.exists() and project.path.read_bytes() == snapshot
