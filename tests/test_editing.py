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


def test_assemble_mixed_versions_reopens_redirected_shots_with_independent_locks(original):
    aimed = recut_sequence(
        original, keep=[3], trims=[(3, 2, 8)],
        keyframes=[(3, 3, 170, 10, 80), (3, 47, -170, 10, 80)],
    )
    saved = {"manual": original, "aimed": aimed}
    mix = assemble_sequence(saved, [("manual", 1), ("aimed", 1), ("aimed", 1)])
    copy = SequencePlan.from_json(mix.to_json())
    assert copy.clips == (original.clips[0], aimed.clips[0], aimed.clips[0])
    assert copy.clips[1].selected_automatically and copy.clips[1].path.camera.provenance == "user"
    moved = recut_sequence(copy, move_keys=[(2, 3, 8)])
    assert moved.clips[1].explicit_keys != aimed.clips[0].explicit_keys
    assert moved.clips[1].sampling_window == aimed.clips[0].sampling_window
    assert moved.clips[2] == aimed.clips[0] and moved.clips[0] == original.clips[0]
    assert assemble_sequence({"mix": moved}, [("mix", 1)]).schema_version == 1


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
    assert shots("--keys", "1") == 2 and "版本" in capsys.readouterr().err
    assert shots(first, "--keys", "4") == 2 and "编号" in capsys.readouterr().err
    for earlier in ("99", "1", "2"):
        assert shots(first, "--keys", earlier, "--keys", "2") == 2
        response = capsys.readouterr()
        assert not response.out and "--keys 只能指定一次" in response.err
    assert shots(second, "--keys", "1") == 0
    keys = capsys.readouterr().out
    assert "帧 0  跳切  yaw 15" in keys and "帧 47  实际机位" in keys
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


def test_aim_after_reorder_preserves_selection_clock_and_locked_jump(original):
    snapshot = original.to_json()
    edited = recut_sequence(
        original, keep=[3, 1, 2], trims=[(3, 2, 8)],
        keyframes=[(3, 0, 170, 20, 80), (3, 48, -170, 30, 60), (1, 10, -20, 5, 85)],
    )
    assert edited.schema_version == 3 and original.to_json() == snapshot
    turn, jump, unedited = SequencePlan.from_json(edited.to_json()).clips
    assert unedited == original.clips[1] and jump.path.cuts == original.clips[0].path.cuts
    assert jump.path.camera.keys[::2] == original.clips[0].path.camera.keys[::2]
    assert jump.path.evaluate(jump.path.cuts[0]) == CameraView(-20, 5, 0, 85)
    assert not jump.selected_automatically
    assert turn.selected_automatically and turn.path.camera.provenance == "user"
    assert turn.path.evaluate(turn.cut_in_rel + 24 / edited.project_fps) == CameraView(180, 25, 0, 70)
    assert turn.path.evaluate(turn.cut_in_rel + 49 / edited.project_fps) == CameraView(-170, 30, 0, 60)
    assert recut_sequence(edited, keep=[2, 3]).schema_version == 1
    assert recut_sequence(edited, keep=[2], trims=[(2, 1, 0)]).schema_version == 2


@pytest.mark.parametrize("start,stop", [(0, 30), (5, 40)])
def test_keyframes_in_either_order_reopen_without_locking_padding(original, start, stop):
    a, b = (1, start, 174, 0, 90), (1, stop, -174, 0, 90)
    plan = recut_sequence(original, keep=[3])
    together = recut_sequence(plan, keyframes=[a, b])
    for first, second in ((a, b), (b, a)):
        once = SequencePlan.from_json(recut_sequence(plan, keyframes=[first]).to_json())
        assert recut_sequence(once, keyframes=[second]) == together
    last = recut_sequence(together, trims=[(1, 59, 0)])
    one = recut_sequence(last, keyframes=[(1, 0, 180, 0, 85)])
    assert one.clips[0].explicit_keys[:2] == together.clips[0].explicit_keys
    assert one.clips[0].path.evaluate(one.clips[0].cut_in_rel).yaw_deg == 180
    assert SequencePlan.from_json(one.to_json()) == one


def test_fixed_view_sets_a_manual_hold_without_changing_shot_origin(original):
    for number in (1, 3):
        fixed = recut_sequence(original, keep=[number], views=[(number, 55, 6, 100)])
        clip, = fixed.clips
        assert clip.path.cuts == () and clip.path.evaluate(clip.cut_out_rel) == CameraView(55, 6, 0, 100)
        assert clip.selected_automatically == (number == 3)
        assert SequenceClip.from_json(clip.to_json()) == clip
        assert SequencePlan.from_json(fixed.to_json()) == fixed
        moved = recut_sequence(fixed, keyframes=[(1, 36, 115, 6, 100)])
        assert moved.clips[0].path.evaluate(clip.cut_out_rel).yaw_deg == 115


def test_reject_misplaced_camera_edits_or_inconsistent_selection(original):
    edited = recut_sequence(original, keyframes=[(3, 5, 0, 0, 70)])
    for field in ("held_edges", "selection_origin", "sampling_window"):
        for index in (0, 2):
            data = edited.to_json()
            del data["clips"][index][field]
            with pytest.raises(ValueError):
                SequencePlan.from_json(data)
        old = original.to_json()
        old["clips"][0][field] = edited.to_json()["clips"][0][field]
        with pytest.raises(ValueError):
            SequencePlan.from_json(old)
    for field, value in (("held_edges", [1, True]), ("held_edges", [True]), ("held_edges", None),
                         ("selection_origin", "unknown")):
        data = edited.to_json()
        data["clips"][2][field] = value
        with pytest.raises(ValueError):
            SequencePlan.from_json(data)
    data = edited.to_json()
    data["clips"][2]["path"]["camera"]["keys"][-1][1]["yaw_deg"] = 55
    with pytest.raises(ValueError):
        SequencePlan.from_json(data)
    data = recut_sequence(original, views=[(1, 0, 0, 70)]).to_json()
    data["clips"][2]["selection_origin"] = "user"
    with pytest.raises(ValueError):
        SequencePlan.from_json(data)


@pytest.mark.parametrize("options", [
    dict(views=[(2, 0, 0, 90)]), dict(views=[(1, "NaN", 0, 90)]),
    dict(views=[(1, 0, "inf", 80)]), dict(views=[(1, -181, 0, 90)]),
    dict(views=[(1, 0, 91, 80)]), dict(views=[(1, 0, 0, 180)]),
    dict(views=[(1, 0, 0, 1e-9)]), dict(views=[(1, 0, 0, 179.99999)]),
    dict(views=[(1, 0, 0, 70)] * 2), dict(keyframes=[(1, 4, 0, 0, 90)] * 2),
    dict(keyframes=[(1, 57, 0, 0, 70)]), dict(keyframes=[(1, 1.5, 10, 0, 80)]),
    dict(keyframes=[(1, 1, 20, 0, 80)], views=[(1, 10, 0, 80)]),
])
def test_reject_invalid_or_conflicting_aim(original, options):
    with pytest.raises(ValueError):
        recut_sequence(original, keep=[1], trims=[(1, 2, 1)], **options)


def test_fractional_jump_shown_without_snapping_into_a_new_frame(original, tmp_path, capsys):
    from dataclasses import replace

    from vibecut import cli
    from vibecut.core.project import Project

    clip = original.clips[0]
    first, (_, view), last = clip.path.camera.keys
    when = clip.cut_in_rel + F(3, 2) / original.project_fps
    path = replace(clip.path, cuts=(when,), camera=replace(clip.path.camera, keys=(first, (when, view), last)))
    stored = replace(original, clips=(replace(clip, path=path),))
    plan = recut_sequence(stored, keyframes=[(1, 2, 100, 20, 55)])
    project = Project.create(tmp_path / "subframe")
    project.sequences["f" * 32] = plan
    project.save()
    assert cli.main(["shots", str(project.path), "ffffffff", "--keys", "1"]) == 0
    text = capsys.readouterr().out
    assert "帧 3/2  跳切（帧间）  yaw 15" in text and "帧 2  关键帧  yaw 100" in text
    restored = Project.load(project.path).sequences["f" * 32]
    assert restored.clips[0].path.cuts == (when,)
    assert restored.clips[0].path.evaluate(when) == view


def test_move_keys_after_trim_and_reopen_preserves_other_locks_and_cuts(original):
    p = recut_sequence(original, keep=[3, 1],
                       keyframes=[(3, 0, 10, 0, 80), (3, 21, 120, 15, 90), (3, 40, -100, 20, 90)])
    plan = SequencePlan.from_json(p.to_json())
    moved = recut_sequence(plan, trims=[(1, 2, 5)], move_keys=[(1, 19, 24), (2, 0, 6)])
    first, second = SequencePlan.from_json(moved.to_json()).clips
    assert first.selected_automatically and not second.selected_automatically
    assert first.explicit_keys[::2] == plan.clips[0].explicit_keys[::2]
    assert first.explicit_keys[1] == (first.cut_in_rel + 24 / plan.project_fps, CameraView(120, 15, 0, 90))
    assert second.path.cuts == plan.clips[1].path.cuts and second.held_edges == (True, False)
    assert second.explicit_keys[1:] == plan.clips[1].explicit_keys[1:]
    assert second.path.evaluate(second.cut_in_rel) == CameraView(-45)
    for bad in (
        [(1, 1, 3)], [(1, 21, 40)], [(1, 21, 60)], [(2, 0, 12)], [(2, 10, 11)],
        [(1, 0, 10), (1, 21, 10)], [(1, 21, 25), (1, 21, 30)],
    ):
        with pytest.raises(ValueError):
            recut_sequence(plan, move_keys=bad)
    with pytest.raises(ValueError):
        recut_sequence(plan, move_keys=[(1, 21, 30)], keyframes=[(1, 30, 90, 5, 80)])
    with pytest.raises(ValueError):
        recut_sequence(original, move_keys=[(3, 0, 1)])
    assert plan == p
