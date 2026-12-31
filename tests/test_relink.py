"""Explicitly reconnect a byte-identical panorama, preserving the saved timeline."""

import os
import threading
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest
from test_autocut import run
from test_contracts import make_source

from vibecut import cli
from vibecut.core.contracts import CONTRACT_VERSION, NormalizedAsset, TimeMap
from vibecut.core.project import Project, ProjectError, StaleRevisionError
from vibecut.media.probe import ProbeCancelledError, content_fingerprint


def _register(project, path, data):
    path.write_bytes(data)
    fingerprint = content_fingerprint(path)
    source = replace(make_source(), path=str(path), size_bytes=len(data),
                     source_id="v1:" + fingerprint[:16], content_fingerprint=fingerprint,
                     stabilization_provenance="insta360-flowstate")
    project.add_source(source)
    return source


@pytest.fixture
def records(tmp_path):
    project = Project.create(tmp_path / "剪辑")
    source = _register(project, tmp_path / "master.mp4", b"master")
    other = _register(project, tmp_path / "other.mp4", b"second")
    proxy = project.path.parent / ".vibecut-cache" / "proxy.bin"
    proxy.parent.mkdir(parents=True)
    proxy.write_bytes(b"master")  # even matching content is reserved
    master = NormalizedAsset(CONTRACT_VERSION, source.source_id, "canonical", source.source_id,
                             source.path, TimeMap(Fraction(0), source.video.fps), source.color,
                             source.stabilization_provenance)
    project.assets.extend((master, replace(master, asset_id="proxy", kind="proxy",
                                           path=str(Path("剪辑") / ".vibecut-cache" / proxy.name))))
    project.save()
    target = tmp_path / "备份 改名.mp4"
    target.write_bytes(b"master")
    return project, source, other, target, proxy


@pytest.mark.skipif(os.name != "nt", reason="Win32 filename normalization")
@pytest.mark.parametrize("suffix", [".", " "])
def test_windows_spelling_cannot_acquire_a_second_lock(records, suffix):
    project, source, _, target, _ = records
    alias = project.path.with_name(project.path.name + suffix)
    assert alias.samefile(project.path)
    before = project.path.read_bytes()
    with project.exclusive_lock():
        assert run("relink", alias, source.source_id, target) == 5
    assert project.path.read_bytes() == before
    assert not alias.with_name(alias.name + ".lock").exists()


@pytest.mark.skipif(os.name != "nt", reason="Win32 filename normalization")
@pytest.mark.parametrize("suffix", [".", " "])
def test_ordinary_writer_cannot_lock_a_windows_alias_first(records, suffix):
    project, *_ = records
    alias = project.path.with_name(project.path.name + suffix)
    before = project.path.read_bytes()
    writer = Project.load(alias)
    with pytest.raises(ProjectError):
        writer.save()
    assert not writer.lock_path.exists()
    assert project.path.read_bytes() == before


@pytest.mark.parametrize("fault", ["cancel", "project", "temporary", "cleanup"])
def test_interrupt_while_reading_back_the_staged_project(records, monkeypatch, fault):
    from vibecut.core import output_paths
    from vibecut.media.relink import relink_source

    project, source, _, target, _ = records
    original = project.path.read_bytes()
    incoming = original.replace(b"master.mp4", b"second.mp4")
    assert original != incoming
    event = threading.Event()
    guarded_read = output_paths.guarded_read
    attempts = []

    def overwrite(path, prefix):
        stamp = path.stat()
        with path.open("r+b") as writer:
            writer.write(prefix)
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

    def interrupt(path):
        stream = guarded_read(path)
        if attempts or not path.name.startswith(project.path.name + ".tmp-"):
            return stream
        if fault == "cleanup" and not event.is_set():
            return stream
        read = stream.read

        def partial_read():
            if attempts:
                return read()
            attempts.append(path)
            start = read(8)
            if fault == "cancel":
                event.set()
            elif fault == "project":
                overwrite(project.path, incoming)
            elif os.name == "nt":
                with pytest.raises(PermissionError):
                    overwrite(path, b"XXXXXXXX")
            else:
                overwrite(path, b"XXXXXXXX")
            return start + read()

        stream.read = partial_read
        return stream

    if fault == "cleanup":
        from vibecut.analysis.edge_inputs import EdgeInputs

        verify = EdgeInputs.verify

        def cancel_after_validation(inputs):
            verify(inputs)
            event.set()

        monkeypatch.setattr(EdgeInputs, "verify", cancel_after_validation)
    monkeypatch.setattr(output_paths, "guarded_read", interrupt)
    if fault == "temporary" and os.name == "nt":
        assert relink_source(project, source.source_id, target, cancel_event=event)
        assert Path(Project.load(project.path).sources[source.source_id].path) == target
    else:
        kind = {"project": StaleRevisionError, "temporary": OSError}.get(fault, ProbeCancelledError)
        with pytest.raises(kind):
            relink_source(project, source.source_id, target, cancel_event=event)
        assert project.path.read_bytes() == (incoming if fault == "project" else original)
        assert project.sources[source.source_id] == source
    temp, = attempts
    if fault in {"temporary", "cleanup"} and os.name == "posix":
        assert temp.read_bytes().startswith(b"XXXXXXXX")
    else:
        assert not temp.exists()


@pytest.mark.parametrize("when", ["before", "during"])
def test_diverged_project_copy_with_same_revision_is_not_overwritten(records, tmp_path, monkeypatch, when):
    from vibecut.analysis.edge_inputs import EdgeInputs
    from vibecut.media.relink import relink_source

    project, source, _, target, _ = records
    copy = tmp_path / "other-project.json"
    copy.write_bytes(project.path.read_bytes())
    incoming = Project.load(copy)
    _register(project, tmp_path / "a.mp4", b"third")
    _register(incoming, tmp_path / "b.mp4", b"fourth")
    project.save()
    incoming.save()
    assert incoming.project_id == project.project_id and incoming.revision == project.revision
    replacement = copy.read_bytes()
    before = project.to_payload()
    if when == "before":
        copy.replace(project.path)
    else:
        verify = EdgeInputs.verify

        def swap(inputs):
            copy.replace(project.path)
            verify(inputs)

        monkeypatch.setattr(EdgeInputs, "verify", swap)
    with pytest.raises(StaleRevisionError):
        relink_source(project, source.source_id, target)
    assert project.path.read_bytes() == replacement
    assert project.to_payload() == before
    assert not list(project.path.parent.glob("*.tmp-*"))


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("change", ["replace", "edit"])
def test_relink_never_adopts_or_removes_another_writers_temporary_file(
        records, tmp_path, monkeypatch, change, cancel):
    from vibecut.core.output_paths import StagedFile
    from vibecut.media.relink import relink_source

    project, source, _, target, _ = records
    before = project.path.read_bytes()
    finish = StagedFile.record_write
    foreign = {}

    def substitute(staged, temp):
        # The writer has closed its descriptor and the protected read has
        # not started yet. This is the last open interval on Windows.
        finish(staged, temp)
        stamp = temp.stat()
        if change == "replace":
            temp.replace(tmp_path / "relocated")
        foreign[temp] = b"X" * stamp.st_size
        temp.write_bytes(foreign[temp])
        os.utime(temp, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        if cancel:
            raise KeyboardInterrupt

    monkeypatch.setattr(StagedFile, "record_write", substitute)
    with pytest.raises(KeyboardInterrupt if cancel else OSError):
        relink_source(project, source.source_id, target)
    assert project.path.read_bytes() == before and project.sources[source.source_id] == source
    temp, = foreign
    assert temp.read_bytes() == foreign[temp]


def test_project_replaced_during_final_media_check_is_preserved(records, tmp_path, monkeypatch):
    from vibecut.analysis.edge_inputs import EdgeInputs
    from vibecut.media.relink import relink_source

    project, source, _, target, _ = records
    incoming = Project.create(tmp_path / "另一工程")
    incoming.save()
    replacement = incoming.path.read_bytes()
    before = project.to_payload()
    verify = EdgeInputs.verify

    def swap_during_verification(inputs):
        incoming.path.replace(project.path)
        verify(inputs)

    monkeypatch.setattr(EdgeInputs, "verify", swap_during_verification)
    with pytest.raises(StaleRevisionError):
        relink_source(project, source.source_id, target)
    assert project.path.read_bytes() == replacement
    assert project.to_payload() == before
    assert not list(project.path.parent.glob("*.tmp-*"))


@pytest.mark.parametrize("kind", ["hard"] if os.name == "nt" else ["hard", "symbolic"])
def test_project_file_alias_cannot_fork_the_locked_project(records, tmp_path, kind):
    project, source, _, target, _ = records
    alias = tmp_path / "工程别名.json"
    if kind == "symbolic":
        alias.symlink_to(project.path)
    else:
        os.link(project.path, alias)
    before = project.path.read_bytes()
    with project.exclusive_lock():
        assert run("relink", alias, source.source_id, target) == 5
    assert alias.samefile(project.path) and project.path.read_bytes() == before
    assert not alias.with_name(alias.name + ".lock").exists()


@pytest.mark.parametrize("code", [21, 1112, 1167])
def test_reconnect_two_originals_from_one_offline_drive(records, tmp_path, monkeypatch, capsys, code):
    project, source, other, target, _ = records
    second = tmp_path / "第二份 副本.mp4"
    second.write_bytes(Path(other.path).read_bytes())
    old = {Path(source.path), Path(other.path)}
    stat = Path.stat

    def unavailable(path, *args, **kwargs):
        if path in old:
            exc = OSError("offline drive")
            exc.winerror = code
            raise exc
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", unavailable)
    assert run("relink", project.path) == 0
    assert capsys.readouterr().out.count("文件缺失") == 2
    assert run("relink", project.path, source.source_id, target) == 0
    half = Project.load(project.path)
    assert half.sources[other.source_id] == other
    assert run("relink", project.path, other.source_id, second) == 0
    done = Project.load(project.path)
    assert done.revision == project.revision + 2
    assert Path(done.sources[source.source_id].path).samefile(target)
    assert Path(done.sources[other.source_id].path).samefile(second)


def test_unreadable_sibling_is_not_treated_as_an_offline_drive(records, monkeypatch):
    project, source, other, target, _ = records
    before = project.path.read_bytes()
    stat = Path.stat

    def denied(path, *args, **kwargs):
        if path == Path(other.path):
            raise PermissionError("access denied")
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)
    assert run("relink", project.path, source.source_id, target) == 4
    assert project.path.read_bytes() == before


@pytest.mark.parametrize("when", ["before", "during"])
def test_offline_source_reappears_as_link_to_replacement(records, tmp_path, when, monkeypatch):
    from vibecut.core import project as storage
    from vibecut.media.relink import relink_source

    project, source, other, target, _ = records
    original = project.path.read_bytes()
    missing = Path(other.path)
    backup = missing.rename(tmp_path / "other-backup.mp4")
    read = storage._read_project_payload

    def restore_during_final_read(path):
        payload = read(path)
        if not missing.exists() and list(path.parent.glob(path.name + ".tmp-*")):
            os.link(target, missing)
        return payload

    with monkeypatch.context() as patch:
        if when == "before":
            os.link(target, missing)
        else:
            patch.setattr(storage, "_read_project_payload", restore_during_final_read)
        with pytest.raises(ProjectError):
            relink_source(project, source.source_id, target)
    assert missing.samefile(target)
    assert project.path.read_bytes() == original
    assert project.sources == {source.source_id: source, other.source_id: other}
    assert not list(project.path.parent.glob("*.tmp-*"))
    missing.unlink()
    backup.replace(missing)
    assert relink_source(project, source.source_id, target)
    saved = Project.load(project.path)
    assert saved.sources[other.source_id] == other
    assert not Path(saved.sources[source.source_id].path).samefile(missing)


@pytest.mark.parametrize("state", ["online", "offline", "returned"])
def test_new_location_requires_an_independent_copy(records, tmp_path, state):
    from vibecut.media.relink import relink_source

    project, source, other, target, _ = records
    original = project.path.read_bytes()
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    second = Path(other.path)
    sibling = incoming / second.name
    os.link(target, sibling)
    if state != "online":
        second.rename(tmp_path / "other-backup.mp4")
    if state == "returned":
        sibling.rename(second)
    with pytest.raises(ProjectError):
        relink_source(project, source.source_id, target)
    assert project.path.read_bytes() == original and project.sources[source.source_id] == source
    assert target.stat().st_nlink == 2 and not list(project.path.parent.glob("*.tmp-*"))
    # A regular copy succeeds even if the card stays offline. A later
    # additional name does not turn a same-path check into a write.
    independent = tmp_path / "独立副本.mp4"
    independent.write_bytes(target.read_bytes())
    assert relink_source(project, source.source_id, independent)
    saved = Project.load(project.path)
    assert saved.sources[other.source_id] == other
    assert Path(saved.sources[source.source_id].path).samefile(independent)
    os.link(independent, tmp_path / "another-name.mp4")
    revision = saved.revision
    assert not relink_source(saved, source.source_id, independent)
    assert Project.load(project.path).revision == revision


def test_online_source_cannot_be_redirected_during_final_scan(records, tmp_path, monkeypatch):
    from vibecut.media import relink

    project, source, other, target, proxy = records
    card, away, returned = (tmp_path / folder for folder in ("card", "away", "returned"))
    card.mkdir()
    returned.mkdir()
    target = target.rename(returned / "other.mp4")
    second = Path(other.path).rename(card / target.name)
    project.sources[other.source_id] = replace(other, path=str(second))
    project.save()
    before = project.path.read_bytes()
    stat = relink._media_stat
    attempts = []

    def check_proxy(path):
        if path == proxy and not attempts and list(project.path.parent.glob("*.tmp-*")):
            attempts.append(path)
            if os.name == "nt":
                with pytest.raises(PermissionError):
                    card.rename(away)
            else:
                card.rename(away)
                card.symlink_to(returned, target_is_directory=True)
        return stat(path)

    with monkeypatch.context() as patch:
        patch.setattr(relink, "_media_stat", check_proxy)
        if os.name == "nt":
            assert relink.relink_source(project, source.source_id, target)
            card.rename(away)  # the handle is released after commit
        else:
            with pytest.raises(ProjectError):
                relink.relink_source(project, source.source_id, target)
            assert second.samefile(target) and project.path.read_bytes() == before
            card.unlink()
    assert attempts == [proxy] and not list(project.path.parent.glob("*.tmp-*"))
    away.rename(card)
    saved = Project.load(project.path)
    assert not Path(saved.sources[source.source_id].path).samefile(second)
    assert second.read_bytes() == b"second" and target.read_bytes() == b"master"


@pytest.mark.parametrize("linked", [False, True])
def test_missing_card_returns_after_its_last_check(records, tmp_path, monkeypatch, linked):
    from vibecut.media import relink

    project, source, other, target, proxy = records
    card = tmp_path / "card"
    card.mkdir()
    second = Path(other.path).rename(card / "other.mp4")
    project.sources[other.source_id] = replace(other, path=str(second))
    project.save()
    before = project.path.read_bytes()
    live = card
    if linked:
        vault = tmp_path / "vault"
        vault.mkdir()
        live = card.rename(vault / "live")
        if os.name == "nt":
            from _winapi import CreateJunction

            CreateJunction(str(live), str(card))
        else:
            card.symlink_to(live, target_is_directory=True)
        assert second.samefile(live / second.name)
    away = live.rename(live.with_name("removed"))
    proxy.rename(tmp_path / "offline-proxy.bin")
    os.utime(live.parent, (946684800, 946684800))  # distinguish even coarse directory clocks
    stat = relink._media_stat
    checks = []

    def inspect(path):
        if path == proxy and list(project.path.parent.glob("*.tmp-*")):
            checks.append(path)
            if len(checks) == 2:
                away.rename(live)
        return stat(path)

    with monkeypatch.context() as patch:
        patch.setattr(relink, "_media_stat", inspect)
        with pytest.raises(ProjectError):
            relink.relink_source(project, source.source_id, target)
    assert second.read_bytes() == b"second" and project.path.read_bytes() == before
    assert not list(project.path.parent.glob("*.tmp-*"))
    assert relink.relink_source(project, source.source_id, target)
    assert Project.load(project.path).sources[other.source_id].path == str(second)


@pytest.mark.parametrize("present", [False, True])
def test_reconnect_with_a_stable_relative_link_for_another_card(records, tmp_path, monkeypatch, present):
    project, source, other, target, _ = records
    card = tmp_path / "old" / "card"
    card.parent.mkdir()
    vault = tmp_path / "vault"
    live = vault / "live"
    live.mkdir(parents=True)
    relative = Path("..") / "vault" / "live"
    try:
        card.symlink_to(relative, target_is_directory=True)
    except OSError as exc:
        if os.name != "nt" or getattr(exc, "winerror", None) != 1314:
            raise
        # Standard Windows accounts may not have symlink privileges.
        # Keep real directory I/O and simulate only readlink's spelling.
        from _winapi import CreateJunction

        CreateJunction(str(live), str(card))
        read = Path.readlink
        monkeypatch.setattr(Path, "readlink", lambda path: relative if path == card else read(path))
    if not present:
        live.rename(vault / "away")
    second = card / "other.mp4"
    project.sources[other.source_id] = replace(other, path=str(second))
    project.save()
    assert run("relink", project.path, source.source_id, target) == 0
    saved = Project.load(project.path)
    assert saved.revision == project.revision + 1
    assert saved.sources[other.source_id].path == str(second)
    assert saved.sources[source.source_id].path == str(target)
    if not present:
        (vault / "away").rename(live)
    Path(other.path).rename(live / second.name)
    assert second.read_bytes() == b"second"
    assert run("relink", project.path, source.source_id, target) == 0
    assert Project.load(project.path).revision == saved.revision


@pytest.mark.parametrize("live_folder", [False, True])
def test_offline_alias_cannot_redirect_to_the_returning_source(records, tmp_path, monkeypatch, live_folder):
    from vibecut.media import relink

    project, source, other, target, proxy = records
    card = tmp_path / "card"
    vault = tmp_path / "vault"
    live = vault / "live"
    dest = tmp_path / "dest"
    live.mkdir(parents=True)
    dest.mkdir()
    target = target.rename(dest / "other.mp4")
    if os.name == "nt":
        from _winapi import CreateJunction

        CreateJunction(str(live), str(card))
    else:
        card.symlink_to(live, target_is_directory=True)
    if not live_folder:
        live.rename(vault / "away")
    second = card / target.name
    project.sources[other.source_id] = replace(other, path=str(second))
    project.save()
    before = project.path.read_bytes()
    proxy.rename(tmp_path / "removed.bin")
    stat = relink._media_stat
    checks = []

    def inspect(path):
        if path == proxy and list(project.path.parent.glob("*.tmp-*")):
            checks.append(path)
            if len(checks) == 2:
                if os.name == "nt":
                    with pytest.raises(PermissionError):
                        card.rename(tmp_path / "unlinked")
                else:
                    card.unlink()
                    card.symlink_to(dest, target_is_directory=True)
        return stat(path)

    with monkeypatch.context() as patch:
        patch.setattr(relink, "_media_stat", inspect)
        if os.name == "nt":
            assert relink.relink_source(project, source.source_id, target)
            card.rmdir()
        else:
            with pytest.raises(ProjectError):
                relink.relink_source(project, source.source_id, target)
            assert second.samefile(target) and project.path.read_bytes() == before
            card.unlink()
    assert checks == [proxy, proxy] and not list(project.path.parent.glob("*.tmp-*"))
    card.mkdir()
    Path(other.path).rename(second)
    assert relink.relink_source(project, source.source_id, target) == (os.name != "nt")
    saved = Project.load(project.path)
    assert not Path(saved.sources[source.source_id].path).samefile(second)


def test_reconnect_only_the_requested_original_and_its_canonical_record(records, monkeypatch, capsys):
    project, source, other, target, _ = records
    monkeypatch.setattr(cli, "_resolve_tools", lambda: pytest.fail("no media tools required"))
    Path(source.path).unlink()
    assert run("relink", project.path.parent) == 0
    report = capsys.readouterr().out
    assert source.source_id in report and other.source_id in report and "缺失" in report
    assert run("relink", project.path, source.source_id, target) == 0
    new = Project.load(project.path)
    assert new.revision == project.revision + 1
    assert new.sources == {source.source_id: replace(source, path=str(target.resolve())), other.source_id: other}
    assert new.assets == [replace(project.assets[0], path=str(target.resolve())), project.assets[1]]
    before = project.path.read_bytes()
    assert run("relink", project.path, source.source_id, target) == 0
    assert project.path.read_bytes() == before and target.read_bytes() == b"master"


def test_missing_changed_or_reserved_replacement_never_rewrites_the_project(records, tmp_path):
    project, source, other, target, proxy = records
    before = project.path.read_bytes()
    alias = tmp_path / "alias.mp4"
    os.link(proxy, alias)
    for path in (tmp_path / "missing", tmp_path, proxy, alias, project.path, project.lock_path):
        assert run("relink", project.path, source.source_id, path) == 5
    Path(other.path).write_bytes(b"master")
    assert run("relink", project.path, source.source_id, other.path) == 5
    for data in (b"MASTER", b"maste"):
        target.write_bytes(data)
        assert run("relink", project.path, source.source_id, target) == 5
        assert target.read_bytes() == data
    assert run("relink", project.path, "unknown", target) == 2
    assert run("relink", project.path, source.source_id) == 2
    assert project.path.read_bytes() == before


def test_lock_and_stale_revision_are_checked_before_reading_media(records, monkeypatch):
    from vibecut.media.relink import relink_source

    project, source, _, target, _ = records
    other = Project.load(project.path)
    with other.exclusive_lock():
        assert run("relink", project.path, source.source_id, target) == 5
        other.save()
    target.unlink()
    before = project.path.read_bytes()
    with pytest.raises(StaleRevisionError):
        relink_source(project, source.source_id, target)
    assert project.path.read_bytes() == before


@pytest.mark.parametrize("fault", ["cancel", "full", "replace", "other-project"])
def test_recheck_the_open_original_at_publication(records, fault, monkeypatch):
    from vibecut.media.relink import relink_source

    project, source, _, target, _ = records
    event = threading.Event()
    before = project.path.read_bytes()
    saved = project.to_payload()
    fsync = os.fsync
    attempted = []

    def during_save(fd):
        fsync(fd)
        attempted.append(True)
        if fault == "cancel":
            event.set()
        elif fault == "full":
            raise OSError("disk full")
        elif fault == "other-project":
            import json

            payload = json.loads(before)
            payload["project_id"] = "replaced"
            project.path.write_text(json.dumps(payload), encoding="utf-8")
        elif os.name == "nt":
            with pytest.raises(PermissionError):
                target.write_bytes(b"MASTER")
        else:
            # Same content under another name can be replaced after the read.
            replacement = target.with_suffix(".other")
            replacement.write_bytes(b"MASTER")
            replacement.replace(target)

    monkeypatch.setattr(os, "fsync", during_save)
    if fault == "replace" and os.name == "nt":
        assert relink_source(project, source.source_id, target, cancel_event=event)
        assert target.read_bytes() == b"master"
        target.write_bytes(b"MASTER")  # no lingering hold after publication
    else:
        errors = {"cancel": ProbeCancelledError, "full": OSError, "replace": ProjectError,
                  "other-project": StaleRevisionError}
        with pytest.raises(errors[fault]):
            relink_source(project, source.source_id, target, cancel_event=event)
        assert project.to_payload() == saved
        if fault == "other-project":
            assert Project.load(project.path).project_id == "replaced"
        else:
            assert project.path.read_bytes() == before
    assert attempted == [True] and not list(project.path.parent.glob("*.tmp-*"))
