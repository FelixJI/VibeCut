"""Reconnect one registered panorama to an explicitly chosen copy."""

from __future__ import annotations

import os
import stat
from contextlib import ExitStack, closing
from dataclasses import replace
from pathlib import Path

from vibecut.core.output_paths import hold_path_links, location_key, watch_directory_names
from vibecut.core.project import Project, ProjectError
from vibecut.media.probe import ProbeCancelledError, stream_fingerprint


_OFFLINE_WINDOWS_ERRORS = (21, 1112, 1167)


def _media_stat(path):
    try:
        return path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        # Windows: device not ready, no media in drive, device disconnected.
        # Unknown failures (including access denied) cannot rule out an alias.
        if getattr(exc, "winerror", None) in _OFFLINE_WINDOWS_ERRORS:
            return None
        raise


def source_file_present(path):
    info = _media_stat(Path(path))
    return info is not None and stat.S_ISREG(info.st_mode)


def _check_location(project, source_id, target, *, hold=None) -> list[Path]:
    """Do not turn a proxy, another source or the project itself into an original."""
    reserved = (project.path, project.lock_path)
    other = list(reserved)
    other.extend(Path(s.path) for s in project.sources.values() if s.source_id != source_id)
    other.extend(Path(a.path) for a in project.media_assets()
                 if (a.kind, a.source_id, a.asset_id) != ("canonical", source_id, source_id))
    info = target.stat()
    key = location_key(target)
    offline = []
    for path in other:
        if location_key(path.absolute()) == key:
            raise ProjectError(f"新位置已被工程或其他素材占用，请选择独立的原片副本  {path}")
        registered = _media_stat(path)
        if registered is None:
            offline.append(path)
        elif os.path.samestat(registered, info):
            raise ProjectError(f"新位置与工程或其他素材指向同一个文件  {path}")
        elif hold is not None and path not in reserved and stat.S_ISREG(registered.st_mode):
            # Pin online sources and proxies through publication. On
            # Windows this prevents renaming their containing folders;
            # verify() also detects redirections on POSIX. No media read.
            stream = hold(path)
            if not os.path.samestat(registered, os.fstat(stream.fileno())):
                raise ProjectError(f"重连期间登记位置已变化，请核对素材后重试  {path}")
    return offline


def _watch_offline(offline, guards):
    """Keep an offline name from reappearing after its last stat."""
    changes = {}
    redirects = {}
    unavailable = []
    for path in offline:
        # A broken junction can become usable when its target reappears
        # outside the directory that contains the junction itself.
        try:
            actual = hold_path_links(path, guards)
        except OSError as exc:
            if getattr(exc, "winerror", None) not in _OFFLINE_WINDOWS_ERRORS:
                raise
            unavailable.append(path)
            continue
        # A POSIX symlink can be repointed without changing the watched
        # destination directory. Retain the original binding as well.
        if location_key(path.absolute()) != location_key(actual):
            redirects[path] = location_key(actual)
        for parent in actual.parents:
            info = _media_stat(parent)
            if info is not None and stat.S_ISDIR(info.st_mode):
                if parent not in changes:
                    changes[parent] = watch_directory_names(parent, guards)
                break
        else:
            # A disconnected volume has no accessible parent to watch.
            unavailable.append(path)
        if _media_stat(path) is not None:
            raise ProjectError(f"重连期间离线位置已恢复，请核对素材后重试  {path}")

    def verify():
        for path in unavailable:
            if _media_stat(path) is not None:
                raise ProjectError(f"重连期间设备已恢复，请核对素材后重试  {path}")
        for path, destination in redirects.items():
            if location_key(path.resolve()) != destination:
                raise ProjectError(f"离线素材的链接已改指其他位置，请核对后重试  {path}")
        for parent, changed in changes.items():
            if changed():
                raise ProjectError(f"离线素材目录已有变动，请核对后重试  {parent}")

    return verify


def relink_source(project: Project, source_id: str, replacement: Path, *, cancel_event=None) -> bool:
    """Check the existing ingest fingerprint once on a handle held through save."""
    from vibecut.analysis.edge_inputs import EdgeInputs
    from vibecut.analysis.errors import SourceUnavailableError

    with project.recovery_lock() as verify_project:
        source = project.sources.get(source_id)
        if source is None:
            raise ValueError("原片编号不存在，请执行 relink PROJECT 查看完整编号")
        if not source_file_present(replacement):
            raise ProjectError(f"找不到可读取的原片文件  {replacement}")
        target = replacement.resolve(strict=True)
        if target.stat().st_size != source.size_bytes:
            raise ProjectError("文件大小与登记原片不同，请选择未重新编码的完整副本")
        _check_location(project, source_id, target)
        with closing(EdgeInputs()) as inputs, ExitStack() as paths:
            def pin(path):
                # Open first. A previously ordinary directory may have
                # been redirected to the same file just before open.
                opened = inputs.rewind(path)
                hold_path_links(path, paths)
                return opened

            stream = inputs.rewind(target)
            links = os.fstat(stream.fileno()).st_nlink
            # Another directory can reappear with a pre-existing hard link
            # after that directory was checked. No rescan or link count
            # comparison can exclude this for a shared file.
            if source.path != str(target) and links != 1:
                raise ProjectError("重连需要独立原片副本，请复制文件后重试，不能用硬链接更换位置")
            if stream_fingerprint(stream, cancel_event=cancel_event) != source.content_fingerprint:
                raise ProjectError("文件内容与登记原片不符，请选择同一份原片的完整副本")

            def check_open_file():
                try:
                    inputs.verify()
                except SourceUnavailableError as exc:
                    raise ProjectError("重连期间原片或代理已变化，请核对素材后重试") from exc

            def final_check():
                hold_path_links(replacement, paths)
                offline = _check_location(project, source_id, target, hold=pin)
                verify_offline = _watch_offline(offline, paths)
                if not target.is_file() or replacement.resolve(strict=True) != target:
                    raise ProjectError("重连期间原片位置已变化，请重新选择")
                check_open_file()
                # A Windows read handle still permits new hard links, even
                # at a source location we just checked while it was offline.
                if os.fstat(stream.fileno()).st_nlink != links:
                    raise ProjectError("重连期间原片的文件链接已变化，请检查其他素材后重试")
                verify_offline()
                if cancel_event is not None and cancel_event.is_set():
                    raise ProbeCancelledError("已取消原片重连")

            def verify():
                # Reject a stale copy before parsing the entire project.
                check_open_file()
                verify_project(final_check)

            if source.path == str(target):
                verify()
                return False

            old = project.assets
            project.sources[source_id] = replace(source, path=str(target))
            project.assets = [
                replace(a, path=str(target))
                if (a.kind, a.source_id, a.asset_id) == ("canonical", source_id, source_id) else a
                for a in old
            ]
            try:
                # A slow JSON write is still part of the validation window.
                project.save(before_replace=verify)
            except BaseException:
                project.sources[source_id] = source
                project.assets = old
                raise
    return True
