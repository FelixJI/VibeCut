"""Reconnect one registered panorama to an explicitly chosen copy."""

from __future__ import annotations

import os
import stat
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from vibecut.core.output_paths import location_key
from vibecut.core.project import Project, ProjectError
from vibecut.media.probe import ProbeCancelledError, stream_fingerprint


def _media_stat(path):
    try:
        return path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        # Windows: device not ready, no media in drive, device disconnected.
        # Unknown failures (including access denied) cannot rule out an alias.
        if getattr(exc, "winerror", None) in (21, 1112, 1167):
            return None
        raise


def source_file_present(path):
    info = _media_stat(Path(path))
    return info is not None and stat.S_ISREG(info.st_mode)


def _check_location(project, source_id, target) -> dict[Path, os.stat_result | None]:
    """Do not turn a proxy, another source or the project itself into an original."""
    other = [project.path, project.lock_path]
    other.extend(Path(s.path) for s in project.sources.values() if s.source_id != source_id)
    other.extend(Path(a.path) for a in project.media_assets()
                 if (a.kind, a.source_id, a.asset_id) != ("canonical", source_id, source_id))
    info = target.stat()
    key = location_key(target)
    checked = {}
    for path in other:
        if location_key(path.absolute()) == key:
            raise ProjectError(f"新位置已被工程或其他素材占用，请选择独立的原片副本  {path}")
        registered = _media_stat(path)
        checked[path] = registered
        if registered is not None and os.path.samestat(registered, info):
            raise ProjectError(f"新位置与工程或其他素材指向同一个文件  {path}")
    return checked


def _recheck_locations(checked, *, shared):
    # A directory can return with a pre-existing hard link. Its arrival
    # need not change the opened file's link count.
    for path, previous in checked.items():
        if previous is None:
            if _media_stat(path) is not None:
                raise ProjectError(f"重连期间离线位置已恢复，请核对素材后重试  {path}")
            if shared:
                raise ProjectError("有素材离线，无法排除硬链接冲突。请使用独立的原片副本或恢复其他素材后重试")
        elif shared:
            current = _media_stat(path)
            if current is None or not os.path.samestat(previous, current):
                raise ProjectError(f"重连期间登记位置已变化，请核对素材后重试  {path}")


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
        with closing(EdgeInputs()) as inputs:
            stream = inputs.rewind(target)
            links = os.fstat(stream.fileno()).st_nlink
            if stream_fingerprint(stream, cancel_event=cancel_event) != source.content_fingerprint:
                raise ProjectError("文件内容与登记原片不符，请选择同一份原片的完整副本")

            def check_open_file():
                try:
                    inputs.verify()
                except SourceUnavailableError as exc:
                    raise ProjectError("重连期间原片已变化，请确认副本后重试") from exc

            def final_check():
                checked = _check_location(project, source_id, target)
                _recheck_locations(checked, shared=links > 1 and source.path != str(target))
                if not target.is_file() or replacement.resolve(strict=True) != target:
                    raise ProjectError("重连期间原片位置已变化，请重新选择")
                check_open_file()
                # A Windows read handle still permits new hard links, even
                # at a source location we just checked while it was offline.
                if os.fstat(stream.fileno()).st_nlink != links:
                    raise ProjectError("重连期间原片的文件链接已变化，请检查其他素材后重试")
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
