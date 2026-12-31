"""Rebuild a single proxy in a new cache generation, leaving old readers intact."""

from __future__ import annotations

import os
import re
import tempfile
import time
from contextlib import closing
from pathlib import Path

from vibecut.core.cache import Cache
from vibecut.core.contracts import NormalizedAsset
from vibecut.core.project import Project, ProjectError


def _proxy(assets, source_id):
    entries = [item for item in assets if item.source_id == source_id and item.kind == "proxy"]
    if len(entries) > 1:
        raise ProjectError("此原片登记了多份代理，请核对工程备份")
    return entries[0] if entries else None


def _plain_folder(path):
    return path.is_dir() and not path.is_symlink() and not path.is_junction()


def _cache_base(project: Project) -> Path:
    # Keep project aliases out of new proxy records. Leave the cache
    # directory itself unresolved so rebuild can reject junctions and links.
    return project.path.parent.resolve() / ".vibecut-cache"


def proxy_inputs(project: Project, source_id: str) -> tuple[Cache, NormalizedAsset | None]:
    """Follow the committed proxy, never a directory found by scanning."""
    base = _cache_base(project)
    proxy = _proxy(project.media_assets(), source_id)
    if proxy is not None:
        folder = Path(proxy.path).parent
        if folder.name.startswith("rebuilt-"):
            if (not re.fullmatch(r"rebuilt-[0-9a-z_]+", folder.name)
                    or not _plain_folder(base) or not _plain_folder(folder)
                    or not folder.parent.samefile(base)):
                raise ProjectError(f"代理恢复目录不可用，请核对工程位置后使用 rebuild-proxy PROJECT {source_id}")
            return Cache(folder), proxy
    return Cache(base), proxy


def _discard(root, identity, owned):
    """Only remove files we saw our own producer finish. Never recurse."""
    if not _plain_folder(root) or not os.path.samestat(identity, root.stat()):
        return
    for path, stamp in owned:
        if path.is_file() and os.path.samestat(stamp, path.lstat()):
            path.unlink()
    root.rmdir()


def rebuild_proxy(project: Project, source_id: str, tools, *, timeout_s, cancel_event, warn):
    """Publish by updating only the project's proxy pointer after validation."""
    from vibecut.analysis.edge_inputs import EdgeInputs
    from vibecut.analysis.errors import ExtractionError, ModelCancelledError, SourceUnavailableError
    from vibecut.analysis.extract import probe_asset_timing
    from vibecut.media.proxy import ensure_proxy

    deadline = time.monotonic() + timeout_s

    def remaining():
        if cancel_event is not None and cancel_event.is_set():
            raise ModelCancelledError("已取消代理重建")
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise ExtractionError("代理重建超时", code="timeout")
        return seconds

    with project.recovery_lock() as verify_project, closing(EdgeInputs()) as inputs:
        source = project.sources.get(source_id)
        if source is None:
            raise ValueError("请指定已登记原片的完整编号")
        old = _proxy(project.assets, source_id)
        remaining()
        try:
            inputs.rewind(source.path)
        except FileNotFoundError as exc:
            raise SourceUnavailableError(
                f"原片缺失，请先恢复原文件或使用 relink PROJECT {source_id} NEW_FILE", code="missing-source",
            ) from exc
        base = _cache_base(project)
        base.mkdir(exist_ok=True)
        if not _plain_folder(base):
            raise ProjectError("重建代理需要工程内的普通缓存目录")
        root = Path(tempfile.mkdtemp(prefix="rebuilt-", dir=base))
        identity = root.stat()
        owned = []
        discard = True
        try:
            with closing(EdgeInputs()) as current:
                asset = ensure_proxy(source, tools, Cache(root), timeout_s=remaining(), cancel_event=cancel_event)
                payload = Path(asset.path)
                if (asset.source_id != source_id or asset.kind != "proxy" or payload.parent != root
                        or not _plain_folder(root) or not os.path.samestat(identity, root.stat())):
                    raise ProjectError("新代理与指定原片或恢复目录不符")
                manifest = root / (payload.name.split(".", 1)[0] + ".json")
                for path in (payload, manifest):
                    if path.is_symlink() or not path.is_file():
                        raise ProjectError("新代理或制作记录缺失")
                    owned.append((path, path.lstat()))
                    current.rewind(path)
                probe_asset_timing(tools, payload, expected_fps=source.video.fps,
                                   expected_frames=source.video.nb_frames, proxy=asset,
                                   timeout_s=remaining(), cancel_event=cancel_event)

                def check_media():
                    if not _plain_folder(root) or not os.path.samestat(identity, root.stat()):
                        raise ProjectError("代理恢复目录发生变化")
                    inputs.verify()
                    current.verify()
                    remaining()

                def check():
                    check_media()
                    verify_project(check_media)

                check_media()
                previous = project.assets
                project.assets = [asset if a is old else a for a in previous] if old else [*previous, asset]
                # A signal can arrive after the atomic replacement. Never
                # remove files that an on-disk project might have adopted.
                discard = False
                try:
                    project.save(before_replace=check)
                except BaseException as exc:
                    project.assets = previous
                    try:
                        live = Project.load(project.path)
                    except (OSError, ProjectError) as read_error:
                        raise ProjectError("无法确认重建是否已提交，保留新代理。请重开工程核实") from read_error
                    if live.project_id == project.project_id:
                        if asset in live.assets and isinstance(exc, KeyboardInterrupt):
                            project.assets = live.assets
                            return asset
                        if not any(Path(a.path).is_relative_to(root) for a in live.assets):
                            discard = True
                    raise
                return asset
        finally:
            if discard:
                try:
                    _discard(root, identity, owned)
                except OSError as exc:
                    warn(f"未能清理本次尚未登记的代理，请检查恢复目录  {exc}")
