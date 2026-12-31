"""Derived-asset cache with content-addressed keys.

Key semantics (invariant): cache identity is bound to the SOURCE CONTENT
(via MediaSource.content_fingerprint), the TOOL identity (ffmpeg/ffprobe
build), the pipeline CONFIG and the colour-space contract. It is never bound
to the edit revision and never to a filename:
  * same content under a new filename -> same key (it *is* the same asset);
  * different content under the same filename -> different key;
  * bumping the project/edit revision alone -> unchanged keys (normalised
    masters are not needlessly invalidated);
  * changing render config (camera, cut window, encoding) only invalidates
    render outputs, not the normalised master; changing tool or colour
    contract invalidates both.

Each producer writes its own payload and temporary manifest. Replacing the
public manifest publishes the validated payload. Readers never discover
unpublished generations by scanning the directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional


def copy_file_checked(source: Path, target: Path, check: Optional[Callable[[], Any]] = None, *, chunk: int = 4 << 20) -> int:
    """Copy ``source`` to ``target`` chunk by chunk, returning the byte count.

    Used for large cache payloads and published outputs: ``check`` runs before
    every chunk so cancellation and overall deadlines are observed without a
    new hash (the producer already verified the bytes).
    """
    copied = 0
    with open(source, "rb") as src, open(target, "wb") as dst:
        while True:
            if check is not None:
                check()
            block = src.read(chunk)
            if not block:
                break
            dst.write(block)
            copied += len(block)
    return copied


class CacheError(RuntimeError):
    pass


def _hash_parts(*parts: Any) -> str:
    return identity_digest(*parts)


def identity_digest(*parts: Any) -> str:
    """Single-pass cache-identity digest over canonical JSON parts.

    This is THE one hash mechanism behind every cache namespace in the
    repo (normalized assets, renders and - via ``analysis.cachekeys`` -
    the task-#5 observation/selection caches). Keys are pure functions of
    the canonical parts fed in here; parts are canonical JSON documents
    (sorted keys), so identity never depends on dict ordering or filenames.
    """
    digest = hashlib.sha256()
    for part in parts:
        digest.update(json.dumps(part, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def normalized_key(*, source_fingerprint: str, source_projection: str, tool_identity: str, kind: str, color: dict[str, Any], config: dict[str, Any] | None = None) -> str:
    """Cache key for a normalised asset (canonical master / proxy).

    Bound to source content + tool + projection + colour contract (+ the
    generating configuration, e.g. proxy dimensions); NOT to the edit plan
    or project revision.
    """
    return _hash_parts(
        {"namespace": "normalized", "schema": 1},
        source_fingerprint,
        source_projection,
        tool_identity,
        kind,
        color,
        config or {},
    )


def render_key(*, normalized: str, config_identity: dict[str, Any]) -> str:
    """Cache key for a rendered artifact: normalised key + render config."""
    return _hash_parts({"namespace": "render", "schema": 1}, normalized, config_identity)


_GENERATION_MARKER = "v2-"


def payload_generation(path: Path) -> str | None:
    """Generation of a verified immutable payload, absent on legacy publications."""
    token = path.stem.partition(".payload-")[2]
    return token if token.startswith(_GENERATION_MARKER) else None


class Cache:
    """File-backed cache storing one JSON metadata doc + one binary payload per key."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _meta_path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def _payload_path(self, key: str, meta: Optional[dict[str, Any]] = None) -> Path:
        if meta is None:
            meta = self._read_meta(key) or {}
        name = meta.get("payload_name", f"{key}.bin")
        if not isinstance(name, str) or Path(name).name != name:
            raise CacheError("invalid cache payload reference")
        if name != f"{key}.bin" and not (name.startswith(f"{key}.payload-") and name.endswith(".bin")):
            raise CacheError("payload does not belong to this cache key")
        return self.root / name

    def has(self, key: str) -> bool:
        """True if a committed entry exists (payload too, when one was written)."""
        meta = self._read_meta(key)
        if meta is None:
            return False
        if meta.get("has_payload"):
            return self._payload_path(key, meta).is_file()
        return True

    def _read_meta(self, key: str) -> Optional[dict[str, Any]]:
        try:
            meta = json.loads(self._meta_path(key).read_text(encoding="utf-8"))
            return meta if isinstance(meta, dict) else None
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError, OSError):
            return None

    def get(self, key: str) -> Optional[tuple[dict[str, Any], Optional[Path]]]:
        """Return (meta, payload_path|None) or None. Never matches partial writes."""
        meta = self._read_meta(key)
        if meta is None:
            return None
        payload = self._payload_path(key, meta) if meta.get("has_payload") else None
        if payload is not None and not payload.is_file():
            return None  # payload vanished -> treat as absent
        return meta, payload

    def published_payload(self, key: str) -> Optional[Path]:
        """Distinguish a fresh key from a damaged committed file entry."""
        try:
            self._meta_path(key).lstat()
        except FileNotFoundError:
            return None
        hit = self.get(key)
        if hit is None or hit[1] is None:
            raise CacheError("published cache record or its payload is missing or invalid")
        return hit[1]

    def put_atomic(
        self,
        key: str,
        meta: dict[str, Any],
        payload_writer: Optional[Callable[[Path], None]] = None,
        *,
        validator: Optional[Callable[[Path], None]] = None,
        versioned_payload: bool = False,
    ) -> Optional[Path]:
        """Write payload via ``payload_writer(tmp)`` (optional), validate, commit.

        A unique immutable payload is written and validated first. One atomic
        manifest replacement publishes its filename together with metadata.
        Failure before that replacement preserves the previous complete entry.
        A crash can leave an unreferenced payload, which is never a cache hit.
        Old generations remain available to readers that already opened them.

        Entries without a payload_writer are manifest-only.
        """
        meta = {**meta, "has_payload": payload_writer is not None}
        self.root.mkdir(parents=True, exist_ok=True)
        committed = False
        payload: Optional[Path] = None
        tmp: Optional[Path] = None
        if payload_writer is not None:
            # Distinguish publications that opt into generation-aware readers
            # from pre-existing payloads without changing the lookup key.
            marker = _GENERATION_MARKER if versioned_payload else ""
            fd, tmp_name = tempfile.mkstemp(prefix=f"{key}.payload-{marker}", suffix=".bin", dir=str(self.root))
            os.close(fd)
            tmp = Path(tmp_name)
        meta_tmp: Optional[Path] = None
        try:
            if tmp is not None:
                payload_writer(tmp)
                if validator is not None:
                    validator(tmp)
                # One manifest replace publishes both metadata and immutable payload.
                payload = tmp
                meta["payload_name"] = payload.name
            meta_fd, meta_tmp_name = tempfile.mkstemp(prefix=f"{key}.meta-", dir=str(self.root))
            meta_tmp = Path(meta_tmp_name)
            with os.fdopen(meta_fd, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, ensure_ascii=False, indent=1, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(meta_tmp, self._meta_path(key))
            committed = True
        finally:
            if tmp is not None and not committed:
                tmp.unlink(missing_ok=True)
            if meta_tmp is not None and meta_tmp.exists():
                meta_tmp.unlink(missing_ok=True)
        return payload

    def invalidate(self, key: str) -> bool:
        """Remove the published entry. Each producer cleans up its own temporary files."""
        existed = self.has(key)
        payload = self._payload_path(key)
        self._meta_path(key).unlink(missing_ok=True)
        payload.unlink(missing_ok=True)
        return existed
