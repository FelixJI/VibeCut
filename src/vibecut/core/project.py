"""Project persistence: schema/revision, atomic replace, single-writer lock.

Layout: a project directory contains ``vibecut.project.json`` plus a
``vibecut.project.json.lock`` sidecar used for cross-process mutual exclusion.

Safety model:
  * saves are written to a temp file *in the same directory*, fsynced, then
    ``os.replace``d - an interrupted save never corrupts the last complete
    version;
  * the on-disk revision is re-checked under the lock right before replace;
    a writer holding a stale revision is rejected (``StaleRevisionError``);
  * concurrent writers are serialised by the lock and the second writer then
    fails the revision check (never silently clobbering).
"""

from __future__ import annotations

import contextlib
import errno
import json
import math
import os
import time
import threading
import uuid
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from vibecut.core.contracts import (
    CONTRACT_VERSION,
    EditPlan,
    JobEvent,
    MediaSource,
    NormalizedAsset,
    frac_str,
    parse_frac,
    write_json_atomic,
)
from vibecut.core.output_paths import guarded_read, location_key, output_name_error
from vibecut.core.sequence import SequencePlan

PROJECT_SCHEMA_VERSION = 2  # v2 adds sequences; old readers must not silently discard them
PROJECT_FILENAME = "vibecut.project.json"
MAX_JOB_EVENTS = 200


class ProjectError(RuntimeError):
    pass


class ProjectFormatError(ProjectError):
    pass


class StaleRevisionError(ProjectError):
    pass


class ProjectLockedError(ProjectError):
    pass


def _load_sources(records: list[dict[str, Any]]) -> dict[str, MediaSource]:
    sources: dict[str, MediaSource] = {}
    for record in records:
        source = MediaSource.from_json(record)
        existing = sources.setdefault(source.source_id, source)
        if existing != source:
            raise ValueError(f"conflicting source records for {source.source_id!r}")
    return sources


def _same_file(first: Path, second: Path) -> bool:
    try:
        return first.samefile(second)
    except OSError:
        # An unrelated registered file may be offline. Its name is still reserved.
        return False


class Project:
    """In-memory view of a project file; mutations are saved via :meth:`save`."""

    def __init__(
        self,
        path: Path,
        *,
        project_id: str,
        revision: int,
        fps: Fraction,
        sources: dict[str, MediaSource],
        assets: list[NormalizedAsset],
        plans: dict[str, EditPlan],
        jobs: list[JobEvent],
        sequences: Optional[dict[str, SequencePlan]] = None,
    ) -> None:
        self.path = Path(path)
        self.project_id = project_id
        self.revision = revision
        self.fps = fps
        self.sources = dict(sources)
        self.assets = list(assets)
        self.plans = dict(plans)
        self.jobs = list(jobs)
        self.sequences = dict(sequences or {})
        # A v1 tracking report describes the original job only. Keep it out
        # of render inputs, cache keys and any newly edited version.
        self._tracked_versions: dict[str, tuple[SequencePlan, dict[str, Any]]] = {}
        self._loaded_revision = revision
        self._on_disk_id = project_id if self.path.is_file() else None
        self._lock_owner: Optional[int] = None
        self._lock_fd: Optional[int] = None

    # -- construction ----------------------------------------------------

    @classmethod
    def create(cls, directory: Path, fps: Fraction = Fraction(30000, 1001)) -> "Project":
        path = Path(directory) / PROJECT_FILENAME
        if path.exists():
            raise ProjectError(f"project file already exists: {path}")
        project = cls(
            path=path,
            project_id=uuid.uuid4().hex,
            revision=0,
            fps=fps,
            sources={},
            assets=[],
            plans={},
            jobs=[],
        )
        project._on_disk_id = None  # first save expects the path to be absent
        return project

    @classmethod
    def load(cls, path: Path) -> "Project":
        path = Path(path)
        try:
            raw = _read_project_payload(path)
        except FileNotFoundError as exc:
            raise ProjectError(f"project file not found: {path}") from exc
        try:
            project = cls(
                path=path,
                project_id=raw["project_id"],
                revision=raw["revision"],
                fps=parse_frac(raw["fps"], name="fps"),
                sources=_load_sources(raw.get("sources", [])),
                assets=[NormalizedAsset.from_json(a) for a in raw.get("assets", [])],
                plans={k: EditPlan.from_json(v) for k, v in raw.get("plans", {}).items()},
                jobs=[JobEvent.from_json(e) for e in raw.get("jobs", [])],
                sequences={k: SequencePlan.from_json(v) for k, v in raw.get("sequences", {}).items()},
            )
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ProjectFormatError(f"invalid project content in {path}: {exc}") from exc
        project._tracked_versions = {
            job: (project.sequences[job], row)
            for job, row in raw.get("sequences", {}).items() if "tracking" in row
        }
        # Bind to the file we actually read, even if it moved during parsing.
        project._on_disk_id = raw["project_id"]
        return project

    # -- serialisation ---------------------------------------------------

    def to_payload(self) -> dict[str, Any]:
        sequences = {}
        for job, plan in self.sequences.items():
            original = self._tracked_versions.get(job)
            sequences[job] = deepcopy(original[1]) if original and original[0] == plan else plan.to_json()
        return {
            "project_schema_version": PROJECT_SCHEMA_VERSION,
            "contract_schema_version": CONTRACT_VERSION,
            "project_id": self.project_id,
            "revision": self.revision,
            "fps": frac_str(self.fps),
            "sources": [s.to_json() for s in self.sources.values()],
            "assets": [a.to_json() for a in self.assets],
            "plans": {k: p.to_json() for k, p in self.plans.items()},
            "sequences": sequences,
            "jobs": [e.to_json() for e in self.jobs[-MAX_JOB_EVENTS:]],
        }

    # -- locking ---------------------------------------------------------

    @property
    def lock_path(self) -> Path:
        return self.path.with_name(self.path.name + ".lock")

    @contextlib.contextmanager
    def exclusive_lock(self, timeout_s: float = 5.0) -> Iterator[int]:
        """Hold the cross-process project write lock for a bounded time."""
        if not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("project lock timeout must be finite and non-negative")
        if self._lock_owner == threading.get_ident():
            yield self._lock_fd
            return
        # All writers must agree on one sidecar, including a command that
        # acquired its lock before a recovery operation even started.
        self._check_lock_name()
        lock_path = self.lock_path
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o666)
        deadline = time.monotonic() + timeout_s
        acquired = False
        try:
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                        if exc.filename is None:
                            exc.filename = str(lock_path)
                        raise
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ProjectLockedError(
                            f"project {self.path} is locked by another writer"
                        )
                    time.sleep(min(0.05, remaining))
            # The OS lock also works on an empty file. The path may
            # already contain unrelated data, so never write a marker.
            self._lock_owner = threading.get_ident()
            self._lock_fd = fd
            yield fd
        finally:
            if acquired:
                self._lock_owner = None
                self._lock_fd = None
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)

    # -- mutation & save ---------------------------------------------------

    def save(self, *, before_replace: Callable[[], None] | None = None) -> int:
        """Atomically persist the project, guarding against stale revisions.

        Recheck the project ID, schema and revision under the write lock.
        The first save of a new project expects its path to be absent.
        """
        with self.exclusive_lock():
            self.check_revision()
            payload = self.to_payload()
            new_revision = self._loaded_revision + 1
            payload["revision"] = new_revision
            if before_replace is None:
                write_json_atomic(self.path, payload)
            else:
                write_json_atomic(self.path, payload, before_replace=before_replace)
            self.revision = new_revision
            self._loaded_revision = new_revision
            self._on_disk_id = self.project_id
        return new_revision

    @contextlib.contextmanager
    def recovery_lock(self) -> Iterator[Callable[[Callable[[], None] | None], None]]:
        """Lock a saved project and guard against independently edited copies."""
        self._check_recovery_path()
        with self.exclusive_lock(timeout_s=0):
            # Two copies can share an ID and revision after different edits.
            # Keep the saved state before making any in-memory changes.
            expected = self.to_payload()

            def verify(final_check: Callable[[], None] | None) -> None:
                self._check_recovery_path()
                with guarded_read(self.path):
                    if Project.load(self.path).to_payload() != expected:
                        raise StaleRevisionError("工程内容在恢复期间发生变化，请重新打开工程")
                    # Keep the verified project protected while checking
                    # media that may have changed during its read.
                    if final_check is not None:
                        final_check()

            verify(None)
            yield verify

    def _check_recovery_path(self) -> None:
        """An alias would take a different lock and replace only that name."""
        import stat

        try:
            record = self.path.lstat()
        except FileNotFoundError:
            raise StaleRevisionError(f"project file disappeared: {self.path}") from None
        if not stat.S_ISREG(record.st_mode) or record.st_nlink > 1:
            raise ProjectError("请直接使用独立的普通工程文件，避免通过文件链接保存到另一份工程")
        self._check_lock_name()

    def _check_lock_name(self) -> None:
        if os.name == "nt":
            # Win32 can open the same file by its short name or discard a
            # trailing dot/space, but adding ".lock" creates a different name.
            if (output_name_error(self.path)
                    or self.path.name.casefold() != self.path.resolve().name.casefold()):
                raise ProjectError("请使用工程文件的完整名称或指定工程目录")

    def check_revision(self) -> None:
        """Call under the project lock before beginning a long-running job."""
        try:
            raw = _read_project_payload(self.path)
        except FileNotFoundError:
            if self._on_disk_id is None:
                return
            raise StaleRevisionError(f"project file disappeared: {self.path}") from None
        if raw["project_id"] != self._on_disk_id:
            raise StaleRevisionError(f"another project occupies {self.path}; refusing stale write")
        if raw["revision"] != self._loaded_revision:
            raise StaleRevisionError(
                f"project moved from revision {self._loaded_revision} to {raw['revision']}; refusing stale write"
            )

    # -- domain helpers ----------------------------------------------------

    def media_assets(self) -> Iterator[NormalizedAsset]:
        """Resolve older project-local proxy paths without rewriting saved records."""
        for asset in self.assets:
            saved = Path(asset.path)
            # Older cache hits recorded e.g. trip/.vibecut-cache/name.bin.
            # Keep that exact generation in this project's cache. Never search
            # the caller's directory or rewrite a legacy record on unrelated saves.
            if asset.kind == "proxy" and not saved.is_absolute() and saved.parent.name == ".vibecut-cache":
                path = self.path.absolute().parent / ".vibecut-cache" / saved.name
                asset = replace(asset, path=str(path))
            yield asset

    def check_source_content(self, source: MediaSource) -> None:
        """A changed file cannot become a new source by using a second name."""
        path = Path(source.path).resolve()
        location = location_key(path)
        for existing in self.sources.values():
            if existing.content_fingerprint == source.content_fingerprint:
                continue
            registered = Path(existing.path).resolve()
            if location_key(registered) == location or _same_file(registered, path):
                raise ProjectError(f"source content changed since ingest: {source.path}")

    def add_source(self, source: MediaSource) -> None:
        self.check_source_content(source)
        if source.source_id in self.sources:
            existing = self.sources[source.source_id]
            if existing.content_fingerprint != source.content_fingerprint:
                raise ProjectError("source_id collision with different fingerprint")
            old, new = Path(existing.path).resolve(), Path(source.path).resolve()
            if old != new:
                if location_key(old) != location_key(new) or not _same_file(old, new):
                    raise ProjectError(
                        f"source relocation requires explicit confirmation。原片已移动时，请使用 "
                        f"relink PROJECT {source.source_id} NEW_FILE，或用原路径重新登记"
                    )
                source = replace(source, path=existing.path)
            if source.stabilization_provenance == "none":
                source = replace(source, stabilization_provenance=existing.stabilization_provenance)
        self.sources[source.source_id] = source

    def add_job_event(self, event: JobEvent) -> None:
        if event.project_revision != self.revision:
            raise StaleRevisionError(
                f"job event revision {event.project_revision} != project revision {self.revision}; late event rejected"
            )
        self.jobs.append(event)
        if len(self.jobs) > MAX_JOB_EVENTS:
            del self.jobs[:-MAX_JOB_EVENTS]


def _read_project_payload(path: Path) -> dict[str, Any]:
    """Read the same versioned header for loads and lock-held save checks."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ProjectFormatError(f"corrupt project file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProjectFormatError(f"expected a project object in {path}")
    project_schema = raw.get("project_schema_version")
    if type(project_schema) is not int or project_schema not in (1, PROJECT_SCHEMA_VERSION):
        raise ProjectFormatError(f"unsupported project schema_version {raw.get('project_schema_version')!r}")
    contract_schema = raw.get("contract_schema_version")
    if type(contract_schema) is not int or contract_schema != CONTRACT_VERSION:
        raise ProjectFormatError(f"unsupported contract_schema_version {raw.get('contract_schema_version')!r}")
    if not isinstance(raw.get("project_id"), str) or not raw["project_id"]:
        raise ProjectFormatError(f"invalid project ID in {path}")
    if type(raw.get("revision")) is not int or raw["revision"] < 0:
        raise ProjectFormatError(f"invalid project revision in {path}")
    return raw
