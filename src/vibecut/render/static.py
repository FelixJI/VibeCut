"""Static export: monocular equirectangular SDR MP4 -> fixed-view flat MP4.

Pipeline order (invariant - never reordered):
  1. check the output location and reject collisions with reserved paths;
  2. verify source fingerprints and recheck the destination before rendering;
  3. write artifact to a temp file in the OUTPUT directory;
  4. run ffmpeg via bounded process management and wait for the real exit;
  5. probe-validate the temp artifact (contract assertions);
  6. re-verify the source fingerprint (detect mid-render source mutation);
  7. commit with a no-clobber link (atomic on both Windows and POSIX); in
       "unique" mode that link result picks the ``stem-N`` sibling;
  8. only then report success (the caller publishes the succeeded JobEvent).

The export timeout and cancellation event also govern output validation.
An interrupted probe must exit before cleanup and cannot prove cache corruption.
"""

from __future__ import annotations

import logging
import os
import threading
import tempfile
import uuid
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Optional

from vibecut.core.cache import Cache, copy_file_checked, normalized_key, render_key
from vibecut.core.contracts import EditPlan, MediaSource
from vibecut.core.sequence import SequencePlan
from vibecut.core.geometry import v360_filter
from vibecut.core.output_paths import (
    OutputDirectory, StagedFile, blocked_parent, location_key, output_name_error, temporary_label,
)
from vibecut.core.proc import run_bounded
from vibecut.media.ffmpeg import FFmpegTools, complete_diagnostics
from vibecut.media.probe import (
    ArtifactTimingError, ArtifactValidationError, ProbeCancelledError, ProbeError,
    ProbeTimeoutError, UnsupportedSourceError,
    content_fingerprint, probe_display_transform, reports_invalid_media, validate_output,
)


class ExportError(RuntimeError):
    pass


class OutputExistsError(ExportError):
    pass


class SourceChangedError(ExportError):
    pass


class ArtifactProcessError(ExportError):
    pass


@dataclass(frozen=True)
class StaticRenderConfig:
    out_width: int = 1920
    out_height: int = 1080
    vcodec: str = "libx264"
    crf: int = 18
    preset: str = "veryfast"
    audio_bitrate: str = "192k"
    timeout_s: float = 600.0
    backend: str = "cpu"  # dynamic: cpu | auto (actual NVDEC/NVENC probes)
    preview: bool = False
    # Render-configuration identity used for cache keys (NOT edit revision):
    def identity(self) -> dict[str, Any]:
        return {
            "pipeline": "static-v1",
            "out_width": self.out_width,
            "out_height": self.out_height,
            "vcodec": self.vcodec,
            "crf": self.crf,
            "preset": self.preset,
            "audio_bitrate": self.audio_bitrate,
            "backend": self.backend,
            "preview": self.preview,
        }


@dataclass(frozen=True)
class PortraitRequest:
    """Register the exact camera choices made during portrait preflight."""
    mode: str
    register: Callable[[SequencePlan, tuple[str, ...]], None]


@dataclass(frozen=True)
class RenderResult:
    job_id: str
    status: str  # succeeded | failed | cancelled
    artifact: Optional[Path] = None
    error: Optional[str] = None
    cache_key: Optional[str] = None
    events: tuple[tuple[str, str], ...] = ()  # (status, note) trace


def _dec(f: Fraction, digits: int = 6) -> str:
    """Exact-ish decimal rendering of a rational for ffmpeg args (µs precision)."""
    scale = 10**digits
    scaled = f.numerator * scale // f.denominator
    sign = "-" if scaled < 0 else ""
    scaled = abs(scaled)
    return f"{sign}{scaled // scale}.{scaled % scale:0{digits}d}"


_MAX_UNIQUE_SUFFIX = 999  # the requested name plus stem-1 .. stem-999


def _reserved_outputs(directory: Path, media: set[Path]) -> set[Path]:
    """Keep missing files and the first directory leading to each file free."""
    reserved = set()
    parent = location_key(directory)
    for item in media:
        path = location_key(item.resolve())
        if parent.is_relative_to(path):
            raise OutputExistsError(f"输出目录占用了工程素材路径，请更换位置  {path}")
        if path.is_relative_to(parent):
            reserved.add(directory / path.relative_to(parent).parts[0])
    return reserved


def _unique_candidates(final: Path, reserved: set[Path]):
    """Only try names that can never block restoration of project media."""
    yield final
    for i in range(1, _MAX_UNIQUE_SUFFIX + 1):
        candidate = final.with_name(f"{final.stem}-{i}{final.suffix}")
        if candidate not in reserved:
            yield candidate


def _no_free_name(final: Path) -> OutputExistsError:
    return OutputExistsError(
        f"cannot find a free unique name next to {final} "
        f"(the requested name and -1..-{_MAX_UNIQUE_SUFFIX} are all taken)"
    )


def _remove_temp_artifact(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logging.getLogger(__name__).warning("Could not remove temporary artifact %s: %s", path, exc)


@dataclass(frozen=True)
class _PrivateOutput:
    """An unnamed Linux MP4. The original reservation stays empty throughout."""
    path: Path
    directory_fd: int
    written: os.stat_result

    def unchanged(self, final: Path | None = None) -> bool:
        try:
            # Follow only our own /proc descriptor, never a link at the destination.
            current = self.path.stat() if final is None else final.lstat()
        except OSError:
            return False
        return (os.path.samestat(self.written, current)
                and self.written.st_size == current.st_size
                and self.written.st_mtime_ns == current.st_mtime_ns
                and (final is not None or (current.st_nlink == 0
                     and self.written.st_ctime_ns == current.st_ctime_ns)))


def commit_artifact(tmp: Path | _PrivateOutput, final: Path) -> Path:
    """No-clobber commit via hard link.

    ``os.link`` fails with FileExistsError when the destination exists (never
    overwriting an existing artifact). If hard links are unsupported on the
    filesystem we fail explicitly instead of falling back to a racy
    check+rename - the original file is always preserved.
    """
    try:
        if isinstance(tmp, _PrivateOutput):
            # A directory descriptor selects linkat; follow the /proc reference
            # to publish its inode, with no intermediate directory entry.
            os.link(tmp.path, final.name, dst_dir_fd=tmp.directory_fd, follow_symlinks=True)
        else:
            os.link(tmp, final)
    except FileExistsError as exc:
        raise OutputExistsError(f"output already exists: {final}") from exc
    except OSError as exc:
        if isinstance(tmp, _PrivateOutput):
            raise ExportError(f"无法安全提交成片，请更换支持硬链接的目录或用 recut --keep 分段导出 ({exc})") from exc
        raise ExportError(
            f"atomic no-clobber commit unavailable on this filesystem ({exc}); "
            "refusing to risk overwriting an existing artifact"
        ) from exc
    # The caller cleans up the temporary link in the verified directory.
    return final


def _check_output_folder(folder: OutputDirectory) -> None:
    if not folder.unchanged():
        raise OutputExistsError(f"输出目录已变动，请检查后重试  {folder.requested}")


def _check_staged(staged: StagedFile, path: Path) -> None:
    if not staged.unchanged(path, exclusive=True):
        raise OutputExistsError(f"视频临时文件已变动，请检查输出目录后重试  {path}")


def _run_private_encoder(tools, command, folder, staged, path, timeout_s, cancel_event, keep):
    """Never copy into a visible temporary name, even after FFmpeg exits."""
    unsupported = "无法在输出目录创建或访问匿名文件，请检查磁盘空间和文件系统支持，或用 recut --keep 分段导出"
    if not hasattr(os, "O_TMPFILE") or not os.path.isdir("/dev/fd"):
        raise ArtifactProcessError(unsupported)
    with ExitStack() as attempt:
        try:
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            attempt.callback(os.close, directory)
            _check_output_folder(folder)
            if not os.path.samestat(os.fstat(directory), folder.resolved.stat()):
                raise OutputExistsError(f"输出目录已变动，请检查后重试  {folder.requested}")
            # O_EXCL here would permanently forbid linking the validated result.
            fd = os.open(".", os.O_TMPFILE | os.O_RDWR, 0o600, dir_fd=directory)
            attempt.callback(os.close, fd)
            media = Path(f"/proc/{os.getpid()}/fd/{fd}")
            if not os.path.samestat(os.fstat(fd), media.stat()):
                raise ArtifactProcessError(unsupported)
        except OSError as exc:
            raise ArtifactProcessError(f"{unsupported} ({exc})") from exc

        # -nostdin leaves fd 0 free. FFmpeg can reopen it for +faststart.
        with os.fdopen(fd, "w+b", closefd=False) as stream:
            result = tools.run((*command[:-1], "/dev/fd/0"), timeout_s=timeout_s,
                               cancel_event=cancel_event, stdin_file=stream)
        _check_output_folder(folder)
        _check_staged(staged, path)
        if (result.cancelled or result.timed_out or result.returncode != 0
                or result.stderr_tail.strip() or not complete_diagnostics(result)):
            return result, None
        size = _final_progress_count(result.stdout_tail, b"total_size=")
        info = os.fstat(fd)
        if not size or size != info.st_size or info.st_nlink:
            raise ArtifactProcessError("无法确认长序列编码写入结果，未提交视频，请检查输出目录后重试")
        # Keep the exact same file through probe, complete decode and commit.
        keep.enter_context(attempt.pop_all())
        return result, _PrivateOutput(media, directory, info)


def _commit_checked(staged: StagedFile, tmp: Path, requested: Path, reserved: set[Path], *, folder: OutputDirectory,
                    unique: bool, cancel_event: Optional[threading.Event],
                    private: _PrivateOutput | None = None) -> Optional[Path]:
    """Check every name, including the first, immediately before publication."""
    candidates = _unique_candidates(requested, reserved) if unique else (requested,)
    for cand in candidates:
        _check_output_folder(folder)
        _check_staged(staged, tmp)
        if private is not None and not private.unchanged():
            raise OutputExistsError("临时视频已变动，未提交视频，请检查输出目录后重试")
        # Even the final folder and media checks may have taken time.
        if cancel_event is not None and cancel_event.is_set():
            return None
        try:
            return commit_artifact(private or tmp, cand)
        except OutputExistsError:
            if not unique:
                raise
    raise _no_free_name(requested)


def build_ffmpeg_argv(
    source: MediaSource,
    plan: EditPlan,
    config: StaticRenderConfig,
    tmp_out: Path,
) -> tuple[str, ...]:
    """Assemble the single-pass ffmpeg argv (list, never a shell string).

    Empirically verified seek semantics (task #2 evidence): ``-ss`` seeks in
    the demuxer's MEDIA timeline, which excludes edit-list shifts - on a
    +1.5s-start file, ``-ss 1.6`` selects nothing while ``-ss 0.1`` selects
    absolute 1.6s..2.2s. The contract's absolute window is therefore
    translated by subtracting ``source.timeline_origin`` (the file's demuxer
    origin) before being passed to ffmpeg.
    """
    abs_in, abs_out = source.cut_window_absolute(plan.cut_in_rel, plan.cut_out_rel)
    seek_target = abs_in - source.timeline_origin
    if seek_target < 0:
        raise ExportError(
            f"absolute cut start {abs_in}s precedes the file timeline origin {source.timeline_origin}s"
        )
    duration = abs_out - abs_in
    view = plan.camera.static_view
    vf = v360_filter(view, config.out_width, config.out_height)
    args = [
        "-xerror", "-err_detect", "explode",
        "-ss", _dec(seek_target),
        "-i", source.path,
        "-t", _dec(duration),
        "-map", f"0:{source.video.index}",
    ]
    if plan.audio and source.audio is not None:
        args += ["-map", f"0:{source.audio.index}"]
    args += [
        "-vf", vf,
        "-r", f"{plan.project_fps.numerator}/{plan.project_fps.denominator}",
        "-c:v", config.vcodec,
        "-crf", str(config.crf),
        "-preset", config.preset,
        "-pix_fmt", "yuv420p",
        # write the full BT.709 VUI so the artifact's colour tags are real,
        # not just container relabelling (input colour was gated to BT.709)
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-colorspace", "bt709",
        "-color_range", "tv",
    ]
    if plan.audio and source.audio is not None:
        args += ["-c:a", "aac", "-b:a", config.audio_bitrate]
    else:
        args += ["-an"]
    args += [
        "-map_metadata", "-1",
        "-movflags", "+faststart",
        "-f", "mp4",  # temp output uses a .partial suffix; muxer must not be guessed
        "-y",  # only ever overwrites our own temp file
        str(tmp_out),
    ]
    return tuple(args)


def _has_automatic_shots(plan: SequencePlan) -> bool:
    return any(clip.selected_automatically for clip in plan.clips)


def render_config_identity(config: StaticRenderConfig, plan: EditPlan | SequencePlan) -> dict[str, Any]:
    """Cache identity of a render: config + plan content that shapes the output.

    Deliberately contains no project/edit revision and no manual-lock flags -
    bumping a revision never invalidates caches.
    """
    if isinstance(plan, SequencePlan):
        # Old manual shots can be one tick early. Old joins can hide a
        # missing picture behind a correct total. Single automatic shots
        # already used this exact clock and can keep their preview cache.
        pipeline = "sequence-v2" if len(plan.clips) == 1 and _has_automatic_shots(plan) else "sequence-v3"
        identity = {**config.identity(), "pipeline": pipeline, "sequence": plan.to_json()}
        if plan.audio:
            # Old previews can play audio early across short packet gaps.
            identity["audio_timing"] = 2
        return identity
    return {
        **config.identity(),
        "cut_in_rel": str(plan.cut_in_rel),
        "cut_out_rel": str(plan.cut_out_rel),
        "project_fps": str(plan.project_fps),
        "camera": plan.camera.static_view.to_json(),
        "audio": plan.audio,
    }


def _final_progress_count(report: bytes, field: bytes) -> int | None:
    """Read one unambiguous counter from the final FFmpeg progress block."""
    lines = report.splitlines()
    if not lines or lines.pop() != b"progress=end":
        return None
    counts = []
    for line in reversed(lines):
        if line.startswith(b"progress="):
            break
        if line.startswith(field):
            counts.append(line[len(field):])
    if len(counts) == 1 and counts[0].isdigit():
        return int(counts[0])
    return None


def _decoded_frame_count(report: bytes) -> int:
    count = _final_progress_count(report, b"frame=")
    if count is None:
        raise ArtifactProcessError("incomplete video decode frame count")
    return count


def _check_cached_preview(payload: Path, validate, decode_to_eof, failure: Exception) -> tuple[str, str]:
    """Probe and decode the immutable input only after its remuxed output failed."""
    probe_note = count_note = ""
    try:
        validate(payload)
    except (ProbeTimeoutError, ProbeCancelledError) as exc:
        return "cache-unverified", str(exc)
    except ArtifactTimingError as exc:
        # A remux can restore hidden pictures. Compare the same playback
        # property, using decoded frames for counts even if the probe
        # stopped first at a duration mismatch.
        if not isinstance(failure, ArtifactTimingError) or failure.metric != "frames":
            return ("cache-corrupt" if exc.confirms(failure) else "cache-unverified"), str(exc)
        count_note = str(exc)
    except ArtifactValidationError as exc:
        return "cache-corrupt", f"{type(exc).__name__}: {exc}"
    except ProbeError as exc:  # ambiguous: bad media or a probe that could not open it - the decode decides
        probe_note = f"probe: {exc}; "
    except Exception as exc:
        return "cache-unverified", f"payload probe did not run: {exc}"
    try:
        decoded = decode_to_eof(payload)
    except ArtifactTimingError as exc:
        if not probe_note and exc.confirms(failure):
            return "cache-corrupt", str(exc)
        return "cache-unverified", probe_note + str(exc)
    except Exception as exc:
        return "cache-unverified", f"payload decode did not run: {exc}"
    if decoded.cancelled or decoded.timed_out:
        return "cache-unverified", "payload decode " + ("cancelled" if decoded.cancelled else "timed out")
    if decoded.returncode != 0 or decoded.stderr_tail.strip():
        diagnostic = decoded.stderr_tail.decode("utf-8", "replace").strip()
        # FFmpeg also exits nonzero for filesystem and runtime failures. Evict
        # only for explicit MP4/H.264 or invalid-input diagnostics.
        event = "cache-corrupt" if reports_invalid_media(decoded.stderr_tail) else "cache-unverified"
        return event, probe_note + "cached payload did not completely decode: " + diagnostic[-400:]
    if count_note:
        return "cache-unverified", count_note + " but full decode had the expected count"
    return ("cache-kept" if not probe_note else "cache-unverified"), probe_note + f"all streams to EOF seconds={decoded.duration_s:.4f}"


def render_static(
    plan: EditPlan | SequencePlan,
    source: MediaSource | dict[str, MediaSource],
    tools: FFmpegTools,
    out_path: Path,
    config: StaticRenderConfig = StaticRenderConfig(),
    *,
    on_exists: str = "fail",  # "fail" | "unique"
    cache: Optional[Cache] = None,
    cancel_event: Optional[threading.Event] = None,
    job_id: Optional[str] = None,
    accept_derived: bool = False,
    on_ready: Callable[[], None] | None = None,
    portrait: PortraitRequest | None = None,
    protected_paths: tuple[Path, ...] = (),
    output_folder: OutputDirectory | None = None,
) -> RenderResult:
    """Export after preflight. An on_ready error aborts before any artifact is created."""
    job_id = job_id or uuid.uuid4().hex
    events: list[tuple[str, str]] = []
    cache_key = None
    final = None

    def _fail(err: Exception, status: str = "failed") -> RenderResult:
        if final is None and cancel_event is not None and cancel_event.is_set():
            status = "cancelled"
        events.append((status, str(err)))
        return RenderResult(job_id=job_id, status=status, error=f"{type(err).__name__}: {err}", events=tuple(events))

    dynamic = isinstance(plan, SequencePlan)
    if cancel_event is not None and cancel_event.is_set():
        return _fail(ExportError("cancelled before render"), "cancelled")
    sources = source if dynamic else {source.source_id: source}
    automatic = False
    if dynamic:
        try:
            automatic = _has_automatic_shots(plan)
            if automatic and not config.preview and accept_derived is not True:
                raise ExportError("director drafts require explicit acceptance for final render")
            plan.validate_sources(sources)
            if config.out_width * (9 if plan.aspect == "16:9" else 16) != config.out_height * (16 if plan.aspect == "16:9" else 9):
                raise ExportError("output dimensions disagree with bound path aspect")
            if config.backend not in ("auto", "cpu"):
                raise ExportError("backend must be auto or cpu")
            sources = {c.source_id: sources[c.source_id] for c in plan.clips}
        except Exception as exc:
            return _fail(exc)
    if not dynamic and plan.source_id != source.source_id:
        return _fail(ExportError(f"plan is for source {plan.source_id}, got {source.source_id}"))
    if not dynamic and plan.camera.provenance != "user":
        return _fail(ExportError("static render requires explicit manual ('user') camera locks"))

    # 1. Reserve even inactive media before reading a potentially long source.
    # All numbered attempts stay in this same directory under the project lock.
    try:
        out_path = Path(out_path)
        if issue := output_name_error(out_path):
            return _fail(OutputExistsError(issue))
        if parent := blocked_parent(out_path):
            return _fail(OutputExistsError(f"上级路径无法用作目录  {parent}"))
        # Never follow the last component. A link can arrive during analysis,
        # and numbered retries must stay next to the name the user supplied.
        # Autocut already published the analysis in this folder. Do not
        # adopt a replacement at the same path when starting its preview.
        folder = output_folder if output_folder is not None else OutputDirectory(out_path.parent)
        if folder.requested != out_path.parent:
            return _fail(OutputExistsError("预览目录与分析目录不一致"))
        out_path = folder.resolved / out_path.name
        media = set(protected_paths)
        media.update(Path(item.path) for item in (source.values() if dynamic else (source,)))

        def check_destination():
            protected = _reserved_outputs(out_path.parent, media)
            _check_output_folder(folder)
            if out_path in protected:
                raise OutputExistsError("output path must differ from the source path。请避开已登记的工程素材")
            return protected

        reserved = check_destination()
    except (OSError, RuntimeError) as exc:
        return _fail(exc)
    if os.path.lexists(out_path):
        if on_exists != "unique":
            return _fail(OutputExistsError(f"output already exists: {out_path}"))
        if all(os.path.lexists(candidate) for candidate in _unique_candidates(out_path, reserved)):
            return _fail(_no_free_name(out_path))

    def _source_unchanged(item, inputs=None):
        if inputs is not None:
            from vibecut.media.probe import stream_fingerprint

            # Check exactly the open file that will supply the pictures.
            current = stream_fingerprint(inputs.rewind(item.path), cancel_event=cancel_event)
        else:
            current = content_fingerprint(Path(item.path), cancel_event=cancel_event)
        return current == item.content_fingerprint

    if portrait is not None and (not dynamic or not automatic or plan.aspect != "9:16" or on_ready is not None):
        return _fail(ExportError("portrait framing requires a new automatic vertical draft"))
    with ExitStack() as resources:
        inputs = None
        # 2. Source immutability (pre) also anchors cache identity.
        try:
            if portrait is not None:
                from vibecut.analysis.edge_inputs import EdgeInputs

                inputs = EdgeInputs()
                resources.callback(inputs.close)
            for item in sources.values():
                if not _source_unchanged(item, inputs):
                    raise SourceChangedError(f"source content changed on disk since ingest: {item.path}")
        except ProbeCancelledError as exc:
            return _fail(exc, "cancelled")
        except SourceChangedError as exc:
            return _fail(exc)
        except OSError as exc:
            return _fail(ExportError(f"source unreadable: {exc}。请检查存储设备和读取权限，恢复原片路径后重试"))
        try:
            reserved.update(check_destination())
            out_path.parent.mkdir(parents=True, exist_ok=True)
            _check_output_folder(folder)
        except RuntimeError as exc:
            return _fail(exc)
        except OSError as exc:
            return _fail(ExportError(f"output directory unavailable: {exc}"))

        transformed = False
        try:
            for item in sources.values():
                if probe_display_transform(Path(item.path), tools, item.video.index,
                                           timeout_s=config.timeout_s, cancel_event=cancel_event):
                    transformed = True
            reserved.update(check_destination())
            if portrait is not None:
                from vibecut.analysis.errors import SourceUnavailableError
                from vibecut.analysis.portrait_checks import frame_portrait

                try:
                    plan, reasons = frame_portrait(plan, sources, tools, inputs, mode=portrait.mode,
                                                   timeout_s=config.timeout_s, cancel_event=cancel_event)
                except SourceUnavailableError as exc:
                    raise SourceChangedError("竖版取景时原片已变化") from exc
                reserved.update(check_destination())
                if on_exists != "unique" and os.path.lexists(out_path):
                    raise OutputExistsError(f"output already exists: {out_path}")
        except (OSError, ProbeError, UnsupportedSourceError, RuntimeError, ValueError) as exc:
            return _fail(exc)

        if cancel_event is not None and cancel_event.is_set():
            return _fail(ExportError("cancelled before registration"), "cancelled")
        if portrait is not None:
            portrait.register(plan, reasons)
        elif on_ready is not None:
            on_ready()

    # Build argv with a temp file in the OUTPUT directory (same volume -> atomic).
    # The temp name carries the FULL job_id (uuid) and is exclusively ours:
    # we never delete or overwrite a path we did not create ourselves.
    tmp_out = out_path.with_name(f".{temporary_label(out_path)}.tmp-{job_id}.partial")
    try:
        _check_output_folder(folder)
        fd = os.open(tmp_out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            staged = StagedFile(fd)
        finally:
            os.close(fd)
    except RuntimeError as exc:
        return _fail(exc)
    except OSError as exc:
        return _fail(ExportError(f"cannot exclusively create temp artifact: {exc}"))
    command_dir = camera_folder = None
    private_output = None
    private_handles = ExitStack()
    try:
        # Output validation and cache diagnostics share the same job controls.
        def _check_frame_count(actual: int) -> None:
            expected = int(plan.duration_rel * plan.project_fps)
            if actual != expected:
                raise ArtifactTimingError(
                    f"sequence frame count {actual} != {expected}", metric="frames", below=actual < expected,
                )

        def _validate(path: Path) -> None:
            probe = validate_output(
                path,
                tools,
                expected_width=config.out_width,
                expected_height=config.out_height,
                expected_fps=plan.project_fps,
                expected_duration_s=float(plan.duration_rel),
                expect_audio=plan.audio if dynamic else plan.audio and source.audio is not None,
                timeout_s=config.timeout_s,
                cancel_event=cancel_event,
            )

            if dynamic:
                video = next(s for s in probe["streams"] if s.get("codec_type") == "video")
                # A fragmented MP4 can omit the sample count. The mandatory
                # decode still has to prove the exact number of pictures.
                count = probe.get("displayed_frame_count", video.get("nb_frames"))
                if count not in (None, "N/A"):
                    if not str(count).isdecimal():
                        raise ArtifactProcessError("invalid video sample count")
                    _check_frame_count(int(count))

        def _decode_to_eof(path: Path):
            # MP4 edit lists can hide trailing samples without any preroll.
            # Count pictures in this existing decode; never duplicate or drop
            # frames to match the nominal rate. Audio may outlast the video.
            report = ("-fps_mode:v", "passthrough", "-progress", "pipe:1") if dynamic else ()
            argv = tools.ffmpeg_argv("-xerror", "-err_detect", "explode", "-i", str(path),
                                     "-map", "0:v:0", "-map", "0:a?", *report, "-f", "null", "-")
            res = tools.run(argv, timeout_s=config.timeout_s, cancel_event=cancel_event)
            if res.cancelled or res.timed_out:
                return res
            if not complete_diagnostics(res):
                raise ArtifactProcessError("incomplete output decode diagnostics。成片解码信息未读完，请重试")
            # ffmpeg_argv pins -loglevel error. Preserve actual decode errors.
            if dynamic and res.returncode == 0 and not res.stderr_tail.strip():
                _check_frame_count(_decoded_frame_count(res.stdout_tail))
            return res

        # cache key: source content + tool + render config + colour contract (never edit revision).
        # The tool identity (one -version run per executable) is read exactly once per render.
        cached_payload: Optional[Path] = None
        if cache is not None:
            tool_identity = tools.identity(cancel_event=cancel_event)
            nkeys = [normalized_key(
                source_fingerprint=item.content_fingerprint,
                source_projection=item.projection,
                tool_identity=tool_identity,
                kind="none",
                config={"space": "canonical-equirect-mono", "stabilization_provenance": item.stabilization_provenance},
                color=item.color.to_json(),
            ) for item in sources.values()]
            identity = render_config_identity(config, plan)
            if dynamic and transformed:
                # A later mirrored input could leave a wrong picture even
                # in a valid legacy preview with no output display matrix.
                identity["display_transform"] = "before-projection"
            cache_key = render_key(normalized="|".join(nkeys), config_identity=identity)
            if dynamic and config.preview:
                hit = cache.get(cache_key)
                if hit is not None and hit[1] is not None:
                    cached_payload = hit[1]

        def _fail_hot(err: Exception) -> RenderResult:
            """Remux/validate/decode failed: blame the cache only on proof, never guess."""
            if cancel_event is not None and cancel_event.is_set():
                return _fail(err, "cancelled")
            if cached_payload is not None:
                verdict, detail = _check_cached_preview(cached_payload, _validate, _decode_to_eof, err)
                if verdict == "cache-corrupt":
                    reason = "cancellation arrived" if cancel_event is not None and cancel_event.is_set() else None
                    if reason is None:
                        try:
                            # Only this proven-bad payload goes: a newer generation published under the
                            # same key is never touched, and a stale manifest is just a miss (overwritten next).
                            cached_payload.unlink()
                        except OSError as exc:
                            reason = f"removal failed: {exc}"
                    if reason is not None:
                        verdict, detail = "cache-unverified", f"payload appears defective ({detail}) but {reason}; entry kept"
                events.append((verdict, detail))
            return _fail(err)

        nvdec = nvenc = False
        if cached_payload is not None:
            # Hot path: remux an immutable cached preview through the same bounded/validated
            # transaction - no backend probes, command directory or per-frame compilation.
            argv = tools.ffmpeg_argv("-xerror", "-i", str(cached_payload), "-map", "0", "-c", "copy",
                                     "-map_metadata", "-1", "-movflags", "+faststart", "-f", "mp4", "-y", str(tmp_out))
            events.append(("cache-hit", cache_key))
            events.append(("backend", "cached-preview remux=cpu-copy; no projection/encoding"))
        elif dynamic:
            from vibecut.render.dynamic import build_sequence_argv, probe_backends, run_sequence_command
            _check_output_folder(folder)
            # A finalizer must not recursively clean a different directory
            # that took over this pathname during a lengthy encode.
            command_dir = tempfile.TemporaryDirectory(prefix=".vibecut-camera-", dir=out_path.parent, delete=False)
            camera_folder = OutputDirectory(Path(command_dir.name))
            if config.backend == "auto":
                nvdec, nvenc, backend_events = probe_backends(tools, Path(command_dir.name), config.timeout_s, cancel_event)
                events.extend(backend_events)
                _check_output_folder(camera_folder)
            events.append(("backend", f"decode={'nvdec' if nvdec else 'cpu'} projection=cpu-v360 encode={'nvenc' if nvenc else 'libx264'}"))
            argv = tools.ffmpeg_argv(*build_sequence_argv(sources, plan, config, tmp_out, Path(command_dir.name), nvdec=nvdec, nvenc=nvenc, cancel_event=cancel_event))
        else:
            argv = tools.ffmpeg_argv(*build_ffmpeg_argv(source, plan, config, tmp_out))

        # 3-4. run and wait for the REAL process exit
        watch_sequence = False

        def run_encoder(command):
            nonlocal watch_sequence, private_output
            _check_output_folder(folder)
            if camera_folder is not None:
                _check_output_folder(camera_folder)
            _check_staged(staged, tmp_out)
            if camera_folder is not None and "-progress" in command:
                watch_sequence = True
            elif watch_sequence:
                # A CPU retry can fit inline after removing hardware flags.
                # Keep the same evidence requirement for the entire retry.
                command = (*command[:-1], "-progress", "pipe:1", command[-1])
            private = watch_sequence and os.name == "posix"
            try:
                if private:
                    result, private_output = _run_private_encoder(
                        tools, command, folder, staged, tmp_out, config.timeout_s, cancel_event, private_handles,
                    )
                elif watch_sequence:
                    result = tools.run(command, timeout_s=config.timeout_s, cancel_event=cancel_event,
                                       watch_output=tmp_out)
                else:
                    result = tools.run(command, timeout_s=config.timeout_s, cancel_event=cancel_event)
            except OSError:
                if camera_folder is not None:
                    # A refused sequence launch must leave our snapshot intact.
                    _check_staged(staged, tmp_out)
                raise
            finally:
                if camera_folder is None:
                    # Static exports and cached remuxes own their single attempt,
                    # including a partial write before a disk error.
                    staged.record_write(tmp_out)
            recorded = True
            if watch_sequence and not private:
                # Zero is a valid final count when the encoder opened the
                # file but failed during initialization. Missing is different.
                written = _final_progress_count(result.stdout_tail, b"total_size=")
                recorded = staged.record_encoder_write(result.output_at_exit, written) and written > 0
            elif not watch_sequence and camera_folder is not None:
                staged.record_write(tmp_out)
            _check_output_folder(folder)
            _check_staged(staged, tmp_out)
            if not recorded and result.returncode == 0:
                raise ArtifactProcessError("无法确认长序列编码写入结果，未提交视频，请检查输出目录后重试")
            # Incomplete diagnostics prove neither hardware failure nor a bad
            # cache entry. Stop before fallback and check the CPU retry as well.
            if not (result.cancelled or result.timed_out) and not complete_diagnostics(result):
                raise ArtifactProcessError("incomplete ffmpeg diagnostics。编码或封装信息未读完，未提交视频，请重试")
            return result

        def encode(command):
            if camera_folder is None:
                return run_encoder(command)
            return run_sequence_command(command, camera_folder, run_encoder, cancel_event)

        res = encode(argv)
        if dynamic and (nvdec or nvenc) and not res.cancelled and not res.timed_out and (res.returncode != 0 or res.stderr_tail.strip()):
            events.append(("cpu-fallback", res.stderr_tail.decode("utf-8", "replace")[:1200]))
            _check_output_folder(camera_folder)
            argv = tools.ffmpeg_argv(*build_sequence_argv(sources, plan, config, tmp_out, Path(command_dir.name), cancel_event=cancel_event))
            res = encode(argv)
            events.append(("backend", "decode=cpu projection=cpu-v360 encode=libx264"))
        if res.cancelled:
            events.append(("cancelled", f"duration={res.duration_s:.2f}s"))
            return RenderResult(job_id=job_id, status="cancelled", cache_key=cache_key, events=tuple(events))
        # ffmpeg_argv pins -loglevel error, so any stderr line is error-level
        # evidence: some builds (6.1.x) exit rc=0 after decoder errors.
        tail = res.stderr_tail.decode("utf-8", "replace").strip()[-800:]
        if res.timed_out:  # a deadline is no evidence about the cache: no attribution
            return _fail(ArtifactProcessError(f"ffmpeg timed out after {config.timeout_s}s"))
        if res.returncode != 0 or tail:
            return _fail_hot(ArtifactProcessError(f"ffmpeg exited rc={res.returncode}: {tail}"))
        encoded_path = private_output.path if private_output else tmp_out
        published = private_output or staged
        if not encoded_path.exists():
            return _fail_hot(ArtifactProcessError("ffmpeg exited 0 but no artifact was produced"))
        events.append(("process-exit", f"rc=0 duration={res.duration_s:.2f}s"))

        # cancellation between exit and validation must not publish success
        if cancel_event is not None and cancel_event.is_set():
            events.append(("cancelled", "after process exit"))
            return RenderResult(job_id=job_id, status="cancelled", cache_key=cache_key, events=tuple(events))

        # 5. probe-validate BEFORE any commit
        header_error = None
        try:
            _validate(encoded_path)
        except ProbeCancelledError as exc:
            return _fail(ExportError(f"cancelled during output validation: {exc}"), "cancelled")
        except ArtifactTimingError as exc:
            if cached_payload is None or exc.metric != "frames":
                return _fail_hot(exc)
            # A bad header blocks publication. Only an actual count
            # mismatch in the decode below warrants checking the cache.
            header_error = exc
        except ArtifactValidationError as exc:
            return _fail_hot(exc)
        except ProbeTimeoutError as exc:  # a deadline is no evidence about the cache: no attribution
            return _fail(ArtifactProcessError(f"output validation timed out after {config.timeout_s}s ({exc})"))
        except Exception as exc:  # probe infrastructure failure - still a clean abort
            return _fail(ExportError(f"validation did not run cleanly: {exc}"))
        else:
            events.append(("validated", "probe contract ok"))

        try:
            decoded = _decode_to_eof(encoded_path)
        except ArtifactValidationError as exc:
            return _fail_hot(exc)
        if decoded.cancelled:
            return _fail(ExportError("cancelled during complete output decode"), "cancelled")
        if decoded.timed_out:  # a deadline is no evidence about the cache: no attribution
            return _fail(ArtifactProcessError(f"output decode timed out after {config.timeout_s}s"))
        if decoded.returncode != 0 or decoded.stderr_tail.strip():
            return _fail_hot(ArtifactProcessError("output did not completely decode: " + decoded.stderr_tail.decode("utf-8", "replace")[-800:]))
        if header_error is not None:
            events.append(("cache-unverified", "output header count disagrees with complete decode"))
            return _fail(header_error)
        events.append(("decoded", f"all streams to EOF seconds={decoded.duration_s:.4f}"))

        # 6. source immutability (post)
        for item in sources.values():
            if not _source_unchanged(item):
                return _fail(SourceChangedError(f"source changed during render: {item.path}"))

        # cancellation between validation and commit must not publish success
        if cancel_event is not None and cancel_event.is_set():
            events.append(("cancelled", "before commit"))
            return RenderResult(job_id=job_id, status="cancelled", cache_key=cache_key, events=tuple(events))

        # 7. Commit the validated file without replacing another job's output.
        try:
            reserved.update(check_destination())
            final = _commit_checked(staged, tmp_out, out_path, reserved, folder=folder, private=private_output,
                                    unique=on_exists == "unique", cancel_event=cancel_event)
        except (OutputExistsError, ExportError) as exc:
            if cached_payload is not None:
                events.append(("cache-kept", "cached preview validated and decoded; commit failed on the output side"))
            return _fail(exc)
        if final is None:
            events.append(("cancelled", "before commit"))
            return RenderResult(job_id=job_id, status="cancelled", cache_key=cache_key, events=tuple(events))
        if final != out_path:
            events.append(("unique-output", str(final)))
        events.append(("committed", str(final)))

        # 8. Cache generation is optional. Once published, the artifact and
        # its exact name survive cancellation of the remaining cache work.
        if (cache is not None and cache_key is not None and cached_payload is None
                and not (cancel_event is not None and cancel_event.is_set()) and folder.unchanged()):
            def check_copy():
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("cancelled preview cache copy")
                if (not folder.unchanged() or not staged.unchanged(tmp_out, exclusive=private_output is not None)
                        or not published.unchanged(final)):
                    raise InterruptedError("output changed during preview cache copy")

            def copy_preview(target):
                check_copy()
                return copy_file_checked(encoded_path, target, check_copy)

            try:
                cache.put_atomic(
                    cache_key,
                    meta={"kind": "render-manifest", "artifact": str(final), "job_id": job_id},
                    payload_writer=copy_preview if dynamic and config.preview else None,
                )
            except OSError:
                pass  # cache bookkeeping is best-effort; artifact is already committed

    except KeyboardInterrupt:
        if final is None:
            return _fail(ExportError("render interrupted"), "cancelled")
    except Exception as exc:
        return _fail(exc)
    finally:
        try:
            # Before publication a new link or a POSIX metadata change
            # can also mean another writer took over the temporary file.
            exclusive = final is None or private_output is not None
            if folder.unchanged() and staged.unchanged(tmp_out, exclusive=exclusive):
                _remove_temp_artifact(tmp_out)
        finally:
            private_handles.close()
            staged.close()
        if (command_dir is not None and camera_folder is not None
                and folder.unchanged() and camera_folder.unchanged()):
            try:
                command_dir.cleanup()
            except OSError as exc:
                logging.getLogger(__name__).warning("Could not remove camera directory %s: %s", command_dir.name, exc)
    if not folder.unchanged():
        return _fail(OutputExistsError(f"视频已提交，但输出目录已变动。请在原目录查找  {final.name}"))
    if not published.unchanged(final):
        return _fail(OutputExistsError(f"已提交的视频已变动，请检查原位置  {final}"))
    return RenderResult(job_id=job_id, status="succeeded", artifact=final, cache_key=cache_key, events=tuple(events))
