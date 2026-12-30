"""Source probing (MediaSource construction) and artifact validation.

Fail-fast rules (invariants, per task #2 contract correction):
  * colour: ONLY explicitly tagged BT.709 / tv-range / 8/10-bit SDR is accepted.
    unknown/untagged or non-709 values are rejected - VibeCut never silently
    relabels colour it did not actually convert;
  * frame timing: CFR is verified from the REAL frame packet PTS on the wire
    (uniform spacing), never inferred from r_frame_rate==avg_frame_rate alone,
    and the first DISPLAYED frame PTS comes from the packets, not blindly
    from stream.start_pts; non-uniform PTS => VFRDetectedError;
  * projection: only precise structured metadata (stream side data / tags) or
    an explicit user declaration is trusted; conflicting metadata, and known
    stereo/dual-fisheye layouts are rejected. No whole-JSON string scanning;
  * projection/colour/container/codec/audio mismatches are raised before any
    render - nothing enters silent-error rendering.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO, Callable, Literal, Optional, Union

from vibecut.core.contracts import (
    CONTRACT_VERSION,
    AudioStream,
    ColorContract,
    MediaSource,
    VideoStream,
    parse_frac,
)
from vibecut.core.proc import DEFAULT_TAIL_LIMIT, ProcessError, run_bounded
from vibecut.media.ffmpeg import FFmpegTools, complete_diagnostics

PROBE_TIMEOUT_S = 30.0

_ALLOWED_VIDEO_CODECS = {"h264", "hevc"}
_ALLOWED_AUDIO_CODECS_PREFIX = ("aac", "mp3", "opus", "flac", "pcm_")
_EQUIRECT_PROJECTION_VALUES = {"equirectangular", "equirect"}
_STEREO_MONO_VALUES = {"", "none", "2d", "mono"}


class ProbeError(RuntimeError):
    pass


class InvalidMediaError(ProbeError):
    """The tool identified invalid input, not just an unsuccessful probe."""


def reports_invalid_media(stderr: bytes, path: Optional[Path] = None) -> bool:
    """Only explicit demuxer or bitstream diagnostics justify replacing a cache entry."""
    # MOV can exit successfully with its sample table intact but no packet
    # bytes. A short read alone is inconclusive unless the offset is past EOF.
    if path is not None:
        for match in re.finditer(
            rb"^\[mov,[^\]\r\n]+\] stream \d+, offset 0x([0-9a-f]{1,16}): partial file\s*$",
            stderr, re.IGNORECASE | re.MULTILINE,
        ):
            if int(match[1], 16) >= path.stat().st_size:
                return True
    return bool(re.search(
        rb"(?:^|: |\] )(?:invalid data found when processing input|moov atom not found|"
        rb"invalid nal unit size(?: \([^\r\n]*\))?\.?)\s*$",
        stderr, re.IGNORECASE | re.MULTILINE,
    ))


class ProbeCancelledError(ProbeError):
    pass


class ProbeTimeoutError(ProbeError):
    pass


class ProbeIncompleteError(ProbeError):
    """Inconclusive metadata, with a path-free explanation for analysis reports."""


def _check_probe_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise ProbeCancelledError("ffprobe cancelled")


class UnsupportedSourceError(RuntimeError):
    pass


class MissingColorInfoError(UnsupportedSourceError):
    """An untagged source is unsupported, but a missing tag cannot prove cache damage."""


class VFRDetectedError(UnsupportedSourceError):
    pass


class ArtifactValidationError(RuntimeError):
    pass


class ArtifactTimingError(ArtifactValidationError):
    """A playback property that rebuilding an MP4 edit list can change."""

    def __init__(self, message: str, *, metric: Literal["fps", "duration", "frames"], below: bool):
        super().__init__(message)
        self.metric = metric
        self.below = below

    def confirms(self, other: Exception) -> bool:
        """Both deviate from the same plan in the same way, possibly by different amounts."""
        return (isinstance(other, ArtifactTimingError)
                and self.metric == other.metric and self.below == other.below)


def content_fingerprint(
    path: Path, *, chunk: int = 1 << 20, cancel_event: Optional[threading.Event] = None,
    check: Optional[Callable[[], Any]] = None,
) -> str:
    """SHA-256 of the raw file bytes (producer; see contracts module docstring).

    Same #2-contract hash as before; long files are hashed chunk by chunk so
    callers can observe cancellation and their overall deadline (``check`` is
    invoked before every chunk and may raise).
    """
    with open(path, "rb") as fh:
        return stream_fingerprint(fh, chunk=chunk, cancel_event=cancel_event, check=check)


def stream_fingerprint(
    fh: BinaryIO, *, chunk: int = 1 << 20, cancel_event: Optional[threading.Event] = None,
    check: Optional[Callable[[], Any]] = None,
) -> str:
    """Same #2 producer for an already open, rewound input. The caller owns it."""
    digest = hashlib.sha256()
    while True:
        _check_probe_cancel(cancel_event)
        if check is not None:
            check()
        block = fh.read(chunk)
        if not block:
            break
        digest.update(block)
    return digest.hexdigest()


def _ffprobe_json(tools: FFmpegTools, path: Path, argv_extra: list[str], *, timeout_s: float = PROBE_TIMEOUT_S, cancel_event: Optional[threading.Event] = None) -> dict[str, Any]:
    argv = tools.ffprobe_argv("-print_format", "json", *argv_extra, "-i", str(path))
    _check_probe_cancel(cancel_event)
    try:
        res = tools.run(argv, timeout_s=timeout_s, cancel_event=cancel_event)
    except subprocess.TimeoutExpired as exc:
        _check_probe_cancel(cancel_event)
        raise ProbeTimeoutError("ffprobe did not exit in time") from exc
    except (ProcessError, OSError) as exc:
        _check_probe_cancel(cancel_event)
        raise ProbeIncompleteError("ffprobe process failed。无法运行媒体探测，请检查工具后重试") from exc
    _check_probe_cancel(cancel_event)
    if res.cancelled:
        raise ProbeCancelledError("ffprobe metadata cancelled")
    if res.timed_out:
        raise ProbeTimeoutError("ffprobe metadata timed out")
    if not complete_diagnostics(res) or len(res.stdout_tail) >= DEFAULT_TAIL_LIMIT:
        raise ProbeIncompleteError("ffprobe metadata incomplete。未能读完媒体探测结果，请重试")
    if res.returncode != 0 or res.stderr_tail.strip():
        tail = res.stderr_tail.decode("utf-8", "replace")[-500:].strip()
        error = InvalidMediaError if reports_invalid_media(res.stderr_tail, path) else ProbeError
        raise error(f"ffprobe failed for {path.name} (rc={res.returncode}): {tail}")
    try:
        data = json.loads(res.stdout_tail.decode("utf-8", "replace"))
        _check_probe_cancel(cancel_event)
        if not isinstance(data, dict):
            raise ProbeIncompleteError("invalid ffprobe metadata。未能解析媒体探测结果，请重试")
        return data
    except json.JSONDecodeError as exc:
        raise ProbeIncompleteError("ffprobe produced unparsable JSON。未能解析媒体探测结果，请重试") from exc


def _bit_depth(pix_fmt: str) -> int:
    """Extract component bit depth from a pix_fmt name ('yuv420p' -> 8,
    'yuv420p10le' -> 10); digits from subsampling (420/422/444) are NOT depth."""
    pf = pix_fmt or ""
    m = re.search(r"(?:^|p)(\d+)(?:l[ea])?$", pf) or re.search(r"(\d+)(?:l[ea])?$", pf)
    if m:
        d = int(m.group(1))
        return d if d in (9, 10, 12, 14, 16, 32) else 8
    return 8


def structured_projection(probe: dict[str, Any]) -> Optional[str]:
    """Determine projection from precise structured metadata only.

    Trusted locations (nothing else is scanned - filenames, comments and
    free-text never influence detection):
      * stream ``side_data_list`` entries whose ``side_data_type`` denotes
        spherical mapping (value of ``projection`` checked);
      * stream tag ``ProjectionType`` (common MP4 spherical tag).

    Returns "equirect" when equirectangular metadata is found, None when no
    structured marker exists. Raises UnsupportedSourceError for structured
    markers that name a DIFFERENT projection, for stereo layouts, or for
    contradictory markers.
    """
    findings: list[str] = []
    for stream in probe.get("streams", []):
        for sd in stream.get("side_data_list") or []:
            sd_type = str(sd.get("side_data_type", ""))
            if "spherical" not in sd_type.lower():
                continue
            proj = str(sd.get("projection", "") or "").lower()
            stereo = str(sd.get("stereo", sd.get("stereo_format", "")) or "").lower()
            if stereo not in _STEREO_MONO_VALUES:
                raise UnsupportedSourceError(
                    f"stereo spherical layout {stereo!r} in metadata; only monoscopic sources are supported"
                )
            findings.append(proj or "spherical-unspecified")
        tag = str((stream.get("tags") or {}).get("ProjectionType", "") or "").lower()
        if tag:
            findings.append(tag)
    distinct = {"equirect" if f in _EQUIRECT_PROJECTION_VALUES else f for f in findings}
    if not distinct:
        return None
    if len(distinct) == 1:
        only = distinct.pop()
        if only in _EQUIRECT_PROJECTION_VALUES:
            return "equirect"
        if only == "spherical-unspecified":
            raise UnsupportedSourceError("spherical metadata present but projection unspecified; declare explicitly if truly equirectangular")
        raise UnsupportedSourceError(f"structured metadata names projection {only!r}, not equirectangular")
    raise UnsupportedSourceError(f"contradictory projection metadata: {sorted(distinct)}")


def _run_ffprobe_to_tempfile(
    argv: list[str], *, timeout_s: float, cancel_event: Optional[threading.Event] = None,
    source_path: Optional[Path] = None,
) -> Path:
    """Run ffprobe with stdout redirected to a controlled temp file.

    Used instead of a pipe when the output may exceed the bounded pipe tail
    (e.g. full packet tables): the temp file lives in the system temp dir,
    belongs exclusively to this call, and is removed by the consumer after
    success or here on every failure. All process ownership, stderr draining
    and bounded cleanup use the shared runner.
    """
    import tempfile

    fd, tmp_name = tempfile.mkstemp(prefix="vibecut-ffprobe-", suffix=".txt")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as output:
            result = run_bounded(argv, timeout_s=timeout_s, cancel_event=cancel_event,
                                 stdout_file=output)
        _check_probe_cancel(cancel_event)
        if result.cancelled:
            raise ProbeCancelledError("ffprobe packet process cancelled")
        if result.timed_out:
            raise ProbeTimeoutError("ffprobe packet process timed out")
        if not complete_diagnostics(result):
            raise ProbeIncompleteError("ffprobe packet scan incomplete。未读全视频包信息，请重试")
        if result.returncode != 0 or result.stderr_tail.strip():
            tail = result.stderr_tail.decode("utf-8", "replace")[-500:].strip()
            error = InvalidMediaError if reports_invalid_media(result.stderr_tail, source_path) else ProbeError
            raise error(
                f"ffprobe failed (rc={result.returncode}, timeout={result.timed_out}, "
                f"cancelled={result.cancelled}): {tail}"
            )
        return tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _video_packet_pts(tools: FFmpegTools, path: Path, stream_index: int, *,
                      timeout_s: float = PROBE_TIMEOUT_S, cancel_event: Optional[threading.Event] = None) -> list[int]:
    pts, _ = _scan_video_packets(tools, path, stream_index, timeout_s=timeout_s, cancel_event=cancel_event)
    return pts


def _scan_video_packets(tools: FFmpegTools, path: Path, stream_index: int, *,
                        timeout_s: float, cancel_event: Optional[threading.Event]) -> tuple[list[int], int]:
    """Return sorted display PTS and the count of leading decoder-only packets.

    FFmpeg's packet D flag denotes discard, including positive-PTS preroll.
    Keep those packets available to the decoder but out of display timing.
    ffprobe writes compact fields (one per line) to a controlled temp file;
    parsing is streamed line-by-line so memory stays bounded per line no
    matter how many packets the file has (pipe tails would truncate).
    """
    argv = list(tools.ffprobe_argv(
        "-of", "compact=p=0:nk=0", "-select_streams", str(stream_index),
        "-show_packets", "-count_packets", "-show_entries",
        "packet=pts,flags:stream=index,nb_read_packets:stream_side_data=:packet_side_data=:stream_tags=:program=",
        "-i", str(path),
    ))
    _check_probe_cancel(cancel_event)
    deadline = time.monotonic() + timeout_s
    tmp = _run_ffprobe_to_tempfile(argv, timeout_s=timeout_s, cancel_event=cancel_event, source_path=path)
    pts: list[int] = []
    leading = total = 0
    complete = False
    try:
        with open(tmp, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:  # streaming: bounded memory per line
                _check_probe_cancel(cancel_event)
                if time.monotonic() >= deadline:
                    raise ProbeTimeoutError("ffprobe packet scan timed out")
                if not line.strip():
                    continue
                if complete or not line.endswith("\n"):
                    raise ProbeIncompleteError("incomplete packet table。视频包记录不完整，请重试")
                fields = dict(part.split("=", 1) for part in line.strip().split("|") if "=" in part)
                # The same scan emits one stream summary after the packets.
                # Count discarded packets too, never use this as the frame count.
                if "nb_read_packets" in fields:
                    if fields.get("index") != str(stream_index) or fields["nb_read_packets"] != str(total):
                        raise ProbeIncompleteError("packet count mismatch。视频包数量与扫描记录不符，请重试")
                    complete = True
                    continue
                if not re.fullmatch(r"[K_][D_][A-Z_]*", fields.get("flags", "")):
                    raise ProbeIncompleteError("ffprobe packet is missing discard flags。未读全视频包标记，请重试")
                total += 1
                if "D" in fields["flags"]:
                    if not pts:
                        leading += 1
                    continue
                try:
                    pts.append(int(fields["pts"]))
                except (KeyError, ValueError) as exc:
                    raise ProbeIncompleteError("displayed packet has no usable PTS。未能读全显示包时间戳，请重试") from exc
    finally:
        tmp.unlink(missing_ok=True)
    _check_probe_cancel(cancel_event)
    if not complete:
        raise ProbeIncompleteError("missing packet summary。视频包扫描未读到末尾，请重试")
    pts.sort()
    _check_probe_cancel(cancel_event)
    if time.monotonic() >= deadline:
        raise ProbeTimeoutError("ffprobe packet scan timed out")
    return pts, leading


def _verify_cfr(pts: list[int], time_base: Fraction, avg_frame_rate: Fraction, stream_start_pts: Optional[int], *,
                cancel_event: Optional[threading.Event] = None, timeout_s: float | None = None) -> tuple[int, Fraction]:
    """Verify constant frame timing from real packet PTS.

    Returns (first_displayed_pts, exact_fps).

    * non-uniform PTS spacing => VFRDetectedError regardless of any rate
      metadata (r/avg frame-rate fields are recorded but never trusted);
    * exact fps implied by the PTS lattice must equal avg_frame_rate;
    * the first displayed frame is the earliest non-discard packet PTS;
      stream.start_pts must agree within one timebase tick (edit-list
      rounding), rather than selecting an arbitrary later displayed frame.
    """
    if len(pts) < 2:
        raise UnsupportedSourceError("fewer than 2 timestamped video packets; cannot verify frame timing")
    deadline = time.monotonic() + timeout_s if timeout_s is not None else None
    _check_probe_cancel(cancel_event)
    deltas = set()
    for a, b in zip(pts, pts[1:]):
        _check_probe_cancel(cancel_event)
        if deadline is not None and time.monotonic() >= deadline:
            raise ProbeTimeoutError("displayed packet verification timed out")
        deltas.add(b - a)
    if len(deltas) != 1:
        d_sorted = sorted(deltas)
        raise VFRDetectedError(
            "variable frame timing verified from packet PTS "
            f"(deltas {d_sorted[0]}..{d_sorted[-1]} in timebase units are non-uniform); "
            "VFR sources are rejected before rendering"
        )
    frame_duration = next(iter(deltas)) * time_base
    if frame_duration <= 0:
        raise UnsupportedSourceError("non-positive frame duration from packet PTS")
    exact_fps = Fraction(1, 1) / frame_duration
    if avg_frame_rate > 0 and exact_fps != avg_frame_rate:
        raise UnsupportedSourceError(
            f"frame PTS imply fps {exact_fps} but container reports avg_frame_rate {avg_frame_rate}; "
            "time mapping is inconsistent and the source is rejected"
        )
    if stream_start_pts is not None and abs(stream_start_pts - pts[0]) > 1:
        raise UnsupportedSourceError(
            f"stream start_pts {stream_start_pts} inconsistent with packet PTS range [{pts[0]}, {pts[-1]}]; "
            "cannot establish the first displayed frame"
        )
    return pts[0], exact_fps


def _missing_field(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().casefold() in ("", "n/a", "unknown", "unspecified"))


def _stream_list(probe: dict, *, filtered: bool = False) -> list[dict]:
    """Missing track information cannot establish a cache or codec mismatch."""
    streams = probe.get("streams")
    fmt = probe.get("format")
    count = fmt.get("nb_streams") if isinstance(fmt, dict) else None
    if (not isinstance(streams, list) or not streams
            or (not filtered and (type(count) is not int or count != len(streams)))):
        raise ProbeIncompleteError("cannot verify complete stream list。未能读全轨道清单，请重试")
    if any(not isinstance(s, dict) or not isinstance(s.get("codec_type"), str)
           or _missing_field(s["codec_type"]) for s in streams):
        raise ProbeIncompleteError("cannot verify stream types。未能读全轨道类型，请重试")
    # ffprobe numbers the complete stream list from 0. A filtered probe
    # keeps the original indices, so gaps there are legitimate.
    indices = [s.get("index") for s in streams]
    if (any(type(i) is not int or i < 0 for i in indices) or len(set(indices)) != len(indices)
            or (not filtered and max(indices) >= count)):
        raise ProbeIncompleteError("invalid stream indices。轨道编号不完整或重复，请重试")
    if not filtered and (not isinstance(fmt.get("format_name"), str) or _missing_field(fmt["format_name"])):
        raise ProbeIncompleteError("incomplete source metadata。未能读全容器和轨道清单，请检查探测工具后重试")
    return streams


def _audio_stream(track: dict) -> AudioStream:
    """Require a usable clock and channel layout before saving a primary track."""
    error = "incomplete audio metadata。未能读全音频轨道信息，请重试"

    def integer(field: str) -> int:
        value = track.get(field)
        if type(value) is int or (isinstance(value, str) and re.fullmatch(r"-?[0-9]+", value)):
            return int(value)
        raise ProbeIncompleteError(error)

    try:
        base = parse_frac(track.get("time_base"), name="audio time_base")
        channels, rate = integer("channels"), integer("sample_rate")
        start = None if track.get("start_pts") in (None, "N/A") else integer("start_pts")
    except (ValueError, OverflowError) as exc:
        raise ProbeIncompleteError(error) from exc
    codec = track.get("codec_name")
    if not isinstance(codec, str) or _missing_field(codec) or base <= 0 or channels <= 0 or rate <= 0:
        raise ProbeIncompleteError(error)
    return AudioStream(index=track["index"], codec=codec, channels=channels, sample_rate=rate,
                       start_pts=start, time_base=base)


def _check_color(vs: dict[str, Any]) -> ColorContract:
    """Strict BT.709 SDR gate: unknown or non-709 values are rejected."""
    color = ColorContract(
        primaries=str(vs.get("color_primaries") or "").lower(),
        transfer=str(vs.get("color_transfer") or "").lower(),
        matrix=str(vs.get("color_space") or "").lower(),
        range=str(vs.get("color_range") or "").lower().replace("mpeg", "tv").replace("jpeg", "pc"),
        bit_depth=_bit_depth(str(vs.get("pix_fmt") or "")),
    )
    problems = []
    if color.primaries != "bt709":
        problems.append(f"primaries {color.primaries or 'unknown/untagged'!r}")
    if color.transfer != "bt709":
        problems.append(f"transfer {color.transfer or 'unknown/untagged'!r}")
    if color.matrix != "bt709":
        problems.append(f"matrix {color.matrix or 'unknown/untagged'!r}")
    if color.range not in ("tv", "mpeg"):
        problems.append(f"range {color.range or 'unknown/untagged'!r} (only limited/tv is converted honestly; full/pc would need real range conversion)")
    if color.bit_depth not in (8, 10):
        problems.append(f"bit depth {color.bit_depth} (only 8/10-bit SDR is supported)")
    if _missing_field(vs.get("pix_fmt")):
        problems.append("unknown pixel format")
    if problems:
        fields = ("color_primaries", "color_transfer", "color_space", "color_range", "pix_fmt")
        error = MissingColorInfoError if any(_missing_field(vs.get(field)) for field in fields) else UnsupportedSourceError
        raise error(
            "source colour contract is not tagged BT.709/tv/8/10-bit SDR: " + "; ".join(problems)
            + ". VibeCut does not silently relabel colour it did not convert; establish the input colour space and perform a real BT.709 SDR conversion first."
        )
    return color


_DEFAULT_PROBE_TIMEOUT = object()  # sentinel: the caller set no total deadline


def probe_source(
    path: Path,
    tools: FFmpegTools,
    *,
    declared_projection: Optional[str] = None,
    timeout_s: Union[float, object] = _DEFAULT_PROBE_TIMEOUT,
    cancel_event: Optional[threading.Event] = None,
) -> MediaSource:
    """Build a MediaSource for a monocular equirectangular SDR MP4/MOV.

    An explicit ``timeout_s`` is a total deadline for the whole probe, the
    two content fingerprints included (the X6 import passes its remaining
    time, so large sources are bounded end to end). Without it every step
    keeps its own 30 s - each ffprobe subprocess, the packet scan - while
    the fingerprints are only cancel-checked: hashing a large source takes
    as long as the disk needs and nothing is shared or counted.
    """
    source, _ = _probe_source_and_streams(
        path, tools, declared_projection=declared_projection, timeout_s=timeout_s, cancel_event=cancel_event,
    )
    _check_audio_codec(source.audio)
    return source


def _check_audio_codec(audio: Optional[AudioStream]) -> None:
    if audio is not None and not audio.codec.startswith(_ALLOWED_AUDIO_CODECS_PREFIX):
        raise UnsupportedSourceError(f"audio codec {audio.codec!r} cannot be cut precisely on the shared timeline")


def _probe_source_and_streams(
    path: Path, tools: FFmpegTools, *, declared_projection: Optional[str],
    timeout_s: Union[float, object], cancel_event: Optional[threading.Event],
) -> tuple[MediaSource, list[dict]]:
    """Keep the original inventory for X6 checks without changing the saved source schema."""
    path = Path(path)
    if not path.is_file():
        raise ProbeError(f"source file not found: {path}")
    if declared_projection is not None and declared_projection != "equirect":
        raise UnsupportedSourceError(f"unsupported declared projection: {declared_projection}")

    explicit = timeout_s is not _DEFAULT_PROBE_TIMEOUT
    deadline = time.monotonic() + float(timeout_s) if explicit else None  # type: ignore[arg-type]

    def remaining():
        _check_probe_cancel(cancel_event)
        if deadline is None:
            return PROBE_TIMEOUT_S
        available = deadline - time.monotonic()
        if available <= 0:
            raise ProbeTimeoutError("source probe timed out")
        return available

    def fingerprint_step() -> str:
        # Only an explicit total deadline bounds this IO (chunk by chunk).
        return content_fingerprint(path, cancel_event=cancel_event, check=remaining if explicit else None)

    remaining()
    fingerprint = fingerprint_step()
    probe = _ffprobe_json(tools, path, ["-show_format", "-show_streams"],
                          timeout_s=remaining(), cancel_event=cancel_event)
    streams = _stream_list(probe)
    fmt = probe["format"]
    container = str(fmt["format_name"])
    if not any(c in container for c in ("mp4", "mov")):
        raise UnsupportedSourceError(f"container {container!r} is not supported (need MP4/MOV)")

    video_streams = [s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")]
    if not video_streams:
        raise UnsupportedSourceError("no displayable video stream found")
    if len(video_streams) > 1:
        raise UnsupportedSourceError("multiple displayable video streams are not supported")
    vs = video_streams[0]
    if (any(_missing_field(vs.get(k)) for k in ("codec_name", "time_base"))
            or any(type(vs.get(dim)) is not int or vs[dim] <= 0 for dim in ("width", "height"))):
        raise ProbeIncompleteError("incomplete video metadata。未能读全视频轨道信息，请重试")
    codec = str(vs["codec_name"])
    if codec not in _ALLOWED_VIDEO_CODECS:
        raise UnsupportedSourceError(f"video codec {codec!r} is not supported (need H.264/HEVC)")

    width, height = int(vs["width"]), int(vs["height"])
    if width != 2 * height:
        raise UnsupportedSourceError(f"equirectangular source must be 2:1, got {width}x{height}")

    # explicit boundary rejection: Dolby Vision layers / stereoscopic 3D side data
    for sd in vs.get("side_data_list") or []:
        sd_type = str(sd.get("side_data_type", "")).lower()
        if "dolby vision" in sd_type or "dvc c" in sd_type or sd_type.startswith("dovi"):
            raise UnsupportedSourceError("Dolby Vision side data detected; HDR-derived sources are out of scope")
        if "stereo 3d" in sd_type or "stereoscopic" in sd_type:
            # FFprobe also uses this side-data class for explicit, non-inverted 2D.
            if (sd.get("type") != "2D" or sd.get("inverted") != 0
                    or sd.get("view") not in (None, "packed")):
                raise UnsupportedSourceError("stereoscopic 3D side data detected; only planar mono video is supported")

    time_base = parse_frac(vs["time_base"], name="time_base")
    if time_base <= 0:
        raise ProbeIncompleteError("stream time_base missing。无法确认视频时基，请重试")
    avg_rate = parse_frac(vs.get("avg_frame_rate") or "0", name="avg_frame_rate")

    # Verify the display geometry independently of the encoded dimensions.
    probe_display_transform(path, tools, int(vs["index"]), timeout_s=remaining(), cancel_event=cancel_event)

    # frame timing verified from real packet PTS (not rate metadata alone)
    packet_pts = _video_packet_pts(tools, path, int(vs["index"]), timeout_s=remaining(),
                                   cancel_event=cancel_event)
    if not packet_pts:
        raise ProbeIncompleteError("missing video packets。未读到显示包信息，请重试")
    stream_start_pts = int(vs["start_pts"]) if vs.get("start_pts") not in (None, "N/A") else None
    first_display_pts, exact_fps = _verify_cfr(packet_pts, time_base, avg_rate, stream_start_pts,
                                              cancel_event=cancel_event, timeout_s=remaining())

    color = _check_color(vs)

    # projection: structured markers or explicit declaration only
    detected = structured_projection(probe)
    declared = declared_projection == "equirect"
    if detected is None and not declared:
        raise UnsupportedSourceError(
            "no structured spherical/equirectangular metadata found; declare the projection explicitly "
            "(e.g. --projection equirect) if this is a monocular equirectangular source"
        )
    if detected is not None and detected != "equirect":
        raise UnsupportedSourceError(f"structured metadata names {detected!r}, not equirectangular")

    audio: Optional[AudioStream] = None
    for s in streams:
        if s.get("codec_type") == "audio":
            audio = _audio_stream(s)
            break

    video = VideoStream(
        index=int(vs["index"]),
        codec=codec,
        width=width,
        height=height,
        start_pts=first_display_pts,  # first displayed frame, verified from packets
        time_base=time_base,
        fps=exact_fps,
        r_frame_rate=parse_frac(vs.get("r_frame_rate") or "0", name="r_frame_rate"),
        nb_frames=len(packet_pts),
    )

    remaining()
    if fingerprint_step() != fingerprint:
        raise ProbeError(f"source changed while probing: {path}")
    remaining()
    origin = Fraction(0)
    raw_start = fmt.get("start_time")
    if raw_start not in (None, "N/A", "-"):
        try:
            origin = max(Fraction(0), parse_frac(str(raw_start), name="format start_time"))
        except Exception:
            origin = Fraction(0)
    return MediaSource(
        schema_version=CONTRACT_VERSION,
        source_id=f"v1:{fingerprint[:16]}",
        path=str(path.resolve()),
        content_fingerprint=fingerprint,
        size_bytes=path.stat().st_size,
        container=container.split(",")[0],
        projection="equirect",
        stereo="mono",
        color=color,
        video=video,
        audio=audio,
        vfr=False,
        declared=declared,
        stabilization_provenance="none",
        timeline_origin=origin,
    ), streams


_CROP_FIELDS = ("crop_left", "crop_top", "crop_right", "crop_bottom")
_DISPLAY_SIDE_FIELDS = "side_data_type,displaymatrix,rotation," + ",".join(_CROP_FIELDS)
_DISPLAY_FRAME_FIELDS = "stream_index,width,height,sample_aspect_ratio," + ",".join(_CROP_FIELDS)
_FRAME_ENTRIES = f"frame={_DISPLAY_FRAME_FIELDS}:frame_side_data={_DISPLAY_SIDE_FIELDS}"
_START_PACKETS = 4
_START_ENTRIES = f"packet=stream_index,flags:{_FRAME_ENTRIES}"


def _sps_block_size(path: Path, tools: FFmpegTools, index: int, codec: str, deadline: float,
                    cancel_event: Optional[threading.Event]) -> tuple[int, int]:
    """Resolve ambiguous encoder padding using the selected stream's SPS."""
    label = "HEVC" if codec == "hevc" else "H.264"
    _check_probe_cancel(cancel_event)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ProbeTimeoutError(f"{label} header probe timed out")
    # Copy a single packet to the null muxer. The reported field order
    # cannot tell us how many rows the encoder must allocate.
    # Encoder SEI can make the trace large. Never trust a truncated tail.
    limit = 1024 * 1024
    argv = tools.ffmpeg_argv(
        "-loglevel", "repeat+level+info", "-nostats", "-xerror", "-i", str(path),
        "-map", f"0:{index}", "-frames:v", "1", "-c:v", "copy",
        "-bsf:v", "trace_headers", "-map_metadata", "-1", "-f", "null", "-",
    )
    try:
        res = run_bounded(argv, timeout_s=remaining, cancel_event=cancel_event, tail_limit=limit)
    except subprocess.TimeoutExpired as exc:
        _check_probe_cancel(cancel_event)
        raise ProbeTimeoutError(f"{label} header probe timed out") from exc
    except (ProcessError, OSError) as exc:
        _check_probe_cancel(cancel_event)
        raise ProbeIncompleteError(f"{label} header probe failed。无法探测视频编码头，请检查工具后重试") from exc
    _check_probe_cancel(cancel_event)
    if res.cancelled:
        raise ProbeCancelledError(f"{label} header probe cancelled")
    if res.timed_out or time.monotonic() >= deadline:
        raise ProbeTimeoutError(f"{label} header probe timed out")
    trace = res.stderr_tail
    error = f"cannot verify {label} padding。请使用支持 trace_headers 的 FFmpeg 或导出无裁切的全景"
    if res.returncode != 0 or not res.pipes_drained or len(trace) >= limit:
        raise ProbeIncompleteError(error)

    prefix = rb"^\[trace_headers @ (?:0x)?[0-9a-fA-F]+\] \[info\] "
    count = len(re.findall(prefix + rb"Sequence Parameter Set\r?$", trace, re.M))

    def field(name: bytes) -> int:
        values = re.findall(prefix + rb"\d+ +" + name + rb" +[01]+ = (\d)\r?$", trace, re.M)
        if len(values) != count or len(set(values)) != 1:
            raise ProbeIncompleteError(error)
        return int(values[0])

    if codec == "h264":
        # Even progressive pictures can use SPS map units two macroblocks
        # high (e.g. x264 fake-interlaced).
        frames_only = field(b"frame_mbs_only_flag")
        if frames_only not in (0, 1):
            raise ProbeIncompleteError(error)
        return 16, 16 * (2 - frames_only)

    log2 = (3 + field(b"log2_min_luma_coding_block_size_minus3")
            + field(b"log2_diff_max_min_luma_coding_block_size"))
    if not 4 <= log2 <= 6:
        raise ProbeIncompleteError(error)
    return 1 << log2, 1 << log2


def _check_coded_window(stream: dict[str, Any], frames: list[dict[str, Any]], *,
                        path: Path, tools: FFmpegTools, deadline: float,
                        cancel_event: Optional[threading.Event]) -> None:
    """Read the decoder's untrimmed window without changing actual playback."""
    width, height = stream.get("width"), stream.get("height")
    coded_w, coded_h = stream.get("coded_width"), stream.get("coded_height")
    if not all(type(n) is int and n > 0 for n in (width, height, coded_w, coded_h)):
        raise ProbeIncompleteError("cannot verify coded display dimensions。未读全画面编码尺寸，请检查探测工具后重试")

    def fits(block_w: int, block_h: int) -> bool:
        return (0 <= coded_w - width <= (-width) % block_w
                and 0 <= coded_h - height <= (-height) % block_h)

    message = "unsupported display crop: need all original pixels。请先导出无偏移、无裁切的完整画面"
    if not fits(16, 16):
        # AVC map units are 16x16 or 16x32. HEVC coding trees are square
        # with sides 16, 32 or 64. Only the middle case needs an SPS.
        codec = stream.get("codec_name")
        if not isinstance(codec, str) or _missing_field(codec):
            raise ProbeIncompleteError("missing codec for padding check。无法判断编码补齐，请重试")
        if not ((codec == "h264" and fits(16, 32)) or (codec == "hevc" and fits(64, 64))):
            raise UnsupportedSourceError(message)
        index = stream.get("index")
        if type(index) is not int or index < 0:
            raise ProbeIncompleteError("cannot select video stream for padding check。未读全编码补齐所需的轨道信息，请检查探测工具后重试")
        block = _sps_block_size(path, tools, index, codec, deadline, cancel_event)
        if not fits(*block):
            raise UnsupportedSourceError(message)
    for frame in frames:
        if not all(type(frame.get(k)) is int and frame[k] > 0 for k in ("width", "height")):
            raise ProbeIncompleteError("cannot verify uncropped frame dimensions。未读全原始帧尺寸，请检查探测工具后重试")
        edges = [frame.get(name) for name in _CROP_FIELDS]
        if not all(type(n) is int and n >= 0 for n in edges):
            raise ProbeIncompleteError("cannot verify codec crop offsets。未读全编码裁边信息，请检查探测工具后重试")
        left, top, right, bottom = edges
        if (left or top or (frame["width"], frame["height"]) != (coded_w, coded_h)
                or width + right != coded_w or height + bottom != coded_h):
            raise UnsupportedSourceError(message)


def _display_axes(stream: dict[str, Any]) -> tuple[int, int] | None:
    """Accept only axis reflections and half turns of a complete 2:1 sphere.

    ffprobe's integer rotation is also zero for a vertical reflection and
    for small rotations. Check the actual 16.16 axes and 2.30 perspective
    terms before relying on FFmpeg's automatic display transform.
    """
    # Without a declared pixel aspect ratio the existing 2:1 contract
    # treats pixels as square. An explicit stretch changes that geometry.
    sar = stream.get("sample_aspect_ratio")
    if sar not in (None, "N/A") and _missing_field(sar):
        raise ProbeIncompleteError("incomplete pixel aspect ratio。无法确认像素比例，请重试")
    if sar not in (None, "N/A", "0:1", "1:1"):
        raise UnsupportedSourceError(
            f"unsupported display geometry: need square pixels, got {sar!r}。请使用方形像素的画面"
        )
    if stream.get("tags", {}).get("rotate", "0") not in (0, "0"):
        raise UnsupportedSourceError("ambiguous display rotation tag")
    # A container clean aperture changes what v360 sees, even when both
    # the encoded and the cropped sizes have the expected aspect ratio.
    sides = stream.get("side_data_list", [])
    incomplete_side = "incomplete display side data。未读全附加信息类型，请检查探测工具后重试"
    if not isinstance(sides, list):
        raise ProbeIncompleteError(incomplete_side)
    for side in sides:
        # An empty record can be a display matrix with all its requested
        # fields missing, not evidence that the frame has no transform.
        kind = side.get("side_data_type") if isinstance(side, dict) else None
        if not isinstance(kind, str) or _missing_field(kind):
            raise ProbeIncompleteError(incomplete_side)
        if kind == "Frame Cropping" or any(key in side for key in _CROP_FIELDS):
            if any(type(side.get(key)) is not int for key in _CROP_FIELDS):
                raise ProbeIncompleteError("incomplete display crop。未读全裁切信息，请检查探测工具后重试")
            if any(side[key] != 0 for key in _CROP_FIELDS):
                raise UnsupportedSourceError(
                    "unsupported display crop: need all original pixels。请先导出不含显示裁切的完整画面"
                )
    # Stream and frame side data use different names for the same matrix.
    # Its presence alone is not proof of either identity or a bad file.
    matrix_types = ("Display Matrix", "3x3 displaymatrix")
    matrices = [side for side in sides if side.get("side_data_type") in matrix_types
                or "displaymatrix" in side or "rotation" in side]
    if not matrices:
        return None
    if len(matrices) != 1:
        raise UnsupportedSourceError("conflicting display matrices")
    side = matrices[0]
    raw = side.get("displaymatrix")
    incomplete = "incomplete display matrix。未读全方向信息，请检查探测工具后重试"
    if (side.get("side_data_type") not in matrix_types or not isinstance(raw, str)
            or type(side.get("rotation")) is not int):
        raise ProbeIncompleteError(incomplete)
    try:
        rows = [line.split(":") for line in raw.strip().splitlines()]
        if [int(label) for label, _ in rows] != [0, 1, 2]:
            raise ValueError
        (x, b, u), (c, y, v), (tx, ty, w) = [
            [int(value) for value in values.split()] for _, values in rows
        ]
    except ValueError as exc:
        raise ProbeIncompleteError(incomplete) from exc
    if (any((b, u, c, v, tx, ty)) or w != 1 << 30 or abs(x) != 65536 or abs(y) != 65536
            or side["rotation"] not in ((0,) if x > 0 else (-180, 180))):
        raise UnsupportedSourceError(
            "unsupported display transform: a 2:1 panorama must stay upright, mirrored or rotated 180 degrees"
        )
    return x, y


def _preroll_frame(path: Path, tools: FFmpegTools, stream: dict[str, Any], *,
                   deadline: float, cancel_event: Optional[threading.Event]) -> dict[str, Any]:
    """Decode the actual initial packet, independently of its discard flag.

    Ignoring the edit list could pick a completely different GOP. Stream-copy
    only the packet the demuxer selected, with its parameter sets, then read
    its geometry as raw AVC or HEVC. Never use the raw stream for timing.
    """
    import tempfile

    error = "cannot verify source frame geometry。未能从视频起始包确认画面，请使用开头可解码的文件"
    index, codec = stream.get("index"), stream.get("codec_name")
    if type(index) is not int or index < 0 or codec not in _ALLOWED_VIDEO_CODECS:
        raise ProbeIncompleteError(error)

    def remaining() -> float:
        _check_probe_cancel(cancel_event)
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise ProbeTimeoutError("preroll probe timed out")
        return seconds

    try:
        with tempfile.TemporaryDirectory(prefix="vibecut-preroll-") as tmp:
            packet = Path(tmp) / f"packet.{codec}"
            argv = tools.ffmpeg_argv(
                "-xerror", "-i", str(path), "-map", f"0:{index}", "-frames:v", "1",
                "-c:v", "copy", "-copyinkf", "-bsf:v", f"{codec}_mp4toannexb",
                "-f", codec, "-n", str(packet),
            )
            res = tools.run(argv, timeout_s=remaining(), cancel_event=cancel_event)
            _check_probe_cancel(cancel_event)
            if res.cancelled:
                raise ProbeCancelledError("preroll probe cancelled")
            if res.timed_out:
                raise ProbeTimeoutError("preroll probe timed out")
            if not complete_diagnostics(res) or res.returncode != 0 or res.stderr_tail.strip():
                raise ProbeIncompleteError(error)
            report = _ffprobe_json(tools, packet, [
                "-f", codec, "-apply_cropping", "0", "-read_intervals", "%+#1", "-show_frames",
                "-show_entries", _FRAME_ENTRIES,
            ], timeout_s=remaining(), cancel_event=cancel_event)
    except subprocess.TimeoutExpired as exc:
        _check_probe_cancel(cancel_event)
        raise ProbeTimeoutError("preroll probe timed out") from exc
    except (ProbeTimeoutError, ProbeCancelledError):
        raise
    except (ProcessError, OSError, ProbeError) as exc:
        _check_probe_cancel(cancel_event)
        raise ProbeIncompleteError(error) from exc
    remaining()
    frames = report.get("frames", [])
    if len(frames) != 1 or frames[0].get("stream_index") != 0:
        raise ProbeIncompleteError(error)
    # The raw stream has no container matrix to inherit. A matching SEI
    # is a second transform too, and can break the filter graph after a seek.
    if _display_axes(frames[0]) is not None:
        raise UnsupportedSourceError(
            "unsupported frame-level display transform in video preroll。请导出只在容器中设置一次方向的画面"
        )
    return frames[0]


def probe_display_transform(path: Path, tools: FFmpegTools, index: int, *, timeout_s: float,
                            cancel_event: Optional[threading.Event]) -> bool:
    """Check the selected stream and its initial packet, including older projects.

    A decoder can also report frame-level orientation without a stream
    matrix. Seeking into an edit cannot rely on such a transform. Do not
    decode the entire source or mistake a discard packet for a timing anchor.
    """
    deadline = time.monotonic() + timeout_s
    report = _ffprobe_json(tools, path, [
        "-apply_cropping", "0", "-select_streams", str(index),
        "-read_intervals", "%+#1", "-show_frames", "-show_streams",
        "-show_entries", "stream=index,codec_type,codec_name,width,height,coded_width,coded_height,"
                         "sample_aspect_ratio:stream_tags=rotate"
                         f":stream_side_data={_DISPLAY_SIDE_FIELDS}:{_FRAME_ENTRIES}",
    ], timeout_s=timeout_s, cancel_event=cancel_event)
    streams = report.get("streams", [])
    if (not isinstance(streams, list) or len(streams) != 1 or not isinstance(streams[0], dict)
            or streams[0].get("index") != index or streams[0].get("codec_type") != "video"):
        raise ProbeIncompleteError("cannot verify video display transform。未读全视频轨道的显示信息，请检查探测工具后重试")
    axes = _display_axes(streams[0])
    frames = report.get("frames", [])
    if not frames:
        frames = [_preroll_frame(path, tools, streams[0], deadline=deadline, cancel_event=cancel_event)]
    elif any(frame.get("stream_index") != index for frame in frames):
        raise ProbeIncompleteError(
            "cannot verify source frame geometry。未能从视频起始包确认画面，请使用开头可解码的全景"
        )
    _check_coded_window(streams[0], frames, path=path, tools=tools, deadline=deadline, cancel_event=cancel_event)
    for frame in frames:
        frame_axes = _display_axes(frame)
        if frame_axes is not None and frame_axes != axes:
            raise UnsupportedSourceError("frame-level display transform has no matching stream matrix")
    return axes not in (None, (65536, 65536))


def _spherical_markers(probe: dict[str, Any]) -> list[str]:
    """Collect structural spherical markers from streams (side data + tags).

    Deliberately does NOT scan free text (filenames, comments) - only precise
    structured fields, so e.g. a directory named *spherical* can never
    trigger a false positive.
    """
    markers: list[str] = []
    for stream in probe.get("streams", []):
        for sd in stream.get("side_data_list") or []:
            sd_type = str(sd.get("side_data_type", ""))
            if "spherical" in sd_type.lower():
                markers.append(sd_type)
        tag = (stream.get("tags") or {}).get("ProjectionType")
        if tag:
            markers.append(str(tag))
    return markers


def _selected_output_start(
    path: Path, tools: FFmpegTools, video: dict[str, Any], *, timeout_s: float,
    cancel_event: Optional[threading.Event], leading: int = 0,
) -> list[dict[str, Any]]:
    """Sample this track alone, including any known decoder-only prefix."""
    # After a packet scan we need only pictures. A long list of preroll
    # packets could otherwise crowd them out of the bounded pipe tail.
    flags = [] if leading else ["-show_packets"]
    entries = _FRAME_ENTRIES if leading else _START_ENTRIES
    sample = _ffprobe_json(tools, path, [
        "-apply_cropping", "0", "-select_streams", str(video["index"]),
        "-read_intervals", f"%+#{leading + _START_PACKETS}", *flags, "-show_frames", "-show_streams",
        "-show_entries", f"stream=index,codec_type,codec_name,width,height,coded_width,coded_height:{entries}",
    ], timeout_s=timeout_s, cancel_event=cancel_event)
    streams = sample.get("streams", [])
    records = sample.get("frames" if leading else "packets_and_frames", [])
    if (len(streams) != 1 or any(streams[0].get(field) != video.get(field)
                                 for field in ("index", "codec_type", "codec_name", "width", "height"))
            or any(item.get("stream_index") != video["index"] for item in records)):
        raise ProbeIncompleteError("cannot verify selected video stream")
    # Until a packet has been decoded, ffprobe can report the *visible*
    # size as the coded size. Use the decoder's dimensions with its frames.
    for field in ("coded_width", "coded_height"):
        video[field] = streams[0].get(field)
    return records


def _rendered_frames(
    path: Path, tools: FFmpegTools, probe: dict[str, Any], video: dict[str, Any], *,
    deadline: float, cancel_event: Optional[threading.Event], video_only: bool,
) -> list[dict[str, Any]]:
    """Check the decoding start and obtain actual pictures for the display checks."""
    def remaining() -> float:
        _check_probe_cancel(cancel_event)
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise ProbeTimeoutError("output picture probe timed out")
        return seconds

    index = video.get("index")
    if type(index) is not int or index < 0:
        raise ProbeIncompleteError("cannot select output video stream")
    sample = probe.get("packets_and_frames", [])
    records = [item for item in sample if item.get("stream_index") == index]
    if not records and not video_only:
        # A muxer can put audio first even for synchronized tracks. Only
        # retry a complete sample of other tracks, retaining the original
        # stream list and container clock for the remaining export checks.
        others = {s["index"] for s in probe["streams"] if type(s.get("index")) is int and s["index"] != index}
        packets = [item for item in sample if item.get("type") == "packet"]
        if len(packets) == _START_PACKETS and all(p.get("stream_index") in others for p in packets):
            records = _selected_output_start(
                path, tools, video, timeout_s=remaining(), cancel_event=cancel_event,
            )

    frames = [item for item in records if item.get("type") == "frame"]
    flags = [item.get("flags") for item in records if item.get("type") == "packet"]
    if not flags or not all(isinstance(f, str) and f for f in flags):
        raise ProbeIncompleteError("cannot verify video preroll。未读全视频起始包标记，请检查探测工具后重试")
    preroll_only = all("D" in f for f in flags)
    # A discarded keyframe can carry orientation that later frames lack.
    # Its raw geometry is evidence about decoding, never about playback.
    preroll = None
    if "D" in flags[0]:
        preroll = _preroll_frame(path, tools, video, deadline=deadline, cancel_event=cancel_event)
        if not video_only:
            pts, leading = _scan_video_packets(
                tools, path, index, timeout_s=remaining(), cancel_event=cancel_event,
            )
            probe["displayed_frame_count"] = len(pts)
            if not frames and preroll_only and pts:
                if leading < len(flags):
                    raise ProbeIncompleteError("inconsistent video preroll")
                frames = _selected_output_start(
                    path, tools, video, timeout_s=remaining(), cancel_event=cancel_event, leading=leading,
                )
    # Analysis verifies displayed PTS separately. An export must still
    # supply a picture here before we publish it or blame its cache.
    if not frames and not (video_only and preroll_only):
        raise ProbeIncompleteError(
            "cannot verify output frame display geometry。起始包未得到视频画面，请使用开头可解码的文件"
        )
    if preroll is not None:
        frames.append(preroll)
    return frames


def _probe_rendered_video(
    path: Path, tools: FFmpegTools, *, timeout_s: float, cancel_event: Optional[threading.Event],
    video_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read one displayed video that must already be in final pixel coordinates."""
    # A master can have arbitrarily early audio. Count only video packets
    # for analysis, keeping every video stream and the container origin.
    # Final exports need all tracks for audio and metadata validation.
    deadline = time.monotonic() + timeout_s
    selection = ["-select_streams", "v"] if video_only else []
    probe = _ffprobe_json(tools, path, [
        "-apply_cropping", "0", *selection, "-show_format", "-show_streams",
        "-read_intervals", f"%+#{_START_PACKETS}", "-show_packets", "-show_frames",
        "-show_entries", f"format:stream:{_START_ENTRIES}",
    ], timeout_s=timeout_s, cancel_event=cancel_event)
    streams = _stream_list(probe, filtered=video_only)
    video = [s for s in streams if s.get("codec_type") == "video"]
    if len(video) != 1:
        raise ArtifactValidationError(f"expected exactly 1 video stream, found {len(video)}")
    v = video[0]
    if not video_only:
        # A wrong codec can prevent MP4 stream copy entirely. It is
        # independently verifiable even if no picture was sampled.
        if _missing_field(v.get("codec_name")):
            raise ProbeIncompleteError("missing output video codec_name")
        if v["codec_name"] != "h264":
            raise ArtifactValidationError(f"video codec {v['codec_name']!r} != h264")
    try:
        if _display_axes(v) not in (None, (65536, 65536)):
            raise ArtifactValidationError("output carries an unapplied display transform")
        frames = _rendered_frames(
            path, tools, probe, v, deadline=deadline, cancel_event=cancel_event, video_only=video_only,
        )
        if any(_display_axes(frame) not in (None, (65536, 65536)) for frame in frames):
            raise ArtifactValidationError("output carries an unapplied display transform")
        _check_coded_window(v, frames, path=path, tools=tools, deadline=deadline, cancel_event=cancel_event)
    except UnsupportedSourceError as exc:
        raise ArtifactValidationError(f"invalid output display transform: {exc}") from exc
    return probe, v


def validate_output(
    path: Path,
    tools: FFmpegTools,
    *,
    expected_width: int,
    expected_height: int,
    expected_fps: Fraction,
    expected_duration_s: float,
    expect_audio: bool,
    tolerance_frames: float = 1.0,
    timeout_s: float = PROBE_TIMEOUT_S,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """Probe a rendered artifact and assert the export contract.

    Must pass before an artifact is committed or a success event published.
    """
    probe, v = _probe_rendered_video(path, tools, timeout_s=timeout_s, cancel_event=cancel_event)
    audio = [s for s in probe["streams"] if s.get("codec_type") == "audio"]
    for field in ("pix_fmt", "avg_frame_rate", "color_primaries", "color_transfer", "color_space", "color_range"):
        if _missing_field(v.get(field)):
            raise ProbeIncompleteError(f"missing output video {field}")
    if int(v["width"]) != expected_width or int(v["height"]) != expected_height:
        raise ArtifactValidationError(f"resolution {v['width']}x{v['height']} != {expected_width}x{expected_height}")
    if v.get("pix_fmt") != "yuv420p":
        raise ArtifactValidationError(f"output pixel format {v.get('pix_fmt')!r} != yuv420p")
    if expect_audio:
        if len(audio) != 1:
            raise ArtifactValidationError("audio stream missing but was expected")
        if _missing_field(audio[0].get("codec_name")):
            raise ProbeIncompleteError("missing output audio codec_name")
        if str(audio[0].get("codec_name")) != "aac":
            raise ArtifactValidationError(f"audio codec {audio[0].get('codec_name')!r} != aac")
    elif audio:
        raise ArtifactValidationError("audio stream present but not expected")

    for key, want in (("color_primaries", "bt709"), ("color_transfer", "bt709"), ("color_space", "bt709")):
        got = str(v.get(key) or "")
        if got != want:
            raise ArtifactValidationError(f"{key} is {got!r}, expected {want!r}")
    if v.get("color_range") not in ("tv", "mpeg"):
        raise ArtifactValidationError(f"color_range {v.get('color_range')!r} != tv")

    markers = _spherical_markers(probe)
    if markers:
        raise ArtifactValidationError(f"output still carries spherical markers: {markers}")

    out_fps = parse_frac(v["avg_frame_rate"], name="out fps")
    if out_fps != expected_fps:
        raise ArtifactTimingError(
            f"output fps {v['avg_frame_rate']} != {expected_fps}", metric="fps", below=out_fps < expected_fps,
        )
    raw_duration = probe.get("format", {}).get("duration")
    try:
        duration = parse_frac(raw_duration, name="output duration")
    except (ValueError, OverflowError) as exc:
        raise ProbeIncompleteError(f"invalid output duration: {raw_duration!r}") from exc
    if duration <= 0:
        raise ArtifactTimingError(
            f"output duration must be positive, got {raw_duration!r}", metric="duration", below=True,
        )
    frame_tol_s = tolerance_frames / float(expected_fps) + 0.05
    if abs(duration - expected_duration_s) > frame_tol_s:
        raise ArtifactTimingError(
            f"duration {duration:.4f}s deviates from expected {expected_duration_s:.4f}s by more than {frame_tol_s:.4f}s",
            metric="duration", below=duration < expected_duration_s,
        )
    nb = probe.get("displayed_frame_count", v.get("nb_frames"))
    if nb not in (None, "N/A"):
        expected_frames = round(expected_duration_s * float(expected_fps))
        if abs(int(nb) - expected_frames) > max(1, int(tolerance_frames)):
            raise ArtifactTimingError(
                f"frame count {nb} != expected ~{expected_frames}", metric="frames", below=int(nb) < expected_frames,
            )
    return probe
