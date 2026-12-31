"""Windows Insta360 Media SDK demo adapter. SDK files stay outside VibeCut."""

from __future__ import annotations

import math
import os
import re
import shutil
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional

from vibecut.core.cache import Cache, CacheError, copy_file_checked, normalized_key
from vibecut.core.contracts import ColorContract, MediaSource, frac_str, parse_frac
from vibecut.core.proc import DEFAULT_TAIL_LIMIT, run_bounded
from vibecut.media.ffmpeg import complete_diagnostics
from vibecut.media.probe import (
    ArtifactValidationError, InvalidMediaError, MissingColorInfoError, ProbeCancelledError, ProbeError,
    ProbeIncompleteError, ProbeTimeoutError, UnsupportedSourceError,
    _audio_stream, _check_audio_codec, _check_color, _ffprobe_json, _probe_source_and_streams, _stream_list,
    _verify_cfr, _video_packet_pts, content_fingerprint, reports_invalid_media,
)
from vibecut.media.proxy import estimate_proxy_bytes, proxy_is_cached


SDK_VERSION = "3.1.5"
STABILIZATION = "insta360-flowstate"
ACCESSORY_CODES = {"auto": "-1", "bare": "0"}  # Media SDK CameraAccessoryType request values.
# INFO line the SDK prints when it auto-selects the accessory from input metadata.
ACCESSORY_AUTO_LINE = re.compile(r"\[accessory\] finally choose accessory type:\s*(-?\d+)")
ACCESSORY_UNDETERMINED = 100  # SDK value when auto selection found no certain type.
ACCESSORY_DETERMINED = range(0, 21)  # Concrete CameraAccessoryType codes; -1 is only the auto *request*.
SLACK_BYTES = 64 * 1024**2  # small temporaries and metadata.
# Master estimate: the SDK's AAC track is not part of the video bitrate.
AUDIO_BITRATE_ALLOWANCE = 512_000
CONTAINER_OVERHEAD_BYTES = 1024**2
CONTAINER_OVERHEAD_RATIO = Fraction(1, 100)
# Unmeasured planning assumptions for the time hint (min/max speed as a
# multiple of real time); never a gate, the --timeout deadline is.
SDK_STITCH_REALTIME = (Fraction(1, 4), Fraction(2))
PROXY_RENDER_REALTIME = (Fraction(5), Fraction(20))


class X6ImportError(RuntimeError):
    pass


@dataclass(frozen=True)
class _Input:
    fps: Fraction
    frame_count: int
    first_time: Fraction
    audio_bounds: tuple[Fraction, Fraction] | None
    color: ColorContract


def _audio_tracks(streams):
    tracks = []
    for stream in streams:
        if stream["codec_type"] != "audio":
            continue
        track = _audio_stream(stream)
        ticks = stream.get("duration_ts")
        if track.start_pts is None or type(ticks) is not int or ticks <= 0:
            raise ProbeIncompleteError("incomplete audio bounds。未读全音频起止信息，请重试")
        tracks.append((track, ticks))
    return tracks


def _audio_bounds(streams, video_start, *, confirmation=None):
    tracks = _audio_tracks(streams)
    # The second probe must describe the same tracks and clocks, including
    # duration (which is deliberately not part of the saved MediaSource).
    if confirmation is not None and (len(confirmation) != len(tracks) or _audio_tracks(confirmation) != tracks):
        raise ProbeIncompleteError("inconsistent master audio probe。两次母版音轨探测不一致，请重试")
    if not tracks:
        return None
    if len(tracks) != 1:
        raise X6ImportError("X6 import requires at most one audio track")
    track, ticks = tracks[0]
    start = track.start_pts * track.time_base - video_start
    return start, start + ticks * track.time_base


def _sdk_files(executable, model_root):
    # Native builds can share a version string. Track normal in-place upgrades
    # without reading or hashing the installed SDK binaries or model weights.
    def identity(path):
        stat = path.stat()
        return str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    dependencies = sorted(set(executable.parent.glob("*.dll")) | set(model_root.rglob("*")))
    return [identity(executable), str(model_root), *[identity(path) for path in dependencies if path.is_file()]]


def _raw_input(path, tools, remaining, cancel_event):
    data = _ffprobe_json(tools, path, ["-show_format", "-show_streams"],
                         timeout_s=remaining(), cancel_event=cancel_event)
    streams = _stream_list(data)
    videos = [s for s in streams if s.get("codec_type") == "video"
              and not s.get("disposition", {}).get("attached_pic")]
    if len(videos) != 2 or not {"mp4", "mov"}.intersection(data["format"]["format_name"].split(",")):
        raise X6ImportError("X6 INSV requires one container with two displayable video tracks")
    lenses = []
    for stream in videos:
        if stream.get("codec_name") not in ("h264", "hevc"):
            raise X6ImportError("unsupported X6 lens codec")
        for side in stream.get("side_data_list", ()):
            label = str(side.get("side_data_type", "")).lower()
            if "dolby vision" in label or "dvc c" in label or label.startswith("dovi"):
                raise X6ImportError("Dolby Vision and HDR are outside the X6 SDR input contract")
        base = parse_frac(stream["time_base"])
        pts = _video_packet_pts(tools, path, int(stream["index"]), timeout_s=remaining(),
                                cancel_event=cancel_event)
        first, fps = _verify_cfr(pts, base, parse_frac(stream.get("avg_frame_rate") or "0"),
                                 int(stream["start_pts"]) if "start_pts" in stream else None,
                                 cancel_event=cancel_event, timeout_s=remaining())
        lenses.append((fps, len(pts), first * base, _check_color(stream), stream["width"], stream["height"]))
    if lenses[0] != lenses[1]:
        raise X6ImportError("X6 lens tracks disagree on display timing, shape or colour")
    fps, count, first, color, _, _ = lenses[0]
    return _Input(fps, count, first, _audio_bounds(streams, first), color)


def _accessory_report(auto_types: set[int], accessory: str) -> dict:
    """Resolve the actual accessory type and its provenance from the SDK log.

    auto: the SDK must report exactly one concrete type (its INFO line
    ``[accessory] finally choose accessory type: N``, 0 = bare, 0..20
    concrete); a missing, undetermined (100), non-concrete (-1, out of
    range) or conflicting report can never succeed.
    explicit (bare): no auto line is expected; the value is recorded as the
    explicit request, and any auto line must agree with it.
    """
    explicit = int(ACCESSORY_CODES[accessory])
    if accessory == "auto":
        if not auto_types:
            raise X6ImportError("SDK auto accessory selection was not reported")
        if len(auto_types) != 1:
            raise X6ImportError(f"conflicting SDK accessory type reports: {sorted(auto_types)}")
        chosen = next(iter(auto_types))
        if chosen == ACCESSORY_UNDETERMINED:
            raise X6ImportError("SDK could not determine the accessory type (100)")
        if chosen not in ACCESSORY_DETERMINED:
            raise X6ImportError(f"SDK reported a non-concrete accessory type {chosen}")
        return {"accessory_type": chosen, "accessory_source": "sdk-auto"}
    if auto_types and auto_types != {explicit}:
        raise X6ImportError(
            f"SDK auto accessory report {sorted(auto_types)} conflicts with the explicit request {explicit}")
    return {"accessory_type": explicit, "accessory_source": "explicit"}


def _sdk_report(lines, *, direction_lock: bool, source_bits: int, width: int, accessory: str = "auto") -> dict:
    """Parse the actual MediaSDKTest 3.1.5 completion and feature output."""
    camera = gyro = finished = ended = False
    features = {}
    summary = None
    auto_types: set[int] = set()
    for line in lines:
        line = line.strip()
        if line.lower().startswith("error:"):
            raise X6ImportError("Media SDK reported a stitching error")
        selected = ACCESSORY_AUTO_LINE.search(line)
        if selected:
            auto_types.add(int(selected.group(1)))
        camera |= bool(re.search(r"cameraName=Insta360 X6(?:\s|$)", line))
        gyro |= "Calculate gyro success!" in line
        finished |= line == "progress: 100; finished: 1"
        ended |= line == "end stitch"
        flag = re.fullmatch(r"(flowstate|direction_lock): (ON|OFF|UNKNOWN|SKIP\(auto\)|FAILED)", line)
        if flag:
            name, status = flag.groups()
            if name in features and features[name] != status:
                raise X6ImportError("conflicting SDK feature reports")
            features[name] = status
        parsed = re.fullmatch(
            r"\[Export Summary\] Request:8bit\(default\) \| Source bit depth:(8|10)bit \| Actual:8bit"
            r" \| Encoder:([\w-]+) \| Encode:(hardware|software) \| Decode:(hardware|software)"
            r" \| Size:(\d+)x(\d+)", line,
        )
        if parsed:
            summary = parsed.groups()
    if not (camera and gyro and finished and ended and summary):
        raise X6ImportError("SDK did not prove X6 identity, gyro use and a finished export")
    if features != {"flowstate": "ON", "direction_lock": "ON" if direction_lock else "OFF"}:
        raise X6ImportError("SDK FlowState or direction lock did not match the requested state")
    bits, encoder, encode, decode, w, h = summary
    if int(bits) != source_bits or (int(w), int(h)) != (width, width // 2):
        raise X6ImportError("SDK reported an unexpected colour depth or size")
    return {"sdk_version": SDK_VERSION, "flowstate": True, "direction_lock": direction_lock,
            "encoder": encoder, "encode": encode, "decode": decode,
            "source_bit_depth": source_bits, "master_bit_depth": 8, **_accessory_report(auto_types, accessory)}


def _remove_sdk_tail(path, video, tools, remaining, cancel_event):
    """Discard one confirmed, out-of-range repeated display packet without transcoding."""
    metadata = _ffprobe_json(tools, path, ["-select_streams", "v:0", "-show_entries", "stream=has_b_frames"],
                             timeout_s=remaining(), cancel_event=cancel_event)
    streams = metadata.get("streams", ())
    if len(streams) != 1 or streams[0].get("has_b_frames") != 0:
        raise X6ImportError("cannot drop an SDK display packet from a reordered video stream")
    step = 1 / (video.fps * video.time_base)
    extra_pts = video.start_pts + (video.nb_frames - 1) * step
    last_source_pts = extra_pts - step
    if step.denominator != 1 or abs(extra_pts) >= 2**53:
        raise X6ImportError("SDK tail is not on an exact representable packet grid")
    seek_time = max(Fraction(0), last_source_pts * video.time_base - 1)
    # Difference before averaging for fine detail, plus a coarse comparison for broad changes.
    difference = (
        f"[0:v:0]select=gte(pts\\,{int(last_source_pts)}),split=2[detail][coarse];"
        "[detail]tblend=all_mode=difference,split=3[native][fine][local];"
        "[native]signalstats,metadata=mode=add:key=vibecut.stats:value=native,"
        "metadata=mode=print:file=-[full];"
        "[fine]scale=trunc(iw/8)*2:trunc(ih/8)*2:flags=area:in_range=full:out_range=full,"
        "signalstats,metadata=mode=add:key=vibecut.stats:value=fine,metadata=mode=print:file=-[details];"
        "[local]scale=trunc(iw/32)*2:trunc(ih/32)*2:flags=area:in_range=full:out_range=full,"
        "signalstats,metadata=mode=add:key=vibecut.stats:value=local,metadata=mode=print:file=-[blocks];"
        "[coarse]scale=192:96:flags=area,format=yuv420p,tblend=all_mode=difference,split=2[small][grid];"
        "[small]signalstats,metadata=mode=add:key=vibecut.stats:value=small,metadata=mode=print:file=-[overview];"
        "[grid]scale=24:12:flags=area:in_range=full:out_range=full,signalstats,"
        "metadata=mode=add:key=vibecut.stats:value=grid,metadata=mode=print:file=-[regions]"
    )
    sample = tools.run(
        tools.ffmpeg_argv("-xerror", "-err_detect", "explode", "-copyts",
                         "-seek_timestamp", "1", "-ss", f"{float(seek_time):.6f}", "-i", str(path),
                         "-an", "-filter_complex", difference, "-map", "[full]", "-map", "[details]",
                         "-map", "[blocks]", "-map", "[overview]", "-map", "[regions]",
                         "-frames:v:0", "1", "-frames:v:1", "1", "-frames:v:2", "1",
                         "-frames:v:3", "1", "-frames:v:4", "1", "-f", "null", "-"),
        timeout_s=remaining(), cancel_event=cancel_event,
    )
    remaining()
    if (sample.returncode != 0 or sample.stderr_tail or not sample.pipes_drained
            or len(sample.stdout_tail) >= DEFAULT_TAIL_LIMIT):
        raise X6ImportError("could not verify the extra SDK display frame")
    summaries = {}
    for record in re.split(r"(?m)^frame:", sample.stdout_tail.decode("ascii", "replace"))[1:]:
        if not re.match(rf"0\s+pts:{int(extra_pts)}\s", record):
            raise X6ImportError("could not verify the extra SDK display frame PTS")
        fields = dict(line.split("=", 1) for line in record.splitlines()[1:] if "=" in line)
        name = fields.get("vibecut.stats")
        if name not in ("native", "fine", "local", "small", "grid") or name in summaries:
            raise X6ImportError("invalid SDK display frame comparison")
        summaries[name] = fields
    try:
        checks = (("native", "AVG", 2), ("native", "MAX", 64), ("fine", "MAX", 24),
                  ("local", "MAX", 10), ("small", "MAX", 12), ("grid", "MAX", 3))
        is_repeat = all(
            0 <= float(summaries[name][f"lavfi.signalstats.{plane}{metric}"]) <= threshold
            for name, metric, threshold in checks for plane in "YUV"
        )
        small_mean = sum(
            weight * float(summaries["small"][f"lavfi.signalstats.{plane}AVG"])
            for plane, weight in zip("YUV", (4, 1, 1))
        ) / 6
    except (KeyError, ValueError) as exc:
        raise X6ImportError("incomplete SDK display frame comparison") from exc
    if not is_repeat or not 0 <= small_mean <= 1:
        raise X6ImportError("extra SDK display frame differs from the preceding frame")
    target = path.with_name("trimmed.mp4")
    remux = tools.run(
        tools.ffmpeg_argv("-xerror", "-copyts", "-i", str(path), "-map", "0:v:0", "-map", "0:a?",
                         "-c", "copy", "-bsf:v", f"noise=drop='eq(pts\\,{int(extra_pts)})'",
                         "-n", str(target)),
        timeout_s=remaining(), cancel_event=cancel_event,
    )
    remaining()
    if remux.returncode != 0 or remux.stderr_tail or not remux.pipes_drained:
        raise X6ImportError("could not remove the repeated SDK display packet")
    return target


def _validate_master(path, expected, width, tools, remaining, cancel_event, *, strip_sdk_tail=False) -> MediaSource:
    source, streams = _probe_source_and_streams(
        path, tools, declared_projection="equirect", timeout_s=remaining(), cancel_event=cancel_event,
    )
    video = source.video
    if (video.width, video.height, video.fps, source.color.bit_depth) != (
        width, width // 2, expected.fps, 8
    ):
        raise X6ImportError("stitched master failed source shape, CFR or bit-depth verification")
    if video.codec != ("hevc" if width > 4096 else "h264"):
        raise X6ImportError("SDK output codec differs from the requested codec")
    audio = None
    if source.audio is not None or expected.audio_bounds is not None:
        metadata = _ffprobe_json(tools, path, ["-select_streams", "a", "-show_streams"],
                                 timeout_s=remaining(), cancel_event=cancel_event)
        selected = [] if metadata.get("streams") == [] else _stream_list(metadata, filtered=True)
        audio = _audio_bounds(streams, video.start_pts * video.time_base, confirmation=selected)
    # A conflicting codec report is not grounds for replacing a cached master.
    _check_audio_codec(source.audio)
    if strip_sdk_tail and video.nb_frames == expected.frame_count + 1:
        trimmed = _remove_sdk_tail(path, video, tools, remaining, cancel_event)
        verified = _validate_master(trimmed, expected, width, tools, remaining, cancel_event)
        if verified.video.start_pts * verified.video.time_base != video.start_pts * video.time_base:
            raise X6ImportError("trimming the repeated SDK frame changed the video start")
        return verified
    if video.nb_frames != expected.frame_count:
        raise X6ImportError("stitched master frame count differs from the original")
    if (audio is None) != (expected.audio_bounds is None):
        raise X6ImportError("stitched master did not preserve audio presence")
    if audio is not None and expected.audio_bounds is not None:
        if any(abs(actual - wanted) > Fraction(2, 25) for actual, wanted in zip(audio, expected.audio_bounds)):
            raise X6ImportError("stitched master audio start or end differs by more than 80 ms")
    decode = tools.run(tools.ffmpeg_argv("-xerror", "-err_detect", "explode", "-i", str(path), "-f", "null", "-"),
                       timeout_s=remaining(), cancel_event=cancel_event)
    remaining()
    if decode.cancelled:
        raise ProbeCancelledError("master decode cancelled")
    if decode.timed_out:
        raise ProbeTimeoutError("master decode timed out")
    if not complete_diagnostics(decode):
        raise ProbeIncompleteError("incomplete master decode diagnostics。未读全母版解码信息，请重试")
    if decode.returncode != 0 or decode.stderr_tail:
        if reports_invalid_media(decode.stderr_tail, path):
            raise X6ImportError("stitched master could not be completely decoded")
        raise ProbeIncompleteError("master decode failed。无法确认母版解码结果，请检查工具与读取权限后重试")
    return source


def _io_floor(source_bytes: int, master_bytes: int, measured_s: float) -> tuple[Optional[float], float]:
    """(measured read bytes/s, verification IO seconds) - a HINT only.

    Derived from the one source hash pass that already ran (source hashed
    twice, master hashed twice, decoded and copied). Scan speed varies with
    OS cache, parallelism and disk path, so this never gates a run; the real
    deadline does. A pass shorter than 0.5 s measures nothing useful.
    """
    if measured_s < 0.5:
        return None, 0.0
    bytes_per_s = source_bytes / measured_s
    return bytes_per_s, (2 * source_bytes + 4 * master_bytes) / bytes_per_s


def _estimate_master_bytes(frame_count: int, fps: Fraction, bitrate: int, has_audio: bool) -> int:
    """Video at the requested bitrate + an AAC allowance + container overhead."""
    duration = Fraction(frame_count) / fps
    body = duration * bitrate / 8 + (duration * AUDIO_BITRATE_ALLOWANCE / 8 if has_audio else 0)
    return math.ceil(body * (1 + CONTAINER_OVERHEAD_RATIO)) + CONTAINER_OVERHEAD_BYTES


def _time_hint(duration_s: float, *, hot: bool, proxy_needed: bool, io_floor_s: float, remaining_s: float) -> dict:
    """Planned time for SDK stitch + proxy + verification IO from stated, unmeasured assumptions."""
    def span(factors, seconds):
        low, high = factors
        return [round(seconds / float(high), 1), round(seconds / float(low), 1)]
    sdk = [0.0, 0.0] if hot else span(SDK_STITCH_REALTIME, duration_s)
    proxy = span(PROXY_RENDER_REALTIME, duration_s) if proxy_needed else [0.0, 0.0]
    return {"source_duration_s": round(duration_s, 1), "sdk_stitch_s": sdk, "proxy_s": proxy,
            "verification_io_s": round(io_floor_s, 1),
            "total_s": [round(sdk[0] + proxy[0] + io_floor_s, 1), round(sdk[1] + proxy[1] + io_floor_s, 1)],
            "timeout_remaining_s": round(remaining_s, 1),
            "assumptions": "SDK stitch 0.25-2x and proxy render 5-20x real time are unmeasured defaults; "
                           "verification IO from one hash pass; hints only - the --timeout deadline is the only time gate"}


def ensure_x6_master(
    path: Path, executable: Path, model_root: Path, tools, cache: Cache, *,
    width: int = 3840, bitrate: int = 24_000_000, direction_lock: bool = False,
    accessory: str = "auto",
    timeout_s: float = 1800, cancel_event=None,
    output_path: Optional[Path] = None, report: Optional[Callable[[dict], None]] = None,
    build_proxy: bool = False,
) -> tuple[MediaSource, dict]:
    """Prepare one content-bound, validated master in the project cache.

    ``output_path`` is where the caller will publish its own master copy and
    ``build_proxy`` whether it will render the 960x480 proxy afterwards (the
    CLI does both). The preflight budgets the cache disk (master copies, an
    estimated proxy temporary + published payload unless a validated hot
    master already has one) and that output disk, summed once per volume,
    and refuses before the SDK runs or anything is written. ``report`` gets
    the budget plus a time hint (SDK + proxy + IO from stated assumptions;
    never a gate) before work starts; a hot cache is measured, not estimated.
    """
    path, executable, model_root = path.resolve(), executable.resolve(), model_root.resolve()
    if path.suffix.lower() != ".insv" or not path.is_file():
        raise X6ImportError("choose one existing X6 INSV source")
    if cache.root.resolve().is_relative_to(path.parent):
        raise X6ImportError("put the project cache outside the original source directory")
    if not executable.is_file() or not model_root.is_dir():
        raise X6ImportError("configure local MediaSDKTest and its model directory")
    if type(width) is not int or not 256 <= width <= 7680 or width % 4:
        raise X6ImportError("master width must be divisible by four and in [256,7680]")
    if type(bitrate) is not int or not 1_000_000 <= bitrate <= 100_000_000:
        raise X6ImportError("master bitrate must be in [1000000,100000000]")
    if accessory not in ACCESSORY_CODES:
        raise X6ImportError("X6 accessory mode must be auto or bare")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise X6ImportError("timeout must be finite and positive")
    deadline = time.monotonic() + timeout_s

    def remaining():
        if cancel_event is not None and cancel_event.is_set():
            raise X6ImportError("X6 import cancelled")
        available = deadline - time.monotonic()
        if available <= 0:
            raise X6ImportError("X6 import timed out")
        return available

    def check_inputs():
        remaining()
        if content_fingerprint(path, check=remaining) != fingerprint:
            raise X6ImportError("X6 original changed during normalization")
        if _sdk_files(executable, model_root) != sdk_files:
            raise X6ImportError("Media SDK or its models changed during normalization")
        remaining()

    remaining()
    hash_started = time.monotonic()
    fingerprint = content_fingerprint(path, check=remaining)
    source_bytes = path.stat().st_size
    hash_elapsed = time.monotonic() - hash_started
    sdk_files = _sdk_files(executable, model_root)
    try:
        expected = _raw_input(path, tools, remaining, cancel_event)
    except (KeyError, TypeError, OverflowError) as exc:
        raise X6ImportError("missing or malformed X6 track metadata") from exc
    cache.root.mkdir(parents=True, exist_ok=True)
    version = run_bounded((str(executable), "-help"), timeout_s=min(60, remaining()),
                          cancel_event=cancel_event, cwd=str(cache.root))
    remaining()
    if version.cancelled:
        raise X6ImportError("MediaSDKTest -help cancelled")
    if version.timed_out:
        raise X6ImportError("MediaSDKTest -help timed out during SDK startup")
    if not complete_diagnostics(version):
        raise X6ImportError("MediaSDKTest -help incomplete diagnostics from output pipes")
    # The real demo exits with a non-zero code and prints ~8 KiB, below the 64 KiB tail.
    if len(version.stdout_tail) >= DEFAULT_TAIL_LIMIT:
        raise X6ImportError("incomplete SDK version output。SDK 帮助过长，无法确认版本")
    if not re.search(rb"(?m)^SDK version: 3\.1\.5\s*$", version.stdout_tail):
        raise X6ImportError("the verified MediaSDKTest interface is version 3.1.5 "
                            f"(rc={version.returncode}, {len(version.stdout_tail)} help bytes without that version line)")
    sdk_help = {"returncode": version.returncode, "stdout_bytes": len(version.stdout_tail)}
    identity = tools.identity(timeout_s=min(15, remaining()), cancel_event=cancel_event)
    key = normalized_key(source_fingerprint=fingerprint, source_projection="x6-dual-lens",
                         tool_identity=identity + f" | SDK {SDK_VERSION}",
                         kind="canonical", color=expected.color.to_json(),
                         config={"pipeline": "x6-sdk-v3", "width": width, "bitrate": bitrate,
                                 "stitch": "optflow", "flowstate": True, "direction_lock": direction_lock,
                                 "accessory": accessory, "sdk_files": sdk_files})
    try:
        cached = cache.get(key)
    except CacheError:
        cached = None
    receipt = cached[0].get("receipt") if cached and cached[1] is not None else None
    # A cached master is reused only with a receipt carrying the accessory
    # evidence of this mode (a concrete 0..20 code; never -1, 100, out of
    # range, bool or an older receipt without it).
    hot = (isinstance(receipt, dict) and receipt.get("sdk_version") == SDK_VERSION
           and receipt.get("kind") == "canonical" and receipt.get("flowstate") is True
           and receipt.get("direction_lock") is direction_lock
           and receipt.get("requested_accessory_mode") == accessory
           and receipt.get("accessory_source") == ("sdk-auto" if accessory == "auto" else "explicit")
           and type(receipt.get("accessory_type")) is int and receipt["accessory_type"] in ACCESSORY_DETERMINED
           and (accessory == "auto" or receipt["accessory_type"] == int(ACCESSORY_CODES[accessory])))
    estimated_bytes = _estimate_master_bytes(expected.frame_count, expected.fps, bitrate,
                                             expected.audio_bounds is not None)
    duration_s = float(Fraction(expected.frame_count) / expected.fps)
    proxy_each = estimate_proxy_bytes(expected.frame_count) if build_proxy else 0  # temporary + published copies
    try:  # A hot cache already holds the real master: budget its measured size, not the estimate.
        cached_bytes = cached[1].stat().st_size if hot else None
    except OSError:
        cached_bytes = None
    # Hint only (see _io_floor); the real deadline and disk checks are the gates.
    measured_bytes_per_s, io_floor_s = _io_floor(source_bytes, estimated_bytes, hash_elapsed)

    def preflight(hot: bool, proxy_needed: bool) -> dict:
        """Budget cache/output disks per volume (same volume summed once) and refuse early."""
        measured = hot and cached_bytes is not None
        master_bytes = cached_bytes if measured else estimated_bytes
        proxy_bytes = 2 * proxy_each if proxy_needed else 0
        budget = {"master_bytes": master_bytes,
                  "master_bytes_basis": "cached payload size" if measured else "frames/fps/bitrate + audio allowance + container overhead",
                  "cache_required_bytes": proxy_bytes + (SLACK_BYTES if hot else 3 * estimated_bytes + SLACK_BYTES),
                  "cache_breakdown": {"master_copies": 0 if hot else 3 * estimated_bytes,
                                      "proxy_temp_and_published": proxy_bytes, "slack": SLACK_BYTES},
                  "output_required_bytes": 0 if output_path is None else master_bytes + SLACK_BYTES}
        volumes: dict[int, dict] = {}

        def require_space(directory: Path, needed: int) -> None:
            existing = directory
            while not existing.exists() and existing.parent != existing:
                existing = existing.parent
            entry = volumes.setdefault(os.stat(existing).st_dev,
                                       {"free_bytes": shutil.disk_usage(existing).free, "required_bytes": 0})
            entry["required_bytes"] += needed

        require_space(cache.root, budget["cache_required_bytes"])
        if output_path is not None:
            require_space(output_path.parent, budget["output_required_bytes"])
        plan = {**budget, "hot_cache": hot,
                "proxy": {"planned": build_proxy, "needed": proxy_needed, "estimated_bytes_each": proxy_each if proxy_needed else 0,
                          "basis": "0.2 bit/pixel at 960x480 + 1% container + 1 MiB (no audio)" if proxy_needed else "already cached"},
                "measured_read_bytes_per_s": None if measured_bytes_per_s is None else round(measured_bytes_per_s),
                "time_hint": _time_hint(duration_s, hot=hot, proxy_needed=proxy_needed, io_floor_s=io_floor_s,
                                        remaining_s=remaining()),
                "volumes": {str(volume): dict(entry) for volume, entry in volumes.items()}, "sdk_help": sdk_help}
        for volume, entry in volumes.items():
            if entry["required_bytes"] > entry["free_bytes"]:
                raise X6ImportError(f"insufficient free space on volume {volume}: need {entry['required_bytes']} bytes "
                                    f"({'hot' if hot else 'cold'} cache + output budgets), have {entry['free_bytes']}")
        return plan

    def announce(plan: dict) -> dict:
        if report is not None:
            report(plan)
        return plan

    if hot:
        cached_meta, master = cached
        try:
            result = _validate_master(master, expected, width, tools, remaining, cancel_event)
        except MissingColorInfoError as exc:
            raise ProbeIncompleteError("missing master colour information。未读全母版色彩信息，请重试") from exc
        except (X6ImportError, ArtifactValidationError, InvalidMediaError, UnsupportedSourceError):
            remaining()  # Cancellation or expiry must not restart the SDK.
        except (ProbeCancelledError, ProbeTimeoutError, ProbeIncompleteError):
            raise
        except ProbeError as exc:
            # A failed probe alone cannot establish that the cached input is bad.
            raise ProbeIncompleteError("master probe failed。无法确认母版，请检查工具与读取权限后重试") from exc
        else:
            # The proxy need follows the real cache: a validated hot master may already have one.
            plan = preflight(True, build_proxy and not proxy_is_cached(
                replace(result, stabilization_provenance=STABILIZATION), identity, cache))
            check_inputs()
            return (replace(result, stabilization_provenance=STABILIZATION),
                    {**receipt, "cache_hit": True, "plan": announce(plan)})
    plan = announce(preflight(False, build_proxy))  # The cold run writes the master copies after all.
    with tempfile.TemporaryDirectory(prefix="x6-tmp-", dir=cache.root) as directory:
        folder = Path(directory)
        master, log = folder / "master.mp4", folder / "sdk.log"
        stdout, stderr = folder / "stdout.log", folder / "stderr.log"
        argv = [str(executable), "-inputs", str(path), "-output", str(master),
                "-model_root_dir", str(model_root) + os.sep, "-output_size", f"{width}x{width // 2}",
                "-bitrate", str(bitrate), "-stitch_type", "optflow", "-enable_flowstate",
                "-camera_accessory_type", ACCESSORY_CODES[accessory],
                "--log_level", "verbose", "--log_file", str(log)]
        if width > 4096:
            argv.append("-enable_h265_encoder")
        if direction_lock:
            argv.append("-enable_directionlock")
        with stdout.open("wb") as out, stderr.open("wb") as err:
            process = run_bounded(argv, timeout_s=remaining(), cancel_event=cancel_event,
                                  cwd=directory, stdout_file=out, stderr_file=err)
        remaining()
        if process.returncode != 0 or process.cancelled or process.timed_out or not process.pipes_drained:
            raise X6ImportError("Media SDK process did not exit successfully")

        def logs():
            for logfile in (stdout, stderr, log):
                if logfile.is_file():
                    with logfile.open("r", encoding="utf-8", errors="replace") as stream:
                        for line in stream:
                            remaining()
                            yield line

        with closing(logs()) as lines:
            receipt = _sdk_report(lines, direction_lock=direction_lock, source_bits=expected.color.bit_depth, width=width,
                                  accessory=accessory)
        verified = _validate_master(master, expected, width, tools, remaining, cancel_event, strip_sdk_tail=True)
        prepared_master = Path(verified.path)
        receipt.update(kind="canonical", original_display_start=frac_str(expected.first_time),
                       fps=frac_str(expected.fps), frame_count=expected.frame_count,
                       requested_accessory_mode=accessory,
                       stripped_trailing_frame=prepared_master != master, master_bytes=estimated_bytes, sdk_help=sdk_help)
        check_inputs()
        prepared = cache.put_atomic(key, {"receipt": receipt}, lambda tmp: copy_file_checked(prepared_master, tmp, remaining),
                                    validator=lambda _: remaining())
        if prepared is None:
            raise X6ImportError("could not publish the stitched master cache payload")
    # The cache payload is the byte-for-byte copy of the validated candidate.
    return replace(verified, path=str(prepared.resolve()), stabilization_provenance=STABILIZATION), {
        **receipt, "cache_hit": False, "plan": plan,
    }
