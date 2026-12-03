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

from vibecut.core.cache import Cache, CacheError, normalized_key
from vibecut.core.contracts import ColorContract, MediaSource, frac_str, parse_frac
from vibecut.core.proc import run_bounded
from vibecut.media.probe import (
    ArtifactValidationError, ProbeError, UnsupportedSourceError,
    _check_color, _ffprobe_json, _verify_cfr, _video_packet_pts, content_fingerprint, probe_source,
)


SDK_VERSION = "3.1.5"
STABILIZATION = "insta360-flowstate"


class X6ImportError(RuntimeError):
    pass


@dataclass(frozen=True)
class _Input:
    fps: Fraction
    frame_count: int
    first_time: Fraction
    audio_bounds: tuple[Fraction, Fraction] | None
    color: ColorContract


def _audio_bounds(streams, video_start):
    audio = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if not audio:
        return None
    if len(audio) != 1:
        raise X6ImportError("X6 import requires at most one audio track")
    try:
        base = parse_frac(audio[0]["time_base"])
        start = int(audio[0]["start_pts"]) * base - video_start
        duration = int(audio[0]["duration_ts"]) * base
    except (KeyError, TypeError, ValueError) as exc:
        raise X6ImportError("X6 audio requires a usable presentation start and duration") from exc
    if base <= 0 or duration <= 0:
        raise X6ImportError("X6 audio duration must be positive")
    return start, start + duration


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
    streams = data.get("streams", ())
    videos = [s for s in streams if s.get("codec_type") == "video"
              and not s.get("disposition", {}).get("attached_pic")]
    if len(videos) != 2 or not {"mp4", "mov"}.intersection(data.get("format", {}).get("format_name", "").split(",")):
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


def _sdk_report(lines, *, direction_lock: bool, source_bits: int, width: int) -> dict:
    """Parse the actual MediaSDKTest 3.1.5 completion and feature output."""
    camera = gyro = finished = ended = False
    features = {}
    summary = None
    for line in lines:
        line = line.strip()
        if line.lower().startswith("error:"):
            raise X6ImportError("Media SDK reported a stitching error")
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
            "source_bit_depth": source_bits, "master_bit_depth": 8}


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
    if sample.returncode != 0 or sample.stderr_tail or not sample.pipes_drained:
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
    source = probe_source(path, tools, declared_projection="equirect", timeout_s=remaining(),
                          cancel_event=cancel_event)
    video = source.video
    if (video.width, video.height, video.fps, source.color.bit_depth) != (
        width, width // 2, expected.fps, 8
    ):
        raise X6ImportError("stitched master failed source shape, CFR or bit-depth verification")
    if video.codec != ("hevc" if width > 4096 else "h264"):
        raise X6ImportError("SDK output codec differs from the requested codec")
    if strip_sdk_tail and video.nb_frames == expected.frame_count + 1:
        trimmed = _remove_sdk_tail(path, video, tools, remaining, cancel_event)
        verified = _validate_master(trimmed, expected, width, tools, remaining, cancel_event)
        if verified.video.start_pts * verified.video.time_base != video.start_pts * video.time_base:
            raise X6ImportError("trimming the repeated SDK frame changed the video start")
        return verified
    if video.nb_frames != expected.frame_count:
        raise X6ImportError("stitched master frame count differs from the original")
    if bool(source.audio) != (expected.audio_bounds is not None):
        raise X6ImportError("stitched master did not preserve audio presence")
    if expected.audio_bounds is not None:
        metadata = _ffprobe_json(tools, path, ["-select_streams", "a", "-show_streams"],
                                 timeout_s=remaining(), cancel_event=cancel_event)
        audio = _audio_bounds(metadata.get("streams", ()), video.start_pts * video.time_base)
        if audio is None or any(abs(actual - wanted) > Fraction(2, 25)
                                for actual, wanted in zip(audio, expected.audio_bounds)):
            raise X6ImportError("stitched master audio start or end differs by more than 80 ms")
    decode = tools.run(tools.ffmpeg_argv("-xerror", "-err_detect", "explode", "-i", str(path), "-f", "null", "-"),
                       timeout_s=remaining(), cancel_event=cancel_event)
    remaining()
    if decode.returncode != 0 or decode.stderr_tail or not decode.pipes_drained:
        raise X6ImportError("stitched master could not be completely decoded")
    return source


def ensure_x6_master(
    path: Path, executable: Path, model_root: Path, tools, cache: Cache, *,
    width: int = 3840, bitrate: int = 24_000_000, direction_lock: bool = False,
    accessory: str = "auto",
    timeout_s: float = 1800, cancel_event=None,
) -> tuple[MediaSource, dict]:
    """Prepare one content-bound, validated master in the project cache."""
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
    accessory_codes = {"auto": "-1", "bare": "0"}  # Media SDK CameraAccessoryType.
    if accessory not in accessory_codes:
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
        if content_fingerprint(path) != fingerprint:
            raise X6ImportError("X6 original changed during normalization")
        if _sdk_files(executable, model_root) != sdk_files:
            raise X6ImportError("Media SDK or its models changed during normalization")
        remaining()

    remaining()
    fingerprint = content_fingerprint(path)
    sdk_files = _sdk_files(executable, model_root)
    try:
        expected = _raw_input(path, tools, remaining, cancel_event)
    except (KeyError, TypeError, OverflowError) as exc:
        raise X6ImportError("missing or malformed X6 track metadata") from exc
    cache.root.mkdir(parents=True, exist_ok=True)
    version = run_bounded((str(executable), "-help"), timeout_s=min(15, remaining()),
                          cancel_event=cancel_event, cwd=str(cache.root))
    remaining()
    if (version.timed_out or version.cancelled or not version.pipes_drained
            or not re.search(rb"(?m)^SDK version: 3\.1\.5\s*$", version.stdout_tail)):
        raise X6ImportError("the verified MediaSDKTest interface is version 3.1.5")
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
    if cached and cached[1] is not None:
        cached_meta, master = cached
        receipt = cached_meta.get("receipt")
        if (isinstance(receipt, dict) and receipt.get("sdk_version") == SDK_VERSION
                and receipt.get("kind") == "canonical" and receipt.get("flowstate") is True
                and receipt.get("direction_lock") is direction_lock
                and receipt.get("requested_accessory_mode") == accessory):
            try:
                result = _validate_master(master, expected, width, tools, remaining, cancel_event)
            except (X6ImportError, ArtifactValidationError, ProbeError, UnsupportedSourceError):
                remaining()  # Cancellation or expiry must not restart the SDK.
            else:
                check_inputs()
                return replace(result, stabilization_provenance=STABILIZATION), {**receipt, "cache_hit": True}

    estimated = Fraction(expected.frame_count, expected.fps) * bitrate / 8
    if shutil.disk_usage(cache.root).free < 3 * estimated + 64 * 1024**2:
        raise X6ImportError("insufficient free space for the stitched master and verification")
    with tempfile.TemporaryDirectory(prefix="x6-tmp-", dir=cache.root) as directory:
        folder = Path(directory)
        master, log = folder / "master.mp4", folder / "sdk.log"
        stdout, stderr = folder / "stdout.log", folder / "stderr.log"
        argv = [str(executable), "-inputs", str(path), "-output", str(master),
                "-model_root_dir", str(model_root) + os.sep, "-output_size", f"{width}x{width // 2}",
                "-bitrate", str(bitrate), "-stitch_type", "optflow", "-enable_flowstate",
                "-camera_accessory_type", accessory_codes[accessory],
                "--log_level", "info", "--log_file", str(log)]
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
            receipt = _sdk_report(lines, direction_lock=direction_lock, source_bits=expected.color.bit_depth, width=width)
        verified = _validate_master(master, expected, width, tools, remaining, cancel_event, strip_sdk_tail=True)
        prepared_master = Path(verified.path)
        receipt.update(kind="canonical", original_display_start=frac_str(expected.first_time),
                       fps=frac_str(expected.fps), frame_count=expected.frame_count,
                       requested_accessory_mode=accessory,
                       stripped_trailing_frame=prepared_master != master)
        check_inputs()
        prepared = cache.put_atomic(key, {"receipt": receipt}, lambda tmp: shutil.copyfile(prepared_master, tmp),
                                    validator=lambda _: remaining())
        if prepared is None:
            raise X6ImportError("could not publish the stitched master cache payload")
    # The cache payload is the byte-for-byte copy of the validated candidate.
    return replace(verified, path=str(prepared.resolve()), stabilization_provenance=STABILIZATION), {
        **receipt, "cache_hit": False,
    }
