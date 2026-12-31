"""Bounded ffmpeg extraction from the canonical panorama asset.

Two extractors:
  * a full-span cheap luma stream (gray, tiny, fps-filtered) for the
    prompt-independent scene/motion/quality features;
  * one small perspective JPEG per (sample time, view) using the frozen
    ``v360`` mapping from ``core.geometry`` (canonical semantics).

All ffmpeg runs go through the repo's bounded process runner (argv direct,
timeout + cancellation, no shell). The decoder's temporary gray file is
owned by the context that consumes its frames.
"""

from __future__ import annotations

import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Optional

from vibecut.analysis.errors import ExtractionError, ModelCancelledError
from vibecut.analysis.views import ViewSpec
from vibecut.core.contracts import NormalizedAsset
from vibecut.core.proc import DEFAULT_TAIL_LIMIT
from vibecut.media.ffmpeg import complete_diagnostics

_THUMB_WIDTH = 192
_THUMB_HEIGHT = 96


def _require_ffmpeg_ok(res, what: str, *, limit: int = DEFAULT_TAIL_LIMIT, failure_code: str = "error") -> None:
    if res.cancelled:
        # user cancellation during ffmpeg is a cancellation, not a failure
        raise ModelCancelledError(f"{what} cancelled")
    if res.timed_out:
        raise ExtractionError(f"{what} timed out", code="timeout")
    if not complete_diagnostics(res, limit=limit):
        raise ExtractionError(f"{what}: incomplete FFmpeg diagnostics")
    tail = res.stderr_tail.decode("utf-8", "replace").strip()[-300:]
    if res.returncode != 0 or tail:
        raise ExtractionError(f"{what} failed rc={res.returncode}: {tail}", code=failure_code)


@contextmanager
def extract_gray_stream(
    tools,
    media_path: str,
    *,
    fps: Fraction,
    cancel_event: Optional[threading.Event],
    timeout_s: float = 300.0,
) -> Iterator[tuple[Iterator[bytes], int, int]]:
    """Yield complete frames only after the decoder has exited successfully."""
    fps = Fraction(fps)
    if fps <= 0:
        raise ExtractionError("cheap fps must be positive")
    argv = tools.ffmpeg_argv(
        "-i", str(media_path), "-map", "0:v:0", "-an",
        "-vf", f"fps={fps.numerator}/{fps.denominator},scale={_THUMB_WIDTH}:{_THUMB_HEIGHT},format=gray",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    )
    from vibecut.core.proc import run_bounded

    with tempfile.TemporaryFile() as fh:
        res = run_bounded(argv, timeout_s=timeout_s, cancel_event=cancel_event, stdout_file=fh)
        _require_ffmpeg_ok(res, "gray stream extraction", failure_code="asset-decode")
        size = fh.seek(0, 2)
        frame_size = _THUMB_WIDTH * _THUMB_HEIGHT
        if size % frame_size:
            raise ExtractionError(f"gray stream size {size} not a frame multiple")
        fh.seek(0)

        def frames() -> Iterator[bytes]:
            for _ in range(size // frame_size):
                if cancel_event is not None and cancel_event.is_set():
                    raise ModelCancelledError("gray stream processing cancelled", stage="cheap-features")
                frame = fh.read(frame_size)
                if len(frame) != frame_size:
                    raise ExtractionError("short read from gray stream")
                yield frame

        yield frames(), _THUMB_WIDTH, _THUMB_HEIGHT


@dataclass(frozen=True)
class AssetTiming:
    first_pts: int
    time_base: Fraction
    timeline_origin: Fraction
    fps: Fraction


def probe_asset_timing(tools, media_path, *, expected_fps, expected_frames, cancel_event=None,
                       timeout_s=30.0, proxy: NormalizedAsset | None = None):
    """Check normalized geometry and packet timing without decoding the full panorama."""
    from vibecut.media.probe import (
        _probe_rendered_video, _video_packet_pts, _verify_cfr, ArtifactValidationError, ProbeError, UnsupportedSourceError,
        ProbeCancelledError, ProbeIncompleteError, ProbeTimeoutError,
    )
    deadline = time.monotonic() + timeout_s
    def remaining():
        if cancel_event is not None and cancel_event.is_set():
            raise ProbeCancelledError("analysis asset probe cancelled")
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise ProbeTimeoutError("analysis asset probe timed out")
        return budget
    try:
        data, video = _probe_rendered_video(
            Path(media_path), tools, timeout_s=remaining(), cancel_event=cancel_event, video_only=True,
        )
        if int(video["width"]) != 2 * int(video["height"]):
            raise ArtifactValidationError("expected a 2:1 panorama")
        if proxy is not None:
            from vibecut.media.proxy import registered_proxy_size

            if (video["width"], video["height"]) != registered_proxy_size(Path(media_path), proxy):
                raise ArtifactValidationError("proxy display size disagrees with its recorded dimensions")
        time_base = Fraction(video["time_base"])
        pts = _video_packet_pts(tools, Path(media_path), int(video["index"]),
                                timeout_s=remaining(), cancel_event=cancel_event)
        first, fps = _verify_cfr(pts, time_base, Fraction(video["avg_frame_rate"]),
                                 int(video["start_pts"]) if video.get("start_pts") is not None else None,
                                 cancel_event=cancel_event, timeout_s=remaining())
        if fps != expected_fps or len(pts) != expected_frames:
            raise ExtractionError("asset displayed packet timing disagrees with verified source")
        origin = Fraction(data.get("format", {}).get("start_time", str(first * time_base)))
        remaining()
        return AssetTiming(first, time_base, origin, fps)
    except ArtifactValidationError as exc:
        raise ExtractionError(
            f"全景代理或母版的登记、显示方向或比例有误，请核对原文件和制作记录（{exc}）",
            stage="asset-geometry",
        ) from exc
    except ProbeCancelledError as exc:
        raise ModelCancelledError("analysis asset timing probe cancelled", stage="asset-timing") from exc
    except ProbeTimeoutError as exc:
        raise ExtractionError("analysis asset timing probe timed out", stage="asset-timing", code="timeout") from exc
    except ProbeIncompleteError as exc:
        raise ExtractionError(str(exc), stage="asset-geometry", code="incomplete") from exc
    except (ProbeError, UnsupportedSourceError, KeyError, ValueError, ZeroDivisionError) as exc:
        raise ExtractionError("cannot verify analysis asset displayed timing") from exc


def _display_pts(timing: AssetTiming, t_rel: Fraction) -> int:
    ticks = Fraction(t_rel) / timing.time_base
    if t_rel < 0 or ticks.denominator != 1 or (t_rel * timing.fps).denominator != 1:
        raise ExtractionError("image time is not a verified displayed frame")
    return timing.first_pts + int(ticks)


def _project(tools, media_path, timing, pts, views, cancel_event, timeout_s, *,
             output: Path | None = None, tail_limit: int = DEFAULT_TAIL_LIMIT):
    from subprocess import TimeoutExpired

    from vibecut.core.contracts import CameraView
    from vibecut.core.geometry import v360_filter
    from vibecut.core.proc import ProcessError

    tb = timing.time_base
    seek = max(0, int(pts * tb - timing.timeline_origin) - 1)
    args = [
        "-n", "-xerror", "-abort_on", "empty_output_stream", "-filter_threads", "1",
        "-copyts", "-ss", str(seek), "-i", str(media_path), "-an",
    ]
    for index, view in enumerate(views):
        camera = CameraView(view.yaw_deg, view.pitch_deg, view.roll_deg, view.h_fov_deg)
        vf = (f"settb=expr={tb.numerator}/{tb.denominator},trim=start_pts={pts}:end_pts={pts + 1},"
              + v360_filter(camera, view.width, view.height))
        # Select by the original displayed PTS first. Give each AVI stream
        # a zero origin so a late sample cannot induce empty padding frames.
        args.extend(["-map", "0:v:0"])
        if output is None:
            args.extend([f"-filter:v:{index}", vf + ",setpts=PTS-STARTPTS"])
        else:
            args.extend(["-vf", vf])
    args.extend(["-frames:v", "1", "-fps_mode", "passthrough", "-q:v", "4"])
    if output is None:
        args.extend(["-c:v", "mjpeg", "-f", "avi", "pipe:1"])
    else:
        args.append(str(output))
    options = {"tail_limit": tail_limit} if output is None else {}
    try:
        res = tools.run(tools.ffmpeg_argv(*args), timeout_s=timeout_s, cancel_event=cancel_event, **options)
    except (OSError, ProcessError, TimeoutExpired) as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise ModelCancelledError("perspective extraction cancelled", stage="extraction") from exc
        if isinstance(exc, TimeoutExpired):
            raise ExtractionError("perspective extraction timed out", code="timeout") from exc
        raise ExtractionError(f"perspective extraction failed: {exc}") from exc
    if cancel_event is not None and cancel_event.is_set():
        raise ModelCancelledError("perspective extraction cancelled", stage="extraction")
    _require_ffmpeg_ok(res, f"perspective extraction at PTS {pts}", limit=tail_limit, failure_code="asset-decode")
    return res.stdout_tail if output is None else None


def extract_perspective_jpeg(
    tools,
    media_path: str,
    t_rel: Fraction,
    view: ViewSpec,
    out_dir: Path,
    *,
    cancel_event: Optional[threading.Event],
    timing: AssetTiming,
    timeout_s: float = 120.0,
) -> Path:
    """One perspective JPEG for (time, view) via the frozen v360 mapping."""
    pts = _display_pts(timing, t_rel)
    safe_view = "".join(c if c.isalnum() or c in "+-._" else "_" for c in view.view_id)
    out = out_dir / f"pts{pts}_v{safe_view}.jpg"
    _project(tools, media_path, timing, pts, (view,), cancel_event, timeout_s, output=out)
    if not out.is_file() or not out.stat().st_size:
        raise ExtractionError("perspective jpeg missing or empty")
    return out


# Limit simultaneous v360 projection maps to the standard eight views.
# A larger individual view still works, in a process of its own.
_MAX_BATCH_PIXELS = 8 * 768 * 432


def extract_perspective_batch(
    tools, media_path: str, t_rel: Fraction, views: tuple[ViewSpec, ...], *,
    cancel_event: Optional[threading.Event], timing: AssetTiming,
    timeout_s: float = 120.0, max_input_bytes: int | None = None,
) -> tuple[bytes, ...]:
    """Read exactly one observation request, in order, or return no images."""
    from vibecut.analysis.errors import BudgetExhaustedError
    from vibecut.analysis.view_packets import read_views

    deadline = time.monotonic() + timeout_s

    def remaining():
        if cancel_event is not None and cancel_event.is_set():
            raise ModelCancelledError("perspective extraction cancelled", stage="extraction")
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise ExtractionError("perspective extraction timed out", code="timeout")
        return budget

    if not 1 <= len(views) <= 8:
        raise ExtractionError("expected one observation batch of 1 to 8 views")
    pts = _display_pts(timing, t_rel)
    remaining()
    images = []
    encoded_bytes = 0
    while len(images) < len(views):
        start = len(images)
        stop = start + 1
        pixels = views[start].width * views[start].height
        while stop < len(views):
            pixels += views[stop].width * views[stop].height
            if pixels > _MAX_BATCH_PIXELS:
                break
            stop += 1
        group = views[start:stop]
        # Base64 needs four bytes for each three-byte block. Allow a
        # separate 64 KiB for at most eight stream headers and padding.
        available = (max_input_bytes if max_input_bytes is not None else 64_000_000) - encoded_bytes
        if available < 4:
            raise BudgetExhaustedError("request exceeds image/input-byte budget")
        limit = 65536 + 3 * (min(available, 64_000_000) // 4)
        data = _project(tools, media_path, timing, pts, group, cancel_event, remaining(), tail_limit=limit)
        remaining()
        # A saturated tail may already have lost its prefix.
        if len(data) >= limit:
            raise BudgetExhaustedError("request exceeds image/input-byte budget")
        for image in read_views(data, group, check=remaining):
            remaining()
            encoded_bytes += 4 * ((len(image) + 2) // 3)
            if max_input_bytes is not None and encoded_bytes > max_input_bytes:
                raise BudgetExhaustedError("request exceeds image/input-byte budget")
            images.append(image)
    remaining()
    return tuple(images)
