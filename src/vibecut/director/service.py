"""Decode a bounded single-shot perspective on the verified display timeline."""

from __future__ import annotations

import math
import re
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path

from vibecut.analysis.errors import AnalysisError
from vibecut.analysis.extract import probe_asset_timing
from vibecut.analysis.views import ViewSpec
from vibecut.core.contracts import CameraView, MediaSource, NormalizedAsset
from vibecut.core.geometry import v360_filter
from vibecut.core.proc import run_bounded
from vibecut.director.tracker import TrackPoint, track_view
from vibecut.media.probe import content_fingerprint

MAX_SHOT = Fraction(30)
TRACK_WIDTH = 192
TRACK_HEIGHT = 108


def track_subject(
    source: MediaSource,
    asset: NormalizedAsset,
    tools,
    *,
    start: Fraction,
    end: Fraction,
    view: ViewSpec,
    seed_bbox: tuple[float, float, float, float],
    tracking_method: str = "template",
    cancel_event: threading.Event | None = None,
    timeout_s: float = 90,
) -> tuple[TrackPoint, ...]:
    """Track one verified seed at a shot's first displayed frame."""
    fps = source.video.fps
    frame_count = source.video.nb_frames
    if source.vfr or not frame_count:
        raise ValueError("tracking requires a verified CFR source")
    if asset.source_id != source.source_id or asset.kind not in ("canonical", "proxy"):
        raise ValueError("tracking asset must be a canonical panorama bound to the source")
    if asset.time_map.asset_start_source_rel != 0 or asset.time_map.fps != fps:
        raise ValueError("tracking asset and source frame grids disagree")
    if not isinstance(start, Fraction) or not isinstance(end, Fraction) or (
        not 0 <= start < end <= Fraction(frame_count) / fps
        or end - start > MAX_SHOT
        or (start * fps).denominator != 1
    ):
        raise ValueError("shot must be within the source, <=30 s, and start on a verified display frame")
    if not (math.isfinite(timeout_s) and timeout_s > 0):
        raise ValueError("tracking timeout must be finite and positive")
    if not all(math.isfinite(angle) for angle in (view.yaw_deg, view.pitch_deg, view.roll_deg)) or abs(view.pitch_deg) > 90:
        raise ValueError("tracking view angles must be finite with pitch within [-90, 90]")
    if view.width * TRACK_HEIGHT != view.height * TRACK_WIDTH or view.width > 256 or view.height > 256:
        raise ValueError("tracking view must be 16:9 and at most 256x256")
    deadline = time.monotonic() + timeout_s
    if tracking_method == "template":
        tracker = track_view
    elif tracking_method == "optical-flow":
        from vibecut.director.optical_flow import load_tracker

        tracker = load_tracker()
    else:
        raise ValueError(f"unknown tracking method: {tracking_method}")

    def remaining() -> float:
        if cancel_event is not None and cancel_event.is_set():
            raise AnalysisError("tracking cancelled", stage="director", code="cancelled")
        result = deadline - time.monotonic()
        if result <= 0:
            raise AnalysisError("tracking timed out", stage="director", code="timeout")
        return result

    fingerprint = source.content_fingerprint
    if content_fingerprint(Path(source.path), check=remaining) != fingerprint:
        raise AnalysisError("source content changed since ingest", stage="director", code="source-changed")
    timing = probe_asset_timing(tools, asset.path, expected_fps=fps, expected_frames=frame_count,
                                proxy_id=asset.asset_id if asset.kind == "proxy" else None,
                                timeout_s=min(30, remaining()), cancel_event=cancel_event)
    ticks = (1 / fps) / timing.time_base
    first = timing.first_pts + int(start * fps) * int(ticks)
    stop = timing.first_pts + math.ceil(end * fps) * int(ticks)
    stride = max(1, math.ceil(fps / 12))
    expected_pts = tuple(range(first, stop, stride * int(ticks)))
    seek = max(0, int(first * timing.time_base - timing.timeline_origin) - 1)
    projection = v360_filter(CameraView(view.yaw_deg, view.pitch_deg, view.roll_deg, view.h_fov_deg),
                             view.width, view.height)
    filters = (
        f"settb=expr={timing.time_base},trim=start_pts={first}:end_pts={stop},"
        f"select=not(mod(n\\,{stride})),{projection},format=gray,showinfo=checksum=0"
    )
    argv = tools.ffmpeg_argv("-loglevel", "info", "-nostats", "-xerror", "-err_detect", "explode",
                            "-filter_threads", "1", "-copyts", "-ss", str(seek), "-i", asset.path,
                            "-map", "0:v:0", "-an", "-vf", filters, "-fps_mode", "passthrough",
                            "-threads:v", "1", "-f", "rawvideo", "-")
    size = view.width * view.height
    with tempfile.TemporaryFile() as raw:
        res = run_bounded(argv, timeout_s=remaining(), cancel_event=cancel_event,
                          stdout_file=raw, tail_limit=256 * 1024)
        observed_pts = tuple(int(value) for value in re.findall(
            rb"\[Parsed_showinfo_\d+ @ [^\]]+\]\s+n:\s*\d+\s+pts:\s*(-?\d+)", res.stderr_tail
        ))
        remaining()
        if res.returncode != 0 or not res.pipes_drained or observed_pts != expected_pts or raw.tell() != len(expected_pts) * size:
            raise AnalysisError("tracking decode did not deliver the expected display frames",
                                stage="director", code="frame-timing")
        raw.seek(0)

        def frames():
            for pts in observed_pts:
                remaining()
                yield (pts - timing.first_pts) * timing.time_base, raw.read(size)

        result = tracker(view, frames(), seed_bbox)

    remaining()
    if content_fingerprint(Path(source.path), check=remaining) != fingerprint:
        raise AnalysisError("source changed during tracking", stage="director", code="source-changed")
    remaining()
    return result
