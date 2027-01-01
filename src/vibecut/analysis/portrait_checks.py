"""Inspect only a new portrait draft, on the exact output frame grid."""

from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from subprocess import TimeoutExpired

from vibecut.analysis.errors import ExtractionError, ModelCancelledError
from vibecut.analysis.extract import _require_ffmpeg_ok
from vibecut.analysis.portrait import SIDE, checked_side_proposal, motion_proposal
from vibecut.analysis.views import default_view_set
from vibecut.core.geometry import v360_filter
from vibecut.core.proc import ProcessError, run_bounded

_MAX_BYTES = 64 * 1024**2


def portrait_camera(source, clip, fps, tools, inputs, *, mode, deadline, cancel_event):
    """Return a held camera and its reason, without changing the saved shot."""
    from vibecut.render.dynamic import _video_sampling

    def remaining():
        if cancel_event is not None and cancel_event.is_set():
            raise ModelCancelledError("portrait framing cancelled")
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise ExtractionError("portrait framing timed out", code="timeout")
        return budget

    remaining()
    path = clip.path
    centre = path.evaluate(clip.cut_in_rel)
    if (path.camera.provenance != "derived" or path.aspect != "9:16" or clip.sampling_window
            or path.cuts or any(camera != centre for _, camera in path.camera.keys)):
        return centre, "locked"
    if source.source_id != clip.source_id or mode not in ("center", "wide", "auto", "motion"):
        raise ValueError("invalid portrait framing request")
    if mode == "center":
        return centre, mode

    # Only a known automatic view can supply the original landscape extent.
    view = next((v for v in default_view_set()
                 if (v.yaw_deg, v.pitch_deg, v.roll_deg, v.vfov_deg())
                 == (centre.yaw_deg, centre.pitch_deg, centre.roll_deg, centre.h_fov_deg)), None)
    if view is None:
        return centre, "locked"
    landscape = replace(centre, h_fov_deg=view.h_fov_deg)
    if mode == "wide":
        return landscape, mode
    ticks = clip.duration_rel * fps
    size = 3 * SIDE**2 * ticks
    if ticks.denominator != 1 or ticks < 2 or size > _MAX_BYTES:
        return centre, "limit"

    frames = int(ticks)
    start, stop = source.cut_window_absolute(clip.cut_in_rel, clip.cut_out_rel)
    seek = int(start - source.timeline_origin) - 1
    timing = _video_sampling(source, clip, start, stop, fps)
    depth = source.color.bit_depth

    def project(camera, width, height, *, statistics):
        projection = v360_filter(camera, width, height) + ":rorder=ypr:reset_rot=1"
        vf = f"{timing},trim=end_frame={frames},{projection}"
        if statistics:
            fmt = "yuv420p10le" if depth == 10 else "yuv420p"
            vf += f",format={fmt},metadata=mode=delete,signalstats,metadata=mode=print:file=-"
        elif depth == 10:
            # Direct 10→8-bit conversion dithers even constant chroma. Truncate
            # the small proposal only. Both full crop checks retain all 10 bits.
            truncate = "floor(val/4)*4"
            vf += f",format=yuv444p10le,lutyuv=y={truncate}:u={truncate}:v={truncate},format=yuv444p"
        else:
            vf += ",format=yuv444p"
        argv = tools.ffmpeg_argv(
            "-xerror", "-err_detect", "explode", "-filter_threads", "1", "-copyts",
            *(("-ss", str(seek)) if seek > 0 else ()),
            "-i", "fd:", "-map", f"0:{source.video.index}", "-an", "-vf", vf,
            "-frames:v", str(frames), "-fps_mode", "passthrough", "-f",
            "null" if statistics else "rawvideo", "-",
        )
        remaining()
        media = inputs.rewind(source.path)
        with tempfile.TemporaryFile() as stream:
            try:
                result = run_bounded(argv, stdin_file=media, stdout_file=stream,
                                     timeout_s=remaining(), cancel_event=cancel_event)
            except (OSError, ProcessError, TimeoutExpired) as exc:
                remaining()
                raise ExtractionError(f"portrait framing failed: {exc}") from exc
            remaining()
            _require_ffmpeg_ok(result, "portrait framing")
            count = stream.seek(0, 2)
            valid = 0 < count <= 4096 * frames if statistics else count == size
            if not valid:
                raise ExtractionError("unexpected portrait measurement size")
            stream.seek(0)
            payload = stream.read(count)
            if len(payload) != count:
                raise ExtractionError("incomplete portrait measurement")
            return payload

    data = project(landscape, SIDE, SIDE, statistics=False)
    side = checked_side_proposal(view, data, frames=frames, depth=depth,
                                 read=lambda w, h: project(centre, w, h, statistics=True))
    remaining()
    if side is not None:
        return side, "side"
    if mode == "motion":
        wider = motion_proposal(view, data, frames=frames)
        remaining()
        if wider is not None:
            return wider, "motion"
    return centre, "unchanged"


def frame_portrait(plan, sources, tools, inputs, *, mode, timeout_s, cancel_event):
    """Replace only eligible held cameras, never the shot's source, keys or timing."""
    if plan.aspect != "9:16" or mode not in ("auto", "center", "wide", "motion"):
        raise ValueError("invalid portrait framing request")
    deadline = time.monotonic() + timeout_s
    clips = []
    reasons = []
    for clip in plan.clips:
        camera, reason = portrait_camera(sources[clip.source_id], clip, plan.project_fps, tools, inputs,
                                         mode=mode, deadline=deadline, cancel_event=cancel_event)
        if reason in ("side", "wide", "motion"):
            path = clip.path
            keys = tuple((t, camera) for t, _ in path.camera.keys)
            clip = replace(clip, path=replace(path, camera=replace(path.camera, keys=keys)))
        clips.append(clip)
        reasons.append(reason)
    result = replace(plan, clips=tuple(clips))
    result.validate_sources(sources)
    inputs.verify()
    return result, tuple(reasons)
