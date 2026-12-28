"""Conservative edge checks on newly proposed, single-observation shots.

A low-contrast scene is not necessarily blank. Use a sustained neutral
black run and a continuous, detailed interior, never a brightness score
for the subject. Neither the source nor any saved edit is changed.
"""

from __future__ import annotations

import math
import os
import tempfile
import time
from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
from subprocess import TimeoutExpired

from vibecut.analysis.cachekeys import cheap_features_key
from vibecut.analysis.errors import ExtractionError, ModelCancelledError, SourceUnavailableError
from vibecut.analysis.extract import AssetTiming, _require_ffmpeg_ok
from vibecut.analysis.frames import fit_frame_window
from vibecut.core.cache import CacheError
from vibecut.core.contracts import CameraView
from vibecut.core.geometry import v360_filter

_MAX_WINDOWS = 10
_MAX_FRAMES = 4800
_MAX_WINDOW_FRAMES = 960
_SIZE = 160
_KIND = "local-view-edges-v3"
_KINDS = {None: (_KIND, "BD?"), "black": ("source-view-black-v3", "B?"),
          "detail": ("source-view-detail-v2", "D?")}


def _bounds(signal, left, right, anchor, sustained, minimum):
    """B is neutral black, D is shared detail, ? is inconclusive."""
    low, high = left, right
    while low < anchor and signal[low] == "B":
        low += 1
    while high > anchor + 1 and signal[high - 1] == "B":
        high -= 1
    if low - left < sustained:
        low = left
    if right - high < sustained:
        high = right
    if (low, high) == (left, right):
        return left, right
    if high - low < minimum or signal[low:high].strip("D"):
        return left, right

    # Only extend an unaffected edge, stopping on the first uncertainty.
    length = right - left
    if high == right:
        while high < len(signal) and high - low < length and signal[high] == "D":
            high += 1
    if low == left:
        while low and high - low < length and signal[low - 1] == "D":
            low -= 1
    return low, high


def _playable_edges(shot, begin, end, anchor, rate, project_fps, sustained):
    """Retain the observed picture even if it is the last before black."""
    if fit_frame_window(begin, end, project_fps, [anchor], rate) is not None:
        return begin, end

    # A slower project may need a fraction of a tick after the last
    # source frame. Give that tick room inside the original nomination,
    # keeping its length bounded and its last displayed picture nonblack.
    stop = anchor + math.ceil(rate / project_fps) / rate
    if not end < stop <= shot.end_rel or (stop - end) * rate >= sustained:
        return None
    start = max(begin, stop - (shot.end_rel - shot.start_rel))
    window = fit_frame_window(start, stop, project_fps, [anchor], rate)
    if window is not None and window[1] - 1 / project_fps < end:
        return start, stop
    return None


def refine_edges(added, observations, sampling, fps, min_take_s, read, *, project_fps=None):
    """Use the same limited set of windows on both cold and hot runs."""
    fps = Fraction(fps)
    if project_fps is None:
        project_fps = Fraction(30000, 1001)  # default for a new project
    times = sampling.times
    sustained = max(2, math.ceil(fps / 3))
    minimum = math.ceil(fps * max(1, min_take_s))
    views = {v.view_id: v for v in sampling.views if v.width * 9 == v.height * 16}
    clear = {(o.view_id, o.time_rel) for o in observations if o.quality in ("good", "acceptable")}
    adjusted = list(added)
    remaining = _MAX_FRAMES
    count = 0
    for i, shot in enumerate(added):
        if count >= _MAX_WINDOWS or remaining == 0:
            break
        a, b = shot.start_rel, shot.end_rel
        view = views.get(shot.view_id)
        if view is None or shot.origin != "coverage":
            continue
        # Skip checks that cannot possibly leave a complete take.
        if not minimum + sustained <= (b - a) * fps <= math.ceil(4 * fps):
            continue
        hits = [j for j, t in enumerate(times) if a <= t < b]
        if len(hits) != 1:
            continue
        j, = hits
        t = times[j]
        if (view.view_id, t) not in clear or any((s * fps).denominator != 1 for s in (a, b, t)):
            continue

        # Frame indices are relative to the verified first displayed PTS.
        # Do not borrow time from the neighbouring sample's half-interval.
        start = (times[j - 1] + t) / 2 if j else Fraction(0)
        end = (times[j + 1] + t) / 2 if j + 1 < len(times) else sampling.duration_s
        first = min(int(a * fps), math.ceil(max(start, a - 2) * fps))
        stop = max(int(b * fps), math.floor(min(end, b + 2) * fps))
        frames = stop - first
        if frames > min(_MAX_WINDOW_FRAMES, remaining):
            continue
        count += 1
        remaining -= frames
        signal = read(view, first, stop)
        left, right = int(a * fps) - first, int(b * fps) - first
        lo, hi = _bounds(signal, left, right, int(t * fps) - first, sustained, minimum)
        if (lo, hi) == (left, right):
            continue
        # Check the entire suspected black run BEFORE any extra display
        # time for the anchor. The final output tick may still precede a
        # picture nominally inside the padded interval.
        black = [(p, q) for p, q in ((left, lo), (hi, right)) if p < q]
        # Both the retained and the borrowed pictures need shared detail.
        # Charge the entire proposal even on cache hits or early vetoes.
        cost = hi - lo + sum(q - p for p, q in black)
        if cost > remaining:
            continue
        remaining -= cost
        if any(read(view, first + p, first + q, proof="black") != "B" * (q - p) for p, q in black):
            continue
        detail = read(view, first + lo, first + hi, proof="detail")
        # The original can veto a move or stop an extension earlier. It
        # cannot introduce detail beyond the checked proxy interval.
        verified = signal[:lo] + detail + signal[hi:]
        lo, hi = _bounds(verified, left, right, int(t * fps) - first, sustained, minimum)
        if (lo, hi) == (left, right):
            continue
        begin, end = (first + lo) / fps, (first + hi) / fps
        cut = _playable_edges(shot, begin, end, t, fps, project_fps, sustained)
        if cut is not None:
            adjusted[i] = replace(shot, start_rel=cut[0], end_rel=cut[1])
    return tuple(adjusted)


def _classify(frame: bytes) -> str:
    area = _SIZE * _SIZE
    y = frame[:area]
    low, high = min(y), max(y)
    # Limited-range black must actually be present. Protect dim
    # greys and even weakly tinted frames, also on a long dark edge.
    if low <= 16 <= high and high - low <= 2:
        # Conversion can round a row of even a neutral plane by one
        # code point. Allow sparse rounding, never a uniform colour cast.
        planes = (frame[area:area + area // 4], frame[area + area // 4:])
        if all(min(p) >= 126 and max(p) <= 130 and p.count(128) >= 0.95 * len(p) for p in planes):
            return "B"
    if high - low >= 24:
        # The shared centre is 9/16 of the square on both axes.
        margin = (_SIZE - _SIZE * 9 // 16) // 2
        centre = b"".join(y[i * _SIZE + margin:(i + 1) * _SIZE - margin]
                          for i in range(margin, _SIZE - margin))
        if max(centre) - min(centre) >= 24:
            return "D"
    return "?"


def _source_states(fh, begin, step, count, remaining, proof):
    """Read full-size black or shared preview detail at exact source times."""
    # The metadata filter is given a clean slate before signalstats. Reject
    # missing, duplicated or displaced pictures, even when all look black.
    if fh.seek(0, 2) > 4096 * count:
        raise ExtractionError("unexpected local source statistics")
    fh.seek(0)
    prefix, *blocks = fh.read().split(b"frame:")
    if prefix or len(blocks) != count:
        raise ExtractionError("local source does not match the verified frame count")
    states = []
    for i, block in enumerate(blocks):
        remaining()
        try:
            header, *rows = block.splitlines()
            number, _, pts = header.partition(b"pts:")
            if int(number) != i or int(pts.split()[0]) != begin + i * step:
                raise ExtractionError("local source does not match the verified timestamps")
            stats = dict(row.split(b"=", 1) for row in rows)
            if proof == "detail":
                span = int(stats[b"lavfi.signalstats.YMAX"]) - int(stats[b"lavfi.signalstats.YMIN"])
                states.append("D" if span >= 24 else "?")
                continue
            black = True
            for plane, neutral in ((b"Y", 16), (b"U", 128), (b"V", 128)):
                key = b"lavfi.signalstats." + plane
                low, high = int(stats[key + b"MIN"]), int(stats[key + b"MAX"])
                if not low <= neutral <= high or high - low > 2:
                    black = False
        except (KeyError, IndexError, ValueError) as exc:
            raise ExtractionError("invalid local source statistics") from exc
        states.append("B" if black else "?")
    return "".join(states)


def _decode(tools, path, timing, view, first, stop, remaining, cancel_event, source_index, proof, original):
    from vibecut.core.proc import ProcessError, run_bounded

    tb = timing.time_base
    begin = timing.first_pts + Fraction(first) / timing.fps / tb
    end = timing.first_pts + Fraction(stop) / timing.fps / tb
    if begin.denominator != 1 or end.denominator != 1:
        raise ExtractionError("local view is off the verified packet grid")
    camera = CameraView(view.yaw_deg, view.pitch_deg, view.roll_deg, view.h_fov_deg)
    vf = f"settb=expr={tb},trim=start_pts={int(begin)}:end_pts={int(end)},"
    if source_index is not None:
        if proof == "detail":
            # Intersect the two preview fields BEFORE any reduction. Leave
            # a four-pixel inset on all sides for interpolation at a border.
            vf += (v360_filter(camera, 640, 640)
                   + ",format=yuv420p,crop=352:352,scale=88:88:flags=area")
        else:
            # Empty must hold throughout both full-size output fields.
            vf += v360_filter(camera, 1920, 1920) + ",format=yuv420p"
        vf += ",metadata=mode=delete,signalstats,metadata=mode=print:file=-"
        output = ("-f", "null", "-")
        stream = f"0:{source_index}"
    else:
        # Project before reduction and protect faint points on the proxy.
        vf += (v360_filter(camera, 640, 640)
               + ",format=yuv420p,dilation=threshold0=12:threshold1=0:threshold2=0,"
               + f"scale={_SIZE}:{_SIZE}:flags=area")
        output = ("-f", "rawvideo", "-pix_fmt", "yuv420p", "-")
        stream = "0:v:0"
    seek = max(0, math.floor(begin * tb - timing.timeline_origin) - 1)
    argv = tools.ffmpeg_argv(
        "-xerror", "-err_detect", "explode", "-copyts", *(("-ss", str(seek)) if seek else ()), "-noautorotate",
        "-i", "fd:" if original is not None else str(path), "-map", stream, "-an",
        "-vf", vf, "-frames:v", str(stop - first),
        "-fps_mode", "passthrough", *output,
    )
    frame_size = _SIZE * _SIZE * 3 // 2
    with tempfile.TemporaryFile() as fh:
        try:
            res = run_bounded(argv, cancel_event=cancel_event, timeout_s=remaining(),
                              stdin_file=original, stdout_file=fh)
        except (ProcessError, TimeoutExpired, OSError) as exc:
            remaining()
            raise ExtractionError(f"local view extraction failed: {exc}") from exc
        # Cancellation may race a child failure or an incomplete output.
        remaining()
        _require_ffmpeg_ok(res, "local view")
        if source_index is not None:
            return _source_states(fh, begin, 1 / timing.fps / tb, stop - first, remaining, proof)
        if fh.seek(0, 2) != frame_size * (stop - first):
            raise ExtractionError("local view does not match the verified frame count")
        fh.seek(0)
        states = []
        for _ in range(first, stop):
            remaining()
            frame = fh.read(frame_size)
            if len(frame) != frame_size:
                raise ExtractionError("truncated local view")
            states.append(_classify(frame))
        return "".join(states)


def _source_stamp(stream):
    # A change can veto publication. This does not establish content
    # equality or become part of the persistent cache key.
    info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def publish_source_checks(pending, source, cache, cancel_event):
    """Publish only after the analysis service revalidates the original."""
    with open(source.path, "rb") as original:
        current = _source_stamp(original)
    if any(before != current for before, _ in pending.values()):
        raise SourceUnavailableError("source changed during local checks", code="source-changed")
    for key, (_, meta) in pending.items():
        if cancel_event.is_set():
            raise ModelCancelledError("cancelled before local source cache commit", stage="shot-edges")
        cache.put_atomic(key, meta=meta)


def signal_reader(source, asset, timing, tools, cache, probe_tools, metering, cancel_event, deadline, *, pending):
    """Bound the whole stage, including lookups, decoding and frame reads."""
    build = None
    counters = metering.cache
    counters.update(edge_windows_hit=0, edge_windows_miss=0, edge_frames_decoded=0,
                    edge_source_hit=0, edge_source_miss=0, edge_source_frames=0)

    def remaining():
        if cancel_event.is_set():
            raise ModelCancelledError("local view cancelled", stage="shot-edges")
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise ExtractionError("local view timed out", stage="shot-edges", code="timeout")
        return budget

    def read(view, first, stop, *, proof=None):
        nonlocal build
        remaining()
        if build is None:
            build = probe_tools()
            remaining()
        # Same cheap-feature cache contract, with its own sampling geometry.
        kind, alphabet = _KINDS[proof]
        counter = "edge_source" if proof else "edge_windows"
        if proof:
            video = source.video
            if video.start_pts is None:
                return "?" * (stop - first)
            grid = AssetTiming(video.start_pts, video.time_base, source.timeline_origin, video.fps)
            path, stream = source.path, video.index
        else:
            grid = timing
            path, stream = asset.path, None
        sample = {"kind": kind, "view": view.to_json(), "first": first, "stop": stop,
                  "fps": str(grid.fps), "first_pts": grid.first_pts, "time_base": str(grid.time_base),
                  "timeline_origin": str(grid.timeline_origin), "stream": stream}
        key = cheap_features_key(source_fingerprint=source.content_fingerprint, asset_id=asset.asset_id,
                                 tool_identity=build, sampling_identity=sample)
        try:
            entry = cache.get(key)
        except CacheError:
            entry = None
        if entry is not None:
            meta, payload = entry
            states = meta.get("states")
            if (payload is None and meta.get("kind") == kind and meta.get("sample") == sample
                    and isinstance(states, str) and len(states) == stop - first
                    and not states.strip(alphabet)):
                remaining()
                counters[counter + "_hit"] += 1
                return states

        counters[counter + "_miss"] += 1
        # Give FFmpeg the same open file we checked. The fd protocol
        # keeps input seeking on a regular file even if the name is moved.
        with open(path, "rb") if proof else nullcontext() as original:
            stamp = _source_stamp(original) if proof else None
            states = _decode(tools, path, grid, view, first, stop, remaining, cancel_event, stream, proof, original)
        remaining()
        counters["edge_frames_decoded"] += len(states)
        meta = {"kind": kind, "sample": sample, "states": states}
        if proof:
            counters["edge_source_frames"] += len(states)
            pending[key] = (stamp, meta)
        else:
            cache.put_atomic(key, meta=meta)
        remaining()
        return states

    return read
