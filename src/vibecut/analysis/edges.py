"""Conservative edge checks on newly proposed, single-observation shots.

A low-contrast scene is not necessarily blank. Use a sustained neutral
black run and a continuous, detailed interior, never a brightness score
for the subject. Neither the source nor any saved edit is changed.
"""

from __future__ import annotations

import math
import tempfile
import time
from dataclasses import replace
from fractions import Fraction
from subprocess import TimeoutExpired

from vibecut.analysis.cachekeys import cheap_features_key
from vibecut.analysis.errors import ExtractionError, ModelCancelledError
from vibecut.analysis.extract import AssetTiming, _require_ffmpeg_ok
from vibecut.analysis.frames import fit_frame_window
from vibecut.core.cache import CacheError
from vibecut.core.contracts import CameraView
from vibecut.core.geometry import v360_filter

_MAX_WINDOWS = 10
_MAX_FRAMES = 4800
_MAX_WINDOW_FRAMES = 960
_CENTER = "source-view-center-v2"
_BLACK = "source-view-black-v6"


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

    # The observation falls just before a black run. A slower
    # project needs a full output tick to show it. Prefer the smallest
    # extension that retains all playable ticks. Rounding up to a source
    # frame alone can put black back at the end on a --source-fps replay.
    tick = Fraction(1) / project_fps
    exact = anchor + tick
    rounded = anchor + math.ceil(rate / project_fps) / rate
    best = None
    for stop in sorted({exact, rounded}):
        if not end < stop <= shot.end_rel or (stop - end) * rate >= sustained:
            continue
        start = max(begin, stop - (shot.end_rel - shot.start_rel))
        window = fit_frame_window(start, stop, project_fps, [anchor], rate)
        if window is None or window[1] - tick >= end:
            continue
        duration = window[1] - window[0]
        if best is None or duration > best[0]:
            # Leave out any partial tick after the usable output window.
            best = duration, (start, window[1])
    return best[1] if best else None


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
        # The first pass examined shared detail on the original itself.
        # Only the regions we might discard need the full field of view.
        cost = sum(q - p for p, q in black)
        if cost > remaining:
            continue
        remaining -= cost
        if any(read(view, first + p, first + q, full=True) != "B" * (q - p) for p, q in black):
            continue
        begin, end = (first + lo) / fps, (first + hi) / fps
        cut = _playable_edges(shot, begin, end, t, fps, project_fps, sustained)
        if cut is not None:
            adjusted[i] = replace(shot, start_rel=cut[0], end_rel=cut[1])
    return tuple(adjusted)


def _source_states(fh, begin, step, count, remaining, *, full, depth):
    """A blank centre is only a proposal. Deletion requires a pure black square."""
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
            low, high = int(stats[b"lavfi.signalstats.YMIN"]), int(stats[b"lavfi.signalstats.YMAX"])
            if not full:
                # Common detail must be clear even in the small preview.
                states.append("D" if high - low >= 24 else "B" if low == high == 16 else "?")
                continue
            # Even a one-code-value change can be a moving light. Do not
            # reduce a 10-bit picture before vetoing a proposed removal.
            scale = 1 << (depth - 8)
            black = low == high == 16 * scale
            for plane in (b"U", b"V"):
                key = b"lavfi.signalstats." + plane
                if int(stats[key + b"MIN"]) != 128 * scale or int(stats[key + b"MAX"]) != 128 * scale:
                    black = False
        except (KeyError, IndexError, ValueError) as exc:
            raise ExtractionError("invalid local source statistics") from exc
        states.append("B" if black else "?")
    return "".join(states)


def _decode(tools, media, timing, view, first, stop, remaining, cancel_event, source_index, *, full, depth):
    from vibecut.core.proc import ProcessError, run_bounded

    tb = timing.time_base
    begin = timing.first_pts + Fraction(first) / timing.fps / tb
    end = timing.first_pts + Fraction(stop) / timing.fps / tb
    if begin.denominator != 1 or end.denominator != 1:
        raise ExtractionError("local view is off the verified packet grid")
    camera = CameraView(view.yaw_deg, view.pitch_deg, view.roll_deg, view.h_fov_deg)
    vf = f"settb=expr={tb},trim=start_pts={int(begin)}:end_pts={int(end)},"
    if full:
        # The inscribed landscape and portrait outputs share the angular
        # scale of this square. Veto a removal on *any* non-neutral sample.
        fmt = "yuv420p10le" if depth == 10 else "yuv420p"
        vf += v360_filter(camera, 1920, 1920) + f",format={fmt}"
    else:
        # Take the intersection of the two preview fields, inset four
        # pixels on each side to exclude interpolation at the boundary.
        vf += (v360_filter(camera, 640, 640)
               + ",format=yuv420p,crop=352:352,scale=88:88:flags=area")
    vf += ",metadata=mode=delete,signalstats,metadata=mode=print:file=-"
    seek = max(0, math.floor(begin * tb - timing.timeline_origin) - 1)
    # Follow FFmpeg's default display transform, as in proxy creation.
    # The same yaw and pitch on the stored raster can point elsewhere.
    argv = tools.ffmpeg_argv(
        "-xerror", "-err_detect", "explode", "-copyts", *(("-ss", str(seek)) if seek else ()),
        "-i", "fd:", "-map", f"0:{source_index}", "-an",
        "-vf", vf, "-frames:v", str(stop - first),
        "-fps_mode", "passthrough", "-f", "null", "-",
    )
    with tempfile.TemporaryFile() as fh:
        try:
            res = run_bounded(argv, cancel_event=cancel_event, timeout_s=remaining(),
                              stdin_file=media, stdout_file=fh)
        except (ProcessError, TimeoutExpired, OSError) as exc:
            remaining()
            raise ExtractionError(f"local view extraction failed: {exc}") from exc
        # Cancellation may race a child failure or an incomplete output.
        remaining()
        _require_ffmpeg_ok(res, "local view")
        return _source_states(fh, begin, 1 / timing.fps / tb, stop - first, remaining,
                              full=full, depth=depth)


def _commit(cache, key, meta, cancel_event):
    if cancel_event.is_set():
        raise ModelCancelledError("cancelled before local view cache commit", stage="shot-edges")
    try:
        cache.put_atomic(key, meta=meta)
    except (CacheError, OSError) as exc:
        if cancel_event.is_set():
            raise ModelCancelledError("cancelled during local view cache commit", stage="shot-edges") from exc
        raise ExtractionError(f"local view cache write failed: {exc}", stage="shot-edges") from exc


def publish_source_checks(pending, inputs, cache, cancel_event):
    """Publish only after the analysis service revalidates the original."""
    inputs.verify()
    for key, meta in pending.items():
        _commit(cache, key, meta, cancel_event)


def signal_reader(source, tools, cache, probe_tools, metering, cancel_event, deadline, *, pending, inputs):
    """Bound the whole stage, including lookups, decoding and frame reads."""
    build = None
    counters = metering.cache
    counters.update(edge_windows_hit=0, edge_windows_miss=0, edge_frames_decoded=0,
                    edge_black_hit=0, edge_black_miss=0, edge_black_frames=0)

    def remaining():
        if cancel_event.is_set():
            raise ModelCancelledError("local view cancelled", stage="shot-edges")
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise ExtractionError("local view timed out", stage="shot-edges", code="timeout")
        return budget

    def read(view, first, stop, *, full=False):
        nonlocal build
        remaining()
        if build is None:
            build = probe_tools()
            remaining()
        # Never let a different or downsampled proxy decide the interval
        # to check. Both passes use the same original and packet clock.
        kind, alphabet = (_BLACK, "B?") if full else (_CENTER, "BD?")
        counter = "edge_black" if full else "edge_windows"
        video = source.video
        if video.start_pts is None:
            return "?" * (stop - first)
        grid = AssetTiming(video.start_pts, video.time_base, source.timeline_origin, video.fps)
        sample = {"kind": kind, "view": view.to_json(), "first": first, "stop": stop,
                  "fps": str(grid.fps), "first_pts": grid.first_pts, "time_base": str(grid.time_base),
                  "timeline_origin": str(grid.timeline_origin), "stream": video.index,
                  "color": source.color.to_json()}
        key = cheap_features_key(source_fingerprint=source.content_fingerprint, asset_id=source.source_id,
                                 tool_identity=build, sampling_identity=sample)
        try:
            entry = cache.get(key)
        except CacheError:
            entry = None
        if entry is not None:
            meta, payload = entry
            states = meta.get("states")
            # A complete record restored to the wrong filename may have
            # the same samples but describe a different source or build.
            if (payload is None and meta.get("key") == key
                    and meta.get("kind") == kind and meta.get("sample") == sample
                    and isinstance(states, str) and len(states) == stop - first
                    and not states.strip(alphabet)):
                remaining()
                counters[counter + "_hit"] += 1
                return states

        counters[counter + "_miss"] += 1
        media = inputs.rewind(source.path)
        states = _decode(tools, media, grid, view, first, stop, remaining, cancel_event, video.index,
                         full=full, depth=source.color.bit_depth)
        remaining()
        counters["edge_frames_decoded"] += len(states)
        if full:
            counters["edge_black_frames"] += len(states)
        pending[key] = {"key": key, "kind": kind, "sample": sample, "states": states}
        return states

    return read
