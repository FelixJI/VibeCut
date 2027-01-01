"""Conservative side-region proposals for 16:9 observations cropped to 9:16.

A small square projection covers the union of both views at equal focal
length. A side proposal needs both actual sizes checked over the entire
shot. Motion can suggest a wider view only if explicitly requested.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import replace

from vibecut.analysis.views import ViewSpec
from vibecut.core.contracts import CameraView

SIDE = 160
_PLANE = SIDE * SIDE
_FRAME = 3 * _PLANE  # YUV444p
_MARGIN = (SIDE - SIDE * 9 // 16) // 2


def _one_region(points: set[int]) -> bool:
    """All points are interior, so an eight-neighbour step cannot wrap a row."""
    left = points.copy()
    todo = [left.pop()]
    while todo:
        i = todo.pop()
        for row in (i - SIDE, i, i + SIDE):
            for other in (row - 1, row, row + 1):
                if other in left:
                    left.remove(other)
                    todo.append(other)
    return not left


def _side_centre(frame: bytes, background: tuple[int, ...]) -> tuple[float, float] | None:
    # Reject anything in the old portrait, even a one-code chroma change.
    # On the sides use a weaker outline to reject clipped or split features
    # and a strong interior to avoid chasing noise and compression fringes.
    outline = set()
    strong = set()
    for channel, base in enumerate(background):
        plane = frame[channel * _PLANE:(channel + 1) * _PLANE]
        solid = bytes([base]) * (SIDE - 2 * _MARGIN)
        if any(not plane.startswith(solid, row + _MARGIN) for row in range(0, _PLANE, SIDE)):
            return None
        contrast = bytes(abs(value - base) for value in range(256))
        delta = plane.translate(contrast)
        for match in re.finditer(rb"[\x08-\xff]", delta):
            i = match.start()
            y, x = divmod(i, SIDE)
            if not (1 < x < SIDE - 2 and _MARGIN + 1 < y < SIDE - _MARGIN - 2):
                return None
            outline.add(i)
            if len(outline) > 24 * 24:
                return None
            if delta[i] >= 32:
                strong.add(i)

    if len(strong) < 9 or not _one_region(outline) or not _one_region(strong):
        return None
    xs = [i % SIDE for i in strong]
    ys = [i // SIDE for i in strong]
    if not (2 <= max(xs) - min(xs) < 24 and 2 <= max(ys) - min(ys) < 24):
        return None
    # Pixel centres are half a pixel in from the continuous rectangle.
    return (min(xs) + max(xs) + 1) / 2, (min(ys) + max(ys) + 1) / 2


def side_proposal(view: ViewSpec, data: bytes, *, frames: int) -> CameraView | None:
    """Suggest one held direction only for a persistent, slowly drifting patch."""
    if (view.width * 9 != view.height * 16 or frames < 2 or len(data) != frames * _FRAME):
        return None
    background = tuple(data[c * _PLANE + _PLANE // 2 + SIDE // 2] for c in range(3))
    centres = []
    for i in range(0, len(data), _FRAME):
        point = _side_centre(data[i:i + _FRAME], background)
        if point is None or (centres and max(abs(a - b) for a, b in zip(centres[-1], point)) > 3):
            return None
        centres.append(point)
    xs, ys = zip(*centres)
    if max(xs) - min(xs) > 8 or max(ys) - min(ys) > 8:
        return None
    square = replace(view, width=SIDE, height=SIDE)
    yaw, pitch = square.direction_at_px((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
    return CameraView(yaw, pitch, view.roll_deg, view.vfov_deg())


def _uniform_field(data: bytes, frames: int) -> tuple[int, ...] | None:
    """Check signalstats at every output tick after the renderer's fps filter."""
    if not data.endswith(b"\n") or len(data) > 4096 * frames:
        return None
    prefix, *reports = data.split(b"frame:")
    if prefix or len(reports) != frames:
        return None
    color = None
    for tick, report in enumerate(reports):
        try:
            header, *rows = report.splitlines()
            match = re.fullmatch(rb"(\d+)\s+pts:\s*(\d+)\s+pts_time:\s*\S+", header)
            if not match or int(match[1]) != tick or int(match[2]) != tick:
                return None
            values = dict(row.split(b"=", 1) for row in rows)
            if len(values) != len(rows):
                return None
            for bound in (b"MIN", b"MAX"):
                levels = tuple(int(values[b"lavfi.signalstats." + plane + bound]) for plane in (b"Y", b"U", b"V"))
                if color is None:
                    color = levels
                if levels != color:
                    return None
        except (KeyError, ValueError):
            return None
    return color


def checked_side_proposal(view: ViewSpec, data: bytes, *, frames: int, depth: int,
                          read: Callable[[int, int], bytes]) -> CameraView | None:
    """Only move if the old crop is featureless at both delivery sizes.

    The callback projects the *original* portrait at its native bit depth.
    A dot can vanish when sampling either the preview or the larger output.
    """
    proposal = side_proposal(view, data, frames=frames)
    if proposal is None or depth not in (8, 10):
        return None
    scale = 1 << (depth - 8)
    color = _uniform_field(read(360, 640), frames)
    if color is None:
        return None
    # Allow for rounding in the 8-bit proposal only. All actual-size
    # samples must match one another exactly, including ten-bit chroma.
    for plane, level in enumerate(color):
        base = data[plane * _PLANE + _PLANE // 2 + SIDE // 2]
        if not 0 <= level < (1 << depth) or abs(level - base * scale) >= scale:
            return None
    if _uniform_field(read(1080, 1920), frames) != color:
        return None
    return proposal


def _activity(frames: list[memoryview]) -> tuple[int, float, float] | None:
    """Find a single moving area near one edge in a quarter of the shot."""
    # Use all three planes. Ignore only corners absent from both crops.
    changed = set()
    edge = set()
    early, late = set(), set()
    half = len(frames) // 2
    for i, levels in enumerate(zip(*frames)):
        if max(levels) - min(levels) < 40:
            continue
        y, x = divmod(i % _PLANE, SIDE)
        if _MARGIN <= x < SIDE - _MARGIN or _MARGIN <= y < SIDE - _MARGIN:
            changed.add((x, y))
            if len(changed) > _PLANE // 7:
                return None  # widespread change, e.g. a pan
        if _MARGIN <= y < SIDE - _MARGIN and abs(x + .5 - SIDE // 2) >= 36:
            edge.add((x, y))
            # Separate half-windows prevent one flash per quarter from
            # appearing to be continuous motion in the selected landscape.
            if max(levels[:half]) - min(levels[:half]) >= 40:
                early.add((x, y))
            if max(levels[-half:]) - min(levels[-half:]) >= 40:
                late.add((x, y))
    if len(changed) < 36 or len(edge) < max(20, len(changed) // 5) or min(len(early), len(late)) < 6:
        return None
    xs, ys = zip(*changed)
    mid = SIDE // 2
    if min(xs) < mid + 6 and max(xs) >= mid - 6:
        return None  # movement at the centre or on both sides

    # Two moving edges of one object can have a static interior. Bridge
    # short gaps in an 8-pixel grid, but reject separate groups.
    cells = {(x // 8, y // 8) for x, y in changed}
    todo = [cells.pop()]
    while todo:
        x, y = todo.pop()
        neighbours = {(a, b) for a, b in cells if abs(x - a) <= 2 and abs(y - b) <= 2}
        cells.difference_update(neighbours)
        todo.extend(neighbours)
    if cells:
        return None
    return (1 if min(xs) >= mid else -1), (min(xs) + max(xs) + 1) / 2, (min(ys) + max(ys) + 1) / 2


def _wider_portrait(view: ViewSpec, side: int) -> CameraView | None:
    """Fit the old portrait plus the active half of the landscape."""
    portrait = replace(view, width=9, height=16, h_fov_deg=view.vfov_deg())
    # Each perspective rectangle is a cone bounded by its four corner
    # rays. Keep the old central 80% inside the same safe area, and leave
    # at least 5% around the newly included side, with room for rounding.
    rays = []
    for source, left, right, top, bottom, span in (
        (portrait, 0, 1, 0, 1, .985),
        (portrait, .1, .9, .1, .9, .79),
        (view, .5, .5 + .5 * side, 0, 1, .875),
    ):
        for x in (left, right):
            for y in (top, bottom):
                rays.append((source.direction_at_px(x * source.width, y * source.height), span))

    # Try fixed directions up to half the difference in horizontal FOV.
    # At a reference FOV of 90°, normalized coordinates give the required
    # tangent of the half angle. Prefer the least zoom-out that fits.
    best = None
    limit = view.h_fov_deg - 2
    reach = math.radians(view.h_fov_deg - portrait.h_fov_deg) / 2
    focal = view.width / (2 * math.tan(math.radians(view.h_fov_deg) / 2))
    for step in range(1, 9):
        offset = side * focal * math.tan(reach * step / 8)
        yaw, pitch = view.direction_at_px(view.width / 2 + offset, view.height / 2)
        sample = replace(portrait, yaw_deg=yaw, pitch_deg=pitch, h_fov_deg=90)
        slope = 0.0
        for direction, span in rays:
            point = sample.project_px(*direction)
            if point is None:
                break
            dx = abs(2 * point[0] / sample.width - 1)
            dy = abs(2 * point[1] / sample.height - 1)
            slope = max(slope, dx / span, dy / span)
        else:
            needed = 2 * math.degrees(math.atan(slope))
            if needed < limit:
                best = CameraView(yaw, pitch, 0.0, needed)
                limit = needed
    return best


def matches_portrait_crop(view: ViewSpec, camera: CameraView) -> bool:
    """Recognize a held portrait reframing without rereading the panorama."""
    if camera.roll_deg != view.roll_deg:
        return False
    if camera.h_fov_deg == view.h_fov_deg:
        return (camera.yaw_deg, camera.pitch_deg) == (view.yaw_deg, view.pitch_deg)
    if view.vfov_deg() < camera.h_fov_deg < view.h_fov_deg:
        return any(_wider_portrait(view, side) == camera for side in (-1, 1))
    if camera.h_fov_deg != view.vfov_deg():
        return False

    # A side crop can fall in two overlapping views. Its centre is the
    # midpoint of two half-pixel bounds on the original square projection.
    square = replace(view, width=SIDE, height=SIDE)
    point = square.project_px(camera.yaw_deg, camera.pitch_deg)
    if point is None:
        return False
    x, y = point
    return (0 < x < SIDE and (x < _MARGIN or x > SIDE - _MARGIN)
            and _MARGIN < y < SIDE - _MARGIN
            and all(abs(4 * v - round(4 * v)) < 1e-6 for v in point))


def motion_proposal(view: ViewSpec, data: bytes, *, frames: int) -> CameraView | None:
    """Opt-in held view with extra room for sustained motion, not a subject track.

    Preserving the original directions cannot preserve every pixel when
    zooming out. Use only on request, never to override the default crop.
    """
    if (view.width * 9 != view.height * 16 or view.roll_deg or frames < 16
            or len(data) != frames * _FRAME or len(data) > 64 * 1024**2):
        return None
    raw = memoryview(data)
    side = None
    centres = []
    for i in range(4):
        # Share a boundary frame when the division is inexact, so playing
        # the same shot backwards does not change the evidence required.
        ticks = range(i * frames // 4, frames - (3 - i) * frames // 4)
        region = _activity([raw[t * _FRAME:(t + 1) * _FRAME] for t in ticks])
        if region is None or (side is not None and region[0] != side):
            return None
        side, x, y = region
        if centres and math.dist(centres[-1], (x, y)) > 18:
            return None
        centres.append((x, y))
    if math.dist(centres[0], centres[-1]) < 3:
        return None  # stationary flash or oscillation
    return _wider_portrait(view, side)
