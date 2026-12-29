"""Conservative side-region proposals for 16:9 observations cropped to 9:16.

A small square projection covers the union of both views at equal focal
length. A proposal is *not* evidence that the old crop was empty. Before
using one, check the source at both actual output sizes over the entire shot.
"""

from __future__ import annotations

import re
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
