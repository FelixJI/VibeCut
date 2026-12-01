"""Bounded, single-shot tracking in one perspective view."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from vibecut.analysis.views import ViewSpec


@dataclass(frozen=True)
class TrackPoint:
    time: Fraction
    yaw: float | None
    pitch: float | None
    confidence: float
    status: str


def _sample_axis(start: int, stop: int) -> tuple[int, ...]:
    size = stop - start
    count = min(8, size)
    return tuple(start + (2 * i + 1) * size // (2 * count) for i in range(count))


def _match(
    frame: bytes,
    width: int,
    offsets: tuple[int, ...],
    template: tuple[float, ...],
    template_mean: float,
    contrast: float,
    xs: range,
    ys: range,
    previous: tuple[int, int],
    separation: int,
) -> tuple[tuple[int, int] | None, float, str]:
    scores: list[tuple[float, int, int]] = []
    for dy in ys:
        for dx in xs:
            shift = dy * width + dx
            values = [frame[offset + shift] for offset in offsets]
            mean = sum(values) / len(values)
            shape_error = sum(abs(value - mean - ref) for value, ref in zip(values, template))
            # Weight shape more heavily while still penalizing absolute brightness drift.
            score = (shape_error / len(values) + abs(mean - template_mean) / 4) / contrast
            scores.append((score, dx, dy))

    px, py = previous
    best, dx, dy = min(scores, key=lambda score: (score[0], (score[1] - px) ** 2 + (score[2] - py) ** 2))
    if best > 0.60:
        return None, 0.0, "lost"
    if any(
        score <= best + 0.12 and (x - dx) ** 2 + (y - dy) ** 2 >= separation**2
        for score, x, y in scores
    ):
        return None, 0.0, "ambiguous"
    return (dx, dy), 1.0 - best, "tracked"


def track_view(
    view: ViewSpec,
    frames: Iterable[tuple[Fraction, bytes]],
    seed_bbox: tuple[float, float, float, float],
) -> tuple[TrackPoint, ...]:
    """Track from a trusted normalized (x, y, width, height) box in the first frame.

    Frames are packed gray8 with increasing source-relative presentation times.
    After the first failed match, a new shot or explicit seed is required.
    """
    width, height = view.width, view.height
    if type(width) is not int or type(height) is not int or not (1 <= width <= 256 and 1 <= height <= 256):
        raise ValueError("tracking view size must be integer dimensions in [1, 256]")
    if len(seed_bbox) != 4 or not all(math.isfinite(value) for value in seed_bbox):
        raise ValueError("seed_bbox must have four finite coordinates")
    x, y, box_width, box_height = seed_bbox
    if x < 0 or y < 0 or box_width <= 0 or box_height <= 0 or x + box_width > 1 or y + box_height > 1:
        raise ValueError("seed_bbox must have positive area within the normalized view")

    left, top = x * width, y * height
    right, bottom = (x + box_width) * width, (y + box_height) * height
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    xs = _sample_axis(math.ceil(left - 0.5), math.ceil(right - 0.5))
    ys = _sample_axis(math.ceil(top - 0.5), math.ceil(bottom - 0.5))
    offsets = tuple(row * width + col for row in ys for col in xs)
    limit_x = (-math.floor(left + 1e-9), math.floor(width - right + 1e-9))
    limit_y = (-math.floor(top + 1e-9), math.floor(height - bottom + 1e-9))
    radius = max(8, min(16, math.ceil(max(right - left, bottom - top) / 2)))
    separation = max(3, min(8, math.ceil(min(right - left, bottom - top) / 2)))

    points: list[TrackPoint] = []
    position: tuple[int, int] | None = (0, 0)
    template: tuple[float, ...] = ()
    template_mean = contrast = 0.0
    for time, frame in frames:
        if not isinstance(time, Fraction) or time < 0 or (points and time <= points[-1].time):
            raise ValueError("tracking frame times must be strictly increasing nonnegative Fractions")
        if not isinstance(frame, bytes) or len(frame) != width * height:
            raise ValueError("tracking frame must contain exactly one gray8 byte per pixel")

        if not points:
            if len(xs) >= 3 and len(ys) >= 3:
                values = [frame[offset] for offset in offsets]
                template_mean = sum(values) / len(values)
                template = tuple(value - template_mean for value in values)
                contrast = sum(map(abs, template)) / len(template)
            confidence, status = 1.0, "seed"
        elif position is None:
            confidence, status = 0.0, "needs-seed"
        elif contrast < 10:
            position, confidence, status = None, 0.0, "lost"
        else:
            px, py = position
            search_x = range(max(limit_x[0], px - radius), min(limit_x[1], px + radius) + 1)
            search_y = range(max(limit_y[0], py - radius), min(limit_y[1], py + radius) + 1)
            position, confidence, status = _match(
                frame, width, offsets, template, template_mean, contrast, search_x, search_y, position, separation
            )

        yaw, pitch = (None, None)
        if position is not None:
            dx, dy = position
            yaw, pitch = view.direction_at_px(center_x + dx, center_y + dy)
        points.append(TrackPoint(time, yaw, pitch, confidence, status))

    if not points:
        raise ValueError("tracking requires at least one frame")
    return tuple(points)
