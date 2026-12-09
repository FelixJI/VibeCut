"""Optional CPU optical flow for one explicitly seeded subject."""

from __future__ import annotations

import math
from collections.abc import Iterable
from fractions import Fraction
from statistics import median

from vibecut.analysis.errors import AnalysisError
from vibecut.analysis.views import ViewSpec
from vibecut.director.tracker import TrackPoint

_Point = tuple[float, float]
_MAX_STEP = 10.0


def load_tracker():
    try:
        import numpy as np
        import cv2
    except (ImportError, OSError) as exc:
        raise AnalysisError(
            "optical-flow tracker requires importable OpenCV (cv2) and NumPy in the VibeCut Python environment",
            stage="director", code="tracker-unavailable",
        ) from exc

    backend = _OpenCV(cv2, np)

    def track(view, frames, seed_bbox):
        try:
            return _track(backend, view, frames, seed_bbox)
        except cv2.error as exc:
            raise AnalysisError("OpenCV optical flow failed", stage="director", code="tracker-failed") from exc

    return track


class _OpenCV:
    def __init__(self, cv2, np):
        self.cv2 = cv2
        self.np = np

    def image(self, frame: bytes, width: int, height: int):
        return self.np.frombuffer(frame, dtype=self.np.uint8).reshape(height, width)

    def seed(self, image, bounds: tuple[int, int, int, int]) -> list[_Point]:
        left, top, right, bottom = bounds
        if right - left < 3 or bottom - top < 3:
            return []
        corners = self.cv2.goodFeaturesToTrack(
            image[top:bottom, left:right], maxCorners=32, qualityLevel=0.01, minDistance=3,
        )
        if corners is None:
            return []
        return [(float(x) + left, float(y) + top) for x, y in corners.reshape(-1, 2)]

    def follow(self, previous, current, points: list[_Point]) -> list[tuple[int, _Point]]:
        cv2, np = self.cv2, self.np
        before = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        after, status, error = cv2.calcOpticalFlowPyrLK(previous, current, before, None, winSize=(15, 15))
        if after is None:
            return []
        height, width = current.shape
        x, y = after.reshape(-1, 2).T
        step = np.linalg.norm((after - before).reshape(-1, 2), axis=1)
        good = ((status.ravel() == 1) & (error.ravel() <= 30) & (step <= _MAX_STEP)
                & (0 <= x) & (x < width) & (0 <= y) & (y < height))
        if not good.any():
            return []
        indices = np.flatnonzero(good)
        before, after = before[good], after[good]
        back, status, _ = cv2.calcOpticalFlowPyrLK(current, previous, after, None, winSize=(15, 15))
        if back is None:
            return []
        round_trip = np.linalg.norm((back - before).reshape(-1, 2), axis=1)
        good = (status.ravel() == 1) & (round_trip <= 1)
        return list(zip(indices[good].tolist(), map(tuple, after[good, 0].tolist())))


def _separated_groups(origins, points, offset, box):
    """The seed points no longer move like one object.

    One real subject translates, scales and rotates: its cumulative offsets are then a smooth (affine)
    function of position with a plausible amount of strain, which is fitted and removed first. Two
    objects, or points slipping between two similarly textured objects, leave offsets that no such
    model explains: either an implausible strain, two groups separated by more than half the tracked
    box, or residuals larger than a quarter of the box. A minority group that has not moved since the
    seed is static background inside the seed box, not a second object.
    """
    n = len(points)
    if n < 4:
        return False
    cx = sum(origin[0] for origin in origins) / n
    cy = sum(origin[1] for origin in origins) / n
    ux = [origin[0] - cx for origin in origins]
    uy = [origin[1] - cy for origin in origins]
    rx = [point[0] - origin[0] - offset[0] for origin, point in zip(origins, points)]
    ry = [point[1] - origin[1] - offset[1] for origin, point in zip(origins, points)]
    sxx, sxy, syy = sum(u * u for u in ux), sum(a * b for a, b in zip(ux, uy)), sum(u * u for u in uy)
    det = sxx * syy - sxy * sxy
    m = [[0.0, 0.0], [0.0, 0.0]]
    if det > 1e-6:
        a, b = sum(r * u for r, u in zip(rx, ux)), sum(r * u for r, u in zip(rx, uy))
        c, d = sum(r * u for r, u in zip(ry, ux)), sum(r * u for r, u in zip(ry, uy))
        m = [[(a * syy - b * sxy) / det, (b * sxx - a * sxy) / det],
             [(c * syy - d * sxy) / det, (d * sxx - c * sxy) / det]]
    a00, a01, a10, a11 = 1 + m[0][0], m[0][1], m[1][0], 1 + m[1][1]
    trace = a00 * a00 + a01 * a01 + a10 * a10 + a11 * a11
    disc = math.sqrt(max(trace * trace - 4 * (a00 * a11 - a01 * a10) ** 2, 0.0))
    largest, smallest = math.sqrt((trace + disc) / 2), math.sqrt(max((trace - disc) / 2, 1e-12))
    if not 0.5 <= smallest or largest > 2.0:
        return True  # strain no single object undergoes within the tracked window
    ex = [r - m[0][0] * x - m[0][1] * y for r, x, y in zip(rx, ux, uy)]
    ey = [r - m[1][0] * x - m[1][1] * y for r, x, y in zip(ry, ux, uy)]
    if math.sqrt(sum(a * a + b * b for a, b in zip(ex, ey)) / n) > 0.25 * box:
        return True
    theta = 0.5 * math.atan2(2 * sum(a * b for a, b in zip(ex, ey)), sum(a * a for a in ex) - sum(b * b for b in ey))
    order = sorted(range(n), key=lambda i: ex[i] * math.cos(theta) + ey[i] * math.sin(theta))
    projected = [ex[i] * math.cos(theta) + ey[i] * math.sin(theta) for i in order]
    gap, at = max((b - a, k + 1) for k, (a, b) in enumerate(zip(projected, projected[1:])))
    if gap < 0.5 * box or min(at, n - at) < max(2, math.ceil(0.2 * n)):
        return False
    for group in (order[:at], order[at:]):
        moved = math.hypot(median(points[i][0] - origins[i][0] for i in group),
                           median(points[i][1] - origins[i][1] for i in group))
        if moved <= 3.0 and 2 * len(group) < n:
            return False  # minority still on the unmoved seed background
    return True


def _track(
    backend,
    view: ViewSpec,
    frames: Iterable[tuple[Fraction, bytes]],
    seed_bbox: tuple[float, float, float, float],
) -> tuple[TrackPoint, ...]:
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
    bounds = tuple(math.ceil(edge - 0.5) for edge in (left, top, right, bottom))
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    offset_x = offset_y = 0.0
    result: list[TrackPoint] = []
    previous = None
    points: list[_Point] = []
    origins: list[_Point] = []
    seed_count = 0
    required = 4
    lost = False

    for time, frame in frames:
        if not isinstance(time, Fraction) or time < 0 or (result and time <= result[-1].time):
            raise ValueError("tracking frame times must be strictly increasing nonnegative Fractions")
        if not isinstance(frame, bytes) or len(frame) != width * height:
            raise ValueError("tracking frame must contain exactly one gray8 byte per pixel")
        if lost:
            result.append(TrackPoint(time, None, None, 0.0, "needs-seed"))
            continue

        current = backend.image(frame, width, height)
        if previous is None:
            points = backend.seed(current, bounds)
            origins = points
            seed_count = len(points)
            required = max(4, math.ceil(0.55 * seed_count))
            confidence, status = 1.0, "seed"
        else:
            matches = backend.follow(previous, current, points) if len(points) >= required else []
            shifts = [(after[0] - points[i][0], after[1] - points[i][1]) for i, after in matches]
            if len(shifts) >= required:
                dx, dy = map(median, zip(*shifts))
                inliers = [i for i, (sx, sy) in enumerate(shifts) if math.hypot(sx - dx, sy - dy) <= 2]
            else:
                inliers = []
            if len(inliers) >= required:
                surviving = [matches[i] for i in inliers]
                origins = [origins[i] for i, _ in surviving]
                points = [point for _, point in surviving]
                # Estimate from the original seed so changing inliers cannot accumulate translation.
                offset_x = median(point[0] - origin[0] for origin, point in zip(origins, points))
                offset_y = median(point[1] - origin[1] for origin, point in zip(origins, points))
            split = len(inliers) < required or _separated_groups(
                origins, points, (offset_x, offset_y), min(right - left, bottom - top))
            if split or not (
                0 <= left + offset_x and right + offset_x <= width
                and 0 <= top + offset_y and bottom + offset_y <= height
            ):
                lost = True
                result.append(TrackPoint(time, None, None, 0.0, "lost"))
                continue
            confidence, status = len(points) / seed_count, "tracked"

        yaw, pitch = view.direction_at_px(center_x + offset_x, center_y + offset_y)
        result.append(TrackPoint(time, yaw, pitch, confidence, status))
        previous = current

    if not result:
        raise ValueError("tracking requires at least one frame")
    return tuple(result)
