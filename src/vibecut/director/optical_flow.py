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


def _motion(origins, points, center, box):
    """Map the seed center by a similarity fit; reject evidence for two moving groups."""
    n = len(points)
    ox, oy = (sum(v) / n for v in zip(*origins))
    px, py = (sum(v) / n for v in zip(*points))
    seed = [(x - ox, y - oy) for x, y in origins]
    current = [(x - px, y - py) for x, y in points]
    spread = sum(x * x + y * y for x, y in seed)
    if spread < 1e-6:
        return None
    # Complex least squares gives a rotation and uniform scale about the seed
    # centroid. Evaluate it at the requested box center, even for off-center texture.
    a = sum(x * u + y * v for (x, y), (u, v) in zip(seed, current)) / spread
    b = sum(x * v - y * u for (x, y), (u, v) in zip(seed, current)) / spread
    x, y = center[0] - ox, center[1] - oy
    offset = (px + a * x - b * y - center[0], py + b * x + a * y - center[1])
    residuals = [(u - a * x + b * y, v - b * x - a * y)
                 for (x, y), (u, v) in zip(seed, current)]
    rms = math.sqrt(sum(x * x + y * y for x, y in residuals) / n)
    if rms <= 1e-5:
        return offset
    if rms > 0.25 * box:
        return None

    # A narrow group of features collapsing onto an occluder can keep a small
    # pixel residual. Check directional collapse or stretch relative to the
    # scale on the other axis. Uniform zoom is unconstrained.
    xx = sum(x * x for x, y in seed)
    xy = sum(x * y for x, y in seed)
    yy = sum(y * y for x, y in seed)
    det = xx * yy - xy * xy
    if det > 1e-6:
        xu = sum(x * u for (x, y), (u, v) in zip(seed, current))
        yu = sum(y * u for (x, y), (u, v) in zip(seed, current))
        xv = sum(x * v for (x, y), (u, v) in zip(seed, current))
        yv = sum(y * v for (x, y), (u, v) in zip(seed, current))
        a00, a01 = (xu * yy - yu * xy) / det, (yu * xx - xu * xy) / det
        a10, a11 = (xv * yy - yv * xy) / det, (yv * xx - xv * xy) / det
        rotation_scale = math.hypot(a00 + a11, a10 - a01) / 2
        distortion = math.hypot(a00 - a11, a10 + a01) / 2
        largest, smallest = rotation_scale + distortion, rotation_scale - distortion
        if largest > 1.5 * smallest and (smallest < 0.5 or largest > 2):
            return None

    shifts = [(u - x, v - y) for (x, y), (u, v) in zip(origins, points)]
    # A compact cluster pinned to its seed and a second cluster moving
    # together are already ambiguous at the step-consensus tolerance.
    stationary = sum(math.hypot(dx, dy) <= 0.5 for dx, dy in shifts)
    support = max(2, math.ceil(n / 5))
    gap = 2 if support <= stationary <= n - support else box / 2
    return None if _split_translations(shifts, gap) else offset


def _split_translations(shifts, min_gap):
    """Look for substantial, compact groups separated along their motion axis."""
    n = len(shifts)
    support = max(2, math.ceil(n / 5))
    if n < 2 * support:
        return False
    low, high = max(((u, v) for i, u in enumerate(shifts) for v in shifts[i + 1:]),
                    key=lambda pair: math.dist(*pair))
    span = math.dist(low, high)
    if span < min_gap:
        return False
    dx, dy = (high[0] - low[0]) / span, (high[1] - low[1]) / span
    projected = sorted(x * dx + y * dy for x, y in shifts)
    return any(projected[k] - projected[k - 1] >= max(min_gap, 0.7 * span)
               for k in range(support, n - support + 1))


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
                # Reject a strong second motion before consensus can permanently
                # discard its features and follow the majority with high confidence.
                if len(shifts) - len(inliers) >= 2 and _split_translations(shifts, 2):
                    inliers = []
            else:
                inliers = []
            if len(inliers) >= required:
                surviving = [matches[i] for i in inliers]
                origins = [origins[i] for i, _ in surviving]
                points = [point for _, point in surviving]
                offset = _motion(origins, points, (center_x, center_y), min(right - left, bottom - top))
            else:
                offset = None
            if offset is not None:
                offset_x, offset_y = offset
            if offset is None or not (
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
