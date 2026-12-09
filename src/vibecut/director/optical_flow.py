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
                # Frame-to-frame agreement is not enough: when the seed points split between two similarly
                # textured objects moving apart (per-frame shifts stay within the 2 px band) the cumulative
                # offsets disagree. Keep only the points whose cumulative offset agrees with the median.
                tolerance = max(3.0, 0.1 * min(right - left, bottom - top))
                agreeing = [i for i, (origin, point) in enumerate(zip(origins, points))
                            if math.hypot(point[0] - origin[0] - offset_x, point[1] - origin[1] - offset_y) <= tolerance]
                if len(agreeing) >= required and len(agreeing) < len(points):
                    origins = [origins[i] for i in agreeing]
                    points = [points[i] for i in agreeing]
                    offset_x = median(point[0] - origin[0] for origin, point in zip(origins, points))
                    offset_y = median(point[1] - origin[1] for origin, point in zip(origins, points))
                inliers = agreeing
            if len(inliers) < required or not (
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
