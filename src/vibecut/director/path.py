"""Create a bounded, editable sequence from observations of one shot."""

from __future__ import annotations

import math
from bisect import bisect_right
from fractions import Fraction

from vibecut.analysis.views import ViewSpec
from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView
from vibecut.core.geometry import wrap_yaw
from vibecut.core.sequence import BoundCameraPath, SequenceClip, SequencePlan
from vibecut.director.tracker import TrackPoint


def follow_sequence(
    source_id: str,
    start: Fraction,
    end: Fraction,
    fps: Fraction,
    search_view: ViewSpec,
    points: tuple[TrackPoint, ...],
    *,
    aspect: str,
    manual: CameraPath | None = None,
    audio: bool = True,
) -> tuple[SequencePlan, dict]:
    """Follow trusted locations with smooth moves, or hold the search view."""
    frame_count = (end - start) * fps
    if fps <= 0 or frame_count.denominator != 1 or frame_count < 1:
        raise ValueError("shot must contain whole output frames")
    if manual is not None and manual.provenance != "user":
        raise ValueError("an existing manual camera must have user provenance")
    if not points or points[0].time != start or any(
        not start <= point.time < end for point in points
    ) or any(a.time >= b.time for a, b in zip(points, points[1:])):
        raise ValueError("camera observations must be ordered and cover the shot start")

    if manual is None:
        h_fov = {"16:9": 80, "9:16": 56}.get(aspect)
        if h_fov is None:
            raise ValueError("unsupported aspect")
        seed = points[0]
        yaw = search_view.yaw_deg if seed.yaw is None else seed.yaw
        pitch = search_view.pitch_deg if seed.pitch is None else seed.pitch
        keys = [(start, CameraView(wrap_yaw(yaw), pitch, 0, h_fov))]
        frames = int(frame_count)
        block = max(1, math.ceil(fps))
        first_lost = next((point.time for point in points if point.yaw is None or point.pitch is None), end)
        for offset in range(0, frames, block):
            at = start + offset / fps
            latest = points[bisect_right(points, at, key=lambda point: point.time) - 1]
            count = min(block, frames - offset)
            moving_frames = min(count, max(0, int((first_lost - at) * fps)))
            seconds = float(moving_frames / fps)
            # Smoothstep has max derivative 1.5 and max second derivative 6.
            # Limit the norm of the yaw/pitch increments, conservative near poles.
            budget = min(45 * seconds / 1.5, 90 * seconds**2 / 6)
            dy = 0.0 if latest.yaw is None or abs(pitch) >= 89 else wrap_yaw(latest.yaw - yaw)
            dp = 0.0 if latest.pitch is None else latest.pitch - pitch
            distance = math.hypot(dy, dp)
            if distance > budget:
                dy *= budget / distance
                dp *= budget / distance
            for k in range(1, count + 1):
                f = min(k, moving_frames) / moving_frames if moving_frames else 0.0
                eased = f * f * (3 - 2 * f)
                keys.append((at + k / fps, CameraView(wrap_yaw(yaw + eased * dy), pitch + eased * dp, 0, h_fov)))
            yaw = wrap_yaw(yaw + dy)
            pitch += dp
        camera = CameraPath(CONTRACT_VERSION, tuple(keys), provenance="derived")
        path = BoundCameraPath(source_id, aspect, camera, schema_version=2)
    else:
        path = BoundCameraPath(source_id, aspect, manual)

    plan = SequencePlan((SequenceClip(source_id, start, end, path),), fps, aspect=aspect, audio=audio)
    width, height = (1920, 1080) if aspect == "16:9" else (1080, 1920)
    visible = safe = lost = 0
    for point in points:
        if point.yaw is None or point.pitch is None:
            lost += 1
            continue
        visible += 1
        camera = path.evaluate(point.time)
        projector = ViewSpec("output", camera.yaw_deg, camera.pitch_deg, camera.roll_deg, camera.h_fov_deg, width, height)
        pixel = projector.project_px(point.yaw, point.pitch)
        if pixel and width * 0.1 <= pixel[0] <= width * 0.9 and height * 0.1 <= pixel[1] <= height * 0.9:
            safe += 1
    speed, acceleration, zoom_speed = _motion_metrics(path, start, end, fps)
    diagnostics = {
        "mode": "manual" if manual else "follow" if visible > 1 else "hold",
        "needs_review": lost > 0 or visible == 0 or safe * 10 < visible * 9
                        or speed > 45.00001 or acceleration > 90.00001 or zoom_speed > 10.00001,
        "short_shot": end - start < 3,
        "safe_samples": safe,
        "visible_samples": visible,
        "unknown_samples": lost,
        "max_angular_speed_deg_s": speed,
        "max_angular_acceleration_deg_s2": acceleration,
        "max_fov_speed_deg_s": zoom_speed,
    }
    return plan, diagnostics


def _motion_metrics(path: BoundCameraPath, start: Fraction, end: Fraction, fps: Fraction) -> tuple[float, float, float]:
    # Measured on the exact same output-time grid as the renderer.
    rate = float(fps)
    previous = path.evaluate(start)
    velocity = None
    speed = acceleration = zoom_speed = 0.0
    for i in range(1, int((end - start) * fps) + 1):
        current = path.evaluate(start + i / fps)
        dy = wrap_yaw(current.yaw_deg - previous.yaw_deg) * rate
        dp = (current.pitch_deg - previous.pitch_deg) * rate
        dr = wrap_yaw(current.roll_deg - previous.roll_deg) * rate
        current_velocity = (dy, dp, dr)
        speed = max(speed, math.hypot(*current_velocity))
        zoom_speed = max(zoom_speed, abs(current.h_fov_deg - previous.h_fov_deg) * rate)
        if velocity is not None:
            acceleration = max(acceleration, math.dist(current_velocity, velocity) * rate)
        velocity = current_velocity
        previous = current
    return speed, acceleration, zoom_speed
