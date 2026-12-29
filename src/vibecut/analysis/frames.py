"""Displayed frames shared by selection and draft conversion."""

from __future__ import annotations

import math
from fractions import Fraction


def displays_picture(left: Fraction, right: Fraction, fps: Fraction, t: Fraction, rate: Fraction) -> bool:
    """The first output tick at or after t must still display that picture."""
    tick = left + math.ceil((t - left) * fps) / fps
    return left <= t and tick < right and tick < t + 1 / rate


def fit_frame_window(start: Fraction, end: Fraction, fps: Fraction,
                     times: list[Fraction], rate: Fraction) -> tuple[Fraction, Fraction] | None:
    """Match the displayed source picture at each output PTS."""
    first = math.ceil(start * rate) / rate
    if (end - start) * fps < 1:
        return None

    # Only move the cut inward. Either the original phase works, or we
    # can put an evidence picture exactly on its preceding output tick.
    starts = {start, first} | {t - int((t - start) * fps) / fps for t in times}

    best = None
    for left in sorted(starts):
        # The fps filter holds the first in-window picture back to output
        # time zero. Bound the visible cut as well as the stored start.
        visible = math.ceil(left * rate) / rate
        if visible - start > 1 / fps:
            break
        # The renderer needs a common signed 32-bit FFmpeg time base.
        if math.lcm(rate.numerator, left.denominator) >= 2**31:
            continue
        frames = int((end - left) * fps)
        if frames < 1:
            break
        right = left + frames / fps
        retained = sum(displays_picture(left, right, fps, t, rate) for t in times)
        # Avoid dropping a valid output frame just to snap to an input PTS.
        score = retained, frames, visible == left
        if retained and (best is None or score > best[0]):
            best = score, left, right
    return None if best is None else (best[1], best[2])
