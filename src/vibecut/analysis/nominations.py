"""Generate experiment A nominations from measured source-relative signals."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from fractions import Fraction
from math import inf, isfinite

from vibecut.analysis.sampling import ChangeNomination


def nominate_changes(
    frame_times: Sequence[Fraction],
    luma_changes: Sequence[float],
    *,
    audio_rms_dbfs: Sequence[tuple[Fraction, float]] = (),
) -> tuple[ChangeNomination, ...]:
    """Rank possible cuts, motion peaks and at most one loudness rise.

    Frame times are verified displayed-frame PTS relative to the first frame.
    Each luma change is the mean absolute difference of adjacent low-resolution
    frames scaled to 0..100 and attached to the later frame. Audio times share
    the video origin and are paired with RMS dBFS (negative infinity is silence).
    The output is a sampling hint with no interpretation of what moved or sounded.
    """
    if not frame_times or frame_times[0] != 0:
        raise ValueError("displayed frame times must start at zero")
    if any(not isinstance(t, Fraction) for t in frame_times) or any(
        frame_times[i] <= frame_times[i - 1] for i in range(1, len(frame_times))
    ):
        raise ValueError("displayed frame times must be strictly increasing Fractions")
    if len(luma_changes) != len(frame_times) - 1 or any(
        not 0 <= score <= 100 for score in luma_changes
    ):
        raise ValueError("expected one luma change in 0..100 per adjacent frame pair")

    cuts: list[tuple[float, Fraction]] = []
    motion: list[tuple[float, Fraction]] = []
    for i, score in enumerate(luma_changes):
        before = luma_changes[max(0, i - 2):i]
        after = luma_changes[i + 1:i + 3]
        previous = before[-1] if before else 0
        following = after[0] if after else 0
        if score < 3 or score <= previous or score < following:
            continue
        neighbours = (*before, *after)
        time = frame_times[i + 1]
        if before and after and score >= max(10, 3 * max(neighbours)):
            cuts.append((score, time))
        else:
            motion.append((score, time))

    ranked = [
        (kind, time, source)
        for kind, source, peaks in (
            ("hard-cut", "adjacent-luma/10-floor/3x-local-max/radius-2", cuts),
            ("motion-peak", "adjacent-luma/3-floor/local-peak", motion),
        )
        for _, time in sorted(peaks, key=lambda peak: (-peak[0], peak[1]))
    ]
    audio_peak = _strongest_loudness_rise(audio_rms_dbfs, frame_times[-1])
    if audio_peak is not None:
        i = bisect_left(frame_times, audio_peak)
        if i > 0 and audio_peak - frame_times[i - 1] < frame_times[i] - audio_peak:
            i -= 1
        ranked.append(("loudness-peak", frame_times[i], "audio-rms/6-db-rise/one-peak"))
    return tuple(
        ChangeNomination(kind, time, rank, source)
        for rank, (kind, time, source) in enumerate(ranked)
    )


def _strongest_loudness_rise(
    levels: Sequence[tuple[Fraction, float]], last_frame: Fraction,
) -> Fraction | None:
    strongest = 6.0
    peak = None
    previous_time = None
    previous_level = None
    for time, level in levels:
        if not isinstance(time, Fraction) or (previous_time is not None and time <= previous_time):
            raise ValueError("audio times must be strictly increasing Fractions")
        if level != -inf and (not isfinite(level) or level > 0):
            raise ValueError("audio RMS must be in dBFS")
        if 0 <= time <= last_frame and previous_level is not None and isfinite(previous_level):
            rise = level - previous_level
            if rise > strongest:
                strongest, peak = rise, time
        previous_time, previous_level = time, level
    return peak
