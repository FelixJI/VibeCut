"""Full-time-span sampling plan over the canonical panorama asset.

The planners share one :class:`SamplingPlan` contract:

  * :func:`plan_sampling` - the default, evenly spread bin midpoints snapped
    to verified displayed frames (unchanged default flow);
  * :func:`include_marked_times` - pin requested source frames inside
    the standard budget while retaining coverage of the rest of the video;
  * :func:`plan_sampling_with_nominations` - *experiment A* (issue #12): an
    explicit, opt-in planner that fixes the 8 uniform anchors of
    ``plan_sampling(samples=8)`` and adds at most 4 change points from
    traceable, pre-sorted nominations (exact displayed-frame hard cuts and
    motion/loudness peaks). Any shortfall is filled from the largest
    uncovered gaps, so the plan always has 12 points like the control group
    (:func:`experiment_baseline`). Nominations only move *observation*
    points; asset, probe, verification and caching paths are untouched.
    Nomination extraction/thresholds stay outside this module (local experiment).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Iterable

from vibecut.analysis.views import ViewSpec, default_view_set

MAX_SAMPLES = 64
EXPERIMENT_SAMPLES = 12  # points per plan in both groups of experiment A
EXPERIMENT_ANCHORS = 8  # experiment group: the 8 uniform anchors of plan_sampling(samples=8)
EXPERIMENT_MAX_CHANGE_POINTS = 4  # experiment group: at most 4 nominated frames
PEAK_MERGE_WINDOW_S = Fraction(1, 2)  # peaks closer than this are one event
NOMINATION_KINDS = ("hard-cut", "motion-peak", "loudness-peak")
FEATURE_BINNING_UNIFORM = "uniform"
FEATURE_BINNING_NEAREST = "nearest-sample"


@dataclass(frozen=True)
class SamplingPlan:
    """Ordered sample times x observation views over the source timeline.

    ``feature_binning`` names the cheap-feature binning rule the plan was
    built for. The default ``"uniform"`` keeps the historical identity and
    equal-width bins; ``"nearest-sample"`` (marked times and experiment A) bins decoded frames
    at the midpoints between the *actual* sample times and is part of the
    cache identity so the two semantics never share an entry.
    """

    times: tuple[Fraction, ...]
    views: tuple[ViewSpec, ...]
    duration_s: Fraction
    feature_binning: str = FEATURE_BINNING_UNIFORM

    def __post_init__(self) -> None:
        if self.duration_s <= 0:
            raise ValueError("duration must be positive")
        if not self.times:
            raise ValueError("sampling plan needs at least one sample")
        if len(self.views) < 6:
            raise ValueError("sampling plan needs the full view set (>= 6 views)")
        if self.feature_binning not in (FEATURE_BINNING_UNIFORM, FEATURE_BINNING_NEAREST):
            raise ValueError(f"unknown feature binning {self.feature_binning!r}")
        prev = Fraction(-1)
        for t in self.times:
            if not Fraction(0) <= t < self.duration_s:
                raise ValueError(f"sample time {t} outside [0, {self.duration_s})")
            if t <= prev:
                raise ValueError("sample times must be strictly increasing")
            prev = t

    def frame_indices(self, fps: Fraction) -> tuple[int, ...]:
        """Displayed-frame indices of the samples; fails if any is off-grid."""
        fps = Fraction(fps)
        out = []
        for t in self.times:
            frames = t * fps
            if frames.denominator != 1:
                raise ValueError(f"sample time {t} is not a displayed frame at {fps} fps")
            out.append(int(frames))
        return tuple(out)

    def identity(self) -> dict:
        """Cache-facing identity of the sampling itself (prompt-independent).

        Default plans keep the exact historical three-key identity; only the
        non-uniform binning rule adds a key, so existing caches stay valid.
        """
        ident = {
            "duration_s": f"{self.duration_s.numerator}/{self.duration_s.denominator}",
            "times": [f"{t.numerator}/{t.denominator}" for t in self.times],
            "views": [v.to_json() for v in self.views],
        }
        if self.feature_binning != FEATURE_BINNING_UNIFORM:
            ident["feature_binning"] = self.feature_binning
        return ident


@dataclass(frozen=True)
class ChangeNomination:
    """One traceable change nomination on the verified displayed-frame grid.

    ``time`` is source-relative (0 = first displayed frame) and must land on
    an exact displayed frame. ``hard-cut`` means ``time`` is the *first frame
    after* the cut; both adjacent frames are observed as a pair.
    ``rank`` is the caller's pre-sorted priority (lower = first); ``source``
    is a free provenance tag (e.g. detector name + parameters) so the plan is
    traceable to the local experiment that produced it.
    """

    kind: str
    time: Fraction
    rank: int
    source: str

    def __post_init__(self) -> None:
        if self.kind not in NOMINATION_KINDS:
            raise ValueError(f"nomination kind must be one of {NOMINATION_KINDS} (got {self.kind!r})")
        if not isinstance(self.time, Fraction):
            raise ValueError("nomination time must be a Fraction")
        if self.time < 0:
            raise ValueError("nomination time must be >= 0")
        if type(self.rank) is not int:
            raise ValueError("nomination rank must be an int")
        if not self.source or not isinstance(self.source, str):
            raise ValueError("nomination needs a non-empty source tag")

    def frames(self, fps: Fraction, frame_count: int) -> tuple[int, ...]:
        """Displayed frames this nomination needs, validated on the grid."""
        frames = self.time * Fraction(fps)
        if frames.denominator != 1:
            raise ValueError(f"off-grid nomination {self.time} is not a displayed frame at {fps} fps")
        k = int(frames)
        if not 0 <= k < frame_count:
            raise ValueError(f"out-of-bounds nomination frame {k} for {frame_count} frames")
        if self.kind == "hard-cut":
            return (k - 1, k) if k > 0 else (k,)
        return (k,)


def plan_sampling(duration_s: Fraction, *, samples: int, views: tuple[ViewSpec, ...] | None = None, verified_fps: Fraction | None = None) -> SamplingPlan:
    """Evenly spread ``samples`` interior times across the *whole* timeline.

    Times are bin midpoints, never t=0 alone, so the plan structurally cannot
    only look at the first seconds of the source.
    """
    duration_s = Fraction(duration_s)
    if not 1 <= samples <= MAX_SAMPLES:
        raise ValueError(f"samples must be 1..{MAX_SAMPLES} (got {samples})")
    views = views if views is not None else default_view_set()
    times = tuple(Fraction(2 * i + 1) * duration_s / (2 * samples) for i in range(samples))
    if verified_fps is not None:
        # verified_fps comes from uniform displayed packet PTS, never rate tags.
        fps = Fraction(verified_fps)
        frame_count = duration_s * fps
        if fps <= 0 or frame_count.denominator != 1 or frame_count < 1:
            raise ValueError("verified CFR duration must contain whole displayed frames")
        times = tuple(sorted({Fraction(min(int(t * fps), int(frame_count) - 1)) / fps for t in times}))
    return SamplingPlan(times=times, views=views, duration_s=duration_s)


def parse_sample_time(text: str) -> Fraction:
    """Read source-relative seconds, MM:SS or HH:MM:SS exactly."""
    text = text.strip()
    if len(text) <= 64 and re.fullmatch(r"[0-9]+(?:/[0-9]+|(?::[0-5][0-9]){0,2}(?:\.[0-9]+)?)", text):
        try:
            seconds = Fraction(0)
            for field in text.split(":"):
                seconds = 60 * seconds + Fraction(field)
            return seconds
        except ZeroDivisionError:
            pass
    raise ValueError("--at 需要非负秒数或时间码，例如 49.4、1001/30000、00:49.4 或 01:02:03")


def include_marked_times(
    uniform: SamplingPlan, requested: tuple[Fraction, ...], *, verified_fps: Fraction,
) -> tuple[SamplingPlan, tuple[Fraction, ...]]:
    """Keep marked frames in the standard sample budget and report their source-relative times."""
    if not requested:
        return uniform, ()
    if uniform.feature_binning != FEATURE_BINNING_UNIFORM:
        raise ValueError("--at 不能与实验采样混用")
    fps = Fraction(verified_fps)
    count = uniform.duration_s * fps
    if fps <= 0 or count.denominator != 1:
        raise ValueError("--at 需要已验证的显示帧时钟")
    baseline = uniform.frame_indices(fps)
    pinned = set()
    for t in requested:
        if type(t) not in (int, Fraction) or not 0 <= t < uniform.duration_s:
            raise ValueError(f"--at 必须在原片范围内，从 0 秒起且小于 {uniform.duration_s} 秒")
        # Each verified frame is visible until (but not including) the next PTS.
        pinned.add(int(t * fps))
    if len(pinned) > len(baseline):
        raise ValueError(f"--at 指定了 {len(pinned)} 个不同帧，本次只能采样 {len(baseline)} 个时刻。"
                         "请减少标记或增加 --samples 和 --max-requests")
    actual = tuple(Fraction(i) / fps for i in sorted(pinned))
    frames = sorted(pinned.union(baseline))
    if len(frames) == len(baseline):
        return uniform, actual

    def cost(i):
        # Removing an interior point joins two gaps. At the ends there
        # is no sample on the far side, so count the entire uncovered
        # distance instead of half. Break ties near the user's marks.
        if i == 0:
            gap = 2 * frames[1]
        elif i == len(frames) - 1:
            gap = 2 * (int(count) - 1 - frames[-2])
        else:
            gap = frames[i + 1] - frames[i - 1]
        return gap, min(abs(frames[i] - t) for t in pinned)

    while len(frames) > len(baseline):
        removable = (i for i, frame in enumerate(frames) if frame not in pinned)
        frames.pop(min(removable, key=cost))
    times = tuple(Fraction(frame) / fps for frame in frames)
    return replace(uniform, times=times, feature_binning=FEATURE_BINNING_NEAREST), actual


def observation_slots(
    plan: SamplingPlan, layout: SamplingPlan, marked: tuple[Fraction, ...], *, verified_fps: Fraction,
) -> tuple[tuple[Fraction, str], ...]:
    """Observe marks first without changing the IDs of retained images.

    The model sees only one instant per request. Keep the original slot
    names for uniform samples and name inserted frames by their verified
    displayed position. Moving one mark cannot rename another picture.
    """
    names = {t: f"s{i:02d}" for i, t in enumerate(layout.times)}
    slots = [(t, names.get(t, f"f{frame}"))
             for t, frame in zip(plan.times, plan.frame_indices(verified_fps), strict=True)]
    return tuple(sorted(slots, key=lambda item: item[0] not in marked))


def experiment_baseline(duration_s: Fraction, *, verified_fps: Fraction, samples: int = EXPERIMENT_SAMPLES,
                        views: tuple[ViewSpec, ...] | None = None) -> SamplingPlan:
    """Control group of experiment A: the default ``samples`` uniform points.

    Identical times to :func:`plan_sampling`; only the cheap-feature binning
    rule is switched to the same nearest-actual-sample semantics as the
    experiment group, which gives it its own cache identity.
    """
    return replace(plan_sampling(duration_s, samples=samples, views=views, verified_fps=verified_fps),
                   feature_binning=FEATURE_BINNING_NEAREST)


def plan_sampling_with_nominations(
    duration_s: Fraction,
    *,
    verified_fps: Fraction,
    nominations: Iterable[ChangeNomination],
    samples: int = EXPERIMENT_SAMPLES,
    anchors: int = EXPERIMENT_ANCHORS,
    views: tuple[ViewSpec, ...] | None = None,
) -> SamplingPlan:
    """Experiment A (issue #12), experiment group: 8 fixed anchors + <= 4 change points.

    Contract (all arithmetic in exact ``Fraction``):

    * ``verified_fps`` is the real packet-verified CFR. The anchors are
      exactly ``plan_sampling(samples=anchors)`` (8 by default) and are never
      moved or dropped; the control group is :func:`experiment_baseline`.
    * ``nominations`` must be pre-sorted by strictly increasing ``rank`` and
      every time must be an exact displayed frame inside ``[0, duration)``;
      anything else raises ``ValueError`` (off-grid / out-of-bounds input is
      rejected, never snapped). Output is always on-grid and in bounds.
    * Change points (at most ``samples - anchors``, i.e. 4) are taken in rank
      order. A hard cut needs both adjacent displayed frames - an anchor may
      serve as one side, and the pair is never merged even though the two
      frames are far less than half a second apart. Peaks (motion/loudness)
      are merged when they fall inside the half-second neighbourhood of an
      already added change point: clustering on one event costs one point.
      A nomination that does not fit the remaining budget is skipped; a
      cheaper later one may still fit.
    * Any shortfall (few or clustered nominations, no audio track -> no
      loudness peaks) is filled from the largest uncovered gaps by their
      on-grid midpoint, computed arithmetically (no per-frame enumeration),
      so the plan has ``samples`` points whenever the source has that many
      displayed frames; shorter sources yield every available frame.
    """
    duration_s = Fraction(duration_s)
    fps = Fraction(verified_fps)
    if not 1 <= anchors < samples <= MAX_SAMPLES:
        raise ValueError(f"need 1 <= anchors < samples <= {MAX_SAMPLES}")
    anchor_plan = plan_sampling(duration_s, samples=anchors, views=views, verified_fps=fps)
    frame_count = int(duration_s * fps)
    noms = tuple(nominations)
    prev_rank = None
    for n in noms:
        if not isinstance(n, ChangeNomination):
            raise ValueError("nominations must be ChangeNomination instances")
        if prev_rank is not None and n.rank <= prev_rank:
            raise ValueError("nominations must be pre-sorted by strictly increasing rank")
        prev_rank = n.rank
    anchors_frames = anchor_plan.frame_indices(fps)
    chosen: set[int] = set(anchors_frames)
    added: list[int] = []  # change points in acceptance order
    budget = samples - anchors
    merge_frames = PEAK_MERGE_WINDOW_S * fps
    for n in noms:
        frames = n.frames(fps, frame_count)
        if n.kind == "hard-cut":
            uncovered = [f for f in frames if f not in chosen]
            if not uncovered or len(uncovered) > budget:
                continue  # same pair again (covered) or not affordable now
            chosen.update(uncovered)
            added.extend(uncovered)
            budget -= len(uncovered)
            continue
        k = frames[0]
        if k in chosen or any(abs(k - f) <= merge_frames for f in added):
            continue  # exactly observed already, or the same event as an earlier peak
        if budget < 1:
            continue
        chosen.add(k)
        added.append(k)
        budget -= 1
    kept = _fill_largest_gaps(sorted(chosen), frame_count, samples)
    return SamplingPlan(
        times=tuple(Fraction(f) / fps for f in kept), views=anchor_plan.views, duration_s=anchor_plan.duration_s,
        feature_binning=FEATURE_BINNING_NEAREST,
    )


def _fill_largest_gaps(frames: list[int], frame_count: int, samples: int) -> list[int]:
    """Fill open slots with the on-grid midpoint of the largest uncovered gap."""
    chosen = set(frames)
    ordered = sorted(frames)
    while len(ordered) < samples and len(ordered) < frame_count:
        bounds = [-1, *ordered, frame_count]  # gap (a, b) has candidate frames a+1 .. b-1
        best: tuple[int, int, int] | None = None
        for a, b in zip(bounds, bounds[1:]):
            mid = (a + b) // 2
            if a + 1 <= mid <= b - 1 and mid not in chosen and (best is None or b - a > best[0]):
                best = (b - a, mid, a)
        if best is None:
            break
        ordered.append(best[1])
        chosen.add(best[1])
        ordered.sort()
    return ordered
