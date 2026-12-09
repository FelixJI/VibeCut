"""Conservative anonymous recurrence evidence within one project."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby, islice


MAX_SIGHTINGS = 512
OVERLAP_CHORD = 2 * math.sin(math.radians(3 / 2))


@dataclass(frozen=True)
class FaceSighting:
    source_id: str
    window_id: str
    time: Fraction
    view_id: str
    face_index: int
    yaw: float
    pitch: float
    embedding: tuple[float, ...]
    background: bool = False


@dataclass(frozen=True)
class CastCandidate:
    sightings: tuple[FaceSighting, ...]
    window_count: int


@dataclass(frozen=True)
class CastReport:
    candidates: tuple[CastCandidate, ...]
    unresolved: tuple[FaceSighting, ...]


def _key(item: FaceSighting):
    return item.source_id, item.time, item.view_id, item.face_index


@dataclass(frozen=True)
class _Prepared:
    item: FaceSighting
    unit: tuple[float, ...]
    direction: tuple[float, float, float]


def _prepare(item: FaceSighting) -> _Prepared:
    if not isinstance(item, FaceSighting):
        raise ValueError("expected a face sighting")
    if any(not isinstance(x, str) or not x.strip() for x in (item.source_id, item.window_id, item.view_id)):
        raise ValueError("source, window and view IDs must be non-empty strings")
    if not isinstance(item.time, Fraction) or item.time < 0:
        raise ValueError("sighting time must be a nonnegative Fraction")
    if type(item.face_index) is not int or item.face_index < 0 or type(item.background) is not bool:
        raise ValueError("face index and background marker are invalid")
    if not math.isfinite(item.yaw) or not math.isfinite(item.pitch) or abs(item.pitch) > 90:
        raise ValueError("invalid sphere direction")
    if not 1 <= len(item.embedding) <= 512 or any(not math.isfinite(v) for v in item.embedding):
        raise ValueError("expected a bounded finite feature vector")
    scale = max(map(abs, item.embedding))
    if scale == 0:
        raise ValueError("feature vector cannot be zero")
    scaled = tuple(v / scale for v in item.embedding)
    norm = math.hypot(*scaled)
    yaw, pitch = map(math.radians, (item.yaw, item.pitch))
    direction = math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)
    return _Prepared(item, tuple(v / norm for v in scaled), direction)


def _can_share(a: _Prepared, b: _Prepared) -> bool:
    if (a.item.source_id, a.item.time) != (b.item.source_id, b.item.time):
        return True
    return a.item.view_id != b.item.view_id and math.dist(a.direction, b.direction) <= OVERLAP_CHORD


def _similarity(left: _Prepared, right: _Prepared) -> float:
    return sum(a * b for a, b in zip(left.unit, right.unit))


def _competing_sightings(frame, groups, same_threshold, different_threshold):
    # Resolve claims on prior sightings before adding anyone at this timestamp.
    disputed = set()
    for group in groups:
        possible = [seen for seen in frame
                    if any(_similarity(seen, member) >= different_threshold for member in group)]
        for i, left in enumerate(possible):
            for right in possible[i + 1:]:
                if not _can_share(left, right) or _similarity(left, right) < same_threshold:
                    disputed.update((_key(left.item), _key(right.item)))
    return disputed


def rank_cast(sightings, *, same_threshold: float = 0.50, different_threshold: float = 0.363) -> CastReport:
    """Suggest all groups recurring in at least two verified windows.

    The caller supplies a single project's sightings and has verified that its
    source-relative times belong to nonoverlapping half-open windows. Matches
    require complete-link agreement, with no competing plausible group.
    """
    if not -1 <= different_threshold < same_threshold <= 1:
        raise ValueError("require -1 <= different threshold < same threshold <= 1")
    observations = tuple(_prepare(item) for item in islice(sightings, MAX_SIGHTINGS + 1))
    if len(observations) > MAX_SIGHTINGS:
        raise ValueError(f"cast experiment supports at most {MAX_SIGHTINGS} sightings")
    if len({len(seen.unit) for seen in observations}) > 1:
        raise ValueError("all feature vectors must have the same dimension")
    if len({_key(seen.item) for seen in observations}) != len(observations):
        raise ValueError("duplicate face sighting")

    groups: list[list[_Prepared]] = []
    unresolved = []
    ordered = sorted(observations, key=lambda entry: _key(entry.item))
    for _, at_time in groupby(ordered, key=lambda entry: (entry.item.source_id, entry.item.time)):
        frame = tuple(at_time)
        disputed = _competing_sightings(frame, groups, same_threshold, different_threshold) if len(frame) > 1 else set()
        for seen in frame:
            if _key(seen.item) in disputed:
                unresolved.append(seen.item)
                continue
            matching = []
            ambiguous = False
            for group in groups:
                if any(not _can_share(member, seen) for member in group):
                    continue
                similarities = [_similarity(seen, member) for member in group]
                if min(similarities) >= same_threshold:
                    matching.append(group)
                elif max(similarities) >= different_threshold:
                    ambiguous = True
            if ambiguous or len(matching) > 1:
                unresolved.append(seen.item)
            elif matching:
                matching[0].append(seen)
            else:
                groups.append([seen])

    candidates = []
    for group in groups:
        members = tuple(entry.item for entry in group)
        windows = {(item.source_id, item.window_id) for item in members if not item.background}
        if len(windows) >= 2:
            candidates.append(CastCandidate(members, len(windows)))
    candidates.sort(key=lambda entry: (-entry.window_count, _key(entry.sightings[0])))
    return CastReport(tuple(candidates), tuple(unresolved))
