"""Read-only version history. Editing always delegates to the saved sequence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from vibecut.analysis.draft import sequence_from_analysis
from vibecut.analysis.errors import StructuredOutputError
from vibecut.analysis.portrait import matches_portrait_crop
from vibecut.analysis.validate import parse_json_strict
from vibecut.analysis.views import default_view_set
from vibecut.core.project import ProjectError
from vibecut.core.sequence import SequencePlan


@dataclass(frozen=True)
class Version:
    key: str
    plan: SequencePlan
    path: Path | None
    status: str

    @property
    def label(self):
        name = self.path.name if self.path else f"未完成 · {self.status}"
        return f"{name}    {self.plan.aspect}    {float(self.plan.duration_rel):.2f} 秒    {self.key[:8]}"


def versions(project):
    events = {event.job_id: (i, event) for i, event in enumerate(project.jobs)}
    for key in sorted(project.sequences, key=lambda key: events.get(key, (-1,))[0], reverse=True):
        event = events.get(key, (None, None))[1]
        status = event.status if event else "无记录"
        path = Path(event.artifact) if status == "succeeded" and event.artifact else None
        yield Version(key, project.sequences[key], path, status)


@dataclass(frozen=True)
class Selection:
    path: Path
    source_id: str
    text: str
    seconds: Fraction
    reasons: dict[int, str]
    view_ids: tuple[str, ...]


def _read_selection(project, saved, path):
    """Read once. A portrait crop may shift the angle, but never the source windows."""
    if not path.is_file():
        raise ValueError("缺少分析记录")
    limit = 16 * 1024**2
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("分析记录过大")
    data = parse_json_strict(raw.decode("utf-8"))
    proposal = sequence_from_analysis(data, project.sources, saved.project_fps, saved.aspect)
    if saved.project_fps not in (project.fps, project.sources[data["source_id"]].video.fps):
        raise ValueError("无法按原时钟重放分析记录")
    views = {view.view_id: view for view in default_view_set()}
    ids = tuple(segment["view_id"] for segment in data["plan"]["segments"])
    for original, actual, view_id in zip(proposal.clips, saved.clips, ids, strict=True):
        if original == actual:
            continue
        # Only the held direction and FOV can change during portrait preflight.
        held = actual.path.camera.keys[0][1]
        if saved.aspect != "9:16" or not matches_portrait_crop(views[view_id], held):
            raise ValueError("分析记录与版本机位不匹配")
        path = original.path
        camera = replace(path.camera, keys=tuple((t, held) for t, _ in path.camera.keys))
        if replace(original, path=replace(path, camera=camera)) != actual:
            raise ValueError("分析记录与版本不匹配")
    return data, ids


_READ_ERRORS = (OSError, KeyError, ValueError, TypeError, OverflowError, ZeroDivisionError, RecursionError,
                StructuredOutputError)


def read_for_reframe(key, views, project, path):
    """Validate the very same data the renderer will consume under the project lock."""
    try:
        data, current = _read_selection(project, project.sequences[key], path)
        if current == views:
            return data
    except _READ_ERRORS:
        pass
    raise ProjectError("分析记录已更改或与所选版本不符，请重新打开工程核对。")


def selection(project, version):
    """Offer a sibling analysis only when the saved shots match."""
    if version.path is None:
        return None
    path = version.path.with_suffix(".analysis.json")
    try:
        data, views = _read_selection(project, version.plan, path)
        focus = data["focus"]["text"]
        if not isinstance(focus, str):
            return None
        reasons = {}
        for i, segment in enumerate(data["plan"]["segments"], 1):
            reason = segment.get("reason")
            score = segment.get("confidence")
            parts = []
            if type(score) in (int, float) and 0 <= score <= 1:
                parts.append(f"模型自评置信度 {score:.0%}")
            if isinstance(reason, str) and reason.strip():
                parts.append(reason.strip()[:160])
            if parts:
                reasons[i] = "初选建议 · " + " · ".join(parts)
        return Selection(path, data["source_id"], focus, Fraction(data["plan"]["target_duration_s"]), reasons, views)
    except _READ_ERRORS:
        # The saved version can still be reviewed and exported offline.
        return None
