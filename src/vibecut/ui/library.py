"""Read-only version history. Editing always delegates to the saved sequence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from vibecut.analysis.draft import sequence_from_analysis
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


def selection(project, version):
    """Offer a sibling analysis only when the validated source windows match."""
    if version.path is None:
        return None
    draft = version.path.with_suffix(".analysis.json")
    try:
        if not draft.is_file() or draft.stat().st_size > 16 * 1024**2:
            return None
        data = json.loads(draft.read_bytes())
        saved = version.plan
        proposal = sequence_from_analysis(data, project.sources, saved.project_fps, saved.aspect)
        if len(proposal.clips) != len(saved.clips):
            return None
        for original, actual in zip(proposal.clips, saved.clips):
            if ((original.source_id, original.cut_in_rel, original.cut_out_rel)
                    != (actual.source_id, actual.cut_in_rel, actual.cut_out_rel)
                    or actual.path.camera.provenance != "derived"):
                return None
        focus = data["focus"]["text"]
        if not isinstance(focus, str):
            return None
        reasons = {}
        for i, segment in enumerate(data["plan"]["segments"], 1):
            reason = segment.get("reason")
            if isinstance(reason, str) and reason.strip():
                reasons[i] = f"初选建议 · {reason.strip()[:160]}"
        return Selection(draft, data["source_id"], focus, Fraction(data["plan"]["target_duration_s"]), reasons)
    except (OSError, KeyError, ValueError, TypeError, OverflowError, ZeroDivisionError, RecursionError):
        # The saved version can still be reviewed and exported offline.
        return None
