"""Search saved observations and bind explicit choices to displayed source frames."""
from __future__ import annotations

import math
import re
import unicodedata
from fractions import Fraction
from pathlib import Path

from vibecut.analysis.draft import AnalysisDraft, held_sequence, read_draft
from vibecut.analysis.errors import StructuredOutputError, ValidationFailureError
from vibecut.analysis.frames import fit_frame_window
from vibecut.analysis.validate import parse_json_strict, validate_observations
from vibecut.core.sequence import SequencePlan


def saved_observations(path: Path, project) -> AnalysisDraft:
    try:
        data = parse_json_strict(path.read_text(encoding="utf-8"))
    except StructuredOutputError as exc:
        raise ValueError("分析 JSON 无效或含有重复字段") from exc
    draft = read_draft(data, project.sources, allow_empty=True)
    asset = data.get("asset_id")
    if not isinstance(asset, str) or not asset:
        raise ValueError("分析文件中缺少用于观察的资产编号")
    if any(item.asset_id == asset and item.source_id != draft.source.source_id for item in project.assets):
        raise ValueError("观察资产与原片不一致")
    # Validate the saved labels as data, including old observations without
    # a framing field. Never read camera directions from free text.
    for name, row in draft.images.items():
        try:
            validate_observations({"observations": [row]}, frozenset({name}))
        except ValidationFailureError as exc:
            raise ValueError(f"{name} 的观察描述无效") from exc
        if any(unicodedata.category(ch) == "Cc" for text in [row["scene"], *row["subjects"]] for ch in text):
            raise ValueError(f"{name} 的观察描述含有不可显示的字符")
    return draft


def observation_caption(row: dict) -> str:
    """Keep ordinary Unicode spaces, escape invisible formatting on the console."""
    text = f"{'、'.join(row['subjects'])}  {row['scene']}"
    return "".join(ch if ch.isprintable() or unicodedata.category(ch) == "Zs" else ascii(ch)[1:-1]
                   for ch in text)


def matching_images(draft: AnalysisDraft, query: str | None):
    term = "" if query is None else query.strip().casefold()
    if query is not None and not term:
        raise ValueError("--find 需要提供非空的查找文字")
    for name, row in sorted(draft.images.items(), key=lambda pair: (Fraction(pair[1]["time_rel"]), pair[0])):
        if any(term in s.casefold() for s in [row["scene"], *row["subjects"]]):
            yield name, row


def picture_window(time: Fraction, length: Fraction, duration: Fraction, fps: Fraction, rate: Fraction):
    """Center on a real display instant, moving inward at either boundary."""
    frames = int(length * fps)
    if not frames or length > duration:
        return None
    span = frames / fps
    # Put the chosen source PTS exactly on an output tick where possible.
    # The first and last allowed starts may work even when that is impossible.
    first = max(0, math.ceil((time + span - duration) * fps))
    last = min(frames - 1, int(time * fps))
    starts = []
    if first <= last:
        centered = time - max(first, min(last, frames // 2)) / fps
        starts.append(centered)
        # When upsampling, the first available source frame can be more
        # than one output tick away. Try the nearest source starts too.
        position = centered * rate
        for index in sorted((math.floor(position), math.ceil(position)), key=lambda i: abs(position - i)):
            starts.append(index / rate)

    for left in [*starts, Fraction(0), duration - span]:
        right = left + span
        # Use the renderer's full eligibility test. An inward adjustment
        # here would shorten the explicitly requested number of frames.
        if 0 <= left and right <= duration and fit_frame_window(left, right, fps, [time], rate) == (left, right):
            return left, right
    return None


def picked_sequence(draft: AnalysisDraft, picks: list[list[str]], fps: Fraction, aspect: str) -> SequencePlan:
    video = draft.source.video
    duration = Fraction(video.nb_frames) / video.fps
    requested = []
    for name, raw in picks:
        if name not in draft.images:
            raise ValueError("--pick 需要 observations 列出的完整画面编号")
        if not re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,12}|/[0-9]{1,12})?", raw):
            raise ValueError("--pick 的时长请用正秒数、小数或分数")
        try:
            length = Fraction(raw)
        except ZeroDivisionError as exc:
            raise ValueError("--pick 的时长分母不能为零") from exc
        if length <= 0 or length > duration:
            raise ValueError(f"{name} 的时长必须大于零且不超过原片 {float(duration):.3f} 秒")
        row = draft.images[name]
        requested.append((name, Fraction(row["time_rel"]), length, draft.views[row["view_id"]]))

    shots = []
    for name, t, length, view in requested:
        window = picture_window(t, length, duration, fps, video.fps)
        if window is None:
            hint = "请调整时长或改选其他时刻"
            if fps != video.fps and all(picture_window(at, size, duration, video.fps, video.fps)
                                        for _, at, size, _ in requested):
                hint = "请使用 --source-fps 按原片帧率输出"
            raise ValueError(f"{name} 不足一帧或当前帧率无法显示所选画面，{hint}")
        shots.append((*window, [t], view))
    return held_sequence(draft.source, shots, fps, aspect)


def example_pick(draft: AnalysisDraft, name: str, fps: Fraction) -> tuple[Fraction, bool] | None:
    """Offer only a pick that the preview command can put on its timeline."""
    video = draft.source.video
    size = min(Fraction(4), Fraction(video.nb_frames) / video.fps)
    # A single source picture can last more than four seconds.
    for rate, length in ((fps, size), (video.fps, max(size, 1 / video.fps))):
        try:
            picked_sequence(draft, [[name, str(length)]], rate, "16:9")
        except ValueError:
            continue
        return length, rate != fps
    return None
