"""Map the displayed output frame to the saved shot. All edits use original shot numbers."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from vibecut.analysis.views import ViewSpec
from vibecut.core.contracts import CameraView
from vibecut.core.sequence import SequencePlan
from vibecut.editing import recut_sequence


def ranges(plan: SequencePlan):
    """Half-open frame ranges in the saved preview, before pending edits."""
    start = 0
    for number, clip in enumerate(plan.clips, 1):
        stop = start + int(clip.duration_rel * plan.project_fps)
        yield number, start, stop
        start = stop


def locate(plan, tick):
    for number, start, end in ranges(plan):
        if start <= tick < end:
            clip = plan.clips[number - 1]
            at = clip.cut_in_rel + Fraction(tick - start, 1) / plan.project_fps
            return number, tick - start, clip.path.evaluate(at)
    raise ValueError("当前帧不在已保存的预览里")


def point_at(plan, tick, x, y):
    """Take a direction from the displayed picture, before pending changes."""
    if not (0 <= x < 1 and 0 <= y < 1):
        raise ValueError("请在画面内点选")
    number, offset, view = locate(plan, tick)
    width, height = (640, 360) if plan.aspect == "16:9" else (360, 640)
    lens = ViewSpec("preview", view.yaw_deg, view.pitch_deg, view.roll_deg, view.h_fov_deg, width, height)
    yaw, pitch = lens.direction_at_px(x * width, y * height)
    return number, offset, CameraView(yaw, pitch, view.roll_deg, view.h_fov_deg)


@dataclass
class Changes:
    # Frames in this structure count from the start of each *displayed* shot.
    # Only convert to the trimmed shot's timeline when applying the changes.
    trims: dict[int, tuple[int, int]] = field(default_factory=dict)
    views: dict[int, CameraView] = field(default_factory=dict)
    keys: dict[int, dict[int, CameraView]] = field(default_factory=dict)

    def options(self, plan, order):
        trims = [(n, *self.trims[n]) for n in order if n in self.trims]
        edited = recut_sequence(plan, keep=order, trims=trims)
        options = ["--keep", *order]
        for number, head, tail in trims:
            options.extend(("--trim", number, head, tail))
        for number, clip in zip(order, edited.clips, strict=True):
            head, _ = self.trims.get(number, (0, 0))
            if number in self.views:
                view = self.views[number]
                options.extend(("--view", number, view.yaw_deg, view.pitch_deg, view.h_fov_deg))
            for frame, view in sorted(self.keys.get(number, {}).items()):
                if not 0 <= frame - head < clip.duration_rel * plan.project_fps:
                    raise ValueError(f"第 {number} 段的关键帧在裁剪范围以外，请先移到保留区间")
                options.extend(("--keyframe", number, frame - head, view.yaw_deg, view.pitch_deg, view.h_fov_deg))
        return options


def keep_locked(previous, previous_id, offered, offered_id):
    """Refill only unlocked positions. Never repeat footage already protected by a lock."""
    if (previous.aspect, previous.project_fps, previous.audio) != (
            offered.aspect, offered.project_fps, offered.audio):
        raise ValueError("重选需保持原版本的画幅、帧率和声音设置")
    locked = {i: clip for i, clip in enumerate(previous.clips, 1) if clip.path.camera.provenance == "user"}
    candidates = iter(
        n for n, shot in enumerate(offered.clips, 1)
        if not any(shot.source_id == saved.source_id
                   and shot.cut_in_rel < saved.cut_out_rel and saved.cut_in_rel < shot.cut_out_rel
                   for saved in locked.values())
    )
    options = []
    for n in range(1, len(previous.clips) + 1):
        if n in locked:
            options.extend(("--take", previous_id, n))
        else:
            replacement = next(candidates, None)
            if replacement is None:
                raise ValueError("可替换的片段不足，保留原版本。新选片可在版本列表单独查看。")
            options.extend(("--take", offered_id, replacement))
    return options
