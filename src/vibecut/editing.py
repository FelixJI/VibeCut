"""Select and trim saved shots without changing their source-bound cameras."""
from __future__ import annotations

from dataclasses import replace

from vibecut.core.sequence import SequencePlan


def resolve_sequence(sequences: dict[str, SequencePlan], reference: str) -> tuple[str, SequencePlan]:
    """Resolve the full saved job ID, or an unambiguous prefix."""
    if not sequences:
        raise ValueError("工程中还没有保存的镜头版本，请先生成一次序列预览")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("请提供 shots 列出的版本编号")
    if reference in sequences:
        return reference, sequences[reference]
    if len(reference) < 8:
        raise ValueError("请至少输入版本编号的前 8 位")
    matches = [key for key in sequences if key.startswith(reference)]
    if not matches:
        raise ValueError("未找到该版本，请用 shots 查看可用编号")
    if len(matches) > 1:
        raise ValueError("该编号匹配多个版本，请输入更长或完整的编号")
    key, = matches
    return key, sequences[key]


def recut_sequence(plan: SequencePlan, *, keep: list[int] | None = None,
                   trims: list[tuple[int, int, int]] | None = None) -> SequencePlan:
    """Use one-based *original* shot numbers, even after a reorder."""
    count = len(plan.clips)
    order = list(range(1, count + 1)) if keep is None else keep
    if not order:
        raise ValueError("至少要保留一个镜头")
    if any(type(n) is not int or not 1 <= n <= count for n in order):
        raise ValueError(f"镜头编号须为 1 到 {count} 的整数")
    selected = set(order)
    if len(selected) != len(order):
        raise ValueError("保留的镜头编号不能重复")

    clips = list(plan.clips)
    trimmed = set()
    for number, head, tail in trims or ():
        if type(number) is not int or number not in selected:
            raise ValueError("只能裁剪保留的镜头，请使用原版本的镜头编号")
        if number in trimmed:
            raise ValueError(f"镜头 {number} 只能指定一次裁剪")
        if any(type(n) is not int or n < 0 for n in (head, tail)):
            raise ValueError("头尾裁剪帧数须为非负整数")
        clip = clips[number - 1]
        frames = clip.duration_rel * plan.project_fps
        if head + tail >= frames:
            raise ValueError(f"镜头 {number} 共 {frames} 帧，至少保留一帧")
        # Keys and hard cuts are expressed on the source clock. Only move
        # the endpoints, leaving the camera and its manual/derived status intact.
        if head or tail:
            clips[number - 1] = replace(
                clip, cut_in_rel=clip.cut_in_rel + head / plan.project_fps,
                cut_out_rel=clip.cut_out_rel - tail / plan.project_fps,
                sampling_window=clip.sampling_window or (clip.cut_in_rel, clip.cut_out_rel),
            )
        trimmed.add(number)
    result = tuple(clips[n - 1] for n in order)
    version = 2 if any(c.sampling_window is not None for c in result) else 1
    return replace(plan, clips=result, schema_version=version)
