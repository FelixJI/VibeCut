"""Select, trim and redirect saved shots while preserving the source clock."""
from __future__ import annotations

from array import array
from dataclasses import replace
from fractions import Fraction

from vibecut.core.contracts import CameraView
from vibecut.core.geometry import v360_args
from vibecut.core.sequence import SequenceClip, SequencePlan, sequence_version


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


def assemble_sequence(sequences: dict[str, SequencePlan], takes: list[tuple[str, int]],
                      *, mute: bool = False) -> SequencePlan:
    """Join whole saved shots in take order, keeping their original sampling windows."""
    if not takes:
        raise ValueError("请用 --take 至少选择一个镜头")
    if not isinstance(mute, bool):
        raise ValueError("静音设置须为布尔值")
    first = None
    clips = []
    for position, (reference, number) in enumerate(takes, 1):
        try:
            _, plan = resolve_sequence(sequences, reference)
            if type(number) is not int or not 1 <= number <= len(plan.clips):
                raise ValueError(f"该版本的镜头编号须为 1 到 {len(plan.clips)} 的整数")
            if first is None:
                first = plan
            if plan.aspect != first.aspect or plan.project_fps != first.project_fps:
                raise ValueError("请用 shots 选择画幅和输出帧率与第一段相同的版本")
            if not mute and plan.audio != first.audio:
                raise ValueError("保声和静音版本不能直接混剪。若要整片静音，请加 --mute")
        except ValueError as exc:
            raise ValueError(f"第 {position} 个 --take 无法使用。{exc}") from exc
        clips.append(plan.clips[number - 1])
    result = tuple(clips)
    return replace(first, clips=result, audio=first.audio and not mute, schema_version=sequence_version(result))


def _check_angles(yaw: float, pitch: float, fov: float, aspect: str):
    if not (-180 <= yaw <= 180 and -90 <= pitch <= 90 and 0 < fov < 180):
        raise ValueError("水平角须在 -180 到 180 度，俯仰角在 -90 到 90 度，水平视野大于 0 且小于 180 度")
    # v360 accepts single-precision options after six-place serialization.
    # A zero FOV silently requests its default. At 180° a flat view can flip.
    w, h = (9, 16) if aspect == "9:16" else (16, 9)
    opts = v360_args(CameraView(h_fov_deg=fov), w, h)
    angles = array("f", (float(opts[k]) for k in ("h_fov", "v_fov")))
    if not all(0 < value < 180 for value in angles):
        raise ValueError("当前画幅下视野过于接近 0 或 180 度，请让视野远离这两个极值")


def _redirect(clip: SequenceClip, changes: dict[Fraction, CameraView], fixed: bool,
              moves: dict[Fraction, Fraction]) -> SequenceClip:
    previous = clip.path.camera
    start, end = clip.sampling_window or (clip.cut_in_rel, clip.cut_out_rel)
    keep = not fixed and previous.provenance == "user"
    keys = dict(clip.explicit_keys) if keep else {}
    if any(old not in keys or new in keys for old, new in moves.items()):
        raise ValueError("原位置必须有已存手工关键帧，目标位置不能占用其它关键帧")
    for old, new in moves.items():
        keys[new] = keys.pop(old)
    keys.update(changes)
    # Do not treat playback holds as new manual input on the next edit.
    # Otherwise adding the same keys one at a time changes the camera.
    held = (min(keys) > start, max(keys) < end)
    if held[0]:
        keys[start] = keys[min(keys)]
    if held[1]:
        keys[end] = keys[max(keys)]
    manual = replace(previous, keys=tuple(sorted(keys.items())), provenance="user")
    path = replace(clip.path, camera=manual, cuts=clip.path.cuts if keep else (), schema_version=1)
    return replace(clip, path=path, redirected_auto=clip.selected_automatically, held_edges=held)


def _manual_cameras(clips: list[SequenceClip], selected: set[int], rate: Fraction, views, keyframes, moves):
    static: set[int] = set()
    points: dict[int, dict[Fraction, CameraView]] = {}
    for fixed, rows in ((True, views), (False, keyframes)):
        for row in rows or ():
            try:
                if len(row) != (4 if fixed else 5) or any(type(x) not in (int, str) for x in row[:-3]):
                    raise ValueError
                number = int(row[0])
                frame = 0 if fixed else int(row[1])
                yaw, pitch, fov = map(float, row[-3:])
            except (TypeError, ValueError, OverflowError):
                raise ValueError("请用整数镜头编号、帧号与以度数表示的角度") from None
            if number not in selected:
                raise ValueError("只能调整保留的镜头，请使用原版本的镜头编号")
            clip = clips[number - 1]
            count = int(clip.duration_rel * rate)
            if not 0 <= frame < count:
                raise ValueError(f"镜头 {number} 可用帧为 0 到 {count - 1}，以本次裁剪后的镜头为准")
            if number in static or (fixed and number in points):
                raise ValueError(f"镜头 {number} 只能指定一次固定机位，不能与关键帧混用")
            _check_angles(yaw, pitch, fov, clip.path.aspect)
            when = clip.cut_in_rel + Fraction(frame) / rate
            changes = points.setdefault(number, {})
            if when in changes:
                raise ValueError(f"不能重复指定镜头 {number} 的第 {frame} 帧")
            if fixed:
                static.add(number)
            changes[when] = CameraView(yaw, pitch, clip.path.evaluate(when).roll_deg, fov)

    # Match an explicit original key, never an interpolated direction or a
    # playback hold. Do not silently replace a different lock or a hard cut.
    moved: dict[int, dict[Fraction, Fraction]] = {}
    for number, before, after in moves or ():
        if any(type(v) is not int for v in (number, before, after)) or number not in selected:
            raise ValueError("移动关键帧须使用保留的镜头编号和两个整数帧号")
        clip = clips[number - 1]
        if number in static or clip.path.camera.provenance != "user":
            raise ValueError("只能移动已保存的手工关键帧，不能同时指定固定机位")
        count = int(clip.duration_rel * rate)
        if min(before, after) < 0 or max(before, after) >= count or before == after:
            raise ValueError(f"请在镜头 {number} 的 0 到 {count - 1} 帧内选择两个不同的位置")
        old = clip.cut_in_rel + before / rate
        new = clip.cut_in_rel + after / rate
        if any(min(old, new) <= cut <= max(old, new) for cut in clip.path.cuts):
            raise ValueError("不能移动或跨过已有跳切")
        shifts = moved.setdefault(number, {})
        changes = points.setdefault(number, {})
        if old in shifts or new in shifts.values() or old in changes or new in changes:
            raise ValueError("不能重复移动或同时修改同一个关键帧")
        shifts[old] = new

    for number, changes in points.items():
        clips[number - 1] = _redirect(clips[number - 1], changes, number in static, moved.get(number, {}))


def recut_sequence(plan: SequencePlan, *, keep: list[int] | None = None,
                   trims: list[tuple[int, int, int]] | None = None,
                   views=None, keyframes=None, move_keys: list[tuple[int, int, int]] | None = None) -> SequencePlan:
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
    _manual_cameras(clips, selected, plan.project_fps, views, keyframes, move_keys)
    result = tuple(clips[n - 1] for n in order)
    version = sequence_version(result)
    return replace(plan, clips=result, schema_version=version)
