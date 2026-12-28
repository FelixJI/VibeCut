"""Turn the standard CLI analysis v2 into held, source-bound camera shots."""

from __future__ import annotations

import math
from fractions import Fraction

from vibecut.analysis.plan import ANALYSIS_SCHEMA_VERSION
from vibecut.analysis.sampling import plan_sampling
from vibecut.analysis.select import SelectionParams
from vibecut.analysis.views import ViewSpec
from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView, MediaSource, parse_frac
from vibecut.core.sequence import BoundCameraPath, SequenceClip, SequencePlan


def _time(row: dict, key: str) -> Fraction:
    value = row.get(key)
    if not isinstance(value, str) or not all(n.isdecimal() for n in value.split("/")) or value.count("/") != 1:
        raise ValueError(f"{key} 需要精确的非负分数时间")
    return parse_frac(value, name=key)


def _rows(row: dict, key: str) -> list[dict]:
    items = row.get(key)
    if not isinstance(items, list) or not items or not all(isinstance(item, dict) for item in items):
        raise ValueError(f"{key} 缺失、为空或格式不正确")
    return items


def _id(item: dict, field: str) -> str:
    name = item.get(field)
    if not isinstance(name, str) or not name:
        raise ValueError(f"{field} 缺失或格式不正确")
    return name


def _index(row: dict, key: str, field: str) -> dict[str, dict]:
    result = {}
    for item in _rows(row, key):
        name = _id(item, field)
        if name in result:
            raise ValueError(f"{field} 重复")
        result[name] = item
    return result


def _observations(data: dict, source: MediaSource, duration: Fraction):
    metering = data.get("metering")
    budget = metering.get("budget") if isinstance(metering, dict) else None
    if not isinstance(budget, dict) or type(budget.get("effective_samples")) is not int:
        raise ValueError("分析文件缺少有效采样数")
    if "sampling_plan" in budget or "observation_views" in budget:
        raise ValueError("仅支持 analyze 生成的标准均匀采样和默认视图")
    sampling = plan_sampling(duration, samples=budget["effective_samples"], verified_fps=source.video.fps)
    if len(sampling.times) != budget["effective_samples"]:
        raise ValueError("采样点数超过素材的可显示帧数")
    expected = {f"s{i:02d}.{v.view_id}": (v.view_id, t)
                for i, t in enumerate(sampling.times) for v in sampling.views}
    images = _index(data, "observations", "img_id")
    for name, image in images.items():
        if expected.get(name) != (image.get("view_id"), _time(image, "time_rel")):
            raise ValueError("观察图像与采样时刻或视角不一致")
    return {v.view_id: v for v in sampling.views}, images


def _evidence(segment, view: ViewSpec, candidates, images, start, end) -> list[Fraction]:
    times = []
    seen = set()
    for ref in _rows(segment, "evidence"):
        cid, iid = _id(ref, "candidate_id"), _id(ref, "img_id")
        if (cid, iid) in seen or len(seen) == 4:
            raise ValueError("镜头证据重复或超出上限")
        seen.add((cid, iid))
        image, candidate = images.get(iid), candidates.get(cid)
        direction = ref.get("view_direction_yaw_pitch_deg")
        if (ref.get("direction_kind") != "view-center"
                or direction != [view.yaw_deg, view.pitch_deg]
                or not all(type(value) in (float, int) for value in direction)):
            raise ValueError("镜头方向必须是所选视图的中心")
        if (not candidate or not image or ref.get("source_id") != segment["source_id"]
                or any(item.get("view_id") != view.view_id for item in (ref, candidate, image))):
            raise ValueError("镜头、候选、证据和观察图像必须来自同一素材和视角")
        t = _time(ref, "time_rel")
        lo, hi = _time(candidate, "start_rel"), _time(candidate, "end_rel")
        if not (t == _time(image, "time_rel") and start <= t < end and lo <= t < hi):
            raise ValueError("证据时刻不匹配或在镜头、候选窗口之外")
        times.append(t)
    # Selection merges windows before cutting, then keeps at most four
    # references *inside* the cut. A neighbouring window's own sample can
    # be outside the cut, so check continuity using all observed windows.
    samples = [_time(o, "time_rel") for o in images.values() if o["view_id"] == view.view_id]
    ranges = [(_time(c, "start_rel"), _time(c, "end_rel")) for c in candidates.values()
              if c["view_id"] == view.view_id]
    covered = start
    for lo, hi in sorted(ranges):
        if lo <= covered < hi and any(lo <= t < hi for t in samples):
            covered = hi
    if covered < end:
        raise ValueError("候选证据未连续覆盖所选镜头")
    return times


def _whole_frames(start: Fraction, end: Fraction, fps: Fraction, times: list[Fraction],
                  source: MediaSource) -> tuple[Fraction, Fraction]:
    """Match the displayed source picture at each output PTS."""
    rate = source.video.fps
    first = math.ceil(start * rate) / rate
    if (end - start) * fps < 1:
        raise ValueError("镜头不足一帧，无法以工程帧率导出")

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
        retained = 0
        for t in times:
            # The first output tick at or after t must precede the next
            # displayed source picture and the end of this shot.
            n = math.ceil((t - left) * fps)
            if left <= t and n < frames and n / fps < t - left + 1 / rate:
                retained += 1
        # Avoid dropping a valid output frame just to snap to an input PTS.
        score = retained, frames, visible == left
        if retained and (best is None or score > best[0]):
            best = score, left, left + frames / fps
    if best is None:
        raise ValueError("无法在一个输出帧误差内保留镜头的图像证据，请尝试 --source-fps 使用原片帧率")
    return best[1], best[2]


def sequence_from_analysis(data: dict, sources: dict[str, MediaSource], project_fps: Fraction,
                           aspect: str = "16:9", *, use_source_fps: bool = False) -> SequencePlan:
    """Validate an analyze --out document before creating a derived sequence.

    Use only registered source metadata and the standard sampling geometry.
    Never treat model text, paths, or image coordinates as camera instructions.
    """
    if (not isinstance(data, dict) or type(data.get("schema_version")) is not int
            or data["schema_version"] != ANALYSIS_SCHEMA_VERSION):
        raise ValueError("需要 analyze --out 生成的分析 v2 JSON")
    plan = data.get("plan")
    if (data.get("status") not in ("succeeded", "partial") or not isinstance(plan, dict)
            or plan.get("status") not in ("complete", "short") or data.get("plan_status") != plan["status"]):
        raise ValueError("分析未生成可用的非空选片，请检查分析状态和候选")
    source_id = data.get("source_id")
    source = sources.get(source_id) if isinstance(source_id, str) else None
    if not source or source.source_id != source_id:
        raise ValueError("工程缺少匹配的素材，请先用 add-source 登记分析时的原片")
    if source.vfr or not source.video.nb_frames:
        raise ValueError("需要已核验的恒定帧率素材")
    if use_source_fps:
        project_fps = source.video.fps
    duration = Fraction(source.video.nb_frames) / source.video.fps
    views, images = _observations(data, source, duration)
    candidates = _index(data, "candidates", "candidate_id")
    for candidate in candidates.values():
        if (candidate.get("source_id") != source_id or _id(candidate, "view_id") not in views
                or not 0 <= _time(candidate, "start_rel") < _time(candidate, "end_rel") <= duration):
            raise ValueError("候选的素材、视角或时间范围无效")

    limits = SelectionParams()
    segments = _index(plan, "segments", "segment_id")
    if len(segments) > limits.max_segments:
        raise ValueError("镜头数量超出标准选片上限")
    clips = []
    previous_end = total = Fraction(0)
    for segment in segments.values():
        view = views.get(_id(segment, "view_id"))
        if not view or segment.get("source_id") != source_id or segment.get("provenance") != "ai-draft":
            raise ValueError("镜头的素材、视角或自动选片标记无效")
        start, end = _time(segment, "cut_in_rel"), _time(segment, "cut_out_rel")
        if (not previous_end <= start < end <= duration or end - start != _time(segment, "duration_rel")
                or end - start > limits.max_segment_s):
            raise ValueError("镜头顺序、范围或时长无效，请检查重叠和越界")
        previous_end = end
        total += end - start
        times = _evidence(segment, view, candidates, images, start, end)
        left, right = _whole_frames(start, end, project_fps, times, source)
        fov = view.h_fov_deg if aspect == "16:9" else view.vfov_deg()
        held = CameraView(view.yaw_deg, view.pitch_deg, view.roll_deg, fov)
        camera = CameraPath(CONTRACT_VERSION, ((left, held), (right, held)), provenance="derived")
        path = BoundCameraPath(source_id, aspect, camera, schema_version=2)
        clips.append(SequenceClip(source_id, left, right, path))

    target = _time(plan, "target_duration_s")
    if (not 1 <= target <= 600 or not isinstance(data.get("focus"), dict)
            or target != _time(data["focus"], "target_duration_s")
            or total != _time(plan, "total_duration_s") or total > target
            or (target - total > limits.tolerance_s) != (plan["status"] == "short")):
        raise ValueError("选片时长、目标与短缺状态不一致")
    sequence = SequencePlan(tuple(clips), project_fps, aspect, audio=source.audio is not None)
    sequence.validate_sources(sources)
    return sequence
