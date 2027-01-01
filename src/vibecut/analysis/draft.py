"""Turn the standard CLI analysis v2 into held, source-bound camera shots."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from vibecut.analysis.frames import fit_frame_window
from vibecut.analysis.plan import ANALYSIS_SCHEMA_VERSION
from vibecut.analysis.sampling import include_marked_times, observation_slots, plan_sampling
from vibecut.analysis.select import SelectionParams
from vibecut.analysis.views import ViewSpec
from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView, MediaSource, parse_frac
from vibecut.core.sequence import BoundCameraPath, SequenceClip, SequencePlan


def _saved_time(value, key: str) -> Fraction:
    if not isinstance(value, str) or not all(n.isdecimal() for n in value.split("/")) or value.count("/") != 1:
        raise ValueError(f"{key} 需要精确的非负分数时间")
    return parse_frac(value, name=key)


def _time(row: dict, key: str) -> Fraction:
    return _saved_time(row.get(key), key)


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
        raise ValueError("仅支持 analyze 生成的标准采样和默认视图")
    fps = source.video.fps
    layout = plan_sampling(duration, samples=budget["effective_samples"], verified_fps=fps)
    if len(layout.times) != budget["effective_samples"]:
        raise ValueError("采样点数超过素材的可显示帧数")
    marked = ()
    if "marked_times" in budget:
        raw = budget["marked_times"]
        if not isinstance(raw, list) or not 1 <= len(raw) <= len(layout.times):
            raise ValueError("分析文件的标记时刻列表无效")
        marked = tuple(_saved_time(t, "marked_times") for t in raw)

    # The file records the displayed times, not the user's unsnapped requests.
    sampling, actual = include_marked_times(layout, marked, verified_fps=fps)
    if actual != marked:
        raise ValueError("标记时刻必须是按时间排序且不重复的原片显示帧")
    slots = observation_slots(sampling, layout, actual, verified_fps=fps)
    expected = {f"{slot}.{v.view_id}": (v.view_id, t) for t, slot in slots for v in sampling.views}
    images = _index(data, "observations", "img_id")
    for name, image in images.items():
        if expected.get(name) != (image.get("view_id"), _time(image, "time_rel")):
            raise ValueError("观察图像与采样时刻或视角不一致")
    return {v.view_id: v for v in sampling.views}, images, bool(marked)


def _evidence(segment, view: ViewSpec, candidates, images, start, end, *, marked, person) -> list[Fraction]:
    samples = {_time(o, "time_rel"): o for o in images.values() if o["view_id"] == view.view_id}
    # Validate every reference. On a different output clock, a secondary
    # image cannot substitute for the one that justified the selected cut.
    anchor = _id(segment, "anchor_img_id") if "anchor_img_id" in segment else None
    times = []
    seen = set()
    evidence = _rows(segment, "evidence")
    # Marked drafts postdate explicit anchors. Only older unmarked
    # drafts may rely on any of several pictures surviving a rate change.
    if marked and len(evidence) > 1 and anchor is None:
        raise ValueError("标记镜头有多张证据图但缺少选片主图，请使用原分析文件")
    for ref in evidence:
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
        if marked:
            # Reconstruct the selector's two endpoints for this candidate,
            # before trimming. In person mode they are the first and last
            # primary views, which may be interior samples of the same shot.
            offered = [when for when, o in samples.items() if lo <= when < hi
                       and (not person or o.get("person_framing") == "primary")]
            if not offered or t not in (min(offered), max(offered)):
                raise ValueError("镜头证据并未提供给该候选的选片请求")
        if anchor is None or iid == anchor:
            times.append(t)
    if not times:
        raise ValueError("选片主图缺少对应的镜头证据")
    # Selection merges windows before cutting, then keeps at most four
    # references *inside* the cut. A neighbouring window's own sample can
    # be outside the cut, so check continuity using all observed windows.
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
    result = fit_frame_window(start, end, fps, times, rate)
    if result is not None:
        return result
    message = ("镜头不足一帧，无法以当前帧率导出" if (end - start) * fps < 1
               else "无法在一个输出帧误差内保留镜头的图像证据")
    raise ValueError(message)


@dataclass(frozen=True)
class AnalysisDraft:
    source: MediaSource
    views: dict[str, ViewSpec]
    images: dict[str, dict]
    shots: list[tuple[Fraction, Fraction, list[Fraction], ViewSpec]]
    selected: frozenset[str]


def read_draft(data: dict, sources: dict[str, MediaSource], *, allow_empty: bool = False) -> AnalysisDraft:
    """Verify the bindings even when a user intends to replace the selection."""
    if (not isinstance(data, dict) or type(data.get("schema_version")) is not int
            or data["schema_version"] != ANALYSIS_SCHEMA_VERSION):
        raise ValueError("需要 analyze --out 生成的分析 v2 JSON")
    plan = data.get("plan")
    unselected = (data.get("status") == "partial" and plan is None and data.get("plan_status") is None)
    empty = isinstance(plan, dict) and plan.get("status") == data.get("plan_status") == "empty"
    chosen = (isinstance(plan, dict) and plan.get("status") in ("complete", "short")
              and data.get("plan_status") == plan["status"])
    if (data.get("status") not in ("succeeded", "partial")
            or not (chosen or (allow_empty and (unselected or empty)))):
        raise ValueError("分析未生成可用的非空选片，请检查分析状态和候选")
    source_id = data.get("source_id")
    source = sources.get(source_id) if isinstance(source_id, str) else None
    if not source or source.source_id != source_id:
        raise ValueError("工程缺少匹配的素材，请先用 add-source 登记分析时的原片")
    if source.vfr or not source.video.nb_frames:
        raise ValueError("需要已核验的恒定帧率素材")
    duration = Fraction(source.video.nb_frames) / source.video.fps
    views, images, marked = _observations(data, source, duration)
    focus = data.get("focus")
    if not isinstance(focus, dict):
        raise ValueError("分析文件缺少剪辑重点")
    person = focus.get("priority") == "person"
    candidates = {} if not chosen and data.get("candidates") == [] else _index(data, "candidates", "candidate_id")
    for candidate in candidates.values():
        if (candidate.get("source_id") != source_id or _id(candidate, "view_id") not in views
                or not 0 <= _time(candidate, "start_rel") < _time(candidate, "end_rel") <= duration):
            raise ValueError("候选的素材、视角或时间范围无效")

    if empty and (plan.get("segments") != [] or _time(plan, "total_duration_s") != 0
                  or _time(plan, "target_duration_s") != _time(focus, "target_duration_s")):
        raise ValueError("空选片仍有镜头或不一致的时长")
    if not chosen:
        return AnalysisDraft(source, views, images, [], frozenset())

    limits = SelectionParams()
    segments = _index(plan, "segments", "segment_id")
    if len(segments) > limits.max_segments:
        raise ValueError("镜头数量超出标准选片上限")
    shots = []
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
        times = _evidence(segment, view, candidates, images, start, end, marked=marked, person=person)
        shots.append((start, end, times, view))

    target = _time(plan, "target_duration_s")
    if (not 1 <= target <= 600 or target != _time(focus, "target_duration_s")
            or total != _time(plan, "total_duration_s") or total > target
            or (target - total > limits.tolerance_s) != (plan["status"] == "short")):
        raise ValueError("选片时长、目标与短缺状态不一致")
    selected = frozenset(ref["img_id"] for segment in segments.values() for ref in segment["evidence"])
    return AnalysisDraft(source, views, images, shots, selected)


def sequence_from_analysis(data: dict, sources: dict[str, MediaSource], project_fps: Fraction,
                           aspect: str = "16:9", *, use_source_fps: bool = False) -> SequencePlan:
    """Validate and replay only the original automatic selection."""
    draft = read_draft(data, sources)
    rate = draft.source.video.fps if use_source_fps else project_fps
    return held_sequence(draft.source, draft.shots, rate, aspect)


def held_sequence(source: MediaSource, shots, project_fps: Fraction, aspect: str) -> SequencePlan:
    """Bind verified samples to their own default view and keep confirmation required."""
    source_id = source.source_id
    clips = []
    for start, end, times, view in shots:
        try:
            left, right = _whole_frames(start, end, project_fps, times, source)
        except ValueError as exc:
            # A different clock is a useful retry only for the entire edit.
            rate = source.video.fps
            if project_fps != rate and all(fit_frame_window(a, b, rate, ts, rate) for a, b, ts, _ in shots):
                raise ValueError(f"{exc}，请尝试 --source-fps 使用原片帧率") from exc
            raise ValueError(f"{exc}，请重新分析并检查目标时长和选段范围") from exc
        fov = view.h_fov_deg if aspect == "16:9" else view.vfov_deg()
        held = CameraView(view.yaw_deg, view.pitch_deg, view.roll_deg, fov)
        camera = CameraPath(CONTRACT_VERSION, ((left, held), (right, held)), provenance="derived")
        path = BoundCameraPath(source_id, aspect, camera, schema_version=2)
        clips.append(SequenceClip(source_id, left, right, path))
    sequence = SequencePlan(tuple(clips), project_fps, aspect, audio=source.audio is not None)
    sequence.validate_sources({source_id: source})
    return sequence
