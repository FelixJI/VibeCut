"""Analysis orchestration: cheap features -> candidates -> observe -> select.

Budget/cancel/caching semantics (task #5):
  * every stage is timed and metered; request count, retry count, cache hits
    and durations end up in the public :class:`MeteringReport`;
  * global budgets (max model requests, total model time) are checked
    before every request and during active HTTP - exceeding them yields a partial, reviewable result,
    never an unbounded run;
  * cancellation is honoured between requests/stages and inside ffmpeg/HTTP;
  * two-level caching: prompt-independent visual observations (cheap
    features + per-batch image observations) vs prompt/duration-dependent
    selections - a changed focus reuses observations but never old selections;
  * when the model is unavailable the run returns ``ai-unavailable`` with
    candidates for the manual path - never a rule-based fallback disguised
    as AI success.

The analysis never writes the project file: no revision can be created or
overwritten by a late response, and manual locks stay untouched.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Optional

from vibecut.analysis import cachekeys
from vibecut.analysis.candidates import candidate_observations as _candidate_observations
from vibecut.analysis.candidates import discover_candidates, general_scenery, observed_candidates
from vibecut.analysis.framing import compare_person_moments, person_candidates, person_samples, recurring_views, stable_person_spans
from vibecut.analysis.errors import AIUnavailableError, AnalysisError, BudgetExhaustedError, ExtractionError, ModelCancelledError, SourceUnavailableError
from vibecut.analysis.features import compute_features, features_from_json, features_to_json
from vibecut.analysis.coverage import describe_coverage, resolve_coverage
from vibecut.analysis.focus import FocusSpec
from vibecut.analysis.model import ModelClient
from vibecut.analysis.plan import ANALYSIS_SCHEMA_VERSION, AnalysisResult, CandidateWindow, MeteringReport, Observation, SelectionPlan
from vibecut.analysis.sampling import SamplingPlan, include_marked_times, observation_slots, plan_sampling
from vibecut.analysis.select import SelectionParams, build_selection_plan
from vibecut.analysis.subjects import subject_evidence
from vibecut.analysis.subject_views import subject_candidates
from vibecut.analysis.transport import LoopbackTransport, validate_endpoint
from vibecut.core.cache import Cache, CacheError
from vibecut.core.contracts import MediaSource, NormalizedAsset
from vibecut.core.proc import ProcessError

DEFAULT_ENDPOINT = "http://127.0.0.1:1234"
DEFAULT_MODEL = "qwen3.8-27b@q4_k_xl"  # user-selected local model; probe-verified before use


@dataclass(frozen=True)
class AnalysisConfig:
    endpoint: str = DEFAULT_ENDPOINT
    model_id: Optional[str] = DEFAULT_MODEL
    samples: int = 12
    image_width: int = 768
    image_height: int = 432
    max_model_requests: int = 32
    max_images_per_request: int = 8
    max_request_input_bytes: int = 6_000_000
    model_timeout_s: float = 300.0
    total_model_budget_s: float = 900.0
    max_repair_retries: int = 1
    max_candidates: int = 24
    ffmpeg_timeout_s: float = 300.0
    selection_max_tokens: int = 4096
    temperature: float = 0.2
    allow_jit_load: bool = False  # explicit opt-in: first chat request may load the model

    marked_times: tuple[Fraction, ...] = ()

    def __post_init__(self):
        if not isinstance(self.marked_times, tuple) or any(
                type(t) not in (int, Fraction) or t < 0 for t in self.marked_times):
            raise ValueError("--at 需要非负的精确原片时间")
        for name, low, high in (("samples", 1, 64), ("max_model_requests", 0, 1024),
                                ("max_images_per_request", 1, 8), ("max_request_input_bytes", 1, 64_000_000),
                                ("max_repair_retries", 0, 1), ("max_candidates", 14, 256),
                                ("image_width", 16, 4096), ("image_height", 16, 4096), ("selection_max_tokens", 256, 8192)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in {low}..{high}")
        for name in ("model_timeout_s", "total_model_budget_s", "ffmpeg_timeout_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be finite and in 0..2")

    def sampling_for(self, source: MediaSource) -> tuple[SamplingPlan, SamplingPlan, tuple[Fraction, ...]]:
        """Choose display frames within the existing request/repair budget."""
        from vibecut.analysis.views import default_view_set

        views = tuple(replace(v, width=self.image_width, height=self.image_height) for v in default_view_set())
        batches = (len(views) + self.max_images_per_request - 1) // self.max_images_per_request
        # Reserve selection and one repair. A fully cached sample may also be used at zero budget.
        count = min(self.samples, max(1, (self.max_model_requests - 2) // batches))
        fps = source.video.fps
        layout = plan_sampling(_source_duration_s(source), samples=count, views=views, verified_fps=fps)
        selected, marked = include_marked_times(layout, self.marked_times, verified_fps=fps)
        return layout, selected, marked

    def budget_json(self) -> dict:
        return {
            "endpoint": self.endpoint, "model_id": self.model_id, "samples": self.samples,
            "max_model_requests": self.max_model_requests, "max_images_per_request": self.max_images_per_request,
            "max_request_input_bytes": self.max_request_input_bytes,
            "model_timeout_s": self.model_timeout_s, "total_model_budget_s": self.total_model_budget_s,
            "max_repair_retries": self.max_repair_retries, "max_candidates": self.max_candidates,
            "temperature": self.temperature, "allow_jit_load": self.allow_jit_load,
            "selection_max_tokens": self.selection_max_tokens,
        }


def _source_duration_s(source: MediaSource) -> Fraction:
    if source.video.nb_frames:
        return Fraction(source.video.nb_frames) / source.video.fps
    raise SourceUnavailableError("source has no verified frame count; refusing to guess duration")


def _cheap_stream_fps(duration_s: Fraction, *, max_frames: int = 1200) -> Fraction:
    fps = Fraction(2)
    frames = fps * duration_s
    if frames > max_frames:
        fps = Fraction(max_frames) / duration_s
    return fps.limit_denominator(1000) if fps.denominator != 1 else fps


class _StageTimer:
    def __init__(self, metering: MeteringReport, name: str) -> None:
        self.metering = metering
        self.name = name

    def __enter__(self) -> "_StageTimer":
        self.start = time.monotonic()
        return self

    def __exit__(self, *exc) -> None:
        self.metering.stage_timings[self.name] = self.metering.stage_timings.get(self.name, 0.0) + (time.monotonic() - self.start)


@dataclass(frozen=True)
class PreparedModel:
    config: AnalysisConfig
    client: ModelClient
    info: dict


def _client(config, metering, transport=None):
    transport = transport or LoopbackTransport(config.endpoint, request_timeout_s=config.model_timeout_s)
    return ModelClient(
        transport, config.model_id, metering=metering,
        request_timeout_s=config.model_timeout_s, temperature=config.temperature, selection_max_tokens=config.selection_max_tokens,
        max_model_requests=config.max_model_requests, total_model_budget_s=config.total_model_budget_s,
        max_request_input_bytes=config.max_request_input_bytes,
        max_images_per_request=config.max_images_per_request, max_repair_retries=config.max_repair_retries,
    )


def model_report(config, *, cancel_event=None, transport=None):
    """One inventory only. No file, tool discovery, loading, or inference."""
    validate_endpoint(config.endpoint)
    usage = MeteringReport(budget=config.budget_json())
    client = _client(config, usage, transport)
    try:
        info = client.probe(cancel_event=cancel_event, allow_jit_load=config.allow_jit_load)
        report = {"ok": True, "model": info}
    except AnalysisError as exc:
        report = {"ok": False, **exc.diagnostic}
    rows = [{"id": row.id, "vision": row.vision, "state": row.state} for row in client.options]
    return {**report, "models": rows, "probe_count": usage.to_json()["probe_count"]}


def prepare_model(config, *, cancel_event=None, transport=None):
    validate_endpoint(config.endpoint)
    metering = MeteringReport(budget=config.budget_json())
    client = _client(config, metering, transport)
    with _StageTimer(metering, "model-probe"):
        info = client.probe(cancel_event=cancel_event, allow_jit_load=config.allow_jit_load)
    return PreparedModel(config, client, info)


def analyze(
    source: MediaSource,
    asset: Optional[NormalizedAsset],
    tools,
    cache: Cache,
    config: AnalysisConfig,
    focus: FocusSpec,
    *,
    cancel_event: Optional[threading.Event] = None,
    transport=None,
    selection_params: SelectionParams | None = None,
    sampling_plan: SamplingPlan | None = None,
    on_progress=None,
    project_fps: Fraction | None = None,
    coverage: str = "auto",
    prepared: PreparedModel | None = None,
) -> AnalysisResult:
    """Run the full bounded analysis; returns a result object, never raises.

    ``sampling_plan`` is the explicit experiment-A path (issue #12): a
    precomputed :class:`SamplingPlan` (e.g. from
    :func:`plan_sampling_with_nominations`) replaces the default uniform
    planner *only* as the observation-point layout. It is validated against
    the verified source duration, the asset's real displayed-frame grid and
    the effective request/view/size budgets, and runs through exactly the
    same asset, probe and source-content checks. ``None`` keeps the default
    uniform sampling flow. Changed candidates invalidate only the selection.

    When provided, project_fps is the exact display rate for checking
    adjusted shot boundaries. It does not change how images are sampled.
    """
    cancel_event = cancel_event or threading.Event()
    if prepared is not None and (prepared.config != config or transport is not None):
        raise ValueError("model preflight does not match analysis")
    metering = prepared.client.metering if prepared else MeteringReport(budget=config.budget_json())

    def notify(stage, **extra):
        if on_progress is not None:
            on_progress(stage, requests=metering.request_count, limit=config.max_model_requests,
                        budget=config.total_model_budget_s, timeout=config.model_timeout_s, **extra)

    diagnostics: list[dict] = []
    observations: list[Observation] = []
    plan: Optional[SelectionPlan] = None
    plan_status: Optional[str] = None
    status = "failed"
    model_info: Optional[dict] = None
    candidates: tuple[CandidateWindow, ...] = ()
    asset_id = ""
    pending_source_checks = {}
    edge_inputs = None
    partial_reason: Optional[str] = None

    try:
        validate_endpoint(config.endpoint)
        if sampling_plan is not None and config.marked_times:
            raise AnalysisError("--at 不能与实验采样混用", stage="validation", code="invalid-marks")
        # Use the unchanged model decisions for local allocation. Leave
        # explicit sampling experiments unchanged unless requested.
        try:
            mode = resolve_coverage(focus.text, coverage) if sampling_plan is None or coverage != "auto" else None
        except ValueError as exc:
            raise AnalysisError(str(exc), stage="validation", code="invalid-coverage") from exc
        if mode:
            metering.budget["coverage"] = mode
        if project_fps is not None and (not isinstance(project_fps, Fraction) or project_fps <= 0):
            raise AnalysisError("project_fps must be a positive Fraction", stage="validation",
                                code="invalid-project-fps")

        notify("asset")
        with _StageTimer(metering, "asset"):
            if asset is None:
                from vibecut.media.probe import ArtifactValidationError, ProbeError
                from vibecut.media.proxy import ensure_proxy
                from vibecut.render.static import ExportError

                try:
                    asset = ensure_proxy(source, tools, cache, cancel_event=cancel_event,
                                         timeout_s=config.ffmpeg_timeout_s)
                except (CacheError, ExportError, ArtifactValidationError, ProbeError, ProcessError,
                        TimeoutExpired, OSError) as exc:
                    if cancel_event.is_set():
                        raise ModelCancelledError("cancelled while preparing proxy") from exc
                    raise ExtractionError(f"proxy unavailable: {exc}") from exc
            if cancel_event.is_set():
                raise ModelCancelledError("cancelled while preparing asset")
            if sampling_plan is None and focus.priority != "person":
                from vibecut.analysis.edge_inputs import EdgeInputs

                # Protect the asset as soon as we get it, before the
                # potentially long source check. Local edges use only
                # the original, acquired on the first uncached interval.
                edge_inputs = EdgeInputs()
                edge_inputs.rewind(asset.path)
            from vibecut.media.probe import content_fingerprint
            if content_fingerprint(Path(source.path)) != source.content_fingerprint:
                raise SourceUnavailableError("source content changed since ingest", code="source-changed")
            if asset.source_id != source.source_id or asset.kind not in ("proxy", "canonical"):
                raise ExtractionError("asset is not a canonical/proxy asset for this source")
            if asset.time_map.fps != source.video.fps:
                raise ExtractionError("asset/source frame rates disagree")
            if asset.time_map.asset_start_source_rel != 0:
                raise ExtractionError("only assets starting at source-relative 0 are analysable in this task")
            asset_id = asset.asset_id
            duration = _source_duration_s(source)
            from vibecut.analysis.extract import probe_asset_timing
            asset_timing = probe_asset_timing(tools, asset.path, expected_fps=source.video.fps,
                                              proxy=asset if asset.kind == "proxy" else None,
                                              expected_frames=source.video.nb_frames, cancel_event=cancel_event,
                                              timeout_s=min(30.0, config.ffmpeg_timeout_s))

        marked = ()
        if sampling_plan is None:
            try:
                layout, sampling, marked = config.sampling_for(source)
            except ValueError as exc:
                raise AnalysisError(str(exc), stage="validation", code="invalid-sampling") from exc
            if marked:
                metering.budget["marked_times"] = [f"{t.numerator}/{t.denominator}" for t in marked]
        else:
            # Experiment A: the explicit plan only chooses observation points; it never
            # bypasses the asset / probe / source-content checks performed above.
            sampling = _validate_explicit_plan(sampling_plan, duration=duration, fps=asset_timing.fps, config=config)
            layout = sampling
            metering.budget["sampling_plan"] = "explicit"
            metering.budget["feature_binning"] = sampling.feature_binning
            metering.budget["observation_views"] = [view.to_json() for view in sampling.views]
        selection_params = selection_params or SelectionParams()
        metering.budget["selection_params"] = {
            name: str(value) if isinstance(value, Fraction) else value
            for name, value in asdict(selection_params).items()
        }
        metering.budget["effective_samples"] = len(sampling.times)

        per_sample = (len(sampling.views) + config.max_images_per_request - 1) // config.max_images_per_request
        notify("features", planned=config.samples, samples=len(sampling.times), batches=len(sampling.times)*per_sample)
        with _StageTimer(metering, "cheap-features"):
            features = _cheap_features(source, asset, tools, cache, sampling, config, cancel_event, metering)

        candidates = discover_candidates(
            features, sampling, source_id=source.source_id, max_candidates=config.max_candidates,
        )
        if sampling_plan is not None or marked:
            # Close non-default windows onto the verified displayed-frame
            # grid (ceil of both edges), which keeps exactly the same on-grid samples inside
            # [start, end) while making the window edges real frame boundaries.
            candidates = _align_candidates_to_frames(candidates, asset_timing.fps, sampling.duration_s)

        if prepared is not None:
            client, model_info = prepared.client, prepared.info
        else:
            client = _client(config, metering, transport)
            try:
                notify("probe")
                with _StageTimer(metering, "model-probe"):
                    model_info = client.probe(cancel_event=cancel_event, allow_jit_load=config.allow_jit_load)
            except AIUnavailableError as exc:
                diagnostics.append(exc.diagnostic)
                return AnalysisResult(
                    status="ai-unavailable", plan_status=None, source_id=source.source_id, asset_id=asset_id,
                    focus=focus.to_json(), plan=None, candidates=candidates, observations=(),
                    model_info={"requested_id": config.model_id}, diagnostics=tuple(diagnostics), metering=metering,
                )

        with _StageTimer(metering, "observe"):
            observations, partial_reason = _observe(
                source, asset, tools, cache, client, config, sampling, metering, cancel_event, observations, asset_timing, notify,
                layout=layout, marked=marked,
            )

        subjects = {}
        if focus.priority == "person":
            candidates = person_candidates(candidates, observations, max_candidates=config.max_candidates)
        elif sampling_plan is None:
            original = candidates
            original_ids = {c.candidate_id for c in original}
            candidates = observed_candidates(candidates, observations, sampling,
                                             verified_fps=asset_timing.fps, max_candidates=config.max_candidates,
                                             min_take_s=selection_params.min_take_s, focus=focus,
                                             project_fps=project_fps, max_segment_s=selection_params.max_segment_s)
            if not general_scenery(focus):
                subjects = subject_evidence(focus, observations)
                candidates = subject_candidates(
                    candidates, observations, sampling, focus, subjects, original_candidates=original,
                    verified_fps=asset_timing.fps, max_candidates=config.max_candidates,
                    min_take_s=selection_params.min_take_s,
                )
            # Replacing a duplicate changes the pictures, even at a full
            # budget. Only the new windows need local edge verification.
            added = tuple(c for c in candidates if c.candidate_id not in original_ids)
            if added:
                from vibecut.analysis.edges import refine_edges, signal_reader

                with _StageTimer(metering, "shot-edges"):
                    read = signal_reader(
                        source, tools, cache, lambda: _tool_identity(tools, config, cancel_event),
                        metering, cancel_event, time.monotonic() + config.ffmpeg_timeout_s,
                        pending=pending_source_checks, inputs=edge_inputs,
                    )
                    retained = tuple(c for c in candidates if c.candidate_id in original_ids)
                    candidates = retained + refine_edges(
                        added, observations, sampling, asset_timing.fps, selection_params.min_take_s,
                        read, project_fps=project_fps,
                    )

        notify("select")
        with _StageTimer(metering, "select"):
            try:
                plan, select_diagnostics = _select(
                    source, asset, cache, client, config, focus, candidates, observations,
                    sampling, metering, cancel_event, selection_params, notify, project_fps, mode,
                    subject_images=subjects.keys(),
                )
            except (AnalysisError, OSError, KeyboardInterrupt):
                # The client's finally block has metered even an interrupted request.
                notify("selection-stopped")
                raise
        notify("validating")
        if cancel_event.is_set():
            raise ModelCancelledError("cancelled before result validation")
        if pending_source_checks:
            from vibecut.media.probe import stream_fingerprint

            def check_cancel():
                if cancel_event.is_set():
                    raise ModelCancelledError("cancelled during result validation")

            # Use the same final content check, on the file actually
            # decoded. No extra full-source pass or new cache identity.
            current = stream_fingerprint(edge_inputs.rewind(source.path), check=check_cancel)
        else:
            current = content_fingerprint(Path(source.path))
        if current != source.content_fingerprint:
            plan = None
            raise SourceUnavailableError("source content changed during analysis", code="source-changed")
        if cancel_event.is_set():
            raise ModelCancelledError("cancelled during result validation")
        if pending_source_checks:
            from vibecut.analysis.edges import publish_source_checks
            publish_source_checks(pending_source_checks, edge_inputs, cache, cancel_event)
            if cancel_event.is_set():
                raise ModelCancelledError("cancelled while publishing local source checks", stage="shot-edges")
        diagnostics.extend(select_diagnostics)
        plan_status = plan.status if plan is not None else None
        status = "partial" if partial_reason or any(d["code"] == "budget-exceeded" for d in select_diagnostics) else "succeeded"
        if partial_reason:
            diagnostics.append({"stage": "budget", "code": "budget-exceeded", "message": partial_reason})
    except BudgetExhaustedError as exc:
        status = "partial"
        diagnostics.append(exc.diagnostic)
    except ModelCancelledError as exc:
        plan = None
        plan_status = None
        status = "cancelled"
        diagnostics.append(exc.diagnostic)
        for msg in getattr(exc, "dropped_items", ()):
            diagnostics.append({"stage": "validation", "code": "item-dropped", "message": str(msg)[:200]})
    except AnalysisError as exc:
        plan = None
        plan_status = None
        status = "failed"
        diagnostics.append(exc.diagnostic)
        for msg in getattr(exc, "dropped_items", ()):
            # rejected-but-observable model items from a failed stage
            diagnostics.append({"stage": "validation", "code": "item-dropped", "message": str(msg)[:200]})
    except OSError as exc:
        plan = None
        plan_status = None
        status = "failed"
        diagnostics.append({"stage": "io", "code": "os-error", "message": str(exc)[:200]})
    finally:
        if edge_inputs is not None:
            edge_inputs.close()

    return AnalysisResult(
        status=status, plan_status=plan_status, source_id=source.source_id, asset_id=asset_id,
        focus=focus.to_json(), plan=plan, candidates=candidates,
        observations=tuple(observations), model_info=model_info,
        diagnostics=tuple(diagnostics), metering=metering,
    )


# -- stage helpers -----------------------------------------------------------


def _validate_explicit_plan(plan, *, duration: Fraction, fps: Fraction, config: AnalysisConfig) -> SamplingPlan:
    """Gate an experiment-A plan against the *verified* source and real budgets."""
    if not isinstance(plan, SamplingPlan):
        raise ExtractionError("explicit sampling plan must be a SamplingPlan")
    if plan.duration_s != duration:
        raise ExtractionError("explicit sampling plan duration does not match the verified source duration")
    if not 1 <= len(plan.times) <= config.samples:
        raise ExtractionError(f"explicit sampling plan exceeds the configured sample budget of {config.samples}")
    from vibecut.analysis.views import default_view_set, equatorial_views

    if len(plan.views) > len(default_view_set()) or len({view.view_id for view in plan.views}) != len(plan.views):
        raise ExtractionError("explicit sampling plan needs unique view IDs within the default view count")
    try:
        plan.frame_indices(fps)  # every sample must be a displayed frame of the verified asset
    except ValueError as exc:
        raise ExtractionError(f"explicit sampling plan is off the verified frame grid: {exc}") from exc
    for v in plan.views:
        if not (0 < v.width <= config.image_width and 0 < v.height <= config.image_height):
            raise ExtractionError(f"explicit sampling plan view {v.view_id} exceeds the configured image size budget")
    batches_per_sample = (len(plan.views) + config.max_images_per_request - 1) // config.max_images_per_request
    if not equatorial_views(plan.views):
        raise ExtractionError("explicit sampling plan requires an equatorial view")
    needed = len(plan.times) * batches_per_sample + 2  # selection + one repair, as in the default flow
    if needed > config.max_model_requests:
        raise BudgetExhaustedError(
            f"explicit sampling plan needs {needed} model requests, budget is {config.max_model_requests}")
    return plan


def _align_candidates_to_frames(candidates, fps: Fraction, duration: Fraction):
    """Snap [start, end) windows up to displayed-frame edges (explicit or marked sampling)."""
    fps = Fraction(fps)
    out = []
    for c in candidates:
        start = Fraction(math.ceil(c.start_rel * fps)) / fps
        end = min(Fraction(math.ceil(c.end_rel * fps)) / fps, duration)
        if start < end:
            out.append(replace(c, start_rel=start, end_rel=end))
    return tuple(out)


def _tool_identity(tools, config, cancel_event) -> str:
    from vibecut.media.ffmpeg import FFmpegMissingError

    if cancel_event.is_set():
        raise ModelCancelledError("cancelled before checking media tools", stage="extraction")
    try:
        build = tools.identity(timeout_s=min(15.0, config.ffmpeg_timeout_s), cancel_event=cancel_event)
    except (FFmpegMissingError, ProcessError, TimeoutExpired, OSError) as exc:
        if cancel_event.is_set():
            raise ModelCancelledError("cancelled while checking media tools", stage="extraction") from exc
        raise ExtractionError(f"media tool check failed: {exc}") from exc
    if cancel_event.is_set():
        raise ModelCancelledError("cancelled while checking media tools", stage="extraction")
    return build


def _cheap_features(source, asset, tools, cache, sampling, config, cancel_event, metering):
    key = cachekeys.cheap_features_key(
        source_fingerprint=source.content_fingerprint, asset_id=cachekeys.visual_asset_id(asset),
        tool_identity=_tool_identity(tools, config, cancel_event),
        sampling_identity=sampling.identity(),
    )
    hit = cache.get(key)
    if hit is not None:
        metering.cache["cheap_features"] = "hit"
        return features_from_json(hit[0]["features"])
    metering.cache["cheap_features"] = "miss"
    from vibecut.analysis.extract import extract_gray_stream

    fps = _cheap_stream_fps(sampling.duration_s)
    with extract_gray_stream(
        tools, asset.path, fps=fps, cancel_event=cancel_event, timeout_s=config.ffmpeg_timeout_s,
    ) as (frames, w, h):
        # Candidate thresholds must see the same precision as existing persisted caches.
        features = features_from_json(features_to_json(compute_features(frames, w, h, sampling, fps)))
    if cancel_event is not None and cancel_event.is_set():
        raise ModelCancelledError("cancelled before caching features", stage="cheap-features")
    cache.put_atomic(key, meta={"kind": "analysis-cheap-features", "schema_version": ANALYSIS_SCHEMA_VERSION,
                                "features": features_to_json(features)})
    return features


def _observe(source, asset, tools, cache, client, config, sampling, metering, cancel_event, observations, asset_timing, notify,
             *, layout=None, marked=()):
    """Per-sample batches of perspective JPEGs; cached per batch (prompt-free)."""
    from vibecut.analysis.extract import extract_perspective_batch
    from vibecut.analysis.errors import ValidationFailureError
    from vibecut.analysis.validate import observations_for_batch

    # Unchanged images keep their uniform IDs. Exact times, camera IDs
    # and slots are bound in the batch below, including inserted frames.
    image_sampling = (layout or sampling).identity()
    image_sampling.pop("feature_binning", None)  # the JPEGs depend only on the sampling geometry and time
    hits = misses = completed = 0
    partial_reason: Optional[str] = None
    try:
        # All batches in this stage use the same tools. Re-probe on the next job.
        build = _tool_identity(tools, config, cancel_event)
        slots = (observation_slots(sampling, layout, marked, verified_fps=asset_timing.fps)
                 if marked else ((t, f"s{i:02d}") for i, t in enumerate(sampling.times)))
        for t, slot in slots:
            views = sampling.views
            for chunk_start in range(0, len(views), config.max_images_per_request):
                if cancel_event.is_set():
                    raise ModelCancelledError("cancelled between observation batches")
                chunk = views[chunk_start:chunk_start + config.max_images_per_request]
                img_metas = [(f"{slot}.{v.view_id}", t, v) for v in chunk]
                batch = [{"img_id": iid, "time_rel": f"{t.numerator}/{t.denominator}", "view_id": v.view_id}
                         for iid, _tt, v in img_metas]
                key = cachekeys.observation_key(
                    source_fingerprint=source.content_fingerprint, asset_id=cachekeys.visual_asset_id(asset),
                    tool_identity=build, sampling_identity=image_sampling,
                    model_id=client.model_id or "", batch=batch,
                    inference_parameters={"temperature": config.temperature, "max_tokens": client.max_tokens,
                                          "origin": client.origin(config.endpoint)},
                )
                meta = {iid: (tt, v.view_id) for iid, tt, v in img_metas}
                hit = cache.get(key)
                if hit is not None:
                    try:
                        cached = observations_for_batch(hit[0], meta, require_framing=True)
                    except ValidationFailureError:
                        pass  # Rebuild this derived batch through the normal request budget.
                    else:
                        hits += 1
                        observations.extend(cached)
                        completed += 1
                        notify("reused", completed=completed, hits=hits)
                        continue
                misses += 1
                if metering.request_count >= config.max_model_requests:
                    partial_reason = f"observation skipped: request budget {config.max_model_requests} reached"
                    continue
                if metering.model_time_s >= config.total_model_budget_s:
                    partial_reason = f"observation skipped: model time budget {config.total_model_budget_s}s reached"
                    continue
                notify("observe", completed=completed, hits=hits)
                jpegs = extract_perspective_batch(
                    tools, asset.path, t, chunk, cancel_event=cancel_event, timing=asset_timing,
                    timeout_s=config.ffmpeg_timeout_s, max_input_bytes=config.max_request_input_bytes,
                )
                images = list(zip(meta, jpegs, strict=True))
                obs, _repair = client.observe(images, meta, cancel_event=cancel_event)
                observations.extend(obs)
                cache.put_atomic(key, meta={
                    "kind": "analysis-observation-batch", "schema_version": ANALYSIS_SCHEMA_VERSION,
                    "observations": [o.to_json() for o in obs],
                })
                completed += 1
                notify("stored", completed=completed, hits=hits)
    finally:
        if marked:
            # Waiting for a marked batch first must not change the chronological
            # order of saved observations or the selection request.
            observations.sort(key=lambda o: o.time_rel)
        # counters survive cancellation/failure: confirmed batches stay
        # observable in the metering report (AC5/AC7)
        metering.cache["observation_batches_hit"] = hits
        metering.cache["observation_batches_miss"] = misses
        notify("observed", completed=completed, hits=hits, limited=partial_reason is not None)
    return observations, partial_reason


def _select(source, asset, cache, client, config, focus, candidates, observations, sampling,
            metering, cancel_event, selection_params, notify, project_fps=None, coverage_mode=None, *, subject_images=()):
    diagnostics: list[dict] = []
    def finish(plan, selections):
        if coverage_mode:
            diagnostics.append(describe_coverage(
                coverage_mode, sampling.duration_s, plan, selections,
                selection_params.min_take_s, selection_params.max_segments, candidates,
            ))
        return plan, diagnostics

    obs_by_view_time: dict[tuple[str, Fraction], Observation] = {}
    for o in observations:
        obs_by_view_time[(o.view_id, o.time_rel)] = o

    def summarize(c: CandidateWindow) -> dict:
        top = _candidate_observations(c, obs_by_view_time)
        if focus.priority == "person":
            top = person_samples(c, obs_by_view_time, top)
        return {
            "candidate_id": c.candidate_id, "view_id": c.view_id,
            "time_start_s": round(float(c.start_rel), 3), "time_end_s": round(float(c.end_rel), 3),
            "observed": [{"img_id": o.img_id, "time_rel": f"{o.time_rel.numerator}/{o.time_rel.denominator}",
                          "subjects": list(o.subjects), "scene": o.scene, "quality": o.quality,
                          **({"person_framing": o.person_framing or "unknown"} if focus.priority == "person" else {})}
                         for o in top],
        }

    candidates_payload = [summarize(c) for c in candidates]
    candidates_payload = [c for c in candidates_payload if c["observed"]]
    if focus.priority == "person" and not candidates_payload and observations:
        diagnostics.append({"stage": "select", "code": "no-person-framing",
                            "message": "没有同一机位的清晰人物构图证据，请人工复核候选。"})
        plan = build_selection_plan(candidates, (), focus, sampling.duration_s, selection_params)
        return finish(replace(plan, shortfall_reason=diagnostics[-1]["message"]), ())
    if compare_person_moments(focus, sampling.duration_s):
        repeated = recurring_views(candidates, observations, focus.target_duration_s)
        spans = stable_person_spans(observations, focus.target_duration_s)
        if not any(o["img_id"] in spans for item in candidates_payload for o in item["observed"]):
            spans = {}
        # Show distinct evidence first. Keep overlapping alternatives for trimming.
        seen = set()
        alternatives = []
        distinct = []
        for item in candidates_payload:
            if spans:
                for o in item["observed"]:
                    o["stable_span_s"] = round(float(spans.get(o["img_id"], 0)), 3)
            images = {o["img_id"] for o in item["observed"]}
            item["recurring_view"] = item["view_id"] in repeated
            (alternatives if images <= seen else distinct).append(item)
            seen.update(images)

        def priority(item):
            span = max(spans.get(o["img_id"], 0) for o in item["observed"])
            return not item["recurring_view"], -span

        candidates_payload = sorted(distinct, key=priority) + alternatives
    grounded_ids = {c["candidate_id"] for c in candidates_payload}
    evidence = {c["candidate_id"]: {o["img_id"]: Fraction(o["time_rel"]) for o in c["observed"]} for c in candidates_payload}
    request_focus = focus.prompt_identity()
    # Count only evidence that survived the final window and edge checks.
    times = {t for images in evidence.values() for key, t in images.items() if key in subject_images}
    if len(times) >= 2:
        request_focus["compare_subject_times"] = "v1"
    key = cachekeys.selection_key(
        source_fingerprint=source.content_fingerprint, asset_id=cachekeys.visual_asset_id(asset),
        model_id=client.model_id or "", focus_json=request_focus,
        candidates=[c.to_json() for c in candidates],
        observations=[o.to_json() for o in observations],
        inference_parameters={"temperature": config.temperature, "max_tokens": config.selection_max_tokens,
                              "origin": client.origin(config.endpoint)},
    )
    hit = cache.get(key)
    if hit is not None:
        metering.cache["selection"] = "hit"
        selections, dropped = _selections_from_meta(hit[0]["selections"], candidates, evidence), []
    else:
        metering.cache["selection"] = "miss"
        if cancel_event.is_set():
            raise ModelCancelledError("cancelled before selection request")
        if metering.request_count >= config.max_model_requests:
            # budget checked between requests here too: selection is skipped
            # (never silently fired over budget); the partial result keeps
            # its reviewable candidates and the budget diagnostic.
            diagnostics.append({"stage": "budget", "code": "budget-exceeded",
                                "message": f"selection skipped: request budget {config.max_model_requests} reached"})
            return None, diagnostics
        notify("select-request")
        selections, repair, dropped = client.select(
            request_focus, candidates_payload,
            {c.candidate_id: (c.start_rel, c.end_rel) for c in candidates if c.candidate_id in grounded_ids},
            cancel_event=cancel_event,
        )
        for msg in repair:
            diagnostics.append({"stage": "model-request", "code": "repair-retry", "message": msg})
        for msg in dropped:
            diagnostics.append({"stage": "validation", "code": "item-dropped", "message": msg[:200]})
        cache.put_atomic(key, meta={
            "kind": "analysis-selection", "schema_version": ANALYSIS_SCHEMA_VERSION,
            "selections": [s.to_json() for s in selections],
        })

    notify("selection-hit" if hit is not None else "selection-stored")
    views_by_id = {v.view_id: v for v in sampling.views}

    def direction_of(cand: CandidateWindow, sel):
        view = views_by_id.get(cand.view_id)
        if view is None:
            return None
        return (view.yaw_deg, view.pitch_deg)

    duration = sampling.duration_s
    plan = build_selection_plan(candidates, tuple(selections), focus, duration, selection_params,
                                direction_of=direction_of, observations=observations,
                                verified_fps=source.video.fps, project_fps=project_fps,
                                coverage_mode=coverage_mode)
    if focus.priority == "person" and selections and not plan.segments:
        diagnostics.append({"stage": "select", "code": "no-usable-person-cut",
                            "message": "裁切后没有满足时长和人物构图要求的片段，请复核候选。"})
    return finish(plan, selections)


def _selections_from_meta(items, candidates, evidence):
    from vibecut.analysis.plan import ModelSelection
    from vibecut.analysis.validate import validate_selections
    from vibecut.analysis.errors import ValidationFailureError
    valid, dropped = validate_selections({"selections": items}, {c.candidate_id: (c.start_rel, c.end_rel) for c in candidates}, evidence)
    if dropped:
        raise ValidationFailureError("cached selection evidence is invalid")
    return [ModelSelection(candidate_id=i["candidate_id"], selected=True, relevance=i["relevance"],
                           confidence=i["confidence"], reason=i["reason"], img_ids=tuple(i["img_ids"]),
                           times_rel=tuple(evidence[i["candidate_id"]][iid] for iid in i["img_ids"])) for i in valid]
