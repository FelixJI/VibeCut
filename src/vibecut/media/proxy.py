"""Normalised proxy generation with content-verified cache reuse.

The proxy cache key binds source CONTENT + tool build + colour contract +
proxy configuration (dimensions). It is never bound to an edit/project
revision. Cache hits are re-verified against the CURRENT source bytes so a
stale object handed in after the file changed cannot produce a false hit.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Optional

from vibecut.core.cache import Cache, CacheError, copy_file_checked, normalized_key
from vibecut.core.contracts import CONTRACT_VERSION, ColorContract, MediaSource, NormalizedAsset, TimeMap
from vibecut.media.ffmpeg import FFmpegMissingError, FFmpegTools, complete_diagnostics
from vibecut.media.probe import (
    ArtifactValidationError, ProbeCancelledError, ProbeError, ProbeTimeoutError, UnsupportedSourceError,
    content_fingerprint, probe_display_transform, validate_output,
)


def registered_proxy_size(path: Path, proxy: NormalizedAsset) -> tuple[int, int]:
    """Read the producer's width and height without scanning for generations."""
    match = re.fullmatch(r"([0-9a-f]{64})(?:\.payload-[^.]+)?\.bin", path.name)
    if not match or proxy.asset_id != f"v1:{match[1][:16]}":
        raise ArtifactValidationError("代理文件与登记编号不符，请核对原片和代理")
    # Neither a loose copy nor an unpublished generation can attest
    # to the target size by reporting its own coded dimensions.
    try:
        hit = Cache(path.parent).get(match[1])
    except CacheError as exc:
        raise ArtifactValidationError("invalid proxy cache record") from exc
    if hit is None or hit[1] != path:
        raise ArtifactValidationError("无法核对已发布的代理文件，请核对代理及制作记录")
    meta, _ = hit
    if meta.get("kind") != "proxy" or meta.get("source_id") != proxy.source_id:
        raise ArtifactValidationError("代理记录与原片不符")
    w, h = meta.get("width"), meta.get("height")
    if type(w) is not int or type(h) is not int or not (w > 0 and h > 0):
        raise ArtifactValidationError("invalid registered proxy dimensions")
    return w, h


def _source_duration_s(source: MediaSource) -> Fraction:
    """Source duration from the verified packet count (exact for CFR)."""
    if source.video.nb_frames:
        return Fraction(source.video.nb_frames) / source.video.fps
    return Fraction(0)


def _proxy_key(source: MediaSource, tool_identity: str, width: int, height: int) -> str:
    return normalized_key(
        source_fingerprint=source.content_fingerprint,
        source_projection=source.projection,
        tool_identity=tool_identity,
        kind="proxy",
        color=source.color.to_json(),
        config={"pipeline": "proxy-v5-sdr8-output", "width": width, "height": height, "scale": "bicubic",
                "video": "libx264-crf23", "space": "canonical-equirect-mono",
                "stabilization_provenance": source.stabilization_provenance},
    )


PROXY_WIDTH, PROXY_HEIGHT = 960, 480
# Disk-budget estimate for one proxy payload. libx264 CRF 23 veryfast on a
# bicubic-downscaled equirect picture averages roughly 0.08-0.15 bit/pixel;
# 0.2 is the assumed upper-typical value (CRF is quality-based, so a noisy
# source can exceed it - the estimate is a planning hint, never a cap).
PROXY_BITS_PER_PIXEL = Fraction(1, 5)
PROXY_CONTAINER_OVERHEAD_BYTES = 1024**2


def estimate_proxy_bytes(frame_count: int, width: int = PROXY_WIDTH, height: int = PROXY_HEIGHT) -> int:
    """Estimated size of one proxy payload: pixels x frames x assumed bits/pixel,
    1 % container overhead and 1 MiB of headers/index (the proxy has no audio)."""
    video = Fraction(width * height) * frame_count * PROXY_BITS_PER_PIXEL / 8
    return math.ceil(video * Fraction(101, 100)) + PROXY_CONTAINER_OVERHEAD_BYTES


def proxy_is_cached(source: MediaSource, tool_identity: str, cache: Cache, *,
                    width: int = PROXY_WIDTH, height: int = PROXY_HEIGHT) -> bool:
    """True when this exact source/tool/config proxy already has a payload (no rebuild IO)."""
    try:
        hit = cache.get(_proxy_key(source, tool_identity, width, height))
    except CacheError:
        return False
    return hit is not None and hit[1] is not None


def ensure_proxy(
    source: MediaSource,
    tools: FFmpegTools,
    cache: Cache,
    *,
    width: int = PROXY_WIDTH,
    height: int = PROXY_HEIGHT,
    timeout_s: float = 300.0,
    cancel_event: Optional[threading.Event] = None,
    registered: NormalizedAsset | None = None,
) -> NormalizedAsset:
    """Create (or reuse) the cached normalised proxy for a source."""
    from vibecut.render.static import ArtifactProcessError, ExportError, SourceChangedError

    deadline = time.monotonic() + timeout_s

    def remaining() -> float:
        if cancel_event is not None and cancel_event.is_set():
            raise ExportError("proxy render cancelled")
        available = deadline - time.monotonic()
        if available <= 0:
            raise ExportError("proxy render timed out")
        return available

    def check_source() -> None:
        remaining()
        if content_fingerprint(Path(source.path), check=remaining) != source.content_fingerprint:
            raise SourceChangedError(f"source content changed since ingest: {source.path}")
        remaining()

    def check_process(result, stage: str) -> None:
        remaining()
        if result.cancelled:
            raise ExportError(f"proxy {stage} cancelled")
        if result.timed_out:
            raise ArtifactProcessError(f"proxy {stage} timed out")
        if not complete_diagnostics(result):
            raise ArtifactProcessError(f"incomplete proxy {stage} diagnostics。代理视频的处理信息未读完，请重试")

    def validate(target: Path) -> None:
        try:
            validate_output(
                target, tools, expected_width=width, expected_height=height,
                expected_fps=source.video.fps,
                expected_duration_s=float(_source_duration_s(source)),
                expect_audio=False, tolerance_frames=2.0,
                timeout_s=remaining(), cancel_event=cancel_event,
            )
        except (ProbeCancelledError, ProbeTimeoutError) as exc:
            raise ExportError(f"proxy validation interrupted: {exc}") from exc
        decoded = tools.run(
            tools.ffmpeg_argv("-xerror", "-i", str(target), "-map", "0:v:0", "-f", "null", "-"),
            timeout_s=remaining(), cancel_event=cancel_event,
        )
        check_process(decoded, "decode")
        # -loglevel error is pinned by ffmpeg_argv: any stderr line proves a
        # decode error even on builds (6.1.x) that exit rc=0.
        diag = decoded.stderr_tail.decode("utf-8", "replace").strip()[-300:]
        if decoded.returncode != 0 or diag:
            raise ExportError(
                "proxy payload could not be completely decoded" + (f": {diag}" if diag else "")
            )
        check_source()

    def asset(payload: Path) -> NormalizedAsset:
        return NormalizedAsset(
            schema_version=CONTRACT_VERSION, asset_id=f"v1:{key[:16]}",
            kind="proxy", source_id=source.source_id, path=str(payload),
            time_map=TimeMap(asset_start_source_rel=Fraction(0), fps=source.video.fps),
            color=ColorContract("bt709", "bt709", "bt709", "tv", 8), stabilization_provenance=source.stabilization_provenance,
        )

    check_source()
    try:
        probe_display_transform(Path(source.path), tools, source.video.index,
                                timeout_s=remaining(), cancel_event=cancel_event)
    except (ProbeError, UnsupportedSourceError) as exc:
        raise ExportError(f"proxy source preflight failed: {exc}") from exc
    try:
        identity = tools.identity(timeout_s=min(15, remaining()), cancel_event=cancel_event)
    except FFmpegMissingError as exc:
        raise ExportError(f"proxy tools unavailable: {exc}") from exc
    key = _proxy_key(source, identity, width, height)
    # A published proxy and its observations share a cache generation.
    # Never silently regenerate a missing payload over those observations.
    if registered is not None:
        target = Path(registered.path)
    else:
        try:
            target = cache.published_payload(key)
        except CacheError as exc:
            raise ArtifactValidationError("已有代理制作记录或对应文件不可用") from exc
    if target is not None:
        expected = asset(target)
        # tempfile returns an absolute path, while the project path can
        # still contain "..". Check the directory itself to establish ownership.
        try:
            in_cache = target.parent.samefile(cache.root)
        except OSError as exc:
            raise ArtifactValidationError("无法核对代理文件所在的缓存目录") from exc
        if ((registered is not None and registered != expected)
                or not in_cache or not target.name.startswith(key + ".")
                or registered_proxy_size(target, expected) != (width, height)):
            raise ArtifactValidationError("已登记代理与原片、制作记录或当前工具不符")
        validate(target)
        return expected

    cache.root.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f"{key}.tmp-", suffix=".mp4", dir=cache.root)
    os.close(fd)
    tmp = Path(name)
    try:
        argv = tools.ffmpeg_argv(
            "-xerror", "-err_detect", "explode",
            "-i", source.path, "-map", f"0:{source.video.index}", "-an",
            "-vf", f"scale={width}:{height}:flags=bicubic",
            "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
            "-colorspace", "bt709", "-color_range", "tv", "-map_metadata", "-1",
            "-f", "mp4", "-y", str(tmp),
        )
        res = tools.run(argv, timeout_s=remaining(), cancel_event=cancel_event)
        check_process(res, "render")
        # rc=0 + non-empty stderr is still a failure: ffmpeg_argv pins
        # -loglevel error, so any stderr byte is error-level evidence.
        tail = res.stderr_tail.decode("utf-8", "replace").strip()[-500:]
        if res.returncode != 0 or tail:
            raise ArtifactProcessError(f"proxy ffmpeg rc={res.returncode}: {tail}")
        check_source()
        payload = cache.put_atomic(
            key,
            meta={"kind": "proxy", "source_id": source.source_id,
                  "width": width, "height": height, "color": ColorContract("bt709", "bt709", "bt709", "tv", 8).to_json()},
            payload_writer=lambda target: copy_file_checked(tmp, target, remaining),
            validator=validate, versioned_payload=True,
        )
        return asset(payload)
    finally:
        tmp.unlink(missing_ok=True)
