"""Dynamic FFmpeg graph construction; artifact lifecycle stays in render.static."""
from __future__ import annotations

import errno
from fractions import Fraction
import math
from pathlib import Path
import tempfile
import time

from vibecut.core.geometry import v360_args
from vibecut.core.sequence import SequencePlan
from vibecut.media.ffmpeg import complete_diagnostics


def _filter_path(path: Path) -> str:
    value = str(path.resolve()).replace("\\", "/")
    # Filename option parsing follows filtergraph parsing; each layer consumes its own escapes.
    for special in ("\\':", "\\'[],; "):
        value = "".join("\\" + char if char in special else char for char in value)
    return value


def probe_backends(tools, directory, timeout_s, cancel_event):
    """Actual tiny H.264 decode/encode attempts, never encoder-list guessing."""
    from vibecut.render.static import ArtifactProcessError
    seed = directory / "capability.mp4"
    runs = []

    def attempt(name, args):
        r = tools.run(tools.ffmpeg_argv(*args), timeout_s=min(timeout_s, 15), cancel_event=cancel_event)
        if r.cancelled:
            raise ArtifactProcessError("capability probe cancelled")
        if not complete_diagnostics(r):
            if r.timed_out:
                raise ArtifactProcessError(f"{name} timed out")
            raise ArtifactProcessError(f"incomplete {name} diagnostics。未读全编码能力探测结果，请重试")
        ok = r.returncode == 0 and not (r.timed_out or r.stderr_tail.strip())
        runs.append((name, f"{'available' if ok else 'unavailable'} seconds={r.duration_s:.4f} "
                     + r.stderr_tail.decode('utf-8', 'replace').strip()[-400:]))
        return ok

    if not attempt("cpu-seed", ["-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=0.1", "-c:v", "libx264", "-y", str(seed)]):
        raise ArtifactProcessError("CPU capability seed failed")
    decode = attempt("nvdec-probe", ["-hwaccel", "cuda", "-i", str(seed), "-f", "null", "-"])
    encode = attempt("nvenc-probe", ["-i", str(seed), "-c:v", "h264_nvenc", "-f", "null", "-"])
    attempt("cpu-v360-probe", ["-i", str(seed), "-vf", "v360=e:flat:w=128:h=72:rorder=ypr:reset_rot=1", "-f", "null", "-"])
    return decode, encode, runs


def _video_sampling(src, clip, start: Fraction, end: Fraction, fps: Fraction) -> str:
    # Convert the original window at the original phase. Only then
    # discard output ticks. Audio and camera time use the edited cut.
    origin = clip.cut_in_rel
    if clip.sampling_window is not None:
        origin, stop = clip.sampling_window
        start, end = src.cut_window_absolute(origin, stop)
    head = clip.cut_in_rel - origin
    # Preserve first-picture padding near the start, but never ask fps
    # to fill the entire skipped prefix after a late seek.
    pad = "" if head and head * src.video.fps > 1 else ":start_time=0"
    crop = f",trim=start_pts={int(head * fps)}" if head else ""
    # Decimal seconds / TB can put an exact cut just past its tick.
    # Trim and rebase on the verified source grid for both camera types.
    # A late seek might already have skipped the original first picture.
    tb = src.video.time_base
    rate = src.video.fps
    delay = math.ceil(origin * rate) / rate - origin
    reset = f"({int((start + delay) / tb)})" if head else "STARTPTS"
    timing = (f"settb=expr={tb},trim=start_pts={math.ceil(start / tb)}:end_pts={math.ceil(end / tb)},"
              f"setpts=PTS-{reset}")
    if delay:
        # Rebase before rescaling to avoid large absolute PTS.
        scale = math.lcm(rate.numerator, origin.denominator)
        if scale >= 2**31 and not clip.selected_automatically:
            # Nearest-tick decisions change only at half output ticks.
            # This grid contains every such boundary AND each input
            # interval. Flooring the nonnegative offset on it cannot
            # cross a boundary, and preserves exact ties.
            scale = math.lcm(rate.numerator, (2 * fps).numerator)
        if scale >= 2**31:
            raise ValueError("shot needs an unrepresentable video time base")
        timing += f",settb=expr=1/{scale},setpts=PTS+{int(delay * scale)}"
    # Manual shots retain nearest-tick sampling. Automatic shots wait
    # for the first tick at or after the PTS, as in analysis.draft.
    rounding = "up" if clip.selected_automatically else "near"
    return f"{timing},fps={fps}{pad}:round={rounding}{crop}"


def build_sequence_argv(sources, plan: SequencePlan, config, tmp_out: Path, directory: Path, *, nvdec=False, nvenc=False, cancel_event=None):
    from vibecut.render.static import ArtifactProcessError, _dec
    deadline = time.monotonic() + config.timeout_s

    def check_preparation():
        if cancel_event is not None and cancel_event.is_set():
            raise ArtifactProcessError("cancelled during camera command preparation")
        if time.monotonic() >= deadline:
            raise ArtifactProcessError("camera command preparation timed out")

    args = ["-xerror", "-err_detect", "explode", "-copyts"]
    graph = []
    for i, clip in enumerate(plan.clips):
        check_preparation()
        src = sources[clip.source_id]
        start, end = src.cut_window_absolute(clip.cut_in_rel, clip.cut_out_rel)
        # Input -ss is relative to the demuxer origin. Leave at least one
        # second of preroll. With -copyts both trims below stay absolute.
        # A trimmed time-lapse can still be showing a picture that
        # started more than a second before the retained output tick.
        preroll = max(1, math.ceil(1 / src.video.fps)) if clip.sampling_window else 1
        seek = int(start - src.timeline_origin) - preroll
        if seek > 0:
            args += ["-ss", str(seek)]
        if nvdec:
            args += ["-hwaccel", "cuda"]
        # Match proxy, analysis and static export: apply the display
        # transform to the whole sphere before flat-view projection.
        args += ["-i", src.path]
        frames = int(clip.duration_rel * plan.project_fps)
        commands = directory / f"camera-{i}.txt"
        with commands.open("w", encoding="utf-8", newline="\n") as fh:
            previous_opts = None
            for n in range(frames):
                check_preparation()
                t = Fraction(n) / plan.project_fps
                view = clip.path.evaluate(clip.cut_in_rel + t)
                opts = v360_args(view, config.out_width, config.out_height)
                if opts == previous_opts:
                    continue  # The filter holds the last absolute orientation and FOV.
                previous_opts = opts
                # reset_rot=1 makes each command an absolute orientation; rorder is initialization-only.
                fh.write(_dec(t) + " " + ", ".join(f"v360@cam{i} {k} {opts[k]}" for k in ("yaw", "pitch", "roll", "h_fov", "v_fov")) + ";\n")
        check_preparation()
        opts = v360_args(clip.path.evaluate(clip.cut_in_rel), config.out_width, config.out_height)
        projection = f"v360@cam{i}=e:flat:rorder=ypr:reset_rot=1:" + ":".join(f"{k}={opts[k]}" for k in ("w", "h", "yaw", "pitch", "roll", "h_fov", "v_fov"))
        timing = _video_sampling(src, clip, start, end, plan.project_fps)
        graph.append(f"[{i}:{src.video.index}]{timing},trim=end_frame={frames},"
                     f"settb=1/{plan.project_fps.numerator},setpts=N*{plan.project_fps.denominator},"
                     f"sendcmd=f={_filter_path(commands)},{projection},format=yuv420p,setsar=1[v{i}]")
        if plan.audio:
            if src.audio:
                # A window outside the recording gives apad no initial PTS.
                # Place leading silence and short internal packet gaps before
                # counting samples. Allow 1 ms for timestamp rounding.
                graph.append(f"[{i}:{src.audio.index}]atrim=start={_dec(start)}:end={_dec(end)},"
                             f"asetpts=PTS-({_dec(start)})/TB,"
                             "aresample=48000:async=1:first_pts=0:min_hard_comp=0.001,"
                             f"aformat=sample_fmts=fltp:channel_layouts=stereo,apad,asetpts=N/SR/TB,"
                             f"atrim=duration={_dec(clip.duration_rel)}[a{i}]")
            else:
                graph.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={_dec(clip.duration_rel)},asetpts=PTS-STARTPTS[a{i}]")
    inputs = "".join(f"[v{i}]" + (f"[a{i}]" if plan.audio else "") for i in range(len(plan.clips)))
    join = f"{inputs}concat=n={len(plan.clips)}:v=1:a={int(plan.audio)}"
    audio = "[a]" if plan.audio else ""
    if len(plan.clips) > 1:
        # Each input is capped at its own frame count. Number the actual
        # pictures so a join cannot borrow the next shot to fill an audio
        # gap or lose a single-frame clip to coincident timestamps.
        graph.append(join + "[joined]" + audio)
        graph.append(f"[joined]settb=1/{plan.project_fps.numerator},setpts=N*{plan.project_fps.denominator}[v]")
    else:
        graph.append(join + "[v]" + audio)
    args += ["-filter_complex", ";".join(graph), "-map", "[v]"]
    if plan.audio:
        args += ["-map", "[a]", "-c:a", "aac", "-b:a", config.audio_bitrate, "-ar", "48000", "-ac", "2"]
    args += ["-c:v", "h264_nvenc" if nvenc else "libx264"]
    if nvenc:
        args += ["-preset", "p4", "-rc", "vbr", "-cq", str(config.crf), "-b:v", "0"]
    else:
        args += ["-crf", str(config.crf), "-preset", config.preset,
                 "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709"]
    return tuple(args + ["-r", str(plan.project_fps), "-pix_fmt", "yuv420p", "-color_primaries", "bt709",
                         "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv", "-map_metadata", "-1",
                         "-metadata:s:v:0", "rotate=0", "-movflags", "+faststart", "-f", "mp4", "-y", str(tmp_out)])


def _argument_limit(exc: OSError) -> bool:
    # CreateProcessW reports ERROR_FILENAME_EXCED_RANGE for a long command.
    return exc.errno == errno.E2BIG or getattr(exc, "winerror", None) == 206


_GRAPH_FILE_OPTIONS = ("-/filter_complex", "-filter_complex_script")


def graph_option_rejected(command, result) -> bool:
    """An option parser refusal precedes any output writes by FFmpeg."""
    if not result.returncode:
        return False
    for option in _GRAPH_FILE_OPTIONS:
        if option in command:
            unknown = f"Unrecognized option '{option[1:]}'.".encode()
            lines = result.stderr_tail.splitlines()
            return lines in ([unknown], [unknown, b"Error splitting the argument list: Option not found"])
    return False


def run_sequence_command(command, folder, launch, cancel_event):
    """Move only the graph to a file if the OS refuses to start FFmpeg."""
    from vibecut.render.static import ArtifactProcessError, _check_output_folder

    try:
        return launch(command)
    except OSError as exc:
        if not _argument_limit(exc):
            raise

    def check_retry():
        if cancel_event is not None and cancel_event.is_set():
            raise ArtifactProcessError("cancelled during filter graph preparation")
        _check_output_folder(folder)

    check_retry()
    index = command.index("-filter_complex")
    # Close before the child opens it on Windows. The camera directory
    # owns cleanup, including partial writes and hardware fallback.
    with tempfile.NamedTemporaryFile(dir=folder.resolved, prefix="graph-", suffix=".txt", delete=False) as graph:
        graph.write(command[index + 1].encode("utf-8"))

    for option in _GRAPH_FILE_OPTIONS:
        check_retry()
        short = (*command[:index], option, graph.name, *command[index + 2:])
        try:
            result = launch(short)
        except OSError as exc:
            if not _argument_limit(exc):
                raise
            raise ArtifactProcessError(
                "素材路径等参数仍超过系统启动限制。请用 --cpu 重试，或用 recut --keep 分段导出。"
            ) from exc

        # FFmpeg 6.1 knows only the script option. Only a complete option
        # parser rejection permits a second attempt, never an encode error.
        if (result.cancelled or result.timed_out or not complete_diagnostics(result)
                or not graph_option_rejected(short, result)):
            return result
    raise ArtifactProcessError("此 FFmpeg 无法读取长序列滤镜文件。请升级 FFmpeg 或用 recut --keep 分段导出。")


def render_sequence(plan, sources, tools, out_path, config=None, **kwargs):
    """Preview and final use this same path; only resolution/quality differ."""
    from vibecut.render.static import StaticRenderConfig, render_static
    if config is None:
        w, h = (1920, 1080) if plan.aspect == "16:9" else (1080, 1920)
        config = StaticRenderConfig(out_width=w, out_height=h, backend="auto")
    return render_static(plan, sources, tools, out_path, config, **kwargs)
