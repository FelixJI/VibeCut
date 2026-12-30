"""Dynamic contracts and real synthetic-only FFmpeg end-to-end checks."""
import json
import math
import threading
import time
from dataclasses import replace
from fractions import Fraction as F

import pytest
from conftest import (requires_ffmpeg, run_ffmpeg, run_ffprobe_json, make_luma_step_video,
                      make_tone_audio, decode_gray_frames, first_bright_frame_index, audio_onset_seconds,
                      make_marker_equirect, centroid_of_bright)
from vibecut.core.cache import Cache
from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView, ContractError
from vibecut.core.project import Project
from vibecut.core.sequence import BoundCameraPath, SequenceClip, SequencePlan
from vibecut.media.probe import probe_source
from vibecut.render.dynamic import render_sequence
from vibecut.render.static import StaticRenderConfig, render_config_identity


def test_dense_camera_lookup_does_not_scan_all_keys():
    class CountedTime(F):
        comparisons = 0
        def __lt__(self, other):
            type(self).comparisons += 1
            return super().__lt__(other)
        def __gt__(self, other):
            type(self).comparisons += 1
            return super().__gt__(other)
    keys = tuple((CountedTime(n,30),CameraView(n/20)) for n in range(3601))
    camera = path("asset",F(120),keys=keys)
    CountedTime.comparisons=0
    for n in range(3600):
        assert abs(camera.evaluate(F(2*n+1,60)).yaw_deg-(n+.5)/20)<1e-8
    assert CountedTime.comparisons < 3600*30
    print("DENSE_LOOKUP_EVIDENCE comparisons",CountedTime.comparisons,"queries",3600)


def test_held_camera_emits_only_changes_and_resets_for_each_clip(tmp_path):
    from types import SimpleNamespace
    from vibecut.render.dynamic import build_sequence_argv

    a, b = CameraView(), CameraView(h_fov_deg=60)
    cuts = (F(1, 3), F(2, 3))
    camera = path("asset", F(1), keys=((F(0), a), (cuts[0], b), (cuts[1], a), (F(1), a)), cuts=cuts)
    clip = SequenceClip("asset", F(0), F(1), camera)
    plan = SequencePlan((clip, clip), F(30), audio=False)
    video = SimpleNamespace(index=0, time_base=F(1, 30), fps=F(30))
    source = SimpleNamespace(path="synthetic.mp4", video=video, audio=None, timeline_origin=F(0),
                             cut_window_absolute=lambda start, end: (start, end))
    build_sequence_argv({"asset": source}, plan, StaticRenderConfig(), tmp_path / "out.mp4", tmp_path)
    for i in range(2):
        lines = (tmp_path / f"camera-{i}.txt").read_text().splitlines()
        assert [line.split()[0] for line in lines] == ["0.000000", "0.333333", "0.666666"]
        for line, fov in zip(lines, (90, 60, 90), strict=True):
            assert f"v360@cam{i} h_fov {fov:.6f}," in line


@pytest.mark.parametrize("mode",["cancel","timeout"])
def test_command_preparation_is_interruptible_after_it_started(tmp_path,monkeypatch,mode):
    from types import SimpleNamespace
    from vibecut.render.dynamic import build_sequence_argv
    from vibecut.render.static import ArtifactProcessError
    keys=tuple((F(n,30),CameraView(n/20)) for n in range(3601))
    camera=path("asset",F(120),keys=keys)
    plan=SequencePlan((SequenceClip("asset",F(0),F(120),camera),),F(30),audio=False)
    # The graph builder consumes verified metadata only; it never opens media or runs FFmpeg.
    source=SimpleNamespace(path="synthetic.mp4",video=SimpleNamespace(index=0),audio=None,timeline_origin=F(0),
                           cut_window_absolute=lambda start,end:(start,end))
    cancel=threading.Event()
    original=BoundCameraPath.evaluate
    evaluations=0
    def observe(self,source_rel):
        nonlocal evaluations
        evaluations+=1
        value=original(self,source_rel)
        if evaluations==1 and mode=="cancel":
            cancel.set()  # preparation has evaluated a frame; stop synchronously before the next
        return value
    monkeypatch.setattr(BoundCameraPath,"evaluate",observe)
    if mode == "timeout":
        from vibecut.render import dynamic
        # Opening the command file can outlast the 10 ms deadline. Expire
        # only the graph builder's clock just after the first evaluation.
        clock = SimpleNamespace(monotonic=lambda: 0.01 if evaluations else 0.0)
        monkeypatch.setattr(dynamic, "time", clock)
    started=time.monotonic()
    with pytest.raises(ArtifactProcessError,match="cancelled.*preparation" if mode=="cancel" else "preparation timed out"):
        build_sequence_argv({"asset":source},plan,StaticRenderConfig(timeout_s=.01 if mode=="timeout" else 5),
                            tmp_path/"out.mp4",tmp_path,cancel_event=cancel)
    elapsed=time.monotonic()-started
    assert evaluations == 1
    assert elapsed < 1
    assert not (tmp_path/"out.mp4").exists()
    print("PREPARATION_EVIDENCE",mode,"evaluated_frames",evaluations,"elapsed",elapsed)


def path(asset, duration, *, aspect="16:9", keys=None, cuts=()):
    keys = keys or ((F(0), CameraView()), (duration, CameraView()))
    return BoundCameraPath(asset, aspect, CameraPath(CONTRACT_VERSION, tuple(keys)), tuple(cuts))


def sequence(source, *, start=F(0), end=None, aspect="16:9", keys=None, cuts=(), fps=None, audio=True):
    duration = F(source.video.nb_frames) / source.video.fps
    p = path(source.source_id, duration, aspect=aspect, keys=keys, cuts=cuts)
    return SequencePlan((SequenceClip(source.source_id, start, end or duration, p),), fps or source.video.fps, aspect, audio)


def test_evaluator_binding_cut_seam_and_schema(tmp_path):
    p = path("asset", F(1), keys=((F(0), CameraView(178)), (F(1, 2), CameraView(-178)), (F(1), CameraView(90))), cuts=(F(1),))
    assert p.evaluate(F(1, 4)).yaw_deg == 180
    assert p.evaluate(F(3, 4)).yaw_deg == -178
    assert p.evaluate(F(1)).yaw_deg == 90
    assert BoundCameraPath.from_json(p.to_json()) == p
    for values in ({"geometry_revision": 99}, {"cuts": (F(1, 3),)}, {"aspect": "1:1"}, {"cuts": (F(1), F(1))}):
        with pytest.raises(ContractError):
            replace(p, **values)
    for view in (CameraView(float("nan")), CameraView(h_fov_deg=float("inf")), CameraView(pitch_deg=91), CameraView(h_fov_deg=180)):
        with pytest.raises(ContractError):
            path("asset", F(1), keys=((F(0), view), (F(1), view)))
    with pytest.raises(ContractError):
        SequenceClip("other", F(0), F(1), p)
    clip = SequenceClip("asset", F(0), F(1), p)
    with pytest.raises(ContractError):
        SequencePlan((clip,), F(30000, 1001))
    plan = SequencePlan((clip,), F(30))
    project = Project.create(tmp_path)
    project.sequences["one"] = plan
    project.save()
    assert Project.load(project.path).sequences["one"] == plan
    assert render_config_identity(StaticRenderConfig(), plan) != render_config_identity(StaticRenderConfig(out_width=640), plan)


@requires_ffmpeg
@pytest.mark.parametrize("stage", ["hardware", "saturated-hardware", "fallback"])
def test_incomplete_encode_aborts_instead_of_switching_backend_or_publishing(
    tools, tmp_path, monkeypatch, stage
):
    from types import SimpleNamespace
    from vibecut.media.ffmpeg import FFmpegTools
    from vibecut.render import dynamic

    src = make_marker_equirect(tools, tmp_path / "scene.mp4", yaw_deg=0, pitch_deg=0, frames=6)
    source = probe_source(src, tools, declared_projection="equirect")
    config = StaticRenderConfig(out_width=320, out_height=180, preview=True, backend="auto")
    cache = Cache(tmp_path / "cache")
    out = tmp_path / "draft.mp4"
    real_run = FFmpegTools.run
    attempts = []

    def run(self, argv, **kwargs):
        if "-filter_complex" not in argv:
            return real_run(self, argv, **kwargs)
        encoder = argv[argv.index("-c:v") + 1]
        attempts.append(encoder)
        if encoder == "h264_nvenc":
            # Simulate hardware failure without requiring a GPU.
            if stage == "saturated-hardware":
                return SimpleNamespace(returncode=1, stderr_tail=b" " * 65536, cancelled=False,
                                       timed_out=False, pipes_drained=True)
            return SimpleNamespace(returncode=1, stderr_tail=b"encoder failed", cancelled=False,
                                   timed_out=False, pipes_drained=stage != "hardware")
        result = real_run(self, argv, **kwargs)
        assert result.returncode == 0 and not result.stderr_tail
        return replace(result, pipes_drained=False)

    monkeypatch.setattr(dynamic, "probe_backends", lambda *args: (False, True, []))
    monkeypatch.setattr(FFmpegTools, "run", run)
    result = render_sequence(sequence(source), {source.source_id: source}, tools, out, config, cache=cache)
    assert attempts == (["h264_nvenc"] if stage != "fallback" else ["h264_nvenc", "libx264"])
    assert result.status == "failed" and "incomplete" in result.error
    assert not out.exists() and not list(tmp_path.glob("*.partial"))
    assert not cache.root.exists() or not list(cache.root.iterdir())


@pytest.mark.parametrize("saturated", [False, True])
def test_backend_selection_cannot_use_incomplete_diagnostics(monkeypatch, tmp_path, saturated):
    from types import SimpleNamespace
    from vibecut.media.ffmpeg import FFmpegTools
    from vibecut.render.dynamic import probe_backends
    from vibecut.render.static import ArtifactProcessError

    tools = FFmpegTools(tmp_path / "ffmpeg", tmp_path / "ffprobe")

    def run(self, argv, **kwargs):
        inject = "-hwaccel" in argv
        return SimpleNamespace(returncode=0, cancelled=False, timed_out=False, duration_s=0.01,
                               stderr_tail=b" " * 65536 if inject and saturated else b"",
                               pipes_drained=saturated or not inject)

    monkeypatch.setattr(FFmpegTools, "run", run)
    with pytest.raises(ArtifactProcessError, match="incomplete"):
        probe_backends(tools, tmp_path, 15, None)


@requires_ffmpeg
def test_dynamic_smoke_backends_and_no_clobber(tools, tmp_path):
    src = make_luma_step_video(tools, tmp_path / "input.mp4", width=320, height=160, fps=F(30), frames=12, step_frame=6)
    source = probe_source(src, tools, declared_projection="equirect")
    plan = sequence(source)
    config = StaticRenderConfig(out_width=320, out_height=180, backend="auto")
    cache = Cache(tmp_path / "cache")
    out = tmp_path / "result.mp4"
    result = render_sequence(plan, {source.source_id: source}, tools, out, config, cache=cache)
    print("BACKEND_EVIDENCE", result.events)
    assert result.status == "succeeded", result.error
    assert any(name == "nvdec-probe" for name, _ in result.events)
    assert any(name == "nvenc-probe" for name, _ in result.events)
    assert any(name == "decoded" for name, _ in result.events)
    assert cache.has(result.cache_key)
    original = out.read_bytes()
    collision = render_sequence(plan, {source.source_id: source}, tools, out, config)
    assert collision.status == "failed" and "OutputExistsError" in collision.error
    assert out.read_bytes() == original
    cancel = threading.Event(); cancel.set()
    failed = render_sequence(plan, {source.source_id: source}, tools, tmp_path / "cancel.mp4", config, cache=cache, cancel_event=cancel)
    assert failed.status == "cancelled" and failed.artifact is None and failed.cache_key is None
    # RTX 4090 accepts 160x90; 32x18 was actually probed to fail NVENC initialization.
    cut_plan = sequence(source, start=F(3,30), end=F(9,30),
                        keys=((F(0),CameraView(0)),(F(12,30),CameraView(40,10,5,70))))
    small_config = replace(config, out_width=32, out_height=18)
    small_out = tmp_path / "small.mp4"
    small = render_sequence(cut_plan, {source.source_id: source}, tools, small_out, small_config)
    assert small.status == "succeeded", small.error
    if any(name == "nvenc-probe" and note.startswith("available") for name, note in small.events):
        assert any(name == "cpu-fallback" for name, _ in small.events)
        assert any("InitializeEncoder failed" in note for name,note in small.events if name=="cpu-fallback")
    cpu = render_sequence(cut_plan, {source.source_id: source}, tools, tmp_path / "small-cpu.mp4",
                          replace(small_config, backend="cpu"))
    assert cpu.status == "succeeded", cpu.error
    fallback_frames = decode_gray_frames(tools, small_out, 32, 18)
    assert len(fallback_frames) == 6
    assert first_bright_frame_index(fallback_frames,32,18)==3
    assert fallback_frames == decode_gray_frames(tools, cpu.artifact, 32, 18)
    preserved = small_out.read_bytes()
    conflict = render_sequence(cut_plan,{source.source_id:source},tools,small_out,small_config)
    assert conflict.status=="failed" and "OutputExistsError" in conflict.error
    assert small_out.read_bytes()==preserved
    print("FALLBACK_EVIDENCE", small.events)


@requires_ffmpeg
def test_sequence_nonzero_pts_fractional_fps_mixed_audio(tools, tmp_path):
    fps = F(30000, 1001)
    silent = make_luma_step_video(tools, tmp_path / "silent.mp4", width=320, height=160, fps=fps, frames=30, step_frame=9, ts_offset=1.5)
    video = make_luma_step_video(tools, tmp_path / "video.mp4", width=320, height=160, fps=fps, frames=30, step_frame=9, ts_offset=1.5)
    tone = make_tone_audio(tools, tmp_path / "tone.m4a", seconds=2, onset_s=float(F(9)/fps))
    av = tmp_path / "av.mp4"
    mux = run_ffmpeg(tools, ["-copyts", "-i", str(video), "-itsoffset", "1.5", "-i", str(tone),
                             "-map", "0:v", "-map", "1:a", "-c", "copy", "-y", str(av)])
    assert mux.returncode == 0, mux.stderr
    sources = [probe_source(p, tools, declared_projection="equirect") for p in (silent, av)]
    assert all(s.first_video_frame_seconds > 1 for s in sources)
    start, end = F(3)/fps, F(18)/fps
    clips = tuple(SequenceClip(s.source_id, start, end, path(s.source_id, F(30)/fps)) for s in sources)
    plan = SequencePlan(clips, fps)
    out = tmp_path / "joined.mp4"
    result = render_sequence(plan, {s.source_id: s for s in sources}, tools, out,
                             StaticRenderConfig(out_width=320, out_height=180))
    assert result.status == "succeeded", result.error
    frames = decode_gray_frames(tools, out, 320, 180)
    assert len(frames) == 30
    assert abs(first_bright_frame_index(frames[:15], 320, 180) - 6) <= 1
    assert abs(first_bright_frame_index(frames[15:], 320, 180) - 6) <= 1
    onset = audio_onset_seconds(tools, out)
    expected = float(F(21)/fps)
    print("SYNC_EVIDENCE", "onset", onset, "expected", expected, "error", abs(onset-expected))
    assert abs(onset - expected) <= 0.080
    streams = run_ffprobe_json(tools, out)["streams"]
    a = next(s for s in streams if s["codec_type"] == "audio")
    assert a["sample_rate"] == "48000" and a["channels"] == 2


@requires_ffmpeg
@pytest.mark.parametrize("windows,active,offset", [
    ([(40, 52), (0, 6)], [2, 3, 4, 5, 6], 0),
    ([(0, 6), (40, 52)], [8, 9, 10, 11, 12], 0),
    ([(0, 6), (55, 65)], [], 0),
    ([(0, 6), (40, 52), (55, 65)], [8, 9, 10, 11, 12], 3.5),
    ([(43, 48), (15, 25), (41, 46)], [0, 1, 2, 3, 16, 17, 18, 19], 3.5),
])
def test_audio_gaps_keep_their_place_in_a_sequence(tools, tmp_path, windows, active, offset):
    import struct

    # The source has an audio track, but only a 500 ms tone starting at 4.2 s.
    src = tmp_path / "gap.mp4"
    encoded = run_ffmpeg(tools, [
        "-f", "lavfi", "-i", "color=black:size=64x32:rate=10:duration=6.6",
        "-itsoffset", "4.2", "-f", "lavfi", "-i", "sine=frequency=800:sample_rate=16000:duration=0.5",
        "-c:v", "libx264", "-g", "9", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-colorspace", "bt709", "-color_range", "tv", "-c:a", "aac", "-b:a", "16k",
        "-output_ts_offset", str(offset), "-movflags", "+frag_keyframe+delay_moov", str(src),
    ])
    assert encoded.returncode == 0, encoded.stderr
    source = probe_source(src, tools, declared_projection="equirect")
    assert source.audio and source.first_video_frame_seconds == F(offset)
    fps = F(30000, 1001) if offset else F(10)
    tick = (3 if offset else 1) / fps
    cam = path(source.source_id, F(66, 10))
    clips = tuple(SequenceClip(source.source_id, a * tick, b * tick, cam) for a, b in windows)
    plan = SequencePlan(clips, fps)
    preview = bool(offset)
    cfg = StaticRenderConfig(out_width=160, out_height=90, preview=preview, backend="cpu")
    cache = Cache(tmp_path / "cache")
    sources = {source.source_id: source}
    dst = tmp_path / "joined.mp4"
    result = render_sequence(plan, sources, tools, dst, cfg, cache=cache)
    assert result.status == "succeeded", result.error
    if preview:
        dst = tmp_path / "repeat.mp4"
        hit = render_sequence(plan, sources, tools, dst, cfg, cache=cache)
        assert hit.status == "succeeded" and any(name == "cache-hit" for name, _ in hit.events)

    video, audio = run_ffprobe_json(tools, dst)["streams"]
    assert int(video["nb_frames"]) == plan.duration_rel * fps
    assert audio["sample_rate"] == "48000" and audio["channels"] == 2
    assert abs(F(audio["duration"]) - plan.duration_rel) < F(1, 40)
    pcm = run_ffmpeg(tools, ["-i", str(dst), "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "s16le", "-"])
    assert pcm.returncode == 0, pcm.stderr
    assert abs(len(pcm.stdout) // 2 - plan.duration_rel * 48000) <= 1024
    # Inspect the interior of every ~100 ms bin, away from AAC transients.
    peaks = []
    for n in range(sum(b - a for a, b in windows)):
        mid = round((n + F(1, 2)) * tick * 48000)
        block = pcm.stdout[2 * (mid - 960):2 * (mid + 960)]
        peaks.append(max(abs(v) for v, in struct.iter_unpack("<h", block)))
    assert [n for n, value in enumerate(peaks) if value > 500] == active
    assert all(value < 180 for n, value in enumerate(peaks) if n not in active)


@requires_ffmpeg
def test_short_gap_inside_recording_keeps_the_later_cue_and_skips_old_preview(tools, tmp_path, monkeypatch):
    from vibecut.render import static

    # At 48 kHz these three absent AAC blocks leave a 64 ms hole.
    # The first non-muted 1024-sample block begins at 118 * 1024 / 48000 s.
    src = tmp_path / "drop.mp4"
    encoded = run_ffmpeg(tools, [
        "-f", "lavfi", "-i", "color=black:size=160x80:rate=30:duration=5",
        "-f", "lavfi", "-i", "sine=frequency=800:sample_rate=48000:duration=4:samples_per_frame=1024,"
        "volume=0:enable='lt(t,2.5)',aselect='not(between(t,1.1,1.16))'",
        "-c:v", "libx264", "-g", "15", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-colorspace", "bt709", "-color_range", "tv", "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+frag_keyframe+delay_moov", str(src),
    ])
    assert encoded.returncode == 0, encoded.stderr
    source = probe_source(src, tools, declared_projection="equirect")
    plan = sequence(source, end=F(4))
    cache = Cache(tmp_path / "cache")
    cfg = StaticRenderConfig(out_width=160, out_height=90, preview=True, backend="cpu")

    def render(name):
        dst = tmp_path / name
        result = render_sequence(plan, {source.source_id: source}, tools, dst, cfg, cache=cache)
        assert result.status == "succeeded", result.error
        return result, dst

    # Earlier releases could cache a successfully encoded, early cue.
    with monkeypatch.context() as old:
        old.setattr(static, "render_config_identity", lambda config, version: {
            **config.identity(), "pipeline": "sequence-v1", "sequence": version.to_json(),
        })
        legacy, _ = render("legacy-key.mp4")
    cold, output = render("corrected.mp4")
    assert audio_onset_seconds(tools, output, threshold=0.2) == pytest.approx(118 * 1024 / 48000, abs=0.01)
    assert all(name != "cache-hit" for name, _ in cold.events)
    assert cache.has(legacy.cache_key)
    hot, cached = render("cached.mp4")
    assert any(name == "cache-hit" for name, _ in hot.events)
    assert audio_onset_seconds(tools, cached, threshold=0.2) == pytest.approx(118 * 1024 / 48000, abs=0.01)


def _world_ray(view, x, y, w, h):
    """Independent Ry Rx Rz reference, image axes x-right/y-down/z-forward."""
    focal = w / (2 * math.tan(math.radians(view.h_fov_deg) / 2))
    x, y, z = (x + .5 - w/2) / focal, (y + .5 - h/2) / focal, 1
    yaw, pitch, roll = map(math.radians, (view.yaw_deg, view.pitch_deg, view.roll_deg))
    x, y = math.cos(roll)*x-math.sin(roll)*y, math.sin(roll)*x+math.cos(roll)*y
    y, z = math.cos(pitch)*y-math.sin(pitch)*z, math.sin(pitch)*y+math.cos(pitch)*z
    x, z = math.cos(yaw)*x+math.sin(yaw)*z, -math.sin(yaw)*x+math.cos(yaw)*z
    norm = math.sqrt(x*x+y*y+z*z)
    return tuple(a/norm for a in (x,y,z))


def _direction_source(tools, out, views, aspect):
    w,h=1440,720
    ow,oh=(320,180) if aspect=="16:9" else (180,320)
    raw=bytearray()
    for view in views:
        image=bytearray([16])*(w*h)
        for fx,fy,value in ((.5,.5,235),(.7,.7,170)):
            target=_world_ray(view,ow*fx-.5,oh*fy-.5,ow,oh)
            latitude=math.asin(-target[1]); longitude=math.atan2(target[0],target[2])
            radius=math.radians(1.5)
            lo=max(0,int((.5-(latitude+radius)/math.pi)*h)-1)
            hi=min(h,int((.5-(latitude-radius)/math.pi)*h)+2)
            for y in range(lo,hi):
                lat=(.5-(y+.5)/h)*math.pi
                for x in range(w):
                    lon=((x+.5)/w-.5)*2*math.pi
                    dot=math.cos(lat)*math.sin(lon)*target[0]-math.sin(lat)*target[1]+math.cos(lat)*math.cos(lon)*target[2]
                    if dot>=math.cos(radius): image[y*w+x]=value
        raw.extend(bytes(image)+bytes([128])*(w*h//2))
    r=run_ffmpeg(tools,["-f","rawvideo","-pix_fmt","yuv420p","-s",f"{w}x{h}","-r","10","-i","-",
                       "-frames:v",str(len(views)),
                       "-c:v","libx264","-crf","0","-x264-params","colorprim=bt709:transfer=bt709:colormatrix=bt709",
                       "-colorspace","bt709","-color_range","tv","-y",str(out)],stdin_data=bytes(raw))
    assert r.returncode == 0, r.stderr
    return probe_source(out,tools,declared_projection="equirect")


def _decode_y(tools,out,w,h):
    r=run_ffmpeg(tools,["-i",str(out),"-f","rawvideo","-pix_fmt","yuv420p","-"])
    assert r.returncode==0,r.stderr
    size=w*h*3//2
    return [r.stdout[n:n+w*h] for n in range(0,len(r.stdout),size)]


@requires_ffmpeg
@pytest.mark.parametrize("aspect",["16:9","9:16"])
def test_dynamic_independent_geometry_preview_final_and_seek(tools,tmp_path,aspect):
    views=[CameraView(0),CameraView(90),CameraView(180),CameraView(-90),CameraView(30,20,17),CameraView(30,20,17),
           CameraView(30,20,17,65),CameraView(178),CameraView(-178),CameraView(90,90,23,80),CameraView(-90,-90,-23,80),CameraView()]
    source=_direction_source(tools,tmp_path/"one.mp4",views,aspect)
    keys=tuple((F(n,10),v) for n,v in enumerate(views))+((F(12,10),views[-1]),)
    plan=sequence(source,aspect=aspect,keys=keys,cuts=tuple(F(n,10) for n in range(1,12)))
    sizes=[(320,180),(1920,1080)] if aspect=="16:9" else [(180,320),(1080,1920)]
    max_errors=[]
    for j,(w,h) in enumerate(sizes):
        out=tmp_path/f"geometry{j}.mp4"
        result=render_sequence(plan,{source.source_id:source},tools,out,StaticRenderConfig(out_width=w,out_height=h,crf=0))
        assert result.status=="succeeded",result.error
        frames=_decode_y(tools,out,w,h)
        assert len(frames)==12
        errors=[]
        for n in range(12):
            for fx,fy in ((.5,.5),(.7,.7)):
                x,y=w*fx-.5,h*fy-.5
                samples=[(xx,yy,max(0,frames[n][yy*w+xx]-25))
                         for yy in range(max(0,int(y-h*.08)),min(h,int(y+h*.08)+1))
                         for xx in range(max(0,int(x-w*.08)),min(w,int(x+w*.08)+1))]
                total=sum(value for _,_,value in samples)
                assert total>0, f"missing world marker frame {n} at {fx},{fy}"
                cx=sum(xx*value for xx,_,value in samples)/total
                cy=sum(yy*value for _,yy,value in samples)/total
                focal=w/(2*math.tan(math.radians(views[n].h_fov_deg)/2))
                error=math.degrees(math.atan(math.hypot(cx-x,cy-y)/focal))
                errors.append(error)
        max_errors.append(max(errors))
        assert max(errors)<=1, f"{aspect} independent direction error {max(errors)}"
    print("GEOMETRY_EVIDENCE",aspect,"preview/final max angular errors",max_errors)
    # Cropping/re-rendering must evaluate source-relative time, including cut sides.
    clip=replace(plan.clips[0],cut_in_rel=F(4,10),cut_out_rel=F(10,10))
    cropped=replace(plan,clips=(clip,))
    w,h=sizes[0]
    seek_out=tmp_path/"seek.mp4"
    result=render_sequence(cropped,{source.source_id:source},tools,seek_out,StaticRenderConfig(out_width=w,out_height=h,crf=0))
    assert result.status=="succeeded",result.error
    baseline=decode_gray_frames(tools,tmp_path/"geometry0.mp4",w,h)[4:10]
    seek=decode_gray_frames(tools,seek_out,w,h)
    assert seek==baseline


@requires_ffmpeg
def test_10bit_sdr_real_conversion_and_proxy(tools,tmp_path):
    from vibecut.media.proxy import ensure_proxy
    src=tmp_path/"tenbit.mp4"
    r=run_ffmpeg(tools,["-f","lavfi","-i","nullsrc=s=320x160:r=30:d=0.2,format=yuv420p10le,geq=lum=64+876*X/W:cb=512:cr=512",
                       "-c:v","libx264","-crf","0","-pix_fmt","yuv420p10le",
                       "-x264-params","colorprim=bt709:transfer=bt709:colormatrix=bt709","-colorspace","bt709","-color_range","tv","-y",str(src)])
    assert r.returncode==0,r.stderr
    source=probe_source(src,tools,declared_projection="equirect")
    assert source.color.bit_depth==10
    out=tmp_path/"eightbit.mp4"
    result=render_sequence(sequence(source),{source.source_id:source},tools,out,StaticRenderConfig(out_width=320,out_height=180,crf=0))
    assert result.status=="succeeded",result.error
    v=next(s for s in run_ffprobe_json(tools,out)["streams"] if s["codec_type"]=="video")
    assert v["pix_fmt"]=="yuv420p" and v["color_transfer"]=="bt709"
    raw=run_ffmpeg(tools,["-i",str(out),"-frames:v","1","-f","rawvideo","-pix_fmt","yuv420p","-"]).stdout[:320*180]
    # Independent ramp reference at the centre ray: original limited-range 10bit ~502 -> 8bit ~125.5.
    assert abs(raw[90*320+160]-126)<=3
    asset=ensure_proxy(source,tools,Cache(tmp_path/"cache"),width=320,height=160)
    assert asset.color.bit_depth==8
    assert run_ffprobe_json(tools,asset.path)["streams"][0]["pix_fmt"]=="yuv420p"


@requires_ffmpeg
def test_seam_short_arc_actual_frames(tools, tmp_path):
    src = make_marker_equirect(tools, tmp_path / "seam.mp4", yaw_deg=180, pitch_deg=0, frames=9, span_deg=2)
    source = probe_source(src, tools, declared_projection="equirect")
    plan = sequence(source, keys=((F(0), CameraView(178)), (F(3,10), CameraView(-178))))
    out = tmp_path / "seam-flat.mp4"
    result = render_sequence(plan, {source.source_id: source}, tools, out, StaticRenderConfig(out_width=640, out_height=360, crf=0))
    assert result.status == "succeeded", result.error
    frames = decode_gray_frames(tools, out, 640, 360)
    errors = []
    for n, frame in enumerate(frames):
        cx, cy = centroid_of_bright([frame],640,360,window=.4)
        actual = math.degrees(math.atan((cx+.5-320)/320))
        expected = 2 - 4*n/9
        errors.append(abs(actual-expected))
    assert max(errors) <= 1
    print("SEAM_EVIDENCE", max(errors))


@requires_ffmpeg
@pytest.mark.parametrize("failure", ["missing-filter", "cancel", "disk-full"])
def test_dynamic_failures_publish_nothing(tools,tmp_path,monkeypatch,failure):
    import errno
    import vibecut.render.dynamic as dynamic
    import vibecut.render.static as renderer
    src=make_luma_step_video(tools,tmp_path/"input.mp4",width=320,height=160,fps=F(30),frames=60,step_frame=30)
    source=probe_source(src,tools,declared_projection="equirect")
    plan=sequence(source)
    cache=Cache(tmp_path/"cache")
    cancel=threading.Event()
    timer=None
    if failure=="missing-filter":
        real=dynamic.build_sequence_argv
        def bad(*args,**kw):
            return tuple(a.replace("v360@cam0=", "missing_filter@cam0=") for a in real(*args,**kw))
        monkeypatch.setattr(dynamic,"build_sequence_argv",bad)
    elif failure=="disk-full":
        def full(*args):
            raise OSError(errno.ENOSPC,"injected full output volume")
        monkeypatch.setattr(renderer,"commit_artifact",full)
    else:
        timer=threading.Timer(.1,cancel.set); timer.start()
    try:
        out=tmp_path/"failure.mp4"
        result=render_sequence(plan,{source.source_id:source},tools,out,
                               StaticRenderConfig(),cache=cache,cancel_event=cancel)
    finally:
        if timer: timer.cancel(); timer.join()
    assert result.status==("cancelled" if failure=="cancel" else "failed")
    assert result.artifact is None and not out.exists()
    assert not list(tmp_path.glob("*.partial")) and not list((tmp_path/"cache").glob("*.json"))
    assert all(name!="committed" for name,_ in result.events)


@requires_ffmpeg
def test_sequence_cli_persists_and_rerenders(tools,tmp_path,monkeypatch):
    from vibecut.cli import main
    monkeypatch.setenv("VIBECUT_FFMPEG",str(tools.ffmpeg))
    monkeypatch.setenv("VIBECUT_FFPROBE",str(tools.ffprobe))
    src=make_marker_equirect(tools,tmp_path/"source.mp4",yaw_deg=0,pitch_deg=0,frames=6)
    source=probe_source(src,tools,declared_projection="equirect")
    project=Project.create(tmp_path/"project"); project.add_source(source); project.save()
    plan=sequence(source)
    data=tmp_path/"sequence.json"; data.write_text(json.dumps(plan.to_json()),encoding="utf-8")
    assert main(["render-sequence",str(project.path),str(data),str(tmp_path/"cli.mp4"),"--preview","--cpu"])==0
    reopened=Project.load(project.path)
    event=next(e for e in reopened.jobs if e.status=="succeeded")
    assert reopened.sequences[event.job_id]==plan
    config=StaticRenderConfig(out_width=640,out_height=360,crf=26,preview=True)
    cached=render_sequence(reopened.sequences[event.job_id],reopened.sources,tools,tmp_path/"cached.mp4",config,
                           cache=Cache(project.path.parent/".vibecut-cache"))
    assert cached.status=="succeeded",cached.error
    assert any(name=="cache-hit" for name,_ in cached.events)
    assert decode_gray_frames(tools,tmp_path/"cached.mp4",640,360)==decode_gray_frames(tools,tmp_path/"cli.mp4",640,360)
    data.write_text('{"schema_version":99}',encoding="utf-8")
    assert main(["render-sequence",str(project.path),str(data),str(tmp_path/"invalid.mp4"),"--cpu"])==2


@requires_ffmpeg
def test_camera_cleanup_runs_even_if_partial_cleanup_fails(tools, tmp_path, monkeypatch, caplog):
    import tempfile
    from pathlib import Path
    import vibecut.render.dynamic as dynamic

    src = make_marker_equirect(tools, tmp_path / "src.mp4", yaw_deg=0, pitch_deg=0)
    source = probe_source(src, tools, declared_projection="equirect")
    output = tmp_path / "out.mp4"
    partial = tmp_path / ".out.mp4.tmp-busy.partial"
    unlink = Path.unlink
    cleanup = tempfile.TemporaryDirectory.cleanup

    def fail_preparation(*args, **kwargs):
        raise OSError("camera preparation failed")

    def busy_file(path, *args, **kwargs):
        if path == partial:
            raise PermissionError("partial is busy")
        return unlink(path, *args, **kwargs)

    def busy_directory(directory):
        cleanup(directory)
        raise PermissionError("camera directory is busy")

    monkeypatch.setattr(dynamic, "build_sequence_argv", fail_preparation)
    monkeypatch.setattr(Path, "unlink", busy_file)
    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", busy_directory)
    result = render_sequence(sequence(source), {source.source_id: source}, tools, output,
                             StaticRenderConfig(backend="cpu"), job_id="busy")
    assert result.status == "failed" and "camera preparation failed" in result.error
    assert result.artifact is None and not output.exists()
    assert "partial is busy" in caplog.text and "camera directory is busy" in caplog.text


@requires_ffmpeg
def test_dynamic_output_path_survives_both_filter_escape_layers(tools, tmp_path):
    directory = tmp_path / "中文 single'quote space,semi;[brackets]"
    directory.mkdir()
    src = make_marker_equirect(tools, directory / "source's 空格,;[].mp4", yaw_deg=0, pitch_deg=0, frames=6)
    source = probe_source(src, tools, declared_projection="equirect")
    out = directory / "out's 空格,;[].mp4"
    result = render_sequence(sequence(source), {source.source_id: source}, tools, out,
                             StaticRenderConfig(out_width=320, out_height=180))
    assert result.status == "succeeded", result.error
    assert len(decode_gray_frames(tools, out, 320, 180)) == 6
    assert not list(directory.glob(".vibecut-camera-*"))


@requires_ffmpeg
def test_repeated_preview_hits_reuse_one_immutable_cache_payload(tools,tmp_path):
    src=make_marker_equirect(tools,tmp_path/"source.mp4",yaw_deg=0,pitch_deg=0,frames=6)
    source=probe_source(src,tools,declared_projection="equirect")
    plan=sequence(source)
    cache=Cache(tmp_path/"cache")
    config=StaticRenderConfig(out_width=320,out_height=180,preview=True)
    first=render_sequence(plan,{source.source_id:source},tools,tmp_path/"preview0.mp4",config,cache=cache)
    assert first.status=="succeeded",first.error
    initial={p.name:(p.stat().st_size,p.stat().st_mtime_ns) for p in cache.root.iterdir()}
    manifest=(cache.root/f"{first.cache_key}.json").read_bytes()
    assert len(initial)==2
    for n in range(1,4):
        hit=render_sequence(plan,{source.source_id:source},tools,tmp_path/f"preview{n}.mp4",config,cache=cache)
        assert hit.status=="succeeded",hit.error
        assert any(name=="cache-hit" for name,_ in hit.events)
        assert {p.name:(p.stat().st_size,p.stat().st_mtime_ns) for p in cache.root.iterdir()}==initial
        assert (cache.root/f"{first.cache_key}.json").read_bytes()==manifest
    assert cache.invalidate(first.cache_key)
    assert list(cache.root.iterdir())==[]


@requires_ffmpeg
def test_render_cancel_during_command_preparation_leaves_no_artifact_or_cache(tools,tmp_path,monkeypatch):
    src=make_luma_step_video(tools,tmp_path/"source.mp4",width=320,height=160,fps=F(30),frames=60,step_frame=30)
    source=probe_source(src,tools,declared_projection="equirect")
    # Dense output sampling makes preparation observable without producing a long input fixture.
    keys=tuple((F(n,1800),CameraView(n/20)) for n in range(3601))
    plan=sequence(source,keys=keys,fps=F(1800))
    cancel=threading.Event()
    original=BoundCameraPath.evaluate
    count=0
    def observe(self,t):
        nonlocal count
        count+=1
        value=original(self,t)
        if count==1:
            cancel.set()  # actual preparation has evaluated its first frame
        return value
    monkeypatch.setattr(BoundCameraPath,"evaluate",observe)
    cache=Cache(tmp_path/"cache")
    result=render_sequence(plan,{source.source_id:source},tools,tmp_path/"cancel.mp4",
                           StaticRenderConfig(),cancel_event=cancel,cache=cache)
    assert result.status=="cancelled" and "command preparation" in result.error
    assert 0 < count < 3600
    assert not (tmp_path/"cancel.mp4").exists()
    assert not list(tmp_path.glob("*.partial")) and not list(tmp_path.glob(".vibecut-camera-*"))
    assert not list(cache.root.glob("*.json"))


@requires_ffmpeg
def test_mixed_source_fps_and_distinct_origins_keep_av_boundaries(tools, tmp_path):
    output_fps = F(30000, 1001)
    sources = []
    source_fps = (F(24), output_fps)
    origins = (F(3, 2), F(7, 2))
    # Each independently clocked source starts dark/silent and changes at its sixth displayed frame.
    for n, (fps, origin) in enumerate(zip(source_fps, origins)):
        video = make_luma_step_video(tools, tmp_path / f"video{n}.mp4", width=320, height=160,
                                     fps=fps, frames=48 if n == 0 else 60, step_frame=6,
                                     ts_offset=float(origin))
        tone = make_tone_audio(tools, tmp_path / f"tone{n}.m4a", seconds=3, onset_s=float(F(6)/fps))
        av = tmp_path / f"av{n}.mp4"
        mux = run_ffmpeg(tools, ["-copyts", "-i", str(video), "-itsoffset", str(float(origin)), "-i", str(tone),
                                "-map", "0:v", "-map", "1:a", "-c", "copy", "-y", str(av)])
        assert mux.returncode == 0, mux.stderr
        sources.append(probe_source(av, tools, declared_projection="equirect"))
    assert sources[0].video.fps == 24 and sources[1].video.fps == output_fps
    for source, origin in zip(sources, origins):
        assert abs(source.first_video_frame_seconds - origin) <= source.video.time_base
    length = F(15) / output_fps
    # Different source-relative cut-ins plus different absolute origins exercise both mappings.
    starts = (F(2)/24, F(3)/output_fps)
    clips = tuple(SequenceClip(source.source_id, start, start + length,
                               path(source.source_id, F(source.video.nb_frames)/source.video.fps))
                  for source, start in zip(sources, starts))
    plan = SequencePlan(clips, output_fps)
    out = tmp_path / "mixed-clocks.mp4"
    result = render_sequence(plan, {s.source_id: s for s in sources}, tools, out,
                             StaticRenderConfig(out_width=320, out_height=180, crf=0))
    assert result.status == "succeeded", result.error
    frames = decode_gray_frames(tools, out, 320, 180)
    assert len(frames) == 30
    observed = []
    for n, (fps, cut_in) in enumerate(zip(source_fps, starts)):
        index = first_bright_frame_index(frames[n*15:(n+1)*15], 320, 180)
        expected = (F(6)/fps - cut_in) * output_fps
        assert index is not None and abs(F(index) - expected) <= 1
        # Decode the actual final output's audio within each concatenated segment.
        segment = tmp_path / f"audio-boundary{n}.mp4"
        split = run_ffmpeg(tools, ["-i", str(out), "-ss", str(float(n*length)), "-t", str(float(length)),
                                  "-map", "0:a:0", "-c:a", "aac", "-y", str(segment)])
        assert split.returncode == 0, split.stderr
        audio = audio_onset_seconds(tools, segment)
        expected_audio = float(F(6)/fps-cut_in)
        video_time = index/float(output_fps)
        assert abs(audio - expected_audio) <= .080
        assert abs(audio - video_time) <= .080
        observed.append({"source_fps": str(fps), "source_origin": str(sources[n].first_video_frame_seconds),
                         "video_frame": index, "expected_frame": float(expected), "audio_onset": audio,
                         "expected_audio": expected_audio})
    print("MIXED_CLOCK_EVIDENCE", observed)


@pytest.fixture
def cached_preview(tools, tmp_path):
    return _make_preview(tools, tmp_path, audio=True)


def _make_preview(tools, tmp_path, *, audio):
    src = make_marker_equirect(tools, tmp_path / "source.mp4", yaw_deg=0, pitch_deg=0, frames=6)
    source = probe_source(src, tools, declared_projection="equirect")
    plan = sequence(source, audio=audio)
    cache = Cache(tmp_path / "cache")
    config = StaticRenderConfig(out_width=320, out_height=180, preview=True)

    def render(output, **kwargs):
        return render_sequence(plan, {source.source_id: source}, tools, output, config, cache=cache, **kwargs)

    first = render(tmp_path / "preview0.mp4")
    assert first.status == "succeeded", first.error
    return src, cache, first, render


_VERDICTS = ("cache-corrupt", "cache-kept", "cache-unverified")


@requires_ffmpeg
def test_preview_cache_hit_skips_cold_path_work_and_reads_tool_identity_once(tools, tmp_path, monkeypatch):
    from vibecut.media.ffmpeg import FFmpegTools
    import vibecut.render.dynamic as dynamic
    import vibecut.render.static as renderer

    sources = []
    for n, yaw in enumerate((0, 90)):
        src = make_marker_equirect(tools, tmp_path / f"source{n}.mp4", yaw_deg=yaw, pitch_deg=0, frames=4)
        sources.append(probe_source(src, tools, declared_projection="equirect"))
    plan = SequencePlan(
        tuple(sequence(s).clips[0] for s in sources), F(30)
    )  # two sources: still one identity read
    cache = Cache(tmp_path / "cache")
    config = StaticRenderConfig(out_width=320, out_height=180, preview=True, backend="auto")
    calls = {"probe": 0, "command_dir": 0, "build": 0, "identity": 0}
    decodes = []
    real_identity, real_run = FFmpegTools.identity, FFmpegTools.run

    def counting_identity(self, **kwargs):
        calls["identity"] += 1
        return real_identity(self, **kwargs)

    def counting_run(self, argv, **kwargs):
        if "null" in argv:
            decodes.append(argv)
        return real_run(self, argv, **kwargs)

    monkeypatch.setattr(FFmpegTools, "identity", counting_identity)
    monkeypatch.setattr(FFmpegTools, "run", counting_run)
    by_source = {s.source_id: s for s in sources}
    first = render_sequence(plan, by_source, tools, tmp_path / "preview0.mp4", config, cache=cache)
    assert first.status == "succeeded", first.error
    assert any(name == "nvdec-probe" for name, _ in first.events)
    assert calls["identity"] == 1

    def forbidden(name):
        def refuse(*args, **kwargs):
            calls[name] += 1
            raise AssertionError(f"{name} must not run on a hot preview cache")

        return refuse

    monkeypatch.setattr(dynamic, "probe_backends", forbidden("probe"))
    monkeypatch.setattr(renderer.tempfile, "TemporaryDirectory", forbidden("command_dir"))
    monkeypatch.setattr(dynamic, "build_sequence_argv", forbidden("build"))
    decodes.clear()
    hit = render_sequence(plan, by_source, tools, tmp_path / "preview1.mp4", config, cache=cache)
    assert hit.status == "succeeded", hit.error
    assert [n for n, _ in hit.events if n in ("cache-hit", "validated", "decoded", "committed")] == [
        "cache-hit",
        "validated",
        "decoded",
        "committed",
    ]
    assert calls == {"probe": 0, "command_dir": 0, "build": 0, "identity": 2}
    assert len(decodes) == 1 and all(
        str(cache.root) not in " ".join(a) for a in decodes
    )  # a healthy hit: one EOF decode, of the output only
    movie = hit.artifact.read_bytes()
    assert movie.index(b"moov") < movie.index(b"mdat")
    assert decode_gray_frames(tools, tmp_path / "preview1.mp4", 320, 180) == decode_gray_frames(
        tools, tmp_path / "preview0.mp4", 320, 180
    )


@requires_ffmpeg
@pytest.mark.parametrize(
    "failure,verdict",
    [
        ("race", "cache-kept"),
        ("disk-full", "cache-kept"),
        ("remux-disk-full", "cache-kept"),
        ("remux-timeout", None),
        ("remux-undrained", None),
        ("decode-undrained", None),
        ("decode-saturated", None),
        ("remux-saturated", None),
        ("incomplete-count", None),
    ],
)  # a deadline is no evidence: no attribution at all
def test_output_side_failures_after_cache_hit_keep_the_good_cache(
    cached_preview, tmp_path, monkeypatch, failure, verdict
):
    import errno
    from vibecut.media.ffmpeg import FFmpegTools
    import vibecut.render.static as renderer

    src, cache, first, render = cached_preview
    assert cache.get(first.cache_key)[1] is not None
    snapshot = {p.name: p.read_bytes() for p in cache.root.iterdir()}
    if failure == "race":

        def collide(tmp, final):
            final.write_bytes(
                b"other"
            )  # another process committed the same destination between our check and the link
            raise renderer.OutputExistsError(f"output already exists: {final}")

        monkeypatch.setattr(renderer, "commit_artifact", collide)
    elif failure == "disk-full":

        def full(*args):
            raise OSError(errno.ENOSPC, "injected full output volume")

        monkeypatch.setattr(renderer.os, "link", full)  # the real no-clobber commit wraps this as ExportError
    else:
        real_run = FFmpegTools.run

        def interrupted(self, argv, **kwargs):
            res = real_run(self, argv, **kwargs)
            if failure in ("decode-saturated", "remux-saturated"):
                target = "null" if failure == "decode-saturated" else "copy"
                return replace(res, stderr_tail=b" " * 65536) if target in argv else res
            if failure in ("decode-undrained", "incomplete-count"):
                if "null" not in argv:
                    return res
                if failure == "decode-undrained":
                    return replace(res, pipes_drained=False)
                # An earlier count is not evidence for the final report.
                return replace(res, stdout_tail=b"frame=6\nprogress=continue\nfps=0.00\nprogress=end\n")
            if "copy" not in argv:  # the cached-preview remux only
                return res
            if failure == "remux-undrained":
                return replace(res, pipes_drained=False)
            return (
                replace(res, timed_out=True)
                if failure == "remux-timeout"
                else replace(res, returncode=1, stderr_tail=b"No space left on device")
            )

        monkeypatch.setattr(FFmpegTools, "run", interrupted)
    out = tmp_path / "preview1.mp4"
    second = render(out)
    assert second.status == "failed" and second.artifact is None
    assert [n for n, _ in second.events if n.startswith("cache-")] == ["cache-hit"] + (
        [verdict] if verdict else []
    ), second.events
    assert {p.name: p.read_bytes() for p in cache.root.iterdir()} == snapshot
    assert not list(tmp_path.glob("*.partial"))
    assert out.read_bytes() == b"other" if failure == "race" else not out.exists()
    # The intact entry still serves the next request without re-rendering.
    monkeypatch.undo()
    third = render(tmp_path / "preview2.mp4")
    assert third.status == "succeeded", third.error
    assert any(name == "cache-hit" for name, _ in third.events)


def _omit_sample_count(monkeypatch, renderer, value):
    validate = renderer.validate_output

    def without_count(*args, **kwargs):
        probe = validate(*args, **kwargs)
        video = next(s for s in probe["streams"] if s.get("codec_type") == "video")
        if value is None:
            video.pop("nb_frames", None)
        else:
            video["nb_frames"] = value
        return probe

    monkeypatch.setattr(renderer, "validate_output", without_count)


@requires_ffmpeg
@pytest.mark.parametrize("count", [None, "N/A"])
def test_unknown_sample_count_requires_a_complete_decode(cached_preview, tools, tmp_path, monkeypatch, count):
    import vibecut.render.static as renderer

    _, cache, first, render = cached_preview
    meta, payload = cache.get(first.cache_key)
    out = tmp_path / "retry.mp4"
    _omit_sample_count(monkeypatch, renderer, count)
    run = type(tools).run

    def incomplete(self, argv, **kwargs):
        result = run(self, argv, **kwargs)
        if "null" in argv:
            return replace(result, stdout_tail=b"frame=6\nprogress=continue\n")
        return result

    with monkeypatch.context() as m:
        m.setattr(type(tools), "run", incomplete)
        attempt = render(out)
    assert attempt.status == "failed" and not out.exists()
    assert "cache-corrupt" not in dict(attempt.events) and cache.get(first.cache_key) == (meta, payload)
    retry = render(out)
    assert retry.status == "succeeded" and "cache-hit" in dict(retry.events)
    assert decode_gray_frames(tools, out, 320, 180) == decode_gray_frames(tools, first.artifact, 320, 180)


def _shorten_video(payload, pictures):
    """Shorten a six-picture MP4 edit without removing samples or shortening audio."""
    data = bytearray(payload.read_bytes())
    fields = [(b"tkhd", 24), (b"elst", 12)]
    if b"soun" in data:
        assert data.index(b"vide") < data.index(b"soun")
    else:
        fields.append((b"mvhd", 20))
    for box, offset in fields:
        start = data.index(box)
        assert data[start + 4] == 0
        field = slice(start + offset, start + offset + 4)
        duration = int.from_bytes(data[field], "big")
        data[field] = (duration * pictures // 6).to_bytes(4, "big")
    return data


@requires_ffmpeg
@pytest.mark.parametrize("missing", [
    "duration", "color_range", "avg_frame_rate", "pix_fmt", "audio_record",
    "unknown_type", "unknown_video", "unknown_audio", "unknown_colour", "empty_list",
])
def test_absent_probe_fields_block_delivery_without_removing_previews(
    cached_preview, tools, tmp_path, monkeypatch, missing
):
    from vibecut.media import probe

    _, cache, first, render = cached_preview
    entry = cache.get(first.cache_key)
    inspect = probe._ffprobe_json

    def incomplete(tools, path, *args, **kwargs):
        report = inspect(tools, path, *args, **kwargs)
        if path.suffix == ".partial" or path == entry[1]:
            if missing == "audio_record":
                assert report["format"]["nb_streams"] == 2
                audio = report["streams"].pop()
                assert audio["codec_type"] == "audio"
            elif missing == "empty_list":
                report["format"]["nb_streams"], report["streams"] = 0, []
            elif missing.startswith("unknown_"):
                index, field = {
                    "unknown_type": (0, "codec_type"), "unknown_video": (0, "codec_name"),
                    "unknown_audio": (1, "codec_name"), "unknown_colour": (0, "color_primaries"),
                }[missing]
                report["streams"][index][field] = "unknown"
            else:
                section = report["format"] if missing == "duration" else report["streams"][0]
                section.pop(missing)
        return report

    out = tmp_path / "retry.mp4"
    with monkeypatch.context() as m:
        m.setattr(probe, "_ffprobe_json", incomplete)
        attempt = render(out)
    assert attempt.status == "failed" and "cache-hit" in dict(attempt.events)
    reason = {
        "audio_record": "stream list", "empty_list": "stream list", "unknown_type": "stream types",
        "unknown_video": "codec_name", "unknown_audio": "codec_name", "unknown_colour": "color_primaries",
    }.get(missing, missing)
    assert reason in attempt.error
    assert not out.exists() and not list(tmp_path.glob("*.partial"))
    assert cache.get(first.cache_key) == entry
    retry = render(out)
    assert retry.status == "succeeded" and "cache-hit" in dict(retry.events)
    assert decode_gray_frames(tools, out, 320, 180) == decode_gray_frames(tools, first.artifact, 320, 180)


@requires_ffmpeg
@pytest.mark.parametrize("audio, fault, reason", [
    (False, "write", "No space"),
    (False, "mirror", "display transform"),
    (True, "mirror", "display transform"),
    (True, "mute", "audio stream missing"),
    (True, "rate", "output fps"),
    (False, "duration", "duration"),
    (True, "header", "frame count"),
])
def test_short_edit_cannot_explain_an_unrelated_failure(tools, tmp_path, monkeypatch, audio, fault, reason):
    from vibecut.media import probe

    _, cache, first, render = _make_preview(tools, tmp_path, audio=audio)
    meta, original = cache.get(first.cache_key)
    data = _shorten_video(original, 3)
    cache.put_atomic(first.cache_key, meta=meta, payload_writer=lambda p: p.write_bytes(data))
    _, short = cache.get(first.cache_key)
    assert len(decode_gray_frames(tools, short, 320, 180)) == 3
    assert F(run_ffprobe_json(tools, short)["format"]["duration"]) == (F(1, 5) if audio else F(1, 10))
    run = type(tools).run
    inspect = probe._ffprobe_json

    def reported(self, path, *args, **kwargs):
        result = inspect(self, path, *args, **kwargs)
        if path.suffix == ".partial":
            if fault == "duration":
                result["format"]["duration"] = "0.400000"
            if fault == "header":
                result["streams"][0]["nb_frames"] = "5"
        return result

    def faulty_remux(self, argv, **kwargs):
        if "copy" not in argv or str(short) not in argv:
            return run(self, argv, **kwargs)
        if fault == "write":
            return replace(run(self, argv, **kwargs), returncode=1, stderr_tail=b"No space left on device")
        # Simulate recovery of all pictures followed by an unrelated
        # output defect, independent of the installed muxer's edit policy.
        args = list(argv)
        args[args.index(str(short))] = str(original)
        if fault == "mirror":
            args.insert(args.index("-i"), "-display_vflip:v:0")
        elif fault == "mute":
            args.insert(-1, "-an")
        elif fault == "rate":
            i = args.index("-i")
            args[i:i] = ["-itsscale:v:0", "2"]
        return run(self, args, **kwargs)

    out = tmp_path / "retry.mp4"
    with monkeypatch.context() as m:
        m.setattr(type(tools), "run", faulty_remux)
        m.setattr(probe, "_ffprobe_json", reported)
        attempt = render(out)

    assert attempt.status == "failed" and reason in attempt.error
    assert "cache-unverified" in dict(attempt.events) and not out.exists()
    assert cache.get(first.cache_key)[1] == short and original.exists()


@requires_ffmpeg
@pytest.mark.parametrize("mode", ["remux", "keep-edit", "write-failure", "unknown-short", "partial-recovery"])
def test_preview_checks_the_pictures_after_remux_even_if_audio_fills_the_duration(
    cached_preview, tools, tmp_path, monkeypatch, mode
):
    from pathlib import Path
    import vibecut.render.static as renderer

    _, cache, first, render = cached_preview
    meta, payload = cache.get(first.cache_key)
    cached_count = 4 if mode == "partial-recovery" else 5
    data = _shorten_video(payload, cached_count)
    cache.put_atomic(first.cache_key, meta=meta, payload_writer=lambda p: p.write_bytes(data))
    _, bad = cache.get(first.cache_key)
    video, audio = run_ffprobe_json(tools, bad)["streams"]
    assert int(video["nb_frames"]) == 6 and F(audio["duration"]) == F(1, 5)
    assert len(decode_gray_frames(tools, bad, 320, 180)) == cached_count

    # Stream copy can rebuild the edit list and recover the last picture.
    # Observe the actual temporary movie independently. Also exercise a
    # known short output regardless of what the installed muxer does.
    run = type(tools).run
    pictures = []

    def remux(self, argv, **kwargs):
        result = run(self, argv, **kwargs)
        if "copy" in argv and str(bad) in argv:
            assert result.returncode == 0 and not result.stderr_tail
            if mode == "write-failure":
                return replace(result, returncode=1, stderr_tail=b"No space left on device")
            temp = Path(argv[-1])
            assert temp.parent == tmp_path and temp.suffix == ".partial"
            if mode in ("keep-edit", "unknown-short", "partial-recovery"):
                # The last case restores only one of two missing pictures.
                temp.write_bytes(_shorten_video(payload, 5))
            pictures.extend(decode_gray_frames(tools, temp, 320, 180))
        return result

    out = tmp_path / "retry.mp4"
    with monkeypatch.context() as m:
        m.setattr(type(tools), "run", remux)
        if mode == "unknown-short":
            _omit_sample_count(m, renderer, None)
        attempt = render(out)

    events = dict(attempt.events)
    assert "cache-hit" in events and not list(tmp_path.glob("*.partial"))
    if mode == "write-failure":
        assert attempt.status == "failed" and "No space" in attempt.error
        assert "cache-unverified" in events and cache.get(first.cache_key)[1] == bad
        assert bad.exists() and not out.exists()
        return

    original = decode_gray_frames(tools, first.artifact, 320, 180)
    assert len(original) == 6
    if mode == "remux" and pictures == original:
        assert attempt.status == "succeeded" and cache.get(first.cache_key)[1] == bad
    else:
        assert len(pictures) == 5
        assert attempt.status == "failed" and "frame count 5 != 6" in attempt.error
        assert f"frame count {cached_count} != 6" in events["cache-corrupt"]
        assert not bad.exists() and payload.exists()
        assert not out.exists()
        retry = render(out)
        assert retry.status == "succeeded" and "cache-hit" not in dict(retry.events)
    assert decode_gray_frames(tools, out, 320, 180) == original


@requires_ffmpeg
@pytest.mark.parametrize("mirror", [False, True])
def test_audio_packets_before_video_do_not_hide_the_cached_picture(
    cached_preview, tools, tmp_path, monkeypatch, mirror
):
    from vibecut.media.probe import validate_output

    _, cache, first, render = cached_preview
    meta, prior = cache.get(first.cache_key)
    interleaved = tmp_path / "interleaved.mp4"
    flags = ["-bsf:v", "h264_metadata=display_orientation=insert:flip=vertical"] if mirror else []
    result = run_ffmpeg(tools, ["-i", str(prior), "-map", "0:a", "-map", "0:v", "-c", "copy",
                                "-audio_preload", "650000", *flags, str(interleaved)])
    assert result.returncode == 0, result.stderr
    payload = cache.put_atomic(first.cache_key, meta=meta, payload_writer=lambda p: p.write_bytes(interleaved.read_bytes()))
    out = tmp_path / "retry.mp4"
    if mirror:
        # An interrupted check of the video track cannot condemn the input.
        run = type(tools).run

        def interrupted(self, argv, **kwargs):
            report = run(self, argv, **kwargs)
            if str(payload) in argv and "-select_streams" in argv:
                return replace(report, pipes_drained=False)
            return report

        with monkeypatch.context() as m:
            m.setattr(type(tools), "run", interrupted)
            attempt = render(out)
        assert attempt.status == "failed" and "cache-unverified" in dict(attempt.events)
        assert not out.exists() and payload.is_file()

        rejected = render(out)
        assert rejected.status == "failed" and "display" in dict(rejected.events)["cache-corrupt"]
        assert not out.exists() and not payload.exists()
    else:
        report = validate_output(payload, tools, expected_width=320, expected_height=180,
                                 expected_fps=F(30), expected_duration_s=0.2, expect_audio=True)
        assert [s["codec_name"] for s in report["streams"]] == ["aac", "h264"]

    retry = render(out)
    assert retry.status == "succeeded", retry.error
    assert ("cache-hit" in dict(retry.events)) == (not mirror)
    assert prior.exists()
    assert decode_gray_frames(tools, out, 320, 180) == decode_gray_frames(tools, first.artifact, 320, 180)


@requires_ffmpeg
@pytest.mark.parametrize(
    "corruption,payload_decodes",
    [
        ("garbage", 1),  # unreadable container: the probe is ambiguous, the independent decode decides
        ("wrong-media", 0),  # explicit contract failure: no decode needed
        ("wrong-codec", 0),  # stream copy may fail before an MP4 exists
        ("audio-first-prores", 0),
        ("bitstream", 1),
    ],
)  # intact container header: only the complete decode exposes the damage
def test_defective_cached_preview_payload_is_removed_and_the_next_request_renders_cold(
    cached_preview, tools, tmp_path, monkeypatch, corruption, payload_decodes
):
    from vibecut.media.ffmpeg import FFmpegTools

    src, cache, first, render = cached_preview
    payload = cache.get(first.cache_key)[1]
    if corruption == "garbage":
        payload.write_bytes(b"not an mp4")
    elif corruption == "wrong-media":
        payload.write_bytes(src.read_bytes())
    elif corruption in ("wrong-codec", "audio-first-prores"):
        wrong = tmp_path / "wrong.mov"
        tracks = (["-map", "0:a", "-map", "0:v", "-audio_preload", "650000"]
                  if corruption == "audio-first-prores" else ["-map", "0"])
        result = run_ffmpeg(tools, ["-i", str(first.artifact), *tracks, "-c:v", "prores_ks",
                                    "-pix_fmt", "yuv422p10le", "-color_range", "tv", "-color_primaries", "bt709",
                                    "-color_trc", "bt709", "-colorspace", "bt709", "-c:a", "copy", str(wrong)])
        assert result.returncode == 0, result.stderr
        payload.write_bytes(wrong.read_bytes())
    else:
        data = bytearray(payload.read_bytes())
        start = data.rfind(b"mdat") + 4
        lo = start + (len(data) - start) // 2
        data[lo:] = b"\xff" * (len(data) - lo)  # faststart moov untouched; later samples' NAL units damaged
        payload.write_bytes(data)
    decodes = []
    real_run = FFmpegTools.run

    def counting(self, argv, **kwargs):
        if str(payload) in argv and "null" in argv:
            decodes.append(argv)
        return real_run(self, argv, **kwargs)

    monkeypatch.setattr(FFmpegTools, "run", counting)
    out = tmp_path / "preview1.mp4"
    second = render(out)
    assert second.status == "failed" and second.artifact is None
    notes = [e for e in second.events if e[0] in _VERDICTS]
    assert [n for n, _ in notes] == ["cache-corrupt"], second.events
    assert ("completely decode" in notes[0][1]) == bool(payload_decodes)
    if corruption in ("wrong-codec", "audio-first-prores"):
        assert "prores" in notes[0][1]
    assert not payload.exists() and not cache.has(first.cache_key)  # a leftover manifest is a miss
    assert len(decodes) == payload_decodes
    assert not out.exists() and not list(tmp_path.glob("*.partial"))
    # Retry: the entry is gone, so the next request renders cold.
    monkeypatch.undo()
    third = render(tmp_path / "preview2.mp4")
    assert third.status == "succeeded", third.error
    assert not any(name == "cache-hit" for name, _ in third.events) and cache.has(third.cache_key)


@requires_ffmpeg
def test_removing_a_defective_payload_keeps_a_newer_generation_published_under_the_same_key(
    cached_preview, tmp_path, monkeypatch
):
    import shutil

    src, cache, first, render = cached_preview
    stale = cache.get(first.cache_key)[1]
    stale.write_bytes(b"not an mp4")
    # Another process publishes a fresh generation under the same key after we read the stale one.
    cache.put_atomic(
        first.cache_key,
        meta={"kind": "render-manifest", "artifact": "newer"},
        payload_writer=lambda t: shutil.copyfile(first.artifact, t),
    )
    newer = cache.get(first.cache_key)[1]
    assert newer != stale
    monkeypatch.setattr(Cache, "get", lambda self, key: ({"has_payload": True, "payload_name": stale.name}, stale))
    second = render(tmp_path / "preview1.mp4")
    assert second.status == "failed" and any(name == "cache-corrupt" for name, _ in second.events)
    assert not stale.exists() and newer.exists()
    monkeypatch.undo()
    assert cache.has(first.cache_key) and cache.get(first.cache_key)[1] == newer


@requires_ffmpeg
@pytest.mark.parametrize("check", ["probe-cannot-run", "probe-timeout", "decode-cancelled", "cancel-during-probe",
                                   "read-io-error", "incomplete-count"])
def test_inconclusive_cached_payload_check_keeps_entry_without_a_verdict(
    cached_preview, tmp_path, monkeypatch, check
):
    from vibecut.media.ffmpeg import FFmpegTools
    import vibecut.render.static as renderer

    src, cache, first, render = cached_preview
    payload = cache.get(first.cache_key)[1]
    cancel = threading.Event()
    if check == "cancel-during-probe":
        payload.write_bytes(src.read_bytes())  # defective on paper, but a cancellation lands while the probe runs
        real_validate = renderer.validate_output

        def validating(path, *args, **kwargs):
            if path == payload:
                cancel.set()
            return real_validate(path, *args, **kwargs)

        monkeypatch.setattr(renderer, "validate_output", validating)
    snapshot = {p.name: p.read_bytes() for p in cache.root.iterdir()}
    real_run = FFmpegTools.run

    def interrupted(self, argv, **kwargs):
        res = real_run(self, argv, **kwargs)
        if "copy" in argv and check != "cancel-during-probe":  # the output-side failure that triggers attribution
            return replace(res, returncode=1, stderr_tail=b"injected output-side remux failure")
        if str(payload) in argv:
            if check == "read-io-error":
                return replace(res, returncode=1, stderr_tail=b"Input/output error")
            if "null" in argv and check == "incomplete-count":
                return replace(res, stdout_tail=b"frame=5\nprogress=continue\n")
            if "null" in argv and check == "decode-cancelled":
                return replace(res, cancelled=True)
            if argv[0] == str(self.ffprobe):
                if check == "probe-cannot-run":
                    raise PermissionError("injected: environment cannot open the payload")
                if check == "probe-timeout":
                    return replace(res, timed_out=True)
        return res

    monkeypatch.setattr(FFmpegTools, "run", interrupted)
    out = tmp_path / "preview1.mp4"
    second = render(out, cancel_event=cancel)
    assert second.artifact is None and second.status == (
        "cancelled" if check == "cancel-during-probe" else "failed"
    )
    assert [n for n, _ in second.events if n.startswith("cache-")] == ["cache-hit", "cache-unverified"], (
        second.events
    )
    assert {p.name: p.read_bytes() for p in cache.root.iterdir()} == snapshot
    assert not out.exists() and not list(tmp_path.glob("*.partial"))
