"""X6 adapter regressions use a fake SDK and synthetic media."""

import json
import math
import os
import shutil
import threading
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import _encode_gray_video, make_luma_step_video, requires_ffmpeg
from vibecut.cli import EXIT_CONFLICT, EXIT_OK, EXIT_RENDER, EXIT_USAGE, main
from vibecut.core.cache import Cache, copy_file_checked
from vibecut.core.contracts import ColorContract
from vibecut.core.project import Project
from vibecut.media import insta360, probe, proxy
from vibecut.media.probe import ProbeCancelledError, content_fingerprint
from vibecut.media.proxy import ensure_proxy, estimate_proxy_bytes


ACCESSORY_LINE = "[accessory] finally choose accessory type: 0"  # SDK INFO line; 0 = bare.
# Real-size demo help: the version line comes last, after ~8 KiB of options.
HELP_OUTPUT = b"Usage: MediaSDKTest [options]\n" + b"  -option  description of the option\n" * 227 + b"SDK version: 3.1.5\n"
assert len(HELP_OUTPUT) >= 8410


SUCCESS_LINES = [
    "Precompute load exposure cameraName=Insta360 X6 mock",
    "Calculate gyro success!",
    "progress: 100; finished: 1",
    "end stitch",
    "flowstate: ON",
    "direction_lock: OFF",
    ACCESSORY_LINE,
    "[Export Summary] Request:8bit(default) | Source bit depth:10bit | Actual:8bit"
    " | Encoder:h264_nvenc | Encode:hardware | Decode:hardware | Size:320x160",
]


@pytest.mark.parametrize("failure", ("callback", "only-progress", "flow-skipped", "wrong-camera", "direction-skipped"))
def test_sdk_terminal_requires_positive_evidence_and_error_wins(failure):
    lines = SUCCESS_LINES.copy()
    request_direction = False
    if failure == "callback":
        lines.append("error: asynchronous write failed")
    elif failure == "only-progress":
        lines[2] = "process = 100%"
    elif failure == "flow-skipped":
        lines[4] = "flowstate: SKIP(auto)"
    elif failure == "wrong-camera":
        lines[0] = "cameraName=Insta360 X5"
    else:
        request_direction = True
    with pytest.raises(insta360.X6ImportError):
        insta360._sdk_report(lines, direction_lock=request_direction, source_bits=10, width=320)


def _lens(index):
    return {
        "index": index, "codec_type": "video", "codec_name": "hevc", "width": 320, "height": 320,
        "time_base": "1/1000", "avg_frame_rate": "25", "start_pts": 40, "pix_fmt": "yuv420p10le",
        "color_primaries": "bt709", "color_transfer": "bt709", "color_space": "bt709", "color_range": "tv",
    }


@pytest.mark.parametrize("fault", ["count", "absent", "unknown", "duplicate"])
def test_x6_raw_input_requires_complete_track_inventory(monkeypatch, fault):
    tracks = [_lens(0), _lens(1), {"index": 2, "codec_type": "audio", "time_base": "1/1000",
                                  "start_pts": 40, "duration_ts": 120}]
    report = {"format": {"format_name": "mov,mp4", "nb_streams": 3}, "streams": tracks}
    if fault == "count":
        report["format"]["nb_streams"] = 4
    elif fault == "absent":
        tracks.pop()
    elif fault == "unknown":
        tracks[-1]["codec_type"] = "unknown"
    else:
        tracks[1]["index"] = 0
    monkeypatch.setattr(insta360, "_ffprobe_json", lambda *args, **kwargs: report)
    monkeypatch.setattr(insta360, "_video_packet_pts", lambda *args, **kwargs: [40, 80, 120])
    with pytest.raises(probe.ProbeIncompleteError):
        insta360._raw_input(Path("synthetic.insv"), None, lambda: 2, None)


def test_raw_lenses_require_identical_verified_display_pts(monkeypatch):
    spec = {"format": {"format_name": "mov,mp4", "nb_streams": 2}, "streams": [_lens(0), _lens(1)]}
    grids = {0: [40, 80, 120], 1: [40, 80, 120]}
    monkeypatch.setattr(insta360, "_ffprobe_json", lambda *args, **kwargs: spec)
    monkeypatch.setattr(insta360, "_video_packet_pts", lambda tools, path, track, **kwargs: grids[track])
    valid = insta360._raw_input(Path("synthetic.insv"), None, lambda: 2, None)
    assert (valid.fps, valid.frame_count, valid.first_time, valid.color.bit_depth) == (F(25), 3, F(1, 25), 10)
    grids[1] = [80, 120, 160]
    spec["streams"][1]["start_pts"] = 80
    with pytest.raises(insta360.X6ImportError, match="timing"):
        insta360._raw_input(Path("synthetic.insv"), None, lambda: 2, None)


@requires_ffmpeg
def test_fake_sdk_normalizes_once_then_cli_registers_verified_master(tmp_path, tools, monkeypatch):
    original_dir = tmp_path / "camera"
    original_dir.mkdir()
    source = original_dir / "arbitrary local name.insv"
    source.write_bytes(b"synthetic demo input")
    exe = tmp_path / "MediaSDKTest.exe"
    exe.touch()
    models = tmp_path / "models"
    models.mkdir()
    project = Project.create(tmp_path / "project", fps=F(10))
    with project.exclusive_lock():
        project.save()
    rendered = make_luma_step_video(tools, tmp_path / "synthetic.mp4", width=320, height=160, fps=F(10),
                                   frames=10, step_frame=4)
    cache = Cache(project.path.parent / ".vibecut-cache")
    expected = insta360._Input(F(10), 10, F(0), None, ColorContract("bt709", "bt709", "bt709", "tv", 10))
    monkeypatch.setattr(insta360, "_raw_input", lambda *args: expected)
    invocations = []

    def fake_run(argv, *, stdout_file=None, stderr_file=None, **kwargs):
        success = {"cancelled": False, "timed_out": False, "pipes_drained": True, "stderr_tail": b""}
        if "-help" in argv:
            return SimpleNamespace(**success, returncode=4294967295, stdout_tail=HELP_OUTPUT)
        invocations.append(argv)
        if len(invocations) == 1:
            assert argv[argv.index("-inputs") + 1] == str(source)
            assert argv[argv.index("-output_size") + 1] == "320x160"
            assert argv[argv.index("-camera_accessory_type") + 1] == "-1"
            assert "-enable_flowstate" in argv
            assert "-enable_h265_encoder" not in argv
        shutil.copyfile(rendered, Path(argv[argv.index("-output") + 1]))
        stdout_file.write("\n".join(SUCCESS_LINES).encode("utf-8"))
        return SimpleNamespace(**success, returncode=0, stdout_tail=b"")

    monkeypatch.setattr(insta360, "run_bounded", fake_run)
    master, cold = insta360.ensure_x6_master(source, exe, models, tools, cache, width=320)
    again, hot = insta360.ensure_x6_master(source, exe, models, tools, cache, width=320)
    assert (cold["cache_hit"], hot["cache_hit"]) == (False, True)
    assert again.path == master.path
    assert len(invocations) == 1
    output = project.path.parent / "master.mp4"
    args = ["add-x6", str(project.path), str(source), str(output), "--sdk-demo", str(exe),
            "--model-root", str(models), "--master-width", "320"]
    for failure in (OSError("synthetic atomic write failure"), KeyboardInterrupt()):
        def fail_save(*args):
            raise failure

        with monkeypatch.context() as patch:
            patch.setattr(Project, "save", fail_save)
            assert main(args) == EXIT_RENDER
        assert not output.exists()
        assert not Project.load(project.path).sources

    save = Project.save
    proxy_budgets = []
    real_ensure_proxy = proxy.ensure_proxy

    def recording_proxy(source, tools, cache, **kwargs):
        proxy_budgets.append(kwargs)
        return real_ensure_proxy(source, tools, cache, **kwargs)

    monkeypatch.setattr(proxy, "ensure_proxy", recording_proxy)

    def interrupt_after_save(project):
        save(project)
        raise KeyboardInterrupt()

    with monkeypatch.context() as patch:
        patch.setattr(Project, "save", interrupt_after_save)
        assert main(args) == EXIT_OK
    assert main(["add-source", str(project.path), str(output), "--projection", "equirect", "--make-proxy"]) == EXIT_OK
    x6_proxy_budgets = [kw["timeout_s"] for kw in proxy_budgets if "timeout_s" in kw]  # add-source uses the default
    assert x6_proxy_budgets and all(300 < budget <= 1800 for budget in x6_proxy_budgets)  # the whole remaining --timeout
    reopened = Project.load(project.path)
    ingested, = reopened.sources.values()
    assert ingested.path == str(output)
    assert ingested.stabilization_provenance == "insta360-flowstate"
    assert set(a.kind for a in reopened.assets) == {"proxy", "canonical"}
    assert all(a.source_id == ingested.source_id for a in reopened.assets)
    assert all(a.stabilization_provenance == ingested.stabilization_provenance for a in reopened.assets)
    before = output.read_bytes()
    assert main(args) == EXIT_CONFLICT
    assert output.read_bytes() == before
    assert source.read_bytes() == b"synthetic demo input"
    assert len(invocations) == 1
    output.unlink()
    assert main(args) == EXIT_CONFLICT
    assert not output.exists()
    (models / "model.mock").write_bytes(b"synthetic model update")
    changed, receipt = insta360.ensure_x6_master(source, exe, models, tools, cache, width=320)
    assert receipt["cache_hit"] is False
    assert changed.path != master.path
    assert len(invocations) == 2
    bare, receipt = insta360.ensure_x6_master(source, exe, models, tools, cache, width=320, accessory="bare")
    assert bare.path != changed.path and receipt["requested_accessory_mode"] == "bare"
    assert invocations[-1][invocations[-1].index("-camera_accessory_type") + 1] == "0"


@pytest.mark.parametrize("failure", ("timeout", "cancelled", "error", "early-stderr"))
def test_process_failure_after_creating_partial_does_not_commit_master(tmp_path, monkeypatch, failure):
    original_dir = tmp_path / "originals"
    original_dir.mkdir()
    source = original_dir / "source.insv"
    source.write_bytes(b"synthetic source bytes")
    exe = tmp_path / "MediaSDKTest.exe"
    exe.touch()
    models = tmp_path / "models"
    models.mkdir()
    cache = Cache(tmp_path / "project" / "cache")
    expected = insta360._Input(F(10), 10, F(0), None, ColorContract("bt709", "bt709", "bt709", "tv", 10))
    monkeypatch.setattr(insta360, "_raw_input", lambda *_: expected)
    tools = SimpleNamespace(identity=lambda **_: "mock tool version")

    def fake_run(argv, *, stdout_file=None, stderr_file=None, **kwargs):
        if "-help" in argv:
            return SimpleNamespace(cancelled=False, timed_out=False, pipes_drained=True,
                                   stderr_tail=b"", returncode=4294967295, stdout_tail=HELP_OUTPUT)
        Path(argv[argv.index("-output") + 1]).write_bytes(b"partial")
        if failure == "early-stderr":
            stderr_file.write(b"error: asynchronous write failed\n" + b"diagnostic\n" * 65536)
            stdout_file.write("\n".join(SUCCESS_LINES).encode("utf-8"))
            return SimpleNamespace(timed_out=False, cancelled=False, pipes_drained=True,
                                   returncode=0, stderr_tail=b"")
        stdout_file.write(b"process = 100%\n")
        return SimpleNamespace(timed_out=failure == "timeout", cancelled=failure == "cancelled",
                               pipes_drained=True, returncode=1, stderr_tail=b"")

    monkeypatch.setattr(insta360, "run_bounded", fake_run)
    diagnostic = "reported a stitching error" if failure == "early-stderr" else "did not exit successfully"
    with pytest.raises(insta360.X6ImportError, match=diagnostic):
        insta360.ensure_x6_master(source, exe, models, tools, cache, width=320)
    assert not tuple(cache.root.iterdir())
    assert source.read_bytes() == b"synthetic source bytes"


@requires_ffmpeg
def test_master_rejects_truncated_audio_even_when_video_and_audio_start_match(tmp_path, tools):
    video = make_luma_step_video(tools, tmp_path / "video.mp4", width=320, height=160, fps=F(10),
                                 frames=10, step_frame=4)
    output = tmp_path / "short-audio.mp4"
    result = tools.run(tools.ffmpeg_argv(
        "-i", str(video), "-f", "lavfi", "-i", "sine=frequency=440:duration=0.25",
        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", str(output),
    ), timeout_s=15)
    assert result.returncode == 0
    expected = insta360._Input(F(10), 10, F(0), (F(0), F(1)),
                                ColorContract("bt709", "bt709", "bt709", "tv", 8))
    with pytest.raises(insta360.X6ImportError, match="audio start or end"):
        insta360._validate_master(output, expected, 320, tools, lambda: 15, None)


@requires_ffmpeg
@pytest.mark.parametrize("mode", ("repeated", "different", "isolated-change", "reordered", "multiple-audio"))
def test_sdk_extra_terminal_packet_is_removed_only_when_safe(tmp_path, tools, mode):
    step_frame = 10 if mode == "different" else 4
    frames = [bytes([16 if i < step_frame else 200]) * (320 * 160) for i in range(11)]
    if mode == "isolated-change":
        tail = bytearray(frames[-1])
        for y in range(10, 27):
            tail[y * 320 + 20:y * 320 + 37] = bytes([210] * 17)
        frames[-1] = bytes(tail)
    video = _encode_gray_video(tools, tmp_path / "video.mp4", frames, 320, 160, F(10),
                               extra_out=["-bf", "2" if mode == "reordered" else "0"])
    expected = insta360._Input(F(10), 10, F(0), None, ColorContract("bt709", "bt709", "bt709", "tv", 8))
    if mode == "multiple-audio":
        output = tmp_path / "multiple-audio.mp4"
        mux = tools.run(tools.ffmpeg_argv(
            "-i", str(video), "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-map", "0:v", "-map", "1:a", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", str(output),
        ), timeout_s=15)
        assert mux.returncode == 0
        video = output
        expected = insta360._Input(F(10), 10, F(0), (F(0), F(1)), expected.color)
        with pytest.raises(insta360.X6ImportError, match="at most one audio track"):
            insta360._validate_master(video, expected, 320, tools, lambda: 15, None, strip_sdk_tail=True)
        return
    if mode != "repeated":
        diagnostic = "reordered video" if mode == "reordered" else "differs from the preceding frame"
        with pytest.raises(insta360.X6ImportError, match=diagnostic):
            insta360._validate_master(video, expected, 320, tools, lambda: 15, None, strip_sdk_tail=True)
        assert not (tmp_path / "trimmed.mp4").exists()
        return
    result = insta360._validate_master(video, expected, 320, tools, lambda: 15, None, strip_sdk_tail=True)
    assert Path(result.path) != video
    assert (result.video.nb_frames, result.video.start_pts, result.video.fps) == (10, 0, F(10))
    with pytest.raises(insta360.X6ImportError, match="frame count"):
        insta360._validate_master(video, expected, 320, tools, lambda: 15, None)


@requires_ffmpeg
@pytest.mark.parametrize("pattern", ("checkerboard", "low-contrast-area", "fine-texture"))
def test_sdk_tail_compares_local_detail_before_resizing(tmp_path, tools, pattern):
    width, height = 3840, 1920
    same = bytes([128]) * (width * height)
    changed = bytearray(same)
    if pattern == "checkerboard":
        # Each 20x20 area averages to the same luma as the otherwise flat frame.
        for y in range(920, 1000):
            for x in range(1880, 1960):
                changed[y * width + x] = 24 if (y // 10 + x // 10) % 2 else 232
    elif pattern == "low-contrast-area":
        for y in range(800, 1120):
            start = y * width + 1600
            changed[start:start + 640] = bytes([144]) * 640
    else:
        for y in range(800, 1120, 20):
            for x in range(1600, 2240, 20):
                for dy in range(4):
                    start = (y + dy) * width + x
                    changed[start:start + 4] = bytes([184]) * 4
                    start += 12 * width + 12
                    changed[start:start + 4] = bytes([72]) * 4
    video = _encode_gray_video(tools, tmp_path / "detail.mp4", [same, same, bytes(changed)],
                               width, height, F(10), extra_out=["-bf", "0", "-preset", "ultrafast"])
    expected = insta360._Input(F(10), 2, F(0), None, ColorContract("bt709", "bt709", "bt709", "tv", 8))
    with pytest.raises(insta360.X6ImportError, match="differs from the preceding frame"):
        insta360._validate_master(video, expected, width, tools, lambda: 20, None, strip_sdk_tail=True)
    assert not (tmp_path / "trimmed.mp4").exists()

def _report(lines, accessory="auto"):
    return insta360._sdk_report(iter(lines), direction_lock=False, source_bits=10, width=320, accessory=accessory)


WITHOUT_ACCESSORY = [line for line in SUCCESS_LINES if "accessory" not in line]


@pytest.mark.parametrize("line", (ACCESSORY_LINE, "2025-01-01 12:00:00.123 [INFO] [accessory] finally choose accessory type: 0"))
def test_auto_accessory_type_and_source_come_from_the_sdk_info_line(line):
    receipt = _report(WITHOUT_ACCESSORY + [line])
    assert (receipt["accessory_type"], receipt["accessory_source"]) == (0, "sdk-auto")
    assert _report(WITHOUT_ACCESSORY + [line, line])["accessory_type"] == 0  # the same report twice agrees


@pytest.mark.parametrize("extra, diagnostic", (
    ([], "not reported"),
    (["[INFO] [accessory] finally choose accessory type: 100"], "determine the accessory type"),
    (["[accessory] finally choose accessory type: 100", "[accessory] finally choose accessory type: 0"], "conflicting"),
    (["[accessory] finally choose accessory type: 1", "[accessory] finally choose accessory type: 0"], "conflicting"),
    (["[accessory] finally choose accessory type: -1"], "non-concrete accessory type -1"),
    (["[accessory] finally choose accessory type: 21"], "non-concrete accessory type 21"),
))
def test_auto_mode_fails_when_the_sdk_report_is_missing_undetermined_or_conflicting(extra, diagnostic):
    with pytest.raises(insta360.X6ImportError, match=diagnostic):
        _report(WITHOUT_ACCESSORY + extra)


def test_explicit_bare_records_the_explicit_value_and_rejects_a_conflicting_sdk_report():
    explicit = _report(WITHOUT_ACCESSORY, "bare")
    assert (explicit["accessory_type"], explicit["accessory_source"]) == (0, "explicit")
    assert _report(SUCCESS_LINES, "bare")["accessory_source"] == "explicit"  # an agreeing report is still explicit
    with pytest.raises(insta360.X6ImportError, match="conflicts with the explicit"):
        _report(WITHOUT_ACCESSORY + ["[accessory] finally choose accessory type: 1"], "bare")


def _fake_sdk(tmp_path, monkeypatch, *, lines=None, rendered=None):
    original_dir = tmp_path / "camera"
    original_dir.mkdir()
    source = original_dir / "arbitrary local name.insv"
    source.write_bytes(b"synthetic demo input")
    exe = tmp_path / "MediaSDKTest.exe"
    exe.touch()
    models = tmp_path / "models"
    models.mkdir()
    cache = Cache(tmp_path / "project" / ".vibecut-cache")
    expected = insta360._Input(F(10), 10, F(0), None, ColorContract("bt709", "bt709", "bt709", "tv", 10))
    monkeypatch.setattr(insta360, "_raw_input", lambda *args: expected)
    invocations, plans = [], []

    def fake_run(argv, *, stdout_file=None, stderr_file=None, **kwargs):
        success = {"cancelled": False, "timed_out": False, "pipes_drained": True, "stderr_tail": b""}
        if "-help" in argv:
            return SimpleNamespace(**success, returncode=4294967295, stdout_tail=HELP_OUTPUT)
        invocations.append(argv)
        if rendered is not None:
            shutil.copyfile(rendered, Path(argv[argv.index("-output") + 1]))
        stdout_file.write("\n".join(SUCCESS_LINES if lines is None else lines).encode("utf-8"))
        return SimpleNamespace(**success, returncode=0, stdout_tail=b"")

    monkeypatch.setattr(insta360, "run_bounded", fake_run)
    return SimpleNamespace(source=source, exe=exe, models=models, cache=cache, tools=SimpleNamespace(identity=lambda **_: "mock"),
                           invocations=invocations, plans=plans)


def test_auto_run_without_sdk_accessory_report_fails_before_caching(tmp_path, monkeypatch):
    sdk = _fake_sdk(tmp_path, monkeypatch, lines=WITHOUT_ACCESSORY)
    with pytest.raises(insta360.X6ImportError, match="not reported"):
        insta360.ensure_x6_master(sdk.source, sdk.exe, sdk.models, sdk.tools, sdk.cache, width=320)
    assert len(sdk.invocations) == 1 and not tuple(sdk.cache.root.iterdir())
    assert sdk.source.read_bytes() == b"synthetic demo input"


def test_sdk_help_with_a_truncated_prefix_cannot_identify_the_sdk(tmp_path, monkeypatch):
    sdk = _fake_sdk(tmp_path, monkeypatch)
    tail = HELP_OUTPUT.rjust(65536, b"x")

    def fake_run(argv, **kwargs):
        assert "-help" in argv, "the SDK must not run"
        return SimpleNamespace(cancelled=False, timed_out=False, pipes_drained=True,
                               stderr_tail=b"", returncode=4294967295, stdout_tail=tail)

    monkeypatch.setattr(insta360, "run_bounded", fake_run)
    with pytest.raises(insta360.X6ImportError, match="incomplete"):
        insta360.ensure_x6_master(sdk.source, sdk.exe, sdk.models, sdk.tools, sdk.cache, width=320)
    assert not sdk.invocations


@pytest.mark.parametrize("failure, diagnostic", (("timeout", "timed out"), ("version", "version 3.1.5"), ("drain", "pipes")))
def test_sdk_help_diagnoses_timeout_drain_and_version_separately(tmp_path, monkeypatch, failure, diagnostic):
    sdk = _fake_sdk(tmp_path, monkeypatch)

    def fake_run(argv, **kwargs):
        assert "-help" in argv, "the SDK must not run"
        return SimpleNamespace(cancelled=False, timed_out=failure == "timeout", pipes_drained=failure != "drain",
                               stderr_tail=b"", returncode=4294967295,
                               stdout_tail=b"SDK version: 3.1.4\n" if failure == "version" else HELP_OUTPUT)

    monkeypatch.setattr(insta360, "run_bounded", fake_run)
    with pytest.raises(insta360.X6ImportError, match=diagnostic):
        insta360.ensure_x6_master(sdk.source, sdk.exe, sdk.models, sdk.tools, sdk.cache, width=320)
    assert not sdk.invocations


@requires_ffmpeg
def test_cli_rejects_a_project_inside_the_source_tree_before_taking_the_lock(tmp_path, monkeypatch, capsys):
    originals = tmp_path / "originals"
    originals.mkdir()
    source = originals / "clip.insv"
    source.write_bytes(b"synthetic")
    project = Project.create(originals / "project", fps=F(10))
    with project.exclusive_lock():
        project.save()

    def forbidden(*args, **kwargs):
        raise AssertionError("the project lock must not be taken")

    monkeypatch.setattr(Project, "exclusive_lock", forbidden)
    args = ["add-x6", str(project.path), str(source), str(tmp_path / "master.mp4"), "--sdk-demo", str(tmp_path / "MediaSDKTest.exe")]
    assert main(args) == EXIT_USAGE
    assert "outside the original source directory tree" in capsys.readouterr().err


@requires_ffmpeg
def test_preflight_budgets_master_proxy_and_output_by_real_cache_state_per_volume(tmp_path, tools, monkeypatch):
    rendered = make_luma_step_video(tools, tmp_path / "synthetic.mp4", width=320, height=160, fps=F(10),
                                   frames=10, step_frame=4)
    sdk = _fake_sdk(tmp_path, monkeypatch, rendered=rendered)
    free = {"bytes": 1 << 40}
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=free["bytes"], total=1 << 40, used=0))
    output = tmp_path / "out" / "master.mp4"
    slack = insta360.SLACK_BYTES
    master = insta360._estimate_master_bytes(10, F(10), 24_000_000, False)  # 1 s of video + 1 % + 1 MiB
    proxy_each = estimate_proxy_bytes(10)  # 1 s at 960x480 and 0.2 bit/pixel
    assert (master, proxy_each) == (3_030_000 + 2**20, 116_352 + 2**20)

    def run(**kwargs):
        return insta360.ensure_x6_master(sdk.source, sdk.exe, sdk.models, tools, sdk.cache, width=320,
                                         output_path=output, report=sdk.plans.append, **kwargs)

    # cold: three master copies + slack + the proxy's temporary and published payloads; then the output copy
    cold_cache = 3 * master + slack + 2 * proxy_each
    cold = cold_cache + master + slack  # same volume
    free["bytes"] = cold - 1
    with pytest.raises(insta360.X6ImportError, match="insufficient free space.*cold cache"):
        run(build_proxy=True)
    assert not sdk.invocations and not sdk.plans
    free["bytes"] = cold
    cached_master, receipt = run(build_proxy=True)
    assert (receipt["cache_hit"], len(sdk.invocations)) == (False, 1)
    assert (receipt["accessory_type"], receipt["accessory_source"]) == (0, "sdk-auto")
    plan, = sdk.plans
    assert plan["hot_cache"] is False and plan["master_bytes"] == master
    assert plan["master_bytes_basis"] == "frames/fps/bitrate + audio allowance + container overhead"
    assert plan["cache_required_bytes"] == cold_cache
    assert plan["cache_breakdown"] == {"master_copies": 3 * master, "proxy_temp_and_published": 2 * proxy_each, "slack": slack}
    assert (plan["proxy"]["needed"], plan["proxy"]["estimated_bytes_each"]) == (True, proxy_each)
    assert len(plan["volumes"]) == 1 and sum(v["required_bytes"] for v in plan["volumes"].values()) == cold
    assert plan["sdk_help"] == receipt["sdk_help"] == {"returncode": 4294967295, "stdout_bytes": len(HELP_OUTPUT)}
    hint = plan["time_hint"]  # SDK + proxy + IO from stated assumptions; a hint, never a gate
    assert hint["source_duration_s"] == 1.0 and hint["sdk_stitch_s"] == [0.5, 4.0] and hint["proxy_s"] == [0.1, 0.2]
    assert hint["verification_io_s"] == 0.0 and hint["total_s"] == [0.5 + 0.1, 4.0 + 0.2]
    assert hint["timeout_remaining_s"] > 1700 and "unmeasured" in hint["assumptions"]
    actual = Path(cached_master.path).stat().st_size  # the hot cache budgets the real payload, not the estimate
    # hot master, cold proxy: only the two proxy payloads + slack in the cache, the measured master + slack for output
    hot = slack + 2 * proxy_each + actual + slack
    free["bytes"] = hot - 1
    with pytest.raises(insta360.X6ImportError, match="insufficient free space.*hot cache"):
        run(build_proxy=True)
    assert len(sdk.invocations) == 1
    free["bytes"] = hot
    sdk.plans.clear()
    _, receipt = run(build_proxy=True)
    assert (receipt["cache_hit"], len(sdk.invocations)) == (True, 1)
    assert (sdk.plans[0]["master_bytes"], sdk.plans[0]["master_bytes_basis"]) == (actual, "cached payload size")
    assert (sdk.plans[0]["cache_required_bytes"], sdk.plans[0]["proxy"]["needed"]) == (slack + 2 * proxy_each, True)
    # a really cached proxy removes its budget: the real cache state decides, not the estimate
    ensure_proxy(cached_master, tools, sdk.cache)
    free["bytes"] = hot - 2 * proxy_each - 1
    with pytest.raises(insta360.X6ImportError, match="insufficient free space.*hot cache"):
        run(build_proxy=True)
    free["bytes"] = hot - 2 * proxy_each
    sdk.plans.clear()
    _, receipt = run(build_proxy=True)
    assert (receipt["cache_hit"], len(sdk.invocations)) == (True, 1)
    assert (sdk.plans[0]["cache_required_bytes"], sdk.plans[0]["proxy"]["needed"]) == (slack, False)
    assert sdk.plans[0]["proxy"]["basis"] == "already cached"
    assert sdk.plans[0]["time_hint"]["sdk_stitch_s"] == sdk.plans[0]["time_hint"]["proxy_s"] == [0.0, 0.0]


def test_master_and_proxy_estimates_follow_frames_resolution_and_fps():
    hour = 108_000  # frames at 30 fps
    video = F(hour, 30) * 24_000_000 / 8
    assert insta360._estimate_master_bytes(hour, F(30), 24_000_000, True) == math.ceil(
        (video + F(hour, 30) * 512_000 / 8) * F(101, 100)) + 2**20
    assert insta360._estimate_master_bytes(hour, F(30), 24_000_000, False) == math.ceil(video * F(101, 100)) + 2**20
    proxy = estimate_proxy_bytes(hour)  # one hour at 960x480, 0.2 bit/pixel + 1 % + 1 MiB
    assert proxy == math.ceil(F(960 * 480) * hour / 40 * F(101, 100)) + 2**20
    assert proxy > 128 * 2**20  # a fixed 128 MiB allowance could never cover a long clip


@requires_ffmpeg
def test_probe_default_gives_every_step_its_own_30s_but_an_explicit_deadline_is_total(tmp_path, tools, monkeypatch):
    src = make_luma_step_video(tools, tmp_path / "probe.mp4", width=320, height=160, fps=F(10), frames=10, step_frame=4)
    clock, completed, budgets = [1000.0], [], []
    monkeypatch.setattr(probe, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    real_fingerprint, real_ffprobe, real_packets = probe.content_fingerprint, probe._ffprobe_json, probe._video_packet_pts

    def slow_fingerprint(path, *, cancel_event=None, check=None, chunk=1 << 20):
        def slow_check():  # every hashed byte "takes" two minutes of wall time
            if check is not None:
                check()
            clock[0] += 120.0
        digest = real_fingerprint(path, cancel_event=cancel_event, check=slow_check, chunk=1)
        completed.append(digest)
        return digest

    def slow_step(real):
        def wrapped(tools, path, *args, timeout_s, cancel_event=None, **kwargs):
            budgets.append(timeout_s)
            clock[0] += 18.0  # this subprocess "takes" 18 s
            return real(tools, path, *args, timeout_s=timeout_s, cancel_event=cancel_event, **kwargs)
        return wrapped

    monkeypatch.setattr(probe, "content_fingerprint", slow_fingerprint)
    monkeypatch.setattr(probe, "_ffprobe_json", slow_step(real_ffprobe))
    monkeypatch.setattr(probe, "_video_packet_pts", slow_step(real_packets))
    source = probe.probe_source(src, tools, declared_projection="equirect")  # the plain CLI call: no explicit timeout
    assert completed == [source.content_fingerprint] * 2  # both hashes ran to the end
    # Container, initial display geometry, then the actual packet clock.
    assert budgets == [30.0, 30.0, 30.0]
    monkeypatch.setattr(probe, "content_fingerprint", real_fingerprint)
    completed.clear()
    budgets.clear()
    source = probe.probe_source(src, tools, declared_projection="equirect", timeout_s=100.0)  # the X6 deadline
    assert budgets == [100.0, 82.0, 64.0]  # one total budget for all three stages
    budgets.clear()
    with pytest.raises(probe.ProbeTimeoutError, match="source probe timed out"):
        probe.probe_source(src, tools, declared_projection="equirect", timeout_s=30.0)
    assert budgets == [30.0, 12.0]  # no packet scan starts after the deadline
    completed.clear()
    budgets.clear()
    monkeypatch.setattr(probe, "content_fingerprint", slow_fingerprint)
    with pytest.raises(probe.ProbeTimeoutError, match="source probe timed out"):
        probe.probe_source(src, tools, declared_projection="equirect", timeout_s=300.0)
    assert completed == [] and budgets == []  # the deadline cuts the hash off inside its first pass


@requires_ffmpeg
@pytest.mark.parametrize("failure", [
    "metadata", "launch", "truncated-json", "missing-metadata", "probe-denied", "decode-denied",
    "decode", "timeout", "cancelled",
    "width", "codec_name", "time_base", "color_space", "pix_fmt", "index",
    "packet-denied", "empty-denied", "partial-in-bounds", "unknown-format",
    "packet-prefix", "packet-saturated", "unknown-container", "unknown-track", "empty-streams",
])
def test_inconclusive_master_check_does_not_trigger_restitch(tmp_path, tools, monkeypatch, failure):
    from dataclasses import replace
    from vibecut.media.ffmpeg import FFmpegTools

    rendered = make_luma_step_video(tools, tmp_path / "scene.mp4", width=320, height=160,
                                    fps=F(10), frames=10, step_frame=4)
    sdk = _fake_sdk(tmp_path, monkeypatch, rendered=rendered)

    def run():
        return insta360.ensure_x6_master(sdk.source, sdk.exe, sdk.models, tools, sdk.cache, width=320)

    first, _ = run()
    before = {p.name: p.read_bytes() for p in sdk.cache.root.iterdir()}
    real_run = FFmpegTools.run

    def interrupted(self, argv, **kwargs):
        metadata = first.path in argv and argv[0] == str(self.ffprobe) and "-show_format" in argv
        if metadata and failure == "launch":
            raise PermissionError("cannot start ffprobe")
        result = real_run(self, argv, **kwargs)
        if metadata:
            if failure == "metadata":
                return replace(result, pipes_drained=False)
            if failure == "truncated-json":
                return replace(result, stdout_tail=result.stdout_tail[:20])
            if failure == "missing-metadata":
                return replace(result, stdout_tail=b"{}")
            if failure in ("width", "codec_name", "time_base", "color_space", "pix_fmt", "index"):
                data = json.loads(result.stdout_tail)
                del data["streams"][0][failure]
                return replace(result, stdout_tail=json.dumps(data).encode())
            if failure == "unknown-format":
                data = json.loads(result.stdout_tail)
                data["streams"][0]["pix_fmt"] = "N/A"
                return replace(result, stdout_tail=json.dumps(data).encode())
            if failure in ("unknown-container", "unknown-track", "empty-streams"):
                data = json.loads(result.stdout_tail)
                if failure == "unknown-container":
                    data["format"]["format_name"] = "unknown"
                elif failure == "unknown-track":
                    data["streams"][0]["codec_type"] = "unknown"
                else:
                    data["format"]["nb_streams"], data["streams"] = 0, []
                return replace(result, stdout_tail=json.dumps(data).encode())
            if failure == "partial-in-bounds":
                return replace(result, stderr_tail=b"[mov,mp4 @ 1] stream 0, offset 0x1: partial file")
            if failure == "probe-denied":
                return replace(result, returncode=1, stderr_tail=b"Permission denied")
        if first.path in argv and "null" in argv:
            if failure == "decode-denied":
                return replace(result, returncode=1, stderr_tail=b"Permission denied")
            if failure in ("decode", "timeout", "cancelled"):
                return replace(result, pipes_drained=False, timed_out=failure == "timeout",
                               cancelled=failure == "cancelled")
        return result

    scan = probe._run_ffprobe_to_tempfile

    def short_table(argv, **kwargs):
        path = scan(argv, **kwargs)
        if failure == "packet-prefix" and first.path in argv:
            rows = path.read_bytes().splitlines(keepends=True)
            assert len(rows) >= 10
            path.write_bytes(b"".join(rows[:9]))
        return path

    real_packets = probe.run_bounded

    def packets(argv, **kwargs):
        result = real_packets(argv, **kwargs)
        if first.path in argv and "-show_packets" in argv and failure == "packet-saturated":
            return replace(result, stderr_tail=b" " * 65536)
        if first.path in argv and "-show_packets" in argv and failure in ("packet-denied", "empty-denied"):
            if failure == "empty-denied":
                kwargs["stdout_file"].truncate(0)
            return replace(result, stderr_tail=b"Permission denied")
        return result

    expected = {"timeout": probe.ProbeTimeoutError, "cancelled": probe.ProbeCancelledError}
    with monkeypatch.context() as patch:
        patch.setattr(FFmpegTools, "run", interrupted)
        patch.setattr(probe, "run_bounded", packets)
        patch.setattr(probe, "_run_ffprobe_to_tempfile", short_table)
        with pytest.raises(expected.get(failure, probe.ProbeIncompleteError)):
            run()
    assert {p.name: p.read_bytes() for p in sdk.cache.root.iterdir()} == before
    again, receipt = run()
    assert again.path == first.path and receipt["cache_hit"] and len(sdk.invocations) == 1


@requires_ffmpeg
def test_incomplete_audio_recheck_preserves_cached_master_and_project(tmp_path, tools, monkeypatch):
    from dataclasses import replace
    from vibecut.media.ffmpeg import FFmpegTools

    video = make_luma_step_video(tools, tmp_path / "video.mp4", width=320, height=160,
                                 fps=F(10), frames=10, step_frame=4)
    rendered = tmp_path / "with-audio.mp4"
    result = tools.run(tools.ffmpeg_argv(
        "-i", str(video), "-f", "lavfi", "-i", "anullsrc=r=48000:d=1",
        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", str(rendered),
    ), timeout_s=15)
    assert result.returncode == 0
    sdk = _fake_sdk(tmp_path, monkeypatch, rendered=rendered)
    expected = insta360._Input(F(10), 10, F(0), (F(0), F(1)), ColorContract("bt709", "bt709", "bt709", "tv", 10))
    monkeypatch.setattr(insta360, "_raw_input", lambda *_: expected)
    project = Project.create(sdk.cache.root.parent, fps=F(10))
    with project.exclusive_lock():
        project.save()
    first, _ = insta360.ensure_x6_master(sdk.source, sdk.exe, sdk.models, tools, sdk.cache, width=320)
    before = {p.name: p.read_bytes() for p in sdk.cache.root.iterdir()}
    output = tmp_path / "output.mp4"
    args = ["add-x6", str(project.path), str(sdk.source), str(output), "--sdk-demo", str(sdk.exe),
            "--model-root", str(sdk.models), "--master-width", "320"]
    real_run = FFmpegTools.run

    def incomplete(self, argv, **kwargs):
        result = real_run(self, argv, **kwargs)
        if change == "first-codec" and first.path in argv and "-show_format" in argv:
            report = json.loads(result.stdout_tail)
            audio, = (stream for stream in report["streams"] if stream["codec_type"] == "audio")
            audio["codec_name"] = "ac3"
            return replace(result, stdout_tail=json.dumps(report).encode())
        if change != "first-codec" and first.path in argv and "-select_streams" in argv and "a" in argv:
            report = json.loads(result.stdout_tail)
            track, = report["streams"]
            if change == "absent":
                report = {}
            elif change in ("duplicate", "added"):
                report["streams"].append(dict(track, index=track["index"] if change == "duplicate" else 2))
            else:
                track.update(change)
            return replace(result, stdout_tail=json.dumps(report).encode())
        return result

    for change in [
        "first-codec", "absent", "duplicate", "added", {"index": True}, {"duration_ts": True}, {"duration_ts": 24000},
        {"time_base": "1/24000"}, {"start_pts": 4800}, {"start_pts": False}, {"sample_rate": "44100"},
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(FFmpegTools, "run", incomplete)
            assert main(args) == EXIT_RENDER
        assert not output.exists() and not Project.load(project.path).sources
        assert {p.name: p.read_bytes() for p in sdk.cache.root.iterdir()} == before
    assert main(args) == EXIT_OK and len(sdk.invocations) == 1
    assert output.read_bytes() == rendered.read_bytes()


@requires_ffmpeg
@pytest.mark.parametrize("damage", ["unreadable", "missing-packets"])
def test_unreadable_media_in_cached_master_still_triggers_restitch(tmp_path, tools, monkeypatch, damage):
    rendered = make_luma_step_video(tools, tmp_path / "scene.mp4", width=320, height=160,
                                    fps=F(10), frames=10, step_frame=4)
    sdk = _fake_sdk(tmp_path, monkeypatch, rendered=rendered)

    def run():
        return insta360.ensure_x6_master(sdk.source, sdk.exe, sdk.models, tools, sdk.cache, width=320)

    first, _ = run()
    if damage == "missing-packets":
        # Preserve the MP4 sample table but cut off the entire mdat payload.
        faststart = tmp_path / "faststart.mp4"
        result = tools.run(tools.ffmpeg_argv(
            "-i", str(rendered), "-c", "copy", "-movflags", "+faststart", str(faststart),
        ), timeout_s=15)
        assert result.returncode == 0
        master = Path(first.path)
        raw = faststart.read_bytes()
        assert raw.index(b"moov") < raw.index(b"mdat")
        master.write_bytes(raw[:raw.index(b"mdat") + 4])
    else:
        Path(first.path).write_bytes(b"broken synthetic master")
    second, receipt = run()
    assert second.path != first.path and not receipt["cache_hit"]
    again, hot = run()
    assert again.path == second.path and hot["cache_hit"] and len(sdk.invocations) == 2


@requires_ffmpeg
@pytest.mark.parametrize("bad", ("missing", -1, 21, 100, True))
def test_cached_receipt_without_a_concrete_accessory_code_is_never_reused(tmp_path, tools, monkeypatch, bad):
    rendered = make_luma_step_video(tools, tmp_path / "synthetic.mp4", width=320, height=160, fps=F(10),
                                   frames=10, step_frame=4)
    sdk = _fake_sdk(tmp_path, monkeypatch, rendered=rendered)

    def run(**kwargs):
        return insta360.ensure_x6_master(sdk.source, sdk.exe, sdk.models, tools, sdk.cache, width=320, **kwargs)

    run()
    meta_path, = sdk.cache.root.glob("*.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if bad == "missing":  # what an older adapter stored
        for field in ("accessory_type", "accessory_source"):
            meta["receipt"].pop(field)
    else:
        meta["receipt"]["accessory_type"] = bad
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    _, again = run()
    assert (again["cache_hit"], len(sdk.invocations)) == (False, 2)
    assert (again["accessory_type"], again["accessory_source"]) == (0, "sdk-auto")
    _, hot = run()
    assert (hot["cache_hit"], len(sdk.invocations)) == (True, 2)


@requires_ffmpeg
def test_explicit_bare_run_never_reuses_an_auto_receipt(tmp_path, tools, monkeypatch):
    rendered = make_luma_step_video(tools, tmp_path / "synthetic.mp4", width=320, height=160, fps=F(10),
                                   frames=10, step_frame=4)
    sdk = _fake_sdk(tmp_path, monkeypatch, rendered=rendered)

    def run(**kwargs):
        return insta360.ensure_x6_master(sdk.source, sdk.exe, sdk.models, tools, sdk.cache, width=320, **kwargs)

    run()
    sdk.invocations.clear()
    _, bare = run(accessory="bare")
    assert (bare["cache_hit"], bare["accessory_type"], bare["accessory_source"], len(sdk.invocations)) == (False, 0, "explicit", 1)
    assert sdk.invocations[0][sdk.invocations[0].index("-camera_accessory_type") + 1] == "0"
    _, hot_bare = run(accessory="bare")
    assert (hot_bare["cache_hit"], hot_bare["accessory_source"]) == (True, "explicit")


def test_io_floor_is_only_claimed_from_a_measured_hash_pass():
    assert insta360._io_floor(10**9, 10**9, 0.1) == (None, 0.0)
    bytes_per_s, floor = insta360._io_floor(2 * 10**9, 10**9, 2.0)
    assert (bytes_per_s, floor) == (10**9, 8.0)  # two source passes + four master passes


def test_long_fingerprint_and_checked_copy_observe_cancellation_per_chunk(tmp_path):
    blob = tmp_path / "blob.bin"
    blob.write_bytes(os.urandom(3 << 20))
    calls = []

    def stop_before_third_chunk():
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        content_fingerprint(blob, chunk=1 << 20, check=stop_before_third_chunk)
    assert len(calls) == 3
    calls.clear()
    with pytest.raises(RuntimeError, match="stop"):
        copy_file_checked(blob, tmp_path / "copy.bin", stop_before_third_chunk, chunk=1 << 20)
    assert len(calls) == 3
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(ProbeCancelledError):
        content_fingerprint(blob, cancel_event=cancel)
    reference = content_fingerprint(blob)
    assert content_fingerprint(blob, chunk=4096, cancel_event=threading.Event(), check=lambda: None) == reference
    assert copy_file_checked(blob, tmp_path / "copy.bin", lambda: None) == 3 << 20
    assert (tmp_path / "copy.bin").read_bytes() == blob.read_bytes()
