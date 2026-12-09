"""X6 adapter regressions use a fake SDK and synthetic media."""

import json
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
from vibecut.media import insta360
from vibecut.media.probe import ProbeCancelledError, content_fingerprint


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


def test_raw_lenses_require_identical_verified_display_pts(monkeypatch):
    def video(index):
        return {
            "index": index, "codec_type": "video", "codec_name": "hevc", "width": 320, "height": 320,
            "time_base": "1/1000", "avg_frame_rate": "25", "start_pts": 40, "pix_fmt": "yuv420p10le",
            "color_primaries": "bt709", "color_transfer": "bt709", "color_space": "bt709", "color_range": "tv",
        }

    spec = {"format": {"format_name": "mov,mp4"}, "streams": [video(0), video(1)]}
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

    def interrupt_after_save(project):
        save(project)
        raise KeyboardInterrupt()

    with monkeypatch.context() as patch:
        patch.setattr(Project, "save", interrupt_after_save)
        assert main(args) == EXIT_OK
    assert main(["add-source", str(project.path), str(output), "--projection", "equirect", "--make-proxy"]) == EXIT_OK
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
                                   returncode=4294967295, stdout_tail=HELP_OUTPUT)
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


@pytest.mark.parametrize("failure, diagnostic", (("timeout", "timed out"), ("version", "version 3.1.5"), ("drain", "pipes")))
def test_sdk_help_diagnoses_timeout_drain_and_version_separately(tmp_path, monkeypatch, failure, diagnostic):
    sdk = _fake_sdk(tmp_path, monkeypatch)

    def fake_run(argv, **kwargs):
        assert "-help" in argv, "the SDK must not run"
        return SimpleNamespace(cancelled=False, timed_out=failure == "timeout", pipes_drained=failure != "drain",
                               returncode=4294967295,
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
def test_preflight_budgets_cold_and_hot_cache_plus_output_once_per_shared_volume(tmp_path, tools, monkeypatch):
    rendered = make_luma_step_video(tools, tmp_path / "synthetic.mp4", width=320, height=160, fps=F(10),
                                   frames=10, step_frame=4)
    sdk = _fake_sdk(tmp_path, monkeypatch, rendered=rendered)
    free = {"bytes": 1 << 40}
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=free["bytes"], total=1 << 40, used=0))
    output = tmp_path / "out" / "master.mp4"
    master = 3_000_000  # 10 frames at 10 fps and 24 Mbit/s
    slack, proxy = insta360.SLACK_BYTES, insta360.PROXY_ALLOWANCE_BYTES

    def run():
        return insta360.ensure_x6_master(sdk.source, sdk.exe, sdk.models, tools, sdk.cache, width=320,
                                         output_path=output, report=sdk.plans.append)

    cold = (3 * master + slack + proxy) + (master + slack)  # cache copies + the CLI's output copy, same volume
    free["bytes"] = cold - 1
    with pytest.raises(insta360.X6ImportError, match="insufficient free space.*cold cache"):
        run()
    assert not sdk.invocations and not sdk.plans
    free["bytes"] = cold
    cached_master, receipt = run()
    assert (receipt["cache_hit"], len(sdk.invocations)) == (False, 1)
    assert (receipt["accessory_type"], receipt["accessory_source"]) == (0, "sdk-auto")
    plan, = sdk.plans
    assert plan["hot_cache"] is False and plan["master_bytes"] == master
    assert plan["master_bytes_basis"] == "frames/fps/bitrate estimate"
    assert len(plan["volumes"]) == 1 and sum(v["required_bytes"] for v in plan["volumes"].values()) == cold
    assert plan["sdk_help"] == receipt["sdk_help"] == {"returncode": 4294967295, "stdout_bytes": len(HELP_OUTPUT)}
    assert "io_floor_hint_s" in plan  # a hint only; never a gate
    actual = Path(cached_master.path).stat().st_size  # the hot cache budgets the real payload, not the estimate
    hot = proxy + actual + slack
    free["bytes"] = hot - 1
    with pytest.raises(insta360.X6ImportError, match="insufficient free space.*hot cache"):
        run()
    assert len(sdk.invocations) == 1
    free["bytes"] = hot
    sdk.plans.clear()
    _, receipt = run()
    assert (receipt["cache_hit"], len(sdk.invocations)) == (True, 1)
    assert sdk.plans[0]["hot_cache"] is True and sdk.plans[0]["cache_required_bytes"] == proxy
    assert (sdk.plans[0]["master_bytes"], sdk.plans[0]["master_bytes_basis"]) == (actual, "cached payload size")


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
