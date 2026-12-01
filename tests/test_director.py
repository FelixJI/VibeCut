"""Synthetic-only single-subject directory and render integration."""

import json
from fractions import Fraction as F

import pytest

from conftest import _encode_gray_video, centroid_of_bright, decode_gray_frames, requires_ffmpeg
from vibecut.analysis.views import ViewSpec
from vibecut.cli import main
from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView, ContractError
from vibecut.core.geometry import equirect_px_to_direction, wrap_yaw
from vibecut.core.project import Project
from vibecut.core.sequence import BoundCameraPath, SequencePlan
from vibecut.director.path import follow_sequence
from vibecut.director.tracker import TrackPoint
from vibecut.media.probe import probe_source


def test_follow_limits_are_wrap_safe_and_manual_path_survives():
    points = (
        TrackPoint(F(0), 178, 2, 1, "seed"),
        TrackPoint(F(1), -175, 10, .95, "tracked"),
        TrackPoint(F(2), -110, 30, .9, "tracked"),
        TrackPoint(F(3), None, None, 0, "ambiguous"),
    )
    view = ViewSpec("test", 178, 2)
    plan, report = follow_sequence("asset", F(0), F(4), F(30), view, points, aspect="9:16")
    camera = plan.clips[0].path
    assert abs(wrap_yaw(camera.evaluate(F(2)).yaw_deg - 178)) < 15
    assert camera.evaluate(F(3)) == camera.evaluate(F(4))
    assert report["max_angular_speed_deg_s"] <= 45
    assert report["max_angular_acceleration_deg_s2"] <= 90
    assert report["max_fov_speed_deg_s"] == 0
    assert report["unknown_samples"] == 1 and report["needs_review"]
    assert SequencePlan.from_json(plan.to_json()) == plan
    with pytest.raises(ContractError, match="provenance"):
        BoundCameraPath("asset", "9:16", camera.camera)

    manual = CameraPath(CONTRACT_VERSION, ((F(0), CameraView()), (F(1), CameraView(100)), (F(4), CameraView(100))))
    locked, conflict = follow_sequence("asset", F(0), F(4), F(30), view, points, aspect="9:16", manual=manual)
    assert locked.clips[0].path.camera == manual
    assert conflict["needs_review"] and conflict["max_angular_speed_deg_s"] > 45


def test_loss_stops_the_move_at_the_verified_observation_and_roll_conflict_is_reported():
    view = ViewSpec("test", 0, 0)
    points = (
        TrackPoint(F(0), 0, 0, 1, "seed"),
        TrackPoint(F(1), 30, 0, .9, "tracked"),
        TrackPoint(F(11, 10), None, None, 0, "lost"),
    )
    plan, report = follow_sequence("asset", F(0), F(3), F(10), view, points, aspect="16:9")
    path = plan.clips[0].path
    assert path.evaluate(F(11, 10)) == path.evaluate(F(2))
    assert report["needs_review"]
    manual = CameraPath(CONTRACT_VERSION, ((F(0), CameraView()), (F(1), CameraView(roll_deg=120)),
                                           (F(3), CameraView(roll_deg=120))))
    locked, conflict = follow_sequence("asset", F(0), F(3), F(10), view, points[:1], aspect="16:9", manual=manual)
    assert locked.clips[0].path.camera == manual
    assert conflict["max_angular_speed_deg_s"] == pytest.approx(120)
    assert conflict["needs_review"]


def test_polar_perspective_basis_is_continuous():
    a = ViewSpec("a", 37, 88.9999, width=192, height=108).direction_at_px(144, 54)
    b = ViewSpec("b", 37, 89.0001, width=192, height=108).direction_at_px(144, 54)
    assert abs(wrap_yaw(b[0] - a[0])) < .01
    assert abs(b[1] - a[1]) < .01


def _moving_marker_frames():
    width, height = 384, 192
    for number in range(36):
        x_center = 378 + number // 2
        data = bytearray([24]) * (width * height)
        for dy in range(-10, 11):
            for dx in range(-10, 11):
                pattern = (dx // 3 * 17 + dy // 4 * 29 + (dx * dy) % 11) % 41
                data[(95 + dy) * width + (x_center + dx) % width] = 190 + pattern
        yield bytes(data)


@requires_ffmpeg
def test_cli_follow_renders_both_aspects_with_verified_timing(tools, tmp_path, capsys):
    source_fps = F(10)
    source_path = _encode_gray_video(tools, tmp_path / "marker.mp4", list(_moving_marker_frames()),
                                     384, 192, source_fps, ts_offset=.5)
    source = probe_source(source_path, tools, declared_projection="equirect")
    assert source.video.start_pts != 0
    project = Project.create(tmp_path / "project")
    with project.exclusive_lock():
        project.add_source(source)
        project.save()
    view = ViewSpec("seam", 179, 0, h_fov_deg=80)
    x, y = equirect_px_to_direction(380, 95, 384, 192)
    a, b = view.project_px(x, y)
    seed = tmp_path / "seed.json"
    end = F(2, 5) + 95 / project.fps
    assert (end * source_fps).denominator != 1
    seed.write_text(json.dumps({"start": "2/5", "end": str(end), "view": view.to_json(),
                                "bbox": [a / view.width - .12, b / view.height - .2, .24, .4]}), encoding="utf-8")
    for aspect, width, height in (("16:9", 640, 360), ("9:16", 360, 640)):
        draft = tmp_path / f"draft-{width}.json"
        output = tmp_path / f"preview-{width}.mp4"
        args = ["track-subject", str(project.path), source.source_id, str(seed), str(draft),
                "--aspect", aspect, "--no-audio"]
        assert main(args) == 0, capsys.readouterr().err
        payload = json.loads(draft.read_text(encoding="utf-8"))
        results = payload["tracking"]
        assert results["observations"][0]["time"] == "2/5"
        assert F(results["observations"][-1]["time"]) == F(7, 2)
        assert results["visible_samples"] >= 29, results
        assert results["safe_samples"] * 10 >= results["visible_samples"] * 9
        assert main(args) == 5
        command = ["render-sequence", str(project.path), str(draft), str(output), "--cpu"]
        assert main(command) == 2
        assert not output.exists()
        from vibecut.render import render_sequence
        bound = SequencePlan.from_json(payload)
        assert bound.project_fps == project.fps
        refused = render_sequence(bound, project.sources, tools, output)
        assert refused.status == "failed" and "explicit acceptance" in refused.error
        assert main(command + ["--preview"]) == 0, capsys.readouterr().err
        frames = decode_gray_frames(tools, output, width, height)
        assert len(frames) == 95
        safe = 0
        for frame in frames:
            px, py = centroid_of_bright([frame], width, height, threshold=130, window=1)
            safe += width * .1 <= px <= width * .9 and height * .1 <= py <= height * .9
        assert safe * 10 >= len(frames) * 9
        reopened = Project.load(project.path)
        assert reopened.sequences
        assert tuple(reopened.sequences.values())[-1].clips[0].path.camera.provenance == "derived"


def test_draft_publication_rechecks_deadline_after_writing_temp_file(tmp_path):
    from vibecut.cli import _write_result_noclobber

    output = tmp_path / "draft.json"

    def deadline():
        assert any(tmp_path.glob(".draft.json.*.tmp"))
        raise TimeoutError("deadline expired")

    with pytest.raises(TimeoutError, match="deadline expired"):
        _write_result_noclobber(output, {"draft": True}, before_publish=deadline)
    assert not output.exists()
    assert not tuple(tmp_path.iterdir())
