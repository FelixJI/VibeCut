import json
import sys
from contextlib import nullcontext
from fractions import Fraction
from types import SimpleNamespace

import pytest

from vibecut.analysis.errors import AnalysisError
from vibecut.analysis.views import ViewSpec
from vibecut import cli
from vibecut.director import optical_flow, service
from vibecut.director.optical_flow import _track, load_tracker
from vibecut.director.tracker import TrackPoint
from vibecut.media import proxy


VIEW = ViewSpec("seam", 179, 0, width=64, height=48)
BBOX = (24 / 64, 16 / 48, 16 / 64, 16 / 48)
CORNERS = [(26.0 + 4 * col, 18.0 + 4 * row) for row in range(2) for col in range(3)]


class FakeFlow:
    def __init__(self, *movements):
        self.movements = iter(movements)
        self.input_counts = []

    def image(self, frame, width, height):
        return frame

    def seed(self, frame, bounds):
        assert bounds == (24, 16, 40, 32)
        return CORNERS.copy()

    def follow(self, previous, current, points):
        assert current[0] == previous[0] + 1
        self.input_counts.append(len(points))
        return [(index, (point[0] + dx, point[1] + dy))
                for index, (point, (dx, dy)) in enumerate(zip(points, next(self.movements)))]


def frames(count):
    return [(Fraction(11 + i, 24), bytes([i]) * (VIEW.width * VIEW.height)) for i in range(count)]


def test_flow_rejects_outliers_and_cannot_reseed_after_loss():
    backend = FakeFlow([(4, -2)] * 5 + [(-4, 3)], [(4, 0)] * 3)
    observations = frames(4)
    points = _track(backend, VIEW, iter(observations), BBOX)

    assert [p.status for p in points] == ["seed", "tracked", "lost", "needs-seed"]
    assert [p.time for p in points] == [time for time, _ in observations]
    assert points[0].yaw > 0 > points[1].yaw
    assert (points[1].yaw, points[1].pitch) == pytest.approx(VIEW.direction_at_px(36, 22))
    assert points[1].confidence == pytest.approx(5 / 6)
    assert all(p.yaw is None and p.pitch is None and p.confidence == 0 for p in points[2:])
    assert backend.input_counts == [6, 5]


def test_flow_stops_a_coherent_track_before_its_box_exits_the_view():
    backend = FakeFlow(*([[(9, 0)] * 6] * 3))
    points = _track(backend, VIEW, frames(5), BBOX)
    assert [p.status for p in points] == ["seed", "tracked", "tracked", "lost", "needs-seed"]


def test_flow_does_not_drift_when_points_return_to_their_seed():
    cycle = [[(-1, 0) if index // 2 == pair else (0.5, 0) for index in range(6)] for pair in range(3)]
    points = _track(FakeFlow(*(cycle * 20)), VIEW, frames(61), BBOX)

    for point in points[3::3]:
        assert point.status == "tracked"
        assert (point.yaw, point.pitch) == pytest.approx((points[0].yaw, points[0].pitch))


def test_coherent_zoom_keeps_the_subject_tracked():
    movement = [((x - 30) / 10, (y - 20) / 10) for x, y in CORNERS]
    points = _track(FakeFlow(*([movement] * 9)), VIEW, frames(10), BBOX)
    assert [point.status for point in points] == ["seed"] + ["tracked"] * 9
    assert points[-1].yaw == pytest.approx(points[0].yaw)
    assert points[-1].pitch == pytest.approx(points[0].pitch)


def test_gradually_separating_groups_require_a_new_seed():
    split = [(-1, 0)] * 3 + [(1, 0)] * 3
    points = _track(FakeFlow(*([split] * 5)), VIEW, frames(6), BBOX)
    assert [point.status for point in points] == [
        "seed", "tracked", "tracked", "tracked", "lost", "needs-seed",
    ]
    assert all(point.yaw is None and point.pitch is None for point in points[-2:])


def test_flow_validates_frames_after_loss():
    observations = frames(3)
    observations[-1] = (observations[-1][0], b"bad")
    with pytest.raises(ValueError, match="gray8"):
        _track(FakeFlow([]), VIEW, observations, BBOX)


def test_optional_tracker_reports_missing_dependencies(monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)
    with pytest.raises(AnalysisError, match="OpenCV.*NumPy") as failed:
        load_tracker()
    assert failed.value.stage == "director"
    assert failed.value.code == "tracker-unavailable"


def test_cli_selects_optical_flow_on_verified_display_timeline(monkeypatch, tmp_path):
    fps = Fraction(12)
    source = SimpleNamespace(source_id="source", path=tmp_path / "source.mp4", vfr=False,
                             video=SimpleNamespace(fps=fps, nb_frames=8), content_fingerprint="matching")
    asset = SimpleNamespace(source_id=source.source_id, asset_id="asset", kind="proxy", path="proxy.mp4",
                            time_map=SimpleNamespace(fps=fps, asset_start_source_rel=Fraction(0)))
    project = SimpleNamespace(path=tmp_path / "project.json", sources={source.source_id: source}, fps=fps,
                              check_revision=lambda: None, exclusive_lock=lambda **_: nullcontext())
    tools = SimpleNamespace(ffmpeg_argv=lambda *argv: argv)
    timing = SimpleNamespace(time_base=Fraction(1, 24), first_pts=14, timeline_origin=Fraction(7, 12))
    view = ViewSpec("verified", 0, 0, width=service.TRACK_WIDTH, height=service.TRACK_HEIGHT)
    observed_frames = [bytes([i]) * (view.width * view.height) for i in range(3)]
    published = {}

    def decode(argv, *, stdout_file, **kwargs):
        stdout_file.write(b"".join(observed_frames))
        logs = b"".join(b"[Parsed_showinfo_5 @ demo] n: %d pts: %d\n" % (i, 16 + 2 * i) for i in range(3))
        return SimpleNamespace(returncode=0, pipes_drained=True, stderr_tail=logs)

    def optical(view_arg, frames_arg, bbox_arg):
        assert view_arg == view and bbox_arg == BBOX
        decoded = list(frames_arg)
        assert decoded == list(zip((Fraction(1, 12), Fraction(1, 6), Fraction(1, 4)), observed_frames))
        return tuple(TrackPoint(time, 0, 0, 1, "seed" if i == 0 else "tracked")
                     for i, (time, _) in enumerate(decoded))

    def publish(path, payload, *, before_publish):
        assert path == output
        before_publish()
        published.update(payload)
        return True

    monkeypatch.setattr(cli, "_resolve_tools", lambda: tools)
    monkeypatch.setattr(cli, "_load_project", lambda _: project)
    monkeypatch.setattr(cli, "_write_result_noclobber", publish)
    monkeypatch.setattr(proxy, "ensure_proxy", lambda *_, **__: asset)
    monkeypatch.setattr(service, "content_fingerprint", lambda _: "matching")
    monkeypatch.setattr(service, "probe_asset_timing", lambda *_, **__: timing)
    monkeypatch.setattr(service, "run_bounded", decode)
    monkeypatch.setattr(optical_flow, "load_tracker", lambda: optical)
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"start": "1/12", "end": "1/3", "view": view.to_json(), "bbox": BBOX}),
                    encoding="utf-8")
    output = tmp_path / "draft.json"
    assert cli.main(["track-subject", str(project.path), source.source_id, str(seed), str(output),
                     "--tracker", "optical-flow"]) == 0
    tracking = published["tracking"]
    assert tracking["algorithm"] == "optical-flow-follow-v1"
    assert [point["time"] for point in tracking["observations"]] == ["1/12", "1/6", "1/4"]
