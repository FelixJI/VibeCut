"""Synthetic decoder output exercises gray-file ownership and feature publication."""
from fractions import Fraction
from threading import Event
from types import SimpleNamespace

import pytest

from vibecut.analysis import extract, service
from vibecut.analysis.errors import ExtractionError, ModelCancelledError
from vibecut.analysis.plan import MeteringReport
from vibecut.analysis.sampling import plan_sampling
from vibecut.core.cache import Cache
from vibecut.core import proc


@pytest.mark.parametrize("failure", ["truncated", "cancelled", "consumer", "undrained"])
def test_interrupted_gray_stream_closes_and_retries_without_partial_cache(tmp_path, monkeypatch, failure):
    frame = bytes([80]) * (extract._THUMB_WIDTH * extract._THUMB_HEIGHT)
    files = []
    cancel = Event()

    def decode(argv, *, stdout_file, **kwargs):
        files.append(stdout_file)
        stdout_file.write(frame * 2)
        if failure == "truncated" and len(files) == 1:
            stdout_file.write(b"x")
        return SimpleNamespace(cancelled=False, timed_out=False, returncode=0, stderr_tail=b"",
                               pipes_drained=failure != "undrained" or len(files) > 1)

    def interrupt(frames, *args):
        assert next(frames) == frame
        if failure == "consumer":
            raise OSError("feature consumer stopped")
        cancel.set()
        next(frames)
        pytest.fail("unexpected second frame")

    inputs = (SimpleNamespace(content_fingerprint="synthetic"),
              SimpleNamespace(path="synthetic", asset_id="proxy"),
              SimpleNamespace(identity=lambda *, timeout_s, cancel_event: "test", ffmpeg_argv=lambda *a: a),
              Cache(tmp_path), plan_sampling(Fraction(1), samples=1), service.AnalysisConfig(), cancel)
    monkeypatch.setattr(proc, "run_bounded", decode)
    expected = {"truncated": ExtractionError, "cancelled": ModelCancelledError,
                "consumer": OSError, "undrained": ExtractionError}
    with monkeypatch.context() as patch:
        if failure in ("cancelled", "consumer"):
            patch.setattr(service, "compute_features", interrupt)
        with pytest.raises(expected[failure]):
            service._cheap_features(*inputs, MeteringReport())
    assert files[0].closed
    cancel.clear()
    meter = MeteringReport()
    features = service._cheap_features(*inputs, meter)
    assert len(files) == 2 and files[1].closed and meter.cache["cheap_features"] == "miss"
    assert features[0].sectors[0].frames == 2 and features[0].sectors[0].mean == 80
    assert service._cheap_features(*inputs, meter) == features
    assert len(files) == 2 and meter.cache["cheap_features"] == "hit"
