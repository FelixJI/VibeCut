"""The optional cast command has a standard-library-only test boundary."""

import json

import pytest

from vibecut.analysis import cast_experiment
from vibecut.analysis.cast import FaceSighting
from vibecut.cli import EXIT_CONFLICT, EXIT_OK, EXIT_USAGE, main


def manifest_data():
    view = {"view_id": "eq", "yaw_deg": 0, "pitch_deg": 0, "width": 384, "height": 216}
    return {
        "schema_version": 1,
        "windows": [
            {"source_id": "synthetic", "window_id": "one", "start": "0", "end": "1"},
            {"source_id": "synthetic", "window_id": "two", "start": "2", "end": "3"},
        ],
        "images": [
            {"source_id": "synthetic", "window_id": "one", "time": "1/10", "file": "one.jpeg", "view": view},
            {"source_id": "synthetic", "window_id": "two", "time": "21/10", "file": "two.jpeg", "view": view},
        ],
    }


def invoke(path, output):
    return main(["cast-candidates", str(path), str(output), "--yunet", "test.onnx", "--sface", "test2.onnx"])


def test_cli_returns_evidence_without_face_vectors_and_keeps_previous_output(tmp_path, monkeypatch):
    source = tmp_path / "manifest.json"
    data = manifest_data()
    data["images"][0]["file"] = "a" * 129 + ".jpeg"
    source.write_text(json.dumps(data), encoding="utf-8")
    output = tmp_path / "out.json"

    def evidence(images, *_):
        for item in images:
            yield FaceSighting(item.source_id, item.window_id, item.time, item.view.view_id,
                               0, 0, 0, (1.0, 0.0), False)

    monkeypatch.setattr(cast_experiment, "_sightings", evidence)
    assert invoke(source, output) == EXIT_OK
    raw = output.read_text(encoding="utf-8")
    assert "embedding" not in raw
    result = json.loads(raw)
    assert result["schema_version"] == 1
    candidate, = result["candidates"]
    assert candidate["window_count"] == 2
    assert [item["time"] for item in candidate["evidence"]] == ["1/10", "21/10"]
    assert invoke(source, output) == EXIT_CONFLICT
    assert output.read_text(encoding="utf-8") == raw


@pytest.mark.parametrize("invalid", ("overlap", "escape", "duplicate", "float-time", "empty-file"))
def test_cli_rejects_invalid_evidence_before_loading_a_model(tmp_path, monkeypatch, invalid):
    data = manifest_data()
    if invalid == "overlap":
        data["windows"][1]["start"] = "1/2"
    elif invalid == "escape":
        data["images"][0]["file"] = "../outside.jpg"
    elif invalid == "duplicate":
        data["images"].append(data["images"][0])
    elif invalid == "float-time":
        data["images"][0]["time"] = 0.1
    else:
        data["images"][0]["file"] = " "
    source = tmp_path / "manifest.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    output = tmp_path / "out.json"
    monkeypatch.setattr(cast_experiment, "_sightings", lambda *_: pytest.fail("local model was called"))
    assert invoke(source, output) == EXIT_USAGE
    assert not output.exists()


def test_empty_evidence_returns_an_empty_report_without_loading_models(tmp_path, monkeypatch):
    data = manifest_data()
    data["images"] = []
    source = tmp_path / "manifest.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    output = tmp_path / "out.json"
    monkeypatch.setattr(cast_experiment, "_sightings", lambda *_: pytest.fail("local model was called"))
    assert invoke(source, output) == EXIT_OK
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["image_count"] == 0
    assert report["candidates"] == report["unresolved"] == []


@pytest.mark.parametrize("payload", ('{"schema_version": 1, "windows": [', '{"time": NaN}', "[" * 2048))
def test_bad_json_gets_a_cli_usage_error(tmp_path, capsys, payload):
    source = tmp_path / "manifest.json"
    source.write_text(payload, encoding="utf-8")
    output = tmp_path / "out.json"
    assert invoke(source, output) == EXIT_USAGE
    err = capsys.readouterr().err
    assert "invalid cast manifest JSON" in err
    assert "Traceback" not in err
    assert not output.exists()
