"""Recover a single proxy without discarding older edits or observations."""

import json
import os
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest
from conftest import make_marker_equirect, requires_ffmpeg
from test_analysis_service import fill_observe_script, lm
from test_autocut import recommend, run
from test_contracts import make_source

from vibecut import cli
from vibecut.core.contracts import CONTRACT_VERSION, NormalizedAsset, TimeMap
from vibecut.core.project import PROJECT_FILENAME, Project, ProjectError, StaleRevisionError


def _analysis_check(lm, tmp_path, root, src):
    analyze = ("analyze", root, src, "--projection", "equirect", "--endpoint", lm.base_url,
               "--samples", "2", "--focus", "风景优先，剪出4秒")

    def check(name, calls):
        output = tmp_path / name
        before = len(lm.chat_calls)
        if calls:
            fill_observe_script(lm, 2)
            recommend(lm)
        assert run(*analyze, "--out", output) == 0
        report = json.loads(output.read_bytes())
        assert len(lm.chat_calls) - before == calls
        cache = report["metering"]["cache"]
        assert cache["observation_batches_hit"] == (0 if calls else 4)
        assert cache["cheap_features"] == cache["selection"] == ("miss" if calls else "hit")
        return report

    return analyze, check


@requires_ffmpeg
def test_rebuild_replaces_only_the_registered_proxy_and_its_cached_observations(
        lm, tools, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_resolve_tools", lambda: tools)
    src = make_marker_equirect(tools, tmp_path / "原片.mp4", yaw_deg=-90, pitch_deg=0, span_deg=9, frames=120)
    root = tmp_path / "工程"
    assert run("init", root, "--fps", "30") == 0
    register = ("add-source", root, src, "--projection", "equirect", "--make-proxy")
    assert run(*register) == 0
    project = root / PROJECT_FILENAME
    before = Project.load(project)
    old, = before.assets
    key = old.source_id
    analyze, check = _analysis_check(lm, tmp_path, root, src)
    cold = check("old.json", 5)
    original = (tmp_path / "old.json").read_bytes()
    proxy = Path(old.path)
    proxy.write_bytes(b"damaged test payload")
    capsys.readouterr()
    assert run(*analyze) == 4
    assert f"rebuild-proxy PROJECT {key}" in capsys.readouterr().err
    assert len(lm.chat_calls) == 5
    assert run("rebuild-proxy", root, key) == 0
    new = Project.load(project)
    current, = new.assets
    assert new.revision == before.revision + 1 and before.sources == new.sources
    assert replace(current, path=old.path) == old and Path(current.path) != proxy
    assert Path(current.path).is_file() and len(lm.chat_calls) == 5
    fresh = check("new.json", 5)
    assert fresh["plan"] == cold["plan"]
    assert run(*register) == 0
    assert Project.load(project).assets == [current]
    assert check("hot.json", 0)["observations"] == fresh["observations"]
    assert proxy.read_bytes() == b"damaged test payload"
    assert (tmp_path / "old.json").read_bytes() == original


@requires_ffmpeg
def test_recreating_implicit_proxy_without_manifest_does_not_reuse_old_images(
        lm, tools, tmp_path, monkeypatch):
    from vibecut.core.cache import Cache
    from vibecut.media.proxy import ensure_proxy

    monkeypatch.setattr(cli, "_resolve_tools", lambda: tools)
    src = make_marker_equirect(tools, tmp_path / "left.mp4", yaw_deg=-90, pitch_deg=0, span_deg=9, frames=120)
    root = tmp_path / "project"
    assert run("init", root, "--fps", "30") == 0
    register = ("add-source", root, src, "--projection", "equirect")
    assert run(*register) == 0
    project = root / PROJECT_FILENAME
    source, = Project.load(project).sources.values()
    implicit = ensure_proxy(source, tools, Cache(root / ".vibecut-cache"))
    prior = Path(implicit.path)
    wrong = make_marker_equirect(tools, tmp_path / "right.mp4", yaw_deg=90, pitch_deg=0, span_deg=9,
                                 width=960, height=480, frames=120)
    prior.write_bytes(wrong.read_bytes())

    # Return the same labels twice. Even identical descriptions must not
    # make the new publication inherit the old selection.
    _, check = _analysis_check(lm, tmp_path, root, src)
    check("before.json", 5)
    assert not Project.load(project).assets
    original = (tmp_path / "before.json").read_bytes()
    prior.with_name(prior.name.split(".", 1)[0] + ".json").rename(tmp_path / "lost.json")
    assert run(*register, "--make-proxy") == 0
    current, = Project.load(project).assets
    assert replace(current, path=implicit.path) == implicit and current.path != implicit.path
    fresh = check("fresh.json", 5)
    assert check("hot.json", 0)["observations"] == fresh["observations"]
    assert (tmp_path / "before.json").read_bytes() == original
    assert prior.read_bytes() == wrong.read_bytes()


@requires_ffmpeg
def test_missing_registered_proxy_cannot_be_replaced_by_registration_or_tracking(
        tools, tmp_path, monkeypatch, capsys):
    from vibecut.analysis.views import ViewSpec

    monkeypatch.setattr(cli, "_resolve_tools", lambda: tools)
    src = make_marker_equirect(tools, tmp_path / "原片.mp4", yaw_deg=-90, pitch_deg=0, span_deg=9, frames=60)
    other = tmp_path / "其他"
    other.mkdir()
    root = other / ".." / "工程"
    assert run("init", root, "--fps", "30") == 0
    register = ("add-source", root, src, "--projection", "equirect", "--make-proxy")
    assert run(*register) == 0
    project = root / PROJECT_FILENAME
    asset, = Project.load(project).assets
    proxy = Path(asset.path)
    assert proxy.parent.samefile(root / ".vibecut-cache")
    assert run(*register) == 0
    assert Project.load(project).assets == [asset]

    # Older cache hits can also have saved the longer spelling. Reopen
    # via the shorter path before exercising the missing-file cases.
    previous = Project.load(project)
    previous.assets = [replace(asset, path=str(root / ".vibecut-cache" / proxy.name))]
    previous.save()
    assert run("add-source", tmp_path / "工程", *register[2:]) == 0
    assert Path(Project.load(project).assets[0].path).samefile(proxy)
    receipt = proxy.with_name(proxy.name.split(".", 1)[0] + ".json")
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({
        "start": "0", "end": "2", "bbox": [.40, .30, .20, .4],
        "view": ViewSpec("left", -90, 0, h_fov_deg=80).to_json(),
    }), encoding="utf-8")
    out = tmp_path / "track.json"
    track = ("track-subject", root, asset.source_id, seed, out, "--aspect", "16:9", "--no-audio")
    for missing, implicit in ((proxy, False), (receipt, False), (proxy, True)):
        if implicit:
            # Analysis can publish a proxy without adding it to the project.
            prior = Project.load(project)
            prior.assets.clear()
            prior.save()
        before = project.read_bytes()
        saved = missing.rename(tmp_path / missing.name)
        cache = {p: p.read_bytes() for p in proxy.parent.iterdir()}
        for args in (register, track):
            capsys.readouterr()
            assert run(*args) == 4
            assert f"rebuild-proxy PROJECT {asset.source_id}" in capsys.readouterr().err
            assert project.read_bytes() == before and not out.exists()
            assert {p: p.read_bytes() for p in proxy.parent.iterdir()} == cache
        saved.rename(missing)
    assert run(*track) == 0 and out.exists()
    assert run(*register) == 0
    assert Project.load(project).assets == [asset]


@requires_ffmpeg
def test_decoding_a_damaged_later_packet_gives_the_rebuild_command(
        lm, tools, tmp_path, monkeypatch, capsys):
    import subprocess

    monkeypatch.setattr(cli, "_resolve_tools", lambda: tools)
    src = tmp_path / "panorama.mp4"
    subprocess.run(tools.ffmpeg_argv(
        "-f", "lavfi", "-i", "testsrc2=size=320x160:rate=30", "-frames:v", "120",
        "-c:v", "libx264", "-g", "120", "-pix_fmt", "yuv420p",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-colorspace", "bt709", "-color_range", "tv", str(src),
    ), check=True, timeout=20)
    root = tmp_path / "project"
    assert run("init", root) == 0
    assert run("add-source", root, src, "--projection", "equirect", "--make-proxy") == 0
    project = root / PROJECT_FILENAME
    asset, = Project.load(project).assets
    proxy = Path(asset.path)
    packets = subprocess.run(tools.ffprobe_argv(
        "-show_packets", "-show_entries", "packet=pos,size", "-of", "json", str(proxy),
    ), capture_output=True, check=True, timeout=15)
    packet = json.loads(packets.stdout)["packets"][70]
    start, size = int(packet["pos"]), int(packet["size"])
    assert size > 16
    # Keep the packet and slice headers readable. Only decoding reveals the damage.
    data = bytearray(proxy.read_bytes())
    data[start + 16:start + size] = bytes(size - 16)
    proxy.write_bytes(data)
    before = project.read_bytes()
    report = tmp_path / "failed.json"
    capsys.readouterr()
    assert run("analyze", root, src, "--projection", "equirect", "--samples", "2",
               "--focus", "风景优先，剪出4秒", "--endpoint", lm.base_url, "--out", report) == 4
    result = json.loads(report.read_bytes())
    assert "gray stream extraction" in result["diagnostics"][0]["message"]
    assert f"rebuild-proxy PROJECT {asset.source_id}" in capsys.readouterr().err
    assert not lm.chat_calls and project.read_bytes() == before and proxy.read_bytes() == data


@pytest.mark.parametrize("failure,expected", [
    ("write", 4), ("cancel", 4), ("invalid", 4), ("disk", 4), ("stale", 5),
    ("foreign", 4), ("after-save", 0), ("uncertain", 5),
    ("sync-cancel", 4), ("sync-stale", 5), ("sync-source", 0 if os.name == "nt" else 4),
    ("sync-verify", 5),
])
def test_failed_rebuild_keeps_the_last_project_and_only_removes_owned_files(
        tmp_path, monkeypatch, capsys, failure, expected):
    from vibecut.analysis import extract
    from vibecut.analysis.errors import ExtractionError
    from vibecut.media import proxy

    active = tmp_path / "source.mp4"
    active.write_bytes(b"original")
    project = Project.create(tmp_path / "edit")
    source = replace(make_source(), path=str(active))
    project.add_source(source)
    base = project.path.parent / ".vibecut-cache"
    base.mkdir(parents=True)
    old = base / "kept.bin"
    old.write_bytes(b"prior proxy")
    original = NormalizedAsset(CONTRACT_VERSION, "proxy-id", "proxy", source.source_id, str(old),
                               TimeMap(Fraction(0), source.video.fps), source.color,
                               source.stabilization_provenance)
    project.assets = [original]
    project.save()
    before = project.path.read_bytes()

    def produce(source, tools, cache, **kwargs):
        if failure == "write":
            raise OSError("disk full")
        path = cache.put_atomic("test-proxy", {}, payload_writer=lambda p: p.write_bytes(b"replacement"))
        return replace(original, path=str(path))

    signals = []

    def validate(tools, path, **kwargs):
        signals.append(kwargs["cancel_event"])
        assert path.read_bytes() == b"replacement"
        if failure == "foreign":
            (path.parent / "keep.txt").write_bytes(b"other writer")
            raise ExtractionError("unreadable")
        if failure == "invalid":
            raise ExtractionError("wrong timing")
        if failure == "cancel":
            kwargs["cancel_event"]._request(None, None)

    save, load = Project.save, Project.load
    sync = os.fsync
    checked = []

    def advance():
        latest = json.loads(before)
        latest["revision"] += 1
        project.path.write_text(json.dumps(latest), encoding="utf-8")

    def during_save(fd):
        sync(fd)
        checked.append(failure)
        if failure == "sync-cancel":
            signals[0]._request(None, None)
        elif failure == "sync-stale":
            advance()
        elif failure == "sync-verify":
            from vibecut.analysis.edge_inputs import EdgeInputs

            verify = EdgeInputs.verify

            def late_revision(inputs):
                verify(inputs)
                advance()

            monkeypatch.setattr(EdgeInputs, "verify", late_revision)
        elif os.name == "nt":
            with pytest.raises(PermissionError):
                active.write_bytes(b"external")
        else:
            other = active.with_suffix(".new")
            other.write_bytes(b"external")
            other.replace(active)

    def persist(current, **kwargs):
        if failure == "disk":
            raise OSError("cannot save")
        if failure == "stale":
            raise StaleRevisionError("changed while encoding")
        if failure.startswith("sync-"):
            with monkeypatch.context() as local:
                local.setattr(os, "fsync", during_save)
                return save(current, **kwargs)
        save(current, **kwargs)
        if failure == "uncertain":
            def unavailable(path):
                raise ProjectError("cannot reopen")
            monkeypatch.setattr(Project, "load", staticmethod(unavailable))
            raise OSError("interrupted")
        if failure == "after-save":
            raise KeyboardInterrupt()

    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(proxy, "ensure_proxy", produce)
    monkeypatch.setattr(extract, "probe_asset_timing", validate)
    monkeypatch.setattr(Project, "save", persist)
    assert run("rebuild-proxy", project.path, source.source_id) == expected
    latest = load(project.path)
    if failure.startswith("sync-"):
        assert checked == [failure] and not list(project.path.parent.glob("*.tmp-*"))
    swapped = failure == "sync-source" and os.name != "nt"
    assert latest.sources == project.sources and active.read_bytes() == (b"external" if swapped else b"original")
    assert old.read_bytes() == b"prior proxy"
    created = list(base.glob("rebuilt-*"))
    if failure in ("after-save", "uncertain") or expected == 0:
        asset, = latest.assets
        assert latest.revision == project.revision + 1
        assert [Path(asset.path).parent] == created
        assert Path(asset.path).read_bytes() == b"replacement"
        if failure == "uncertain":
            assert "重开工程" in capsys.readouterr().err
    else:
        assert latest.assets == [original]
        if failure in ("sync-stale", "sync-verify"):
            assert latest.revision == project.revision + 1
        else:
            assert project.path.read_bytes() == before
        if failure == "foreign":
            root, = created
            remaining, = root.iterdir()
            assert remaining.read_bytes() == b"other writer"
        else:
            assert not created


def test_damaged_implicit_proxy_manifest_can_be_diagnosed_without_contacting_a_model(
        tmp_path, monkeypatch, capsys):
    from vibecut.core.cache import Cache
    from vibecut.media import proxy

    media = tmp_path / "input.mp4"
    media.write_bytes(b"source")
    source = replace(make_source(), path=str(media))
    project = Project.create(tmp_path / "project")
    project.add_source(source)
    project.save()
    base = project.path.parent / ".vibecut-cache"
    base.mkdir()
    manifest = base / "implicit.json"
    invalid = b'{"has_payload":true,"payload_name":"unrelated.bin"}'
    manifest.write_bytes(invalid)
    assert not project.assets

    def from_cache(source, tools, cache, **kwargs):
        assert isinstance(cache, Cache) and cache.root == base
        cache.get("implicit")
        pytest.fail("bad cache record accepted")

    monkeypatch.setattr(proxy, "ensure_proxy", from_cache)
    monkeypatch.setattr(cli, "_resolve_tools", object)
    monkeypatch.setattr(cli, "_probe_or_exit", lambda *a: (source, 0))
    assert run("analyze", project.path, media, "--projection", "equirect", "--focus", "风景优先，剪出4秒") == 4
    assert f"rebuild-proxy PROJECT {source.source_id}" in capsys.readouterr().err
    assert manifest.read_bytes() == invalid and not Project.load(project.path).assets
