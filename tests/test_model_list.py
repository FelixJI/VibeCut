"""Local model selection must be supported by the service response."""

from itertools import permutations

import pytest

from vibecut.analysis.errors import AIUnavailableError, NoVisionError
from vibecut.analysis.model_list import choose_model

NATIVE = "/api/v1/models"
LEGACY = "/api/v0/models"
COMPAT = "/v1/models"


def native(key, *instances, vision=True):
    return {"key": key, "type": "llm", "capabilities": {"vision": vision},
            "loaded_instances": [{"id": name} for name in instances]}


def test_distinguish_loaded_instance_from_disk_model_name():
    active = dict(native("studio/pano", "camera-2"),
                  variants=["studio/pano@q4", "studio/pano@q8"], selected_variant="studio/pano@q4")
    others = [native("downloaded"), native("text", "text", vision=False),
              dict(native("vectors", "vectors"), type="embedding")]
    for order in permutations([active, *others]):
        info = choose_model(NATIVE, {"models": list(order)}, None)
        assert info["id"] == "camera-2" and info["requested_id"] is None
        assert info["key"] == "studio/pano" and info["variant"] == "studio/pano@q4"
        assert info["state"] == "loaded" and info["vision"] is True


def test_two_instances_need_exact_choice_and_missing_choice_never_switches():
    data = {"models": [native("studio/pano", "first", "second")]}
    with pytest.raises(AIUnavailableError, match="--model"):
        choose_model(NATIVE, data, None)
    with pytest.raises(AIUnavailableError):
        choose_model(NATIVE, data, "studio/pano", allow_jit_load=True)
    chosen = choose_model(NATIVE, data, "second")
    assert chosen["id"] == chosen["requested_id"] == "second"


@pytest.mark.parametrize("api,data", [
    (NATIVE, {"models": [native("m")]}),
    (LEGACY, {"data": [{"id": "m", "state": "not-loaded", "type": "vlm"}]}),
])
def test_authorized_jit_needs_both_an_explicit_model_and_permission(api, data):
    for requested, jit in [(None, False), (None, True), ("m", False)]:
        with pytest.raises(AIUnavailableError):
            choose_model(api, data, requested, allow_jit_load=jit)
    info = choose_model(api, data, "m", allow_jit_load=True)
    assert info["jit_load"] and info["id"] == "m"


def test_legacy_tool_tags_do_not_override_loaded_vision_or_an_explicit_denial():
    ready = {"id": "active", "type": "vlm", "state": "loaded", "capabilities": ["tool_use"]}
    idle = dict(ready, id="idle", state="not-loaded")
    listing = {"data": [idle, ready, {"id": "index", "type": "embeddings"}]}
    for requested in (None, "active"):
        info = choose_model(LEGACY, listing, requested)
        assert info["id"] == "active" and info["vision"] is True
    with pytest.raises(AIUnavailableError) as error:
        choose_model(LEGACY, listing, "idle")
    assert error.value.code == "model-not-loaded"
    for denied in (dict(ready, vision=False), dict(ready, type="llm")):
        with pytest.raises(NoVisionError):
            choose_model(LEGACY, {"data": [denied]}, "active")


def test_legacy_accepts_empty_tag_list_but_never_uses_tags_to_guess_vision():
    row = {"id": "demo", "state": "loaded", "capabilities": []}
    assert choose_model(LEGACY, {"data": [dict(row, type="vlm")]}, None)["id"] == "demo"
    with pytest.raises(AIUnavailableError) as error:
        choose_model(LEGACY, {"data": [dict(row, capabilities=["tool_use"])]}, None)
    assert error.value.code == "model-choice-required"


@pytest.mark.parametrize("tags", [[None], [" "], ["tool_use", {"vision": True}]])
def test_malformed_legacy_tags_are_rejected(tags):
    row = {"id": "active", "type": "vlm", "state": "loaded", "capabilities": tags}
    with pytest.raises(AIUnavailableError) as error:
        choose_model(LEGACY, {"data": [row]}, "active")
    assert error.value.code == "invalid-model-list"


def test_legacy_vision_beats_alphabetical_guess_or_unknown_capability():
    a = {"id": "a", "state": "loaded"}
    b = {"id": "b", "state": "loaded", "type": "vlm", "quantization": "Q4"}
    for order in ([a, b], [b, a]):
        info = choose_model(LEGACY, {"data": order}, None)
        assert info["id"] == "b" and info["quantization"] == "Q4" and info["variant"] is None
        assert choose_model(LEGACY, {"data": order}, "a")["vision"] is None


@pytest.mark.parametrize("api", [LEGACY, COMPAT])
def test_id_alone_is_not_proof_of_a_loaded_vision_model(api):
    data = {"data": [{"id": "my-vision-vlm"}]}
    with pytest.raises(AIUnavailableError, match="--model"):
        choose_model(api, data, None)
    info = choose_model(api, data, "my-vision-vlm")
    assert info["id"] == "my-vision-vlm"
    assert info["state"] is info["vision"] is None


@pytest.mark.parametrize("entry", [
    {"type": "llm"}, {"type": "embeddings"}, {"type": "decision"},
    {"type": "vlm", "vision": False}, {"type": "no-vision"},
])
def test_explicit_choice_does_not_enable_known_non_visual_models(entry):
    data = {"data": [dict(entry, id="a", state="loaded")]}
    with pytest.raises(NoVisionError):
        choose_model(LEGACY, data, "a", allow_jit_load=True)


@pytest.mark.parametrize("api,listing", [
    (NATIVE, {"models": [native("a", "m"), native("b", "m")]}),
    (NATIVE, {"models": [native("m", "m"), native("m", "other")]}),
    (NATIVE, {"models": [dict(native("m"), loaded_instances=[{"name": "m"}])]}),
    (NATIVE, {"models": [dict(native("m"), loaded_instances=None)]}),
    (NATIVE, {"models": [dict(native("m", "m"), selected_variant="bad", variants=["ok"])]}),
    (NATIVE, {"models": [dict(native("m", "m"), selected_variant="ok", variants=["ok"], quantization={})]}),
    (LEGACY, {"data": [{"id": "m", "state": "loaded", "type": "vlm"},
                       {"id": "m", "state": "not-loaded", "type": "vlm"}]}),
    (COMPAT, {"data": [{"id": "m"}, {"id": "m", "vision": False}]}),
    (COMPAT, {"data": [{"id": "m"}, None]}),
    (LEGACY, {"data": [{"id": "m", "state": "loading", "type": "vlm"}]}),
])
def test_ambiguous_or_incomplete_records_cannot_trigger_inference(api, listing):
    for requested in (None, "m"):
        with pytest.raises(AIUnavailableError):
            choose_model(api, listing, requested, allow_jit_load=True)


@pytest.mark.parametrize("bad", [None, 0, 1, "false", [], {"enabled": True}])
def test_malformed_capabilities_are_not_id_only_compatibility(bad):
    for api, data in [(NATIVE, {"models": [native("m", "m", vision=bad)]}),
                      (COMPAT, {"data": [{"id": "m", "vision": bad}]}),
                      (LEGACY, {"data": [{"id": "m", "type": "vlm", "vision": bad}]})]:
        with pytest.raises(AIUnavailableError) as exc:
            choose_model(api, data, "m")
        assert exc.value.code == "invalid-model-list"


@pytest.mark.parametrize("api,data", [
    (NATIVE, {"models": [native("download", "display"), native("display", "other")]}),
    (NATIVE, {"models": [dict(native("m", "display"), state="not-loaded")]}),
    (NATIVE, {"models": [dict(native("m"), loaded_instances=[{"id": "display", "state": "loading"}])]}),
    (NATIVE, {"models": [dict(native("m", "display"), variants=["a", "a"], selected_variant="a")]}),
    (NATIVE, {"models": [dict(native("m", "display"), variants=["a", 5], selected_variant="a")]}),
    (LEGACY, {"data": [{"id": "display", "type": "llm", "state": "loaded", "vision": True}]}),
    (LEGACY, {"data": [{"id": "display", "type": "no-vision", "state": "loaded", "vision": True}]}),
    (COMPAT, {"data": [{"id": "display", "type": [], "state": "loaded", "vision": True}]}),
])
def test_conflicting_instance_or_capability_never_becomes_an_implicit_target(api, data):
    for requested in (None, "display"):
        with pytest.raises(AIUnavailableError) as error:
            choose_model(api, data, requested, allow_jit_load=True)
        assert error.value.code == "invalid-model-list"


def test_compatibility_list_cannot_override_an_explicit_nonvisual_capability():
    named = {"id": "display", "capabilities": {"vision": False}, "state": "loaded"}
    with pytest.raises(NoVisionError):
        choose_model(COMPAT, {"data": [named]}, "display")
