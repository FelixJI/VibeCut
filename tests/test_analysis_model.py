"""Model client against the offline loopback fixture: probe, observe, select,
one-bounded-repair, structured failures, OOM/vision error mapping (AC5)."""

import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analysis_offline_server import OfflineLM, observe_payload, select_payload

from vibecut.analysis import validate
from vibecut.analysis.errors import (
    AIUnavailableError,
    ModelAPIError,
    ModelOOMError,
    NoVisionError,
    StructuredOutputError,
)
from vibecut.analysis.model import ModelClient, OBSERVE_RESPONSE_SCHEMA
from vibecut.analysis.plan import MeteringReport
from vibecut.analysis.transport import LoopbackTransport

MODEL = "qwen3.8-27b@q4_k_xl"


def _client(lm, **kw) -> ModelClient:
    metering = MeteringReport()
    transport = LoopbackTransport(lm.base_url, request_timeout_s=kw.pop("timeout", 10.0))
    return ModelClient(transport, MODEL, metering=metering, **kw), metering


def test_probe_reports_state_and_records():
    lm = OfflineLM().start()
    try:
        client, metering = _client(lm)
        info = client.probe()
        assert info["id"] == MODEL and info["state"] == "loaded" and info["vision"] is True
        assert metering.requests[0]["kind"] == "probe"
    finally:
        lm.stop()


def test_probe_not_loaded_is_ai_unavailable():
    lm = OfflineLM(model_state="not-loaded").start()
    try:
        client, _ = _client(lm)
        with pytest.raises(AIUnavailableError) as exc:
            client.probe()
        assert exc.value.code == "model-not-loaded"
    finally:
        lm.stop()


def test_probe_no_vision():
    lm = OfflineLM(vision=False).start()
    try:
        client, _ = _client(lm)
        with pytest.raises(NoVisionError) as exc:
            client.probe()
        assert exc.value.stage == "model-probe"
    finally:
        lm.stop()


def test_probe_unknown_model_lists_available():
    lm = OfflineLM().start()
    try:
        client, _ = _client(lm)
        client.model_id = "ghost-model"
        with pytest.raises(AIUnavailableError) as exc:
            client.probe()
        assert exc.value.code == "model-not-found"
    finally:
        lm.stop()


def _observe_images():
    # tiny valid JPEG header bytes are enough - fixture never decodes them
    return [("s00.eq+030", b"\xff\xd8\xff\xe0fake"), ("s00.eq-030", b"\xff\xd8\xff\xe0fake")]


def _observe_meta():
    from fractions import Fraction

    return {"s00.eq+030": (Fraction("1/2"), "eq+030"), "s00.eq-030": (Fraction("1/2"), "eq-030")}


def test_observe_schema_advertises_the_validators_text_limits():
    fields = OBSERVE_RESPONSE_SCHEMA["properties"]["observations"]["items"]["properties"]
    subjects = fields["subjects"]
    assert subjects["maxItems"] == validate.MAX_SUBJECTS
    assert subjects["items"]["minLength"] == fields["scene"]["minLength"] == 1
    assert subjects["items"]["maxLength"] == validate.MAX_SUBJECT_LEN
    assert fields["scene"]["maxLength"] == validate.MAX_SCENE_LEN


def test_observe_happy_path_meters_images():
    lm = OfflineLM().start()
    try:
        client, metering = _client(lm)
        lm.chat_script.append({"content": observe_payload(["s00.eq+030", "s00.eq-030"])})
        obs, repairs = client.observe(_observe_images(), _observe_meta())
        assert repairs == [] and len(obs) == 2
        assert metering.requests[-1]["images"] == 2
        assert metering.requests[-1]["kind"] == "observe"
        # no prompt/image content ever lands in metering
        import json as _json

        assert "fake" not in _json.dumps(metering.to_json())
    finally:
        lm.stop()


@pytest.mark.parametrize("scene", ["x" * 61, "湖" * 61, "   "], ids=["english", "chinese", "blank"])
def test_scene_repair_describes_the_same_images_without_selection_instructions(monkeypatch, scene):
    lm = OfflineLM().start()
    try:
        client, meter = _client(lm)
        sent = []
        send = client.transport.post_json

        def inspect(path, payload, **kwargs):
            sent.append(payload["messages"])
            return send(path, payload, **kwargs)

        monkeypatch.setattr(client.transport, "post_json", inspect)
        meta = _observe_meta()
        bad = observe_payload(list(meta), scene=scene, subjects=["invalid-batch-only"])
        valid = observe_payload(list(reversed(meta)), scene="湖" * 60, subjects=["红色气球"])
        lm.chat_script.extend([{"content": bad}, {"content": valid}])
        obs, repairs = client.observe(_observe_images(), meta)
        assert len(repairs) == meter.retry_count == 1
        assert [r["images"] for r in meter.requests] == [2, 2]
        assert {o.img_id: (o.time_rel, o.view_id) for o in obs} == meta
        assert all(o.scene == "湖" * 60 and o.subjects == ("红色气球",) for o in obs)
        first, retry = sent
        assert retry[:-1] == first
        assert "invalid-batch-only" not in json.dumps(retry)
        correction = retry[-1]["content"][0]["text"]
        assert "scene" in correction and "subjects" in correction
        assert "候选" not in correction and "img_ids" not in correction
    finally:
        lm.stop()


@pytest.mark.parametrize("extra", [
    '"img_id": "s00.eq-030",',
    r'"sc\u0065ne": "' + "山" * 61 + '",',
    '"time_rel": "27/1",',
], ids=["other-image", "overlong-scene", "invented-time"])
def test_observe_retries_ambiguous_or_misplaced_fields(extra):
    lm = OfflineLM().start()
    try:
        client, meter = _client(lm)
        meta = _observe_meta()
        raw = json.dumps(observe_payload(list(meta), scene="错误首答"))
        ambiguous = raw.replace('{"img_id"', "{" + extra + '"img_id"', 1)
        lm.chat_script.extend([
            {"raw": json.dumps({"choices": [{"message": {"content": ambiguous}}]})},
            {"content": observe_payload(list(reversed(meta)), scene="湖边")},
        ])
        obs, repairs = client.observe(_observe_images(), meta)
        assert len(repairs) == meter.retry_count == 1
        assert {o.img_id: (o.time_rel, o.view_id) for o in obs} == meta
        assert all(o.scene == "湖边" for o in obs)
    finally:
        lm.stop()


def test_repeated_selection_list_cannot_turn_a_bad_result_into_no_matches():
    windows, candidates = _three_candidates()
    lm = OfflineLM().start()
    try:
        client, meter = _client(lm)
        content = '{"selections":[{"candidate_id":"unknown"}],"selections":[]}'
        lm.chat_script.extend([{"raw": json.dumps({"choices": [{"message": {"content": content}}]})}] * 2)
        with pytest.raises(StructuredOutputError):
            client.select({}, candidates, windows)
        assert meter.request_count == 2 and meter.retry_count == 1
    finally:
        lm.stop()


def _escaped_reply(payload):
    # Round-trip both JSON layers exactly as a service returning \u escapes.
    return {"raw": json.dumps({"choices": [{"message": {"content": json.dumps(payload)}}]})}


@pytest.mark.parametrize("field,value", [("scene", "天空\ud83c"), ("subjects", ["气球\udf88"])])
def test_observe_repairs_unpaired_surrogate_before_caching(field, value):
    lm = OfflineLM().start()
    try:
        client, meter = _client(lm)
        meta = _observe_meta()
        bad = observe_payload(list(meta))
        bad["observations"][0][field] = value
        good = observe_payload(list(meta), scene="蓝天🎈", subjects=["红色气球"])
        lm.chat_script.extend([_escaped_reply(bad), _escaped_reply(good)])
        obs, repairs = client.observe(_observe_images(), meta)
        assert len(repairs) == meter.retry_count == 1
        assert {o.img_id for o in obs} == set(meta)
        assert all(o.scene == "蓝天🎈" and o.subjects == ("红色气球",) for o in obs)
    finally:
        lm.stop()


def test_duplicate_service_content_cannot_replace_a_failed_batch():
    lm = OfflineLM().start()
    try:
        client, meter = _client(lm)
        reply = _escaped_reply(observe_payload(list(_observe_meta())))
        reply["raw"] = reply["raw"].replace('"content":', '"content":"invalid","content":', 1)
        lm.chat_script.append(reply)
        with pytest.raises(ModelAPIError) as exc:
            client.observe(_observe_images(), _observe_meta())
        assert exc.value.code == "bad-json"
        assert meter.request_count == 1 and meter.retry_count == 0
    finally:
        lm.stop()


def test_contradictory_model_inventory_is_not_a_vision_confirmation(monkeypatch):
    reply = b'{"data":[{"id":"local","type":"llm","type":"vlm","state":"loaded"}]}'
    transport = LoopbackTransport("http://127.0.0.1:1234")
    monkeypatch.setattr(transport, "request", lambda *args, **kwargs: (200, {}, reply))
    meter = MeteringReport()
    client = ModelClient(transport, "local", metering=meter)
    with pytest.raises(ModelAPIError) as exc:
        client.probe()
    assert exc.value.code == "bad-json"
    assert meter.request_count == 0 and len(meter.requests) == 1


def test_invalid_unicode_service_envelope_is_a_metered_api_error():
    lm = OfflineLM().start()
    try:
        client, meter = _client(lm)
        lm.chat_script.append({"raw": json.dumps({"choices": [{"message": {"content": "\ud83c"}}]})})
        with pytest.raises(ModelAPIError) as exc:
            client.observe(_observe_images(), _observe_meta())
        assert exc.value.code == "bad-json"
        assert meter.request_count == 1 and meter.retry_count == 0
    finally:
        lm.stop()


def test_invalid_unicode_reason_does_not_discard_valid_selection():
    windows, payload = _three_candidates()
    lm = OfflineLM().start()
    try:
        client, meter = _client(lm)
        items = [_item("c0001", "a", "气球\ud83c"), _item("c0002", "b", "气球🎈")]
        lm.chat_script.append(_escaped_reply(select_payload(items)))
        sels, repairs, dropped = client.select({"priority": "scenery"}, payload, windows)
        assert [(s.candidate_id, s.reason) for s in sels] == [("c0002", "气球🎈")]
        assert len(dropped) == 1 and dropped[0].startswith("c0001:")
        assert not repairs and meter.request_count == 1
    finally:
        lm.stop()


def test_observe_repair_retry_once_then_fail():
    lm = OfflineLM().start()
    try:
        client, metering = _client(lm)
        lm.chat_script.append({"content": observe_payload(["ghost-id"])})  # invalid
        lm.chat_script.append({"content": observe_payload(["s00.eq+030", "s00.eq-030"])})  # repaired
        obs, repairs = client.observe(_observe_images(), _observe_meta())
        assert len(obs) == 2 and len(repairs) == 1
        assert metering.retry_count == 1
        # still invalid after repair -> stage fails
        lm.chat_script.append({"content": observe_payload(["ghost"])})
        lm.chat_script.append({"content": observe_payload(["ghost"])})
        with pytest.raises((StructuredOutputError, validate.ValidationFailureError)):
            client.observe(_observe_images(), _observe_meta())
        assert metering.retry_count == 2  # exactly one retry per call, never more
    finally:
        lm.stop()


def test_malformed_content_json_fails_after_one_retry():
    lm = OfflineLM().start()
    try:
        client, metering = _client(lm)
        # HTTP body itself is not JSON: transport-level API error, no retry consumed
        lm.chat_script.append({"raw": "not-json"})
        with pytest.raises(ModelAPIError) as exc:
            client.observe(_observe_images(), _observe_meta())
        assert exc.value.code == "bad-json"
        assert metering.retry_count == 0
        # body is JSON but message.content is not a JSON string: structured-output
        # failure with exactly one bounded repair retry, then stage failure
        bad_content = '{"choices": [{"message": {"content": "still not json"}}]}'
        lm.chat_script.append({"raw": bad_content})
        lm.chat_script.append({"raw": bad_content})
        with pytest.raises(StructuredOutputError):
            client.observe(_observe_images(), _observe_meta())
        assert metering.retry_count == 1
    finally:
        lm.stop()


@pytest.mark.parametrize("priority", ["scenery", "person", "balanced"])
def test_selection_focus_ranking_reaches_the_model(monkeypatch, priority):
    client = ModelClient(LoopbackTransport("http://127.0.0.1:1234"), MODEL, metering=MeteringReport())
    focus = {"priority": priority}
    candidates = [{"candidate_id": "c0001", "observed": [{"img_id": "image", "time_rel": "1"}]}]

    def inspect_request(messages, schema, name, *, validator, **kwargs):
        prompt = messages[1]["content"][0]["text"]
        instructions, inputs = prompt.split("\n重点：")
        focus_json, candidates_json = inputs.split("\n候选：")
        assert json.loads(focus_json) == focus
        assert json.loads(candidates_json) == candidates
        for term in ("relevance", "confidence", "乘积"):
            assert (term in instructions) == (priority in {"scenery", "person"})
        assert ("面孔" in instructions) == (priority == "person")
        return validator({"selections": []}), []

    monkeypatch.setattr(client, "_chat_with_repair", inspect_request)
    client.select(focus, candidates, {"c0001": (0, 2)})


def test_select_validates_and_maps_oom():
    from fractions import Fraction

    lm = OfflineLM().start()
    try:
        client, _ = _client(lm)
        lm.chat_script.append({"content": select_payload([
            {"candidate_id": "c0001", "img_ids": ["image"], "relevance": 0.9, "confidence": 0.8,
             "reason": "有人物跳舞"},
        ])})
        sels, repairs, dropped = client.select(
            {"priority": "person"}, [{"candidate_id": "c0001", "observed": [{"img_id": "image", "time_rel": "1/1"}]}], {"c0001": (Fraction(0), Fraction(2))},
        )
        assert len(sels) == 1 and not dropped and not repairs

        lm.chat_script.append({"status": 500, "message": "CUDA out of memory while loading KV cache"})
        with pytest.raises(ModelOOMError):
            client.select({"priority": "person"}, [{"candidate_id": "c0001", "observed": [{"img_id": "image", "time_rel": "1/1"}]}], {"c0001": (Fraction(0), Fraction(2))})

        lm.chat_script.append({"status": 400, "message": "image input is not supported by this model"})
        with pytest.raises(NoVisionError) as exc:
            client.select({"priority": "person"}, [{"candidate_id": "c0001", "observed": [{"img_id": "image", "time_rel": "1/1"}]}], {"c0001": (Fraction(0), Fraction(2))})
        assert exc.value.stage == "model-request"
    finally:
        lm.stop()


@pytest.mark.parametrize("message,code", [
    ("invalid image data URI", "api-error"),
    ("no room for the requested context", "api-error"),
    ("CUDA OOM during image processing", "oom"),
    ("this model does not support image inputs", "no-vision"),
])
def test_observe_reports_request_error_cause(message, code):
    lm = OfflineLM().start()
    try:
        client, _ = _client(lm)
        client.probe()
        lm.chat_script.append({"status": 400, "message": message})
        with pytest.raises((ModelAPIError, NoVisionError)) as exc:
            client.observe(_observe_images(), _observe_meta())
        assert (exc.value.stage, exc.value.code) == ("model-request", code)
    finally:
        lm.stop()


def test_select_repair_drops_bad_items_keeps_good_ones():
    from fractions import Fraction

    lm = OfflineLM().start()
    try:
        client, _ = _client(lm)
        windows = {"c0001": (Fraction(0), Fraction(2)), "c0002": (Fraction(5), Fraction(8))}
        lm.chat_script.append({"content": select_payload([
            {"candidate_id": "cXXXX", "img_ids": ["image"], "relevance": 1, "confidence": 1,
             "reason": "x"},
            {"candidate_id": "c0002", "img_ids": ["image"], "relevance": 0.7, "confidence": 0.6,
             "reason": "风景好"},
        ])})
        sels, repairs, dropped = client.select({"priority": "scenery"}, [{"candidate_id": "c0002", "observed": [{"img_id": "image", "time_rel": "6/1"}]}], windows)
        assert [s.candidate_id for s in sels] == ["c0002"]
        assert dropped  # bad id recorded, dropped item never enters a plan
    finally:
        lm.stop()


def test_cancel_between_requests():
    lm = OfflineLM().start()
    try:
        client, _ = _client(lm)
        cancel = threading.Event()
        cancel.set()
        with pytest.raises(Exception):
            client.observe(_observe_images(), _observe_meta(), cancel_event=cancel)
        assert len(lm.chat_calls) == 0
    finally:
        lm.stop()


@pytest.mark.parametrize("limits, expected_calls", [
    ({"max_model_requests": 1}, 1),
    ({"max_repair_retries": 0}, 1),
    ({"max_request_input_bytes": 1}, 0),
])
def test_repair_and_input_budgets_are_hard_limits(limits, expected_calls):
    from vibecut.analysis.errors import BudgetExhaustedError, ValidationFailureError
    lm = OfflineLM().start()
    try:
        client, metering = _client(lm, **limits)
        lm.chat_script.extend([{"content": observe_payload(["ghost"])}] * 2)
        with pytest.raises((BudgetExhaustedError, ValidationFailureError)):
            client.observe(_observe_images(), _observe_meta())
        assert len(lm.chat_calls) == expected_calls
        assert metering.request_count == expected_calls
        assert metering.retry_count == 0
    finally:
        lm.stop()


def test_total_model_budget_bounds_the_active_request():
    import time
    from vibecut.analysis.errors import BudgetExhaustedError
    lm = OfflineLM().start()
    try:
        client, metering = _client(lm, request_timeout_s=5.0, total_model_budget_s=0.15)
        lm.chat_script.append({"delay": 1.0, "content": observe_payload(["s00.eq+030", "s00.eq-030"])})
        start = time.monotonic()
        with pytest.raises(BudgetExhaustedError):
            client.observe(_observe_images(), _observe_meta())
        assert time.monotonic() - start < 0.8
        assert metering.request_count == 1
    finally:
        lm.stop()



def test_truncated_output_is_metered_without_reasoning_text():
    import json
    lm = OfflineLM().start()
    try:
        client, meter = _client(lm, max_repair_retries=0)
        lm.chat_script.append({"raw": json.dumps({"choices": [{"finish_reason": "length", "message":
            {"content": "", "reasoning_content": "private thinking"}}]})})
        with pytest.raises(StructuredOutputError):
            client.observe(_observe_images(), _observe_meta())
        assert meter.requests[0]["finish_reason"] == "length"
        assert meter.requests[0]["output_token_budget"] == 2048
        assert "private thinking" not in json.dumps(meter.to_json())
    finally:
        lm.stop()



def test_one_observed_image_cannot_be_moved_to_another_time_or_bbox():
    from fractions import Fraction
    from vibecut.analysis.errors import ValidationFailureError
    lm = OfflineLM().start()
    try:
        client, _ = _client(lm, max_repair_retries=0)
        payload = [{"candidate_id": "c1", "observed": [{"img_id": "actual-image", "time_rel": "5/1"}]}]
        base = {"candidate_id": "c1", "img_ids": ["actual-image"], "relevance": 1, "confidence": 1, "reason": "red square"}
        for extra in ({"event_time_s": 9}, {"bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}, {"relevance": 10 ** 400}):
            lm.chat_script.append({"content": {"selections": [{**base, **extra}]}})
            with pytest.raises(ValidationFailureError):
                client.select({}, payload, {"c1": (Fraction(0), Fraction(12))})
        lm.chat_script.append({"content": {"selections": [base]}})
        selections, _, _ = client.select({}, payload, {"c1": (Fraction(0), Fraction(12))})
        assert selections[0].times_rel == (Fraction(5),)
        assert selections[0].img_ids == ("actual-image",)
    finally:
        lm.stop()


# -- issue #18: dropped items describe the final response; retry diagnostics stay


def _item(cid, iid, reason="x"):
    return {"candidate_id": cid, "img_ids": [iid], "relevance": 0.9, "confidence": 0.8, "reason": reason}


def _three_candidates():
    from fractions import Fraction

    windows = {"c0001": (Fraction(0), Fraction(2)), "c0002": (Fraction(5), Fraction(8)), "c0003": (Fraction(9), Fraction(12))}
    payload = [{"candidate_id": cid, "observed": [{"img_id": iid, "time_rel": time}]}
               for cid, iid, time in (("c0001", "a", "1/1"), ("c0002", "b", "6/1"), ("c0003", "c", "10/1"))]
    return windows, payload


@pytest.mark.parametrize("final_items, dropped_cid", [
    ([_item("c0002", "b", "风景好")], None),  # clean retry: nothing dropped
    ([_item("c0002", "b", "风景好"), _item("c0003", "not-provided")], "c0003"),  # only this response's drop
], ids=["clean-retry", "retry-with-drop"])
def test_select_successful_retry_reports_only_the_final_response_drops(final_items, dropped_cid):
    windows, payload = _three_candidates()
    lm = OfflineLM().start()
    try:
        client, metering = _client(lm)
        lm.chat_script.append({"content": select_payload([_item("cXXXX", "a")])})  # round 1: all invalid
        lm.chat_script.append({"content": select_payload(final_items)})
        sels, repairs, dropped = client.select({"priority": "scenery"}, payload, windows)
        assert [s.candidate_id for s in sels] == ["c0002"]
        assert len(repairs) == 1 and metering.retry_count == 1  # retry diagnostic kept
        if dropped_cid is None:
            assert dropped == []
        else:
            assert len(dropped) == 1 and dropped[0].startswith(dropped_cid + ":")
    finally:
        lm.stop()


def test_select_final_failure_still_attaches_every_confirmed_invalid_item():
    from vibecut.analysis.errors import ValidationFailureError

    windows, payload = _three_candidates()
    lm = OfflineLM().start()
    try:
        client, _ = _client(lm)
        lm.chat_script.append({"content": select_payload([_item("cXXXX", "a")])})
        lm.chat_script.append({"content": select_payload([_item("c0001", "not-provided")])})
        with pytest.raises(ValidationFailureError) as exc:
            client.select({"priority": "person"}, payload, windows)
        dropped = getattr(exc.value, "dropped_items", [])
        assert len(dropped) == 2 and dropped[-1].startswith("c0001:")  # both rounds stay observable
    finally:
        lm.stop()


@pytest.mark.parametrize("phase", ["first", "repair", "truncated"])
def test_wrong_reply_model_is_not_observed_or_repaired(phase):
    lm = OfflineLM().start()
    try:
        client, usage = _client(lm)
        if phase == "repair":
            lm.chat_script.append({"content": observe_payload(["wrong-img"])})
        content = json.dumps(observe_payload([k for k, _ in _observe_images()]))
        choice = {"message": {"content": content}, "finish_reason": "length" if phase == "truncated" else "stop"}
        lm.chat_script.append({"raw": json.dumps({"model": MODEL + "-other", "choices": [choice]})})
        with pytest.raises(ModelAPIError) as err:
            client.observe(_observe_images(), _observe_meta())
        assert (err.value.stage, err.value.code) == ("model-request", "model-mismatch")
        assert usage.request_count == len(lm.chat_calls) == (2 if phase == "repair" else 1)
    finally:
        lm.stop()
