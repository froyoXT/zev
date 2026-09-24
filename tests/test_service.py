"""Hermetic service tests: shaping + error taxonomy (no network, no key)."""

import types

import httpx
import pytest

from tests.fakes import FakeClient, noul_body
from zev.service import Evaluator

# MockTransport never sends this. It is not a credential.
_MOCK_API_KEY = "fixture"


def evaluator_with(client):
    return Evaluator(client_factory=lambda: client)


def test_projects_exact_envelope_and_drops_extras():
    ev = evaluator_with(
        FakeClient(
            response={
                **noul_body(),
                "extra_top": 1,
                "answers": {
                    **noul_body()["answers"],
                    "ghost": {"type": "noul", "noul": 0.5},
                },
            }
        )
    )
    out = ev.evaluate("x", {"q": {"type": "noul", "instructions": "?"}}, "")
    assert list(out) == ["model", "answers", "usage"]
    assert out["model"] == "jev-x"
    assert list(out["answers"]) == ["q"]


def test_rejects_missing_and_mismatched_ids():
    ev = evaluator_with(FakeClient(response=noul_body()))
    with pytest.raises(Exception, match="missing ids"):
        ev.evaluate("x", {"other": {"type": "noul", "instructions": "?"}}, "")
    mismatch = {"model": "m", "answers": {"q": {"type": "choice"}}, "usage": {}}
    ev2 = evaluator_with(FakeClient(response=mismatch))
    with pytest.raises(Exception, match="type-mismatched"):
        ev2.evaluate("x", {"q": {"type": "noul", "instructions": "?"}}, "")


def test_rejects_malformed_envelope():
    for body in [
        {"model": "m", "answers": {"q": {"type": "noul"}}},  # no usage
        {"model": "m", "answers": {}, "usage": {}},  # missing id
        "nope",
    ]:
        ev = evaluator_with(FakeClient(response=body))
        with pytest.raises(Exception, match="[INTERNAL_ERROR]"):
            ev.evaluate("x", {"q": {"type": "noul", "instructions": "?"}}, "")


def test_shapes_sdk_objects_and_stringifies_score_keys():
    from typesafe_sdk import ChoiceAnswer, NoulAnswer, ScoreAnswer

    ns = types.SimpleNamespace(
        model="jev-1.13.0",
        answers={
            "n": NoulAnswer(type="noul", noul=0.7),
            "c": ChoiceAnswer(
                type="choice",
                choice="a",
                confidence=0.9,
                probabilities={"a": 0.9, "b": 0.1},
            ),
            "s": ScoreAnswer(
                type="score",
                score=1.0,
                confidence=0.8,
                legend={0: "low", 1: "high"},
                probabilities={0: 0.2, 1: 0.8},
            ),
        },
        usage=types.SimpleNamespace(input_tokens=10, output_tokens=2),
    )
    ev = evaluator_with(FakeClient(response=ns))
    out = ev.evaluate(
        "x",
        {
            "n": {"type": "noul", "instructions": "?"},
            "c": {
                "type": "choice",
                "instructions": "?",
                "criteria": {"a": None, "b": None},
            },
            "s": {"type": "score", "instructions": "?", "criteria": ["low", "high"]},
        },
        "",
    )
    assert out["answers"]["n"]["noul"] == pytest.approx(0.7)
    assert out["answers"]["c"]["choice"] == "a"
    assert set(out["answers"]["s"]["legend"]) == {"0", "1"}
    assert set(out["answers"]["s"]["probabilities"]) == {"0", "1"}
    assert out["usage"] == {"input_tokens": 10, "output_tokens": 2}


def test_no_fetch_on_invalid_input():
    seen: list = []
    ev = evaluator_with(FakeClient(response=noul_body(), seen=seen))
    with pytest.raises(Exception, match="state: missing"):
        ev.evaluate("", {"q": {"type": "noul", "instructions": "?"}}, "")
    assert seen == []


def test_non_serializable_input_is_invalid_params_without_fetch():
    seen: list = []
    ev = evaluator_with(FakeClient(response=noul_body(), seen=seen))
    with pytest.raises(Exception) as excinfo:
        ev.evaluate({"k": {1, 2}}, {"q": {"type": "noul", "instructions": "?"}}, "")
    assert "[INVALID_PARAMS]" in str(excinfo.value)
    assert "not JSON-serializable" in str(excinfo.value)
    assert seen == []


def test_circular_and_deep_input_is_invalid_params_without_fetch():
    seen: list = []
    circular: dict = {}
    circular["self"] = circular
    ev = evaluator_with(FakeClient(response=noul_body(), seen=seen))
    with pytest.raises(Exception) as excinfo:
        ev.evaluate(circular, {"q": {"type": "noul", "instructions": "?"}}, "")
    assert "[INVALID_PARAMS]" in str(excinfo.value)
    assert seen == []


def test_nonfinite_input_is_invalid_params_without_fetch():
    seen: list = []
    ev = evaluator_with(FakeClient(response=noul_body(), seen=seen))
    with pytest.raises(Exception) as excinfo:
        ev.evaluate(
            {"k": float("nan")}, {"q": {"type": "noul", "instructions": "?"}}, ""
        )
    assert "[INVALID_PARAMS]" in str(excinfo.value)
    assert "non-finite" in str(excinfo.value)
    assert seen == []


def test_timeout_error_names_timeout_not_connection_refused():
    from typesafe_sdk import TypeSafeAPITimeoutError

    ev = evaluator_with(FakeClient(error=TypeSafeAPITimeoutError("boom")))
    with pytest.raises(Exception) as excinfo:
        ev.evaluate("x", {"q": {"type": "noul", "instructions": "?"}}, "")
    assert "[INTERNAL_ERROR]" in str(excinfo.value)
    assert "timed out" in str(excinfo.value)
    assert "before reaching" not in str(excinfo.value)


def test_transport_error_names_exception_class_not_body():
    from typesafe_sdk import TypeSafeAPIConnectionError

    ev = evaluator_with(FakeClient(error=TypeSafeAPIConnectionError("boom")))
    with pytest.raises(Exception) as excinfo:
        ev.evaluate("x", {"q": {"type": "noul", "instructions": "?"}}, "")
    text = str(excinfo.value)
    assert "[INTERNAL_ERROR]" in text
    assert "TypeSafeAPIConnectionError" in text
    assert "attempt failed" in text
    assert "quota may have been spent" in text
    assert "before reaching" not in text
    assert "boom" not in text


def test_upstream_calls_run_concurrently():
    """Two in-flight evaluations must overlap, not serialize.

    A rendezvous barrier inside the fake fails (BrokenBarrierError) if the
    second call cannot enter while the first is still inside — the exact
    regression the old process-wide lock would reintroduce.
    """
    import concurrent.futures
    import threading

    from tests.fakes import FakeClient as BaseFake

    barrier = threading.Barrier(2, timeout=10)

    class BlockingClient(BaseFake):
        def system_one(self, *, state, questions, model=None):
            barrier.wait()
            return self.response

    client = BlockingClient(response=noul_body())
    ev = Evaluator(client_factory=lambda: client)
    question = {"q": {"type": "noul", "instructions": "?"}}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(ev.evaluate, "x", question, "") for _ in range(2)]
        outs = [f.result(timeout=15) for f in futs]
    assert [o["model"] for o in outs] == ["jev-x", "jev-x"]


def _api_error(cls, status, body=None, **kw):
    return cls(status=status, body=body, headers=httpx.Headers({}), **kw)


def test_caller_fault_names_upstream_detail():
    from typesafe_sdk import TypeSafeUnprocessableEntityError

    err = _api_error(
        TypeSafeUnprocessableEntityError,
        422,
        {"detail": [{"loc": ["body", "questions", "s"], "msg": "bad level"}]},
    )
    ev = evaluator_with(FakeClient(error=err))
    with pytest.raises(Exception) as excinfo:
        ev.evaluate("x", {"q": {"type": "noul", "instructions": "?"}}, "")
    assert "[INVALID_PARAMS]" in str(excinfo.value)
    assert "upstream detail: questions.s: bad level" in str(excinfo.value)


def test_error_taxonomy():
    from typesafe_sdk import (
        TypeSafeAPIConnectionError,
        TypeSafeAPIError,
        TypeSafeAPIResponseValidationError,
        TypeSafeAuthenticationError,
        TypeSafeBadRequestError,
        TypeSafeInternalServerError,
        TypeSafeNotFoundError,
        TypeSafeRateLimitError,
    )

    cases = [
        (_api_error(TypeSafeAuthenticationError, 401), "INTERNAL_ERROR", "credentials"),
        (_api_error(TypeSafeRateLimitError, 429), "INTERNAL_ERROR", "throttled"),
        (_api_error(TypeSafeInternalServerError, 529), "INTERNAL_ERROR", "overloaded"),
        (
            _api_error(TypeSafeAPIError, 402),
            "INTERNAL_ERROR",
            "do not retry without fixing billing",
        ),
        (
            _api_error(TypeSafeAPIError, 409),
            "INTERNAL_ERROR",
            "do not retry",
        ),
        (
            _api_error(TypeSafeAPIError, 415),
            "INTERNAL_ERROR",
            "content encoding",
        ),
        (
            _api_error(TypeSafeAPIError, 413),
            "INVALID_PARAMS",
            "fix state/questions/model",
        ),
        (_api_error(TypeSafeNotFoundError, 404), "INTERNAL_ERROR", "endpoint"),
        (
            _api_error(TypeSafeBadRequestError, 400),
            "INVALID_PARAMS",
            "rejected the request",
        ),
        (_api_error(TypeSafeInternalServerError, 500), "INTERNAL_ERROR", "API error"),
        (
            TypeSafeAPIConnectionError("boom"),
            "INTERNAL_ERROR",
            "attempt failed",
        ),
        (
            _api_error(
                TypeSafeAPIResponseValidationError, 200, {}, field_path="answers.q.noul"
            ),
            "INTERNAL_ERROR",
            "malformed",
        ),
    ]
    for error, tag, fragment in cases:
        ev = evaluator_with(FakeClient(error=error))
        with pytest.raises(Exception) as excinfo:
            ev.evaluate("x", {"q": {"type": "noul", "instructions": "?"}}, "")
        assert f"[{tag}]" in str(excinfo.value), error
        assert fragment in str(excinfo.value), error


def test_list_models_shapes_and_validates():
    payload = types.SimpleNamespace(
        models=[
            {
                "name": "jev-latest",
                "description": "flagship",
                "release_date": "2026-01-01",
            },
            {"name": "jev-preview", "description": None, "release_date": ""},
        ]
    )
    ev = evaluator_with(FakeClient(models_payload=payload))
    out = ev.list_models()
    assert out == {
        "models": [
            {
                "name": "jev-latest",
                "description": "flagship",
                "release_date": "2026-01-01",
            },
            {"name": "jev-preview", "description": "", "release_date": ""},
        ]
    }
    bad = types.SimpleNamespace(models=[{"name": "  "}])
    with pytest.raises(Exception, match="malformed"):
        evaluator_with(FakeClient(models_payload=bad)).list_models()


def test_auth_errors_say_do_not_retry():
    from typesafe_sdk import (
        TypeSafeAuthenticationError,
        TypeSafePermissionDeniedError,
    )

    cases = [
        (_api_error(TypeSafeAuthenticationError, 401), "fixing credentials"),
        (_api_error(TypeSafePermissionDeniedError, 403), "fixing access"),
    ]
    for error, fragment in cases:
        ev = evaluator_with(FakeClient(error=error))
        with pytest.raises(Exception) as excinfo:
            ev.evaluate("x", {"q": {"type": "noul", "instructions": "?"}}, "")
        assert "[INTERNAL_ERROR]" in str(excinfo.value)
        assert fragment in str(excinfo.value)


def test_truncate_detail_totals_exactly_max_chars():
    from zev.service import _DETAIL_MAX, truncate_detail

    assert truncate_detail("a" * _DETAIL_MAX) == "a" * _DETAIL_MAX
    assert len(truncate_detail("a" * (_DETAIL_MAX + 50))) == _DETAIL_MAX
    assert truncate_detail("a" * (_DETAIL_MAX + 50)).endswith(".")
    assert len(list(truncate_detail("あ" * (_DETAIL_MAX + 50)))) == _DETAIL_MAX


def test_log_safe_strips_newlines():
    from zev.service import _log_safe

    assert "\n" not in _log_safe("a\nb\rc")
    assert _log_safe("ok") == "ok"


def test_or_empty_only_none_and_strings():
    from zev.service import _or_empty

    assert _or_empty(None) == ""
    assert _or_empty("x") == "x"
    assert _or_empty("") == ""
    assert _or_empty(False) is None
    assert _or_empty(0) is None
    assert _or_empty([]) is None
    assert _or_empty({}) is None
    assert _or_empty(True) is None


def test_shared_client_reused_and_closed(monkeypatch):
    import zev.service as svc

    created = []

    class FakeSDK:
        def __init__(self, **kw):
            created.append(kw)

        def close(self):
            created.append("closed")

    monkeypatch.setattr(svc, "TypeSafeClient", FakeSDK)
    svc.close_shared_client()
    first = svc._get_shared_client()
    second = svc._get_shared_client()
    assert first is second
    kwargs = [c for c in created if c != "closed"]
    assert len(kwargs) == 1
    import httpx2

    timeout = kwargs[0]["timeout"]
    assert isinstance(timeout, httpx2.Timeout)
    phases = (timeout.pool, timeout.connect, timeout.write, timeout.read)
    assert phases == (1.0, 5.0, 4.0, 10.0)
    assert sum(phases) <= svc.config.RETRY_TIMEOUT_S
    assert kwargs[0]["retry"].timeout == svc.config.RETRY_TIMEOUT_S
    svc.close_shared_client()
    assert created[-1] == "closed"
    assert svc._get_shared_client() is not first
    svc.close_shared_client()


def test_real_client_shared_pool_is_thread_safe():
    """One real SDK client must serve two threads concurrently.

    Uses httpx2.MockTransport with a rendezvous barrier: if the pool
    serialized requests, the second thread could not enter while the first
    is in-flight and the barrier would break. Verified against
    typesafe-sdk 0.7.5; re-run on every SDK/httpx2 bump.
    """
    import concurrent.futures
    import threading

    import httpx2
    from typesafe_sdk import TypeSafeClient

    barrier = threading.Barrier(2, timeout=10)

    def handler(request):
        barrier.wait(timeout=10)
        body = {
            "model": "jev-test",
            "answers": {"q": {"type": "noul", "noul": 0.5}},
            "usage": {"input_tokens": 1, "output_tokens": 0},
        }
        return httpx2.Response(200, json=body)

    client = TypeSafeClient(
        api_key=_MOCK_API_KEY, transport=httpx2.MockTransport(handler)
    )
    try:
        question = {"q": {"type": "noul", "instructions": "?"}}
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [
                pool.submit(client.system_one, state="x", questions=dict(question))
                for _ in range(2)
            ]
            outs = [f.result(timeout=15) for f in futs]
        assert [o.model for o in outs] == ["jev-test", "jev-test"]
    finally:
        client.close()


def _assert_key_refusal(text: str, secret: str | None = None) -> None:
    assert "[INTERNAL_ERROR]" in text
    assert "TYPESAFE_API_KEY" in text
    assert "do not retry" in text
    assert "before reaching" not in text
    assert "No API key" not in text
    assert "API key must" not in text
    if secret:
        assert secret not in text


def test_missing_or_invalid_api_key_is_not_retryable(monkeypatch):
    import zev.service as svc

    question = {"q": {"type": "noul", "instructions": "?"}}
    svc.close_shared_client()
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    try:
        with pytest.raises(Exception) as excinfo:
            Evaluator().evaluate("x", question, "")
        _assert_key_refusal(str(excinfo.value))
    finally:
        svc.close_shared_client()

    secret = _MOCK_API_KEY
    monkeypatch.setenv("TYPESAFE_API_KEY", secret)
    try:
        with pytest.raises(Exception) as excinfo:
            Evaluator().evaluate("x", question, "")
        _assert_key_refusal(str(excinfo.value), secret)
    finally:
        svc.close_shared_client()


def test_sdk_shape_error_is_invalid_params():
    from typesafe_sdk import TypeSafeError

    ev = evaluator_with(FakeClient(error=TypeSafeError("State is required.")))
    with pytest.raises(Exception) as excinfo:
        ev.evaluate("x", {"q": {"type": "noul", "instructions": "?"}}, "")
    text = str(excinfo.value)
    assert "[INVALID_PARAMS]" in text
    assert "question shape" in text
    assert "before reaching" not in text
    assert "State is required" not in text


def test_unencodable_body_is_invalid_params(monkeypatch):
    from typesafe_sdk import TypeSafeError

    message = "The request body could not be encoded as JSON"
    ev = evaluator_with(FakeClient(error=TypeSafeError(message)))
    with pytest.raises(Exception) as excinfo:
        ev.evaluate("x", {"q": {"type": "noul", "instructions": "?"}}, "")
    text = str(excinfo.value)
    assert "[INVALID_PARAMS]" in text
    assert "encodable JSON" in text
    assert "before reaching" not in text
    assert message not in text

    import zev.service as svc

    def nested(depth: int) -> dict:
        node: dict = {"leaf": "x"}
        for _ in range(depth):
            node = {"n": node}
        return node

    question = {"q": {"type": "noul", "instructions": "?"}}
    svc.close_shared_client()
    monkeypatch.setenv("TYPESAFE_API_KEY", _MOCK_API_KEY)
    try:
        with pytest.raises(Exception) as excinfo:
            Evaluator().evaluate(nested(120), question, "")
        deep = str(excinfo.value)
        assert "[INVALID_PARAMS]" in deep
        assert "exceeds 64 levels" in deep
        assert "encodable JSON" not in deep
        with pytest.raises(Exception) as excinfo:
            Evaluator().evaluate("\ud800", question, "")
        text = str(excinfo.value)
        assert "[INVALID_PARAMS]" in text
        assert "encodable JSON" in text
        assert "before reaching" not in text
        assert message not in text
        assert "\ud800" not in text
    finally:
        svc.close_shared_client()


def test_omitted_model_is_jev_latest_not_the_env_default(monkeypatch):
    """An empty model is the published jev-latest, not TYPESAFE_DEFAULT_MODEL."""
    import json

    import httpx2
    from typesafe_sdk import TypeSafeClient
    from typesafe_sdk.constants import DEFAULT_MODEL

    monkeypatch.setenv("TYPESAFE_DEFAULT_MODEL", "jev-preview")
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx2.Response(
            200,
            json={
                "model": "jev-1.13.0",
                "answers": {"q": {"type": "noul", "noul": 0.5}},
                "usage": {"input_tokens": 1, "output_tokens": 0},
            },
        )

    client = TypeSafeClient(
        api_key=_MOCK_API_KEY,
        transport=httpx2.MockTransport(handler),
    )
    try:
        out = Evaluator(client_factory=lambda: client).evaluate(
            "x", {"q": {"type": "noul", "instructions": "?"}}, ""
        )
    finally:
        client.close()
    assert seen["body"]["model"] == DEFAULT_MODEL == "jev-latest"
    assert out["model"] == "jev-1.13.0"


def _png_b64(payload: bytes = b"") -> str:
    import base64

    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + payload).decode("ascii")


def _jpeg_b64() -> str:
    import base64

    return base64.b64encode(b"\xff\xd8\xff\x00").decode("ascii")


def _apng_b64() -> str:
    chunk = (8).to_bytes(4, "big") + b"acTL" + b"\x00" * 12
    return _png_b64(chunk)


def test_box_without_an_image_is_rejected_before_fetch():
    seen: list = []
    ev = evaluator_with(FakeClient(response=noul_body(), seen=seen))
    with pytest.raises(Exception, match="need an image"):
        ev.evaluate("x", {"mug": {"type": "box", "instructions": "the mug"}}, "")
    assert seen == []


def test_images_send_the_danger_zone_header_and_skip_the_text_budget():
    from typesafe_sdk import Image

    from zev import config

    seen: list = []
    box = {
        "model": "jev-1.14.0",
        "answers": {
            "mug": {
                "type": "box",
                "box": {"top": 0.1, "bottom": 0.2, "left": 0.3, "right": 0.4},
                "confidence": None,
            }
        },
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }
    ev = evaluator_with(FakeClient(response=noul_body(), seen=seen))
    question = {"q": {"type": "noul", "instructions": "Is the subject in photo?"}}
    asset = {"photo": {"format": "png", "data_base64": _png_b64()}}
    ev.evaluate("see photo", question, "", False, asset)
    assert seen[0]["model"] == "jev-latest"
    assert seen[0]["extra_headers"] == {config.IMAGES_HEADER: "true"}
    assert isinstance(seen[0]["assets"]["photo"], Image)
    seen.clear()

    ev.evaluate("see photo", question, "", True, asset)
    assert seen[0]["extra_headers"] == {
        config.LONG_CONTEXT_HEADER: "true",
        config.IMAGES_HEADER: "true",
    }
    seen.clear()

    # Base64 larger than the 64k-token text cap must not be counted as text.
    bulky = {"photo": {"format": "png", "data_base64": _png_b64(b"\x00" * 200_000)}}
    ev.evaluate("see photo", question, "", False, bulky)
    assert "extra_headers" in seen[-1]

    ev = evaluator_with(FakeClient(response=box, seen=seen))
    out = ev.evaluate(
        {"note": "kitchen"},
        {"mug": {"type": "box", "instructions": "the mug in kitchen"}},
        "jev-preview",
        False,
        {"kitchen": {"format": "jpeg", "data_base64": _jpeg_b64(), "type": "image"}},
    )
    assert out["answers"]["mug"]["confidence"] is None
    assert out["answers"]["mug"]["box"]["left"] == 0.3
    assert seen[-1]["model"] == "jev-preview"

    seen.clear()
    ev = evaluator_with(FakeClient(response=box, seen=seen))
    with pytest.raises(Exception, match="jev-preview or jev-1.14.0"):
        ev.evaluate(
            "kitchen",
            {"mug": {"type": "box", "instructions": "the mug in kitchen"}},
            "",
            False,
            {"kitchen": {"format": "jpeg", "data_base64": _jpeg_b64()}},
        )
    assert seen == []


def test_image_assets_are_rejected_before_fetch():
    from zev import config

    seen: list = []
    ev = evaluator_with(FakeClient(response=noul_body(), seen=seen))
    question = {"q": {"type": "noul", "instructions": "?"}}

    def reject(assets, match):
        seen.clear()
        with pytest.raises(Exception, match=match):
            ev.evaluate("photo", question, "", False, assets)
        assert seen == []

    reject({}, "non-empty object")
    reject({"photo": "nope"}, "format and data_base64")
    reject({"photo": {"format": "gif", "data_base64": _png_b64()}}, "png, jpg, or jpeg")
    reject(
        {"photo": {"format": "png", "data_base64": _png_b64(), "part": "file"}},
        "no file parts",
    )
    reject(
        {"photo": {"format": "png", "type": "video", "data_base64": _png_b64()}},
        'type must be "image"',
    )
    data_url = "data:image/png;base64," + _png_b64()
    reject(
        {"photo": {"format": "png", "data_base64": data_url}},
        "not a data: URL",
    )
    reject(
        {"photo": {"format": "png", "data_base64": _png_b64() + "\n"}},
        "whitespace",
    )
    reject(
        {"photo": {"format": "jpeg", "data_base64": _png_b64()}},
        "do not match format",
    )
    reject({"  ": {"format": "png", "data_base64": _png_b64()}}, "non-blank")
    reject(
        {"x" * 1025: {"format": "png", "data_base64": _png_b64()}},
        "longer than 1024",
    )
    reject(
        {"unused": {"format": "png", "data_base64": _png_b64()}},
        "not referenced",
    )
    # The reference is an object key here, which the API does not replace.
    seen.clear()
    with pytest.raises(Exception, match="not referenced"):
        ev.evaluate(
            {"photo": "x"},
            question,
            "",
            False,
            {"photo": {"format": "png", "data_base64": _png_b64()}},
        )
    assert seen == []
    reject(
        {"shot": {"format": "png", "data_base64": _apng_b64()}},
        "animated PNG",
    )

    config_image_cap = config.MAX_IMAGE_BYTES
    config.MAX_IMAGE_BYTES = 4
    try:
        reject(
            {"photo": {"format": "png", "data_base64": _png_b64()}},
            "larger than 4 bytes",
        )
    finally:
        config.MAX_IMAGE_BYTES = config_image_cap


def test_long_context_header_and_budget():
    from zev import config

    seen: list = []
    ev = evaluator_with(FakeClient(response=noul_body(), seen=seen))
    question = {"q": {"type": "noul", "instructions": "?"}}
    ev.evaluate("x", question, "", False)
    assert "extra_headers" not in seen[0]
    seen.clear()
    ev.evaluate("x", question, "", True)
    assert seen[0]["extra_headers"] == {config.LONG_CONTEXT_HEADER: "true"}
    huge = "x" * (config.BUDGET_CHARS + 10)
    with pytest.raises(Exception, match="64k-token request budget"):
        ev.evaluate(huge, question, "", False)
    ev.evaluate(huge, question, "", True)
    with pytest.raises(Exception, match="must be a boolean"):
        ev.evaluate("x", question, "", None)


def test_nesting_limit_matches_the_api_rule():
    def nest(levels: int) -> dict:
        node: dict = {"leaf": "x"}
        for _ in range(levels - 1):
            node = {"n": node}
        return node

    ev = evaluator_with(FakeClient(response=noul_body()))
    question = {"q": {"type": "noul", "instructions": "?"}}
    ev.evaluate(nest(64), question, "")
    with pytest.raises(Exception, match="exceeds 64 levels"):
        ev.evaluate(nest(65), question, "")
    deep_criteria = {
        "q": {
            "type": "noul",
            "instructions": "?",
            "criteria": {"true": nest(65), "false": "no"},
        }
    }
    with pytest.raises(Exception, match="criteria nesting exceeds 64"):
        ev.evaluate("x", deep_criteria, "")


def test_compression_is_zstd_only_for_the_official_api(monkeypatch):
    from zev.service import _compression_for_base_url

    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    assert _compression_for_base_url() == "zstd"
    monkeypatch.setenv("TYPESAFE_BASE_URL", "https://api.typesafe.ai/")
    assert _compression_for_base_url() == "zstd"
    monkeypatch.setenv("TYPESAFE_BASE_URL", "https://openrouter.ai/api")
    assert _compression_for_base_url() is False


def test_non_key_config_error_stays_pre_request():
    from typesafe_sdk import TypeSafeError

    ev = evaluator_with(
        FakeClient(error=TypeSafeError("timeout must be a positive, finite number."))
    )
    with pytest.raises(Exception) as excinfo:
        ev.evaluate("x", {"q": {"type": "noul", "instructions": "?"}}, "")
    text = str(excinfo.value)
    assert "[INTERNAL_ERROR]" in text
    assert "before reaching" in text
    assert "TypeSafeError" in text
    assert "do not retry" not in text
    assert "timeout must" not in text
