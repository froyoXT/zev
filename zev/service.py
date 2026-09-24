"""Request pipeline: validate → budget → fetch (SDK) → shape.

Validation runs entirely before any network call so invalid requests never
spend quota. Error messages are part of the wire contract (tests assert
substrings) — do not reword them. Unknown top-level question keys pass
through untouched (API forward-compat escape hatch).

All HTTP transport, auth, retries, and response typing are delegated to
the official ``typesafe-sdk``. This module only maps SDK exceptions to the
tagged ``[INVALID_PARAMS]`` / ``[INTERNAL_ERROR]`` taxonomy:

- caller fault (``400``, ``413``, ``422``) → INVALID_PARAMS
- ``401`` (bad key), ``403`` (access denied), and ``402`` (billing) → do not retry
- any other ``4xx`` → do not retry by rewriting the question
- ``408/429`` (throttle), ``529`` (overloaded), other ``5xx``,
  ``404/405`` (endpoint), transport, malformed upstream at 200 → INTERNAL_ERROR
- a body the SDK cannot encode (deep nesting, a lone surrogate) → INVALID_PARAMS
"""

import base64
import contextlib
import itertools
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager
from typing import Any, Literal

import httpx2
from typesafe_sdk import (
    Image,
    RetryPolicy,
    TypeSafeAPIConnectionError,
    TypeSafeAPIError,
    TypeSafeAPIResponseValidationError,
    TypeSafeAPITimeoutError,
    TypeSafeClient,
    TypeSafeError,
)
from typesafe_sdk.constants import DEFAULT_BASE_URL, DEFAULT_MODEL

from . import config
from .budgets import check_budget, check_state_budget
from .errors import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    McpError,
    fail,
    fail_list_models,
    fail_system_one,
)
from .sanitize import sanitize_qid

logger = logging.getLogger("zev")

_DETAIL_MAX = 200

# Process-wide call counter so concurrent calls are distinguishable in
# logs. Guarded by a lock so ids stay unique on free-threaded builds
# (itertools.count next() is GIL-atomic only); ids are for correlation
# only and never exposed to clients.
_call_ids = itertools.count(1)
_call_id_lock = threading.Lock()


def _next_call_id() -> int:
    with _call_id_lock:
        return next(_call_ids)


# ---------------------------------------------------------------------------
# Pre-spend validation (wire contract — do not reword messages)
# ---------------------------------------------------------------------------


def validate_state(state: Any) -> None:
    ok = False
    if isinstance(state, str):
        ok = bool(state.strip())
    elif isinstance(state, dict):
        ok = bool(state)
    elif isinstance(state, list):
        ok = bool(state)
    if not ok:
        raise fail_system_one(
            INVALID_PARAMS,
            "state: missing or not a non-empty string|object|array",
            "bad-state",
        )


def validate_questions(questions: Any) -> dict[str, Any]:
    if not isinstance(questions, dict) or not questions:
        raise fail_system_one(
            INVALID_PARAMS,
            "questions must be a non-empty object of id -> question",
            "bad-questions-shape",
        )
    for raw_id, question in questions.items():
        _validate_one_question(raw_id, question)
    return questions


def validate_long_context(long_context: Any) -> bool:
    """False is the models-page default. Only an explicit true opts in.

    An omitted argument arrives as False. Null is a caller bug, same as an
    explicit null model: substituting the default would hide a bad call.
    """
    if long_context is False:
        return False
    if long_context is True:
        return True
    raise fail_system_one(
        INVALID_PARAMS, "long_context: must be a boolean", "bad-long-context"
    )


def validate_model(model: Any) -> str:
    # A missing key takes the "" default at the MCP layer, so an explicit
    # null is a type error here — and, like every pre-spend rejection, costs
    # no quota. "" means "no override" (SDK default); a whitespace-only
    # string is rejected rather than silently defaulted, since an explicit
    # blank is almost certainly a caller bug and silently substituting
    # jev-latest could misroute tuned thresholds.
    if not isinstance(model, str):
        raise fail_system_one(
            INVALID_PARAMS, "model: must be a string", "bad-model-type"
        )
    if model == "":
        return ""
    cleaned = model.strip()
    if not cleaned:
        raise fail_system_one(
            INVALID_PARAMS, "model: must be a non-blank string", "bad-model-blank"
        )
    if len(cleaned) > config.MAX_MODEL_LEN:
        raise fail_system_one(INVALID_PARAMS, "model: id too long", "bad-model")
    return cleaned


def _validate_one_question(raw_id: Any, question: Any) -> None:
    if not isinstance(raw_id, str) or not sanitize_qid(raw_id):
        raise fail_system_one(
            INVALID_PARAMS, "question ids must be non-blank strings", "blank-qid"
        )
    if len(raw_id) > config.MAX_QID_LEN:
        raise fail_system_one(
            INVALID_PARAMS,
            f"question id too long (>{config.MAX_QID_LEN})",
            f"long-qid id={sanitize_qid(raw_id)}",
        )
    qid = sanitize_qid(raw_id)
    if not isinstance(question, dict):
        raise fail_system_one(
            INVALID_PARAMS,
            f"question '{qid}' must be an object",
            f"bad-question id={qid}",
        )
    qtype = question.get("type", "")
    if qtype == "box":
        # SDK 0.7.5: instructions are optional and Box has no criteria.
        # The image and the jev-1.14 model are checked once assets arrive.
        _validate_box(qid, question)
        return
    if qtype not in config.QUESTION_TYPES:
        want = ", ".join(f"'{t}'" for t in config.QUESTION_TYPES)
        raise fail_system_one(
            INVALID_PARAMS,
            f"question '{qid}': type must be one of [{want}]",
            f"bad-type id={qid}",
        )
    instructions = question.get("instructions")
    criteria = question.get("criteria")
    if qtype == "choice":
        # typesafe-sdk 0.7.5 marks choice instructions NotRequired. A value
        # that is present still has to be non-empty. The HTTP prose page
        # marks them required; the SDK is what this server sends.
        _validate_choice(qid, criteria)
        if instructions is not None:
            _require_instructions(qid, instructions)
    elif qtype == "score":
        _validate_score(qid, criteria)
        if instructions is not None:
            _require_instructions(qid, instructions)
    else:
        # typesafe-sdk 0.7.5: a noul may omit instructions when criteria
        # describes an outcome. Both absent is rejected before any request.
        _validate_noul(qid, criteria)
        if instructions is None and not _noul_describes_outcome(criteria):
            raise fail_system_one(
                INVALID_PARAMS,
                f"question '{qid}': noul needs instructions or a described "
                "true/false outcome",
                f"bad-noul id={qid}",
            )
        if instructions is not None:
            _require_instructions(qid, instructions)


def _validate_box(qid: str, question: Mapping[str, Any]) -> None:
    if "criteria" in question:
        raise fail_system_one(
            INVALID_PARAMS,
            f"question '{qid}': box takes no criteria",
            f"bad-box id={qid}",
        )
    instructions = question.get("instructions")
    if instructions is not None:
        _require_instructions(qid, instructions)


def _prepare_assets(
    state: Any,
    questions: Mapping[str, Any],
    model: str,
    assets: Any,
) -> dict[str, Image] | None:
    """Turn MCP base64 assets into SDK Image objects, or None when omitted.

    The text char budget must not see these bytes: a real image is larger
    than the 64k-token text cap. Limits here are the published byte and
    reference caps. Width, height, and image-token count stay with the API;
    there is no published image-token estimator.
    """
    has_box = any(
        isinstance(question, dict) and question.get("type") == "box"
        for question in questions.values()
    )
    if assets is None:
        if has_box:
            raise fail_system_one(
                INVALID_PARAMS,
                "box questions need an image in assets",
                "box-needs-image",
            )
        return None
    if not isinstance(assets, dict) or not assets:
        raise fail_system_one(
            INVALID_PARAMS,
            "assets must be a non-empty object of reference -> image",
            "bad-assets",
        )
    _reject_asset_refs(assets)
    images: dict[str, Image] = {}
    total = 0
    for name, spec in assets.items():
        raw = _decode_asset(name, spec)
        total += len(raw)
        if total > config.MAX_IMAGES_BYTES:
            raise fail_system_one(
                INVALID_PARAMS,
                f"images together are larger than {config.MAX_IMAGES_BYTES} bytes",
                "bad-asset-total",
            )
        try:
            images[name] = Image(raw)
        except TypeSafeError as exc:
            raise fail_system_one(
                INVALID_PARAMS,
                f"asset '{_asset_label(name)}': image bytes are not usable",
                f"bad-asset name={_asset_label(name)}",
            ) from exc
    for name in images:
        if not _asset_is_referenced(name, state, questions):
            label = _asset_label(name)
            raise fail_system_one(
                INVALID_PARAMS,
                f"asset '{label}' is not referenced; place the key inside a "
                "string in state, instructions, or criteria",
                f"asset-unreferenced name={label}",
            )
    if has_box and not _box_model_ok(model or DEFAULT_MODEL):
        raise fail_system_one(
            INVALID_PARAMS,
            "box questions need jev-preview or jev-1.14.0; jev-latest is "
            "jev-1.13.0 and does not answer box",
            "box-model",
        )
    return images


def _box_model_ok(model: str) -> bool:
    """Box is Jev 1.14 only. jev-latest currently selects jev-1.13.0."""
    return model == "jev-preview" or model.startswith("jev-1.14")


def _reject_asset_refs(assets: Mapping[Any, Any]) -> None:
    total = 0
    for name in assets:
        if not isinstance(name, str) or not name.strip():
            raise fail_system_one(
                INVALID_PARAMS,
                "asset reference must be a non-blank string",
                "bad-asset-ref",
            )
        size = len(name.encode("utf-8"))
        if size > config.MAX_ASSET_REF_BYTES:
            raise fail_system_one(
                INVALID_PARAMS,
                f"asset reference longer than {config.MAX_ASSET_REF_BYTES} UTF-8 bytes",
                "bad-asset-ref",
            )
        total += size
    if total > config.MAX_ASSET_REFS_BYTES:
        raise fail_system_one(
            INVALID_PARAMS,
            "asset references together exceed "
            f"{config.MAX_ASSET_REFS_BYTES} UTF-8 bytes",
            "bad-asset-refs",
        )


def _decode_asset(name: str, spec: Any) -> bytes:
    label = _asset_label(name)
    if not isinstance(spec, dict):
        raise fail_system_one(
            INVALID_PARAMS,
            f"asset '{label}': must be an object with format and data_base64",
            f"bad-asset name={label}",
        )
    if "part" in spec:
        raise fail_system_one(
            INVALID_PARAMS,
            f"asset '{label}': send data_base64; this server has no file parts",
            f"bad-asset name={label}",
        )
    kind = spec.get("type", "image")
    if kind != "image":
        raise fail_system_one(
            INVALID_PARAMS,
            f"asset '{label}': type must be \"image\"",
            f"bad-asset name={label}",
        )
    image_format = spec.get("format")
    if image_format not in config.IMAGE_FORMATS:
        raise fail_system_one(
            INVALID_PARAMS,
            f"asset '{label}': format must be png, jpg, or jpeg",
            f"bad-asset name={label}",
        )
    encoded = spec.get("data_base64")
    if not isinstance(encoded, str) or not encoded:
        raise fail_system_one(
            INVALID_PARAMS,
            f"asset '{label}': data_base64 must be standard base64",
            f"bad-asset name={label}",
        )
    if encoded.startswith("data:") or "base64," in encoded[:80]:
        raise fail_system_one(
            INVALID_PARAMS,
            f"asset '{label}': data_base64 must be the raw image, not a data: URL",
            f"bad-asset name={label}",
        )
    if any(ch.isspace() for ch in encoded):
        raise fail_system_one(
            INVALID_PARAMS,
            f"asset '{label}': data_base64 must not contain whitespace",
            f"bad-asset name={label}",
        )
    try:
        raw = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise fail_system_one(
            INVALID_PARAMS,
            f"asset '{label}': data_base64 must be standard base64",
            f"bad-asset name={label}",
        ) from exc
    if not raw:
        raise fail_system_one(
            INVALID_PARAMS,
            f"asset '{label}': data_base64 must be standard base64",
            f"bad-asset name={label}",
        )
    if len(raw) > config.MAX_IMAGE_BYTES:
        raise fail_system_one(
            INVALID_PARAMS,
            f"asset '{label}': image is larger than {config.MAX_IMAGE_BYTES} bytes",
            f"bad-asset name={label}",
        )
    detected = _image_kind(raw)
    expected = "png" if image_format == "png" else "jpeg"
    if detected is None or detected != expected:
        detail = (
            "image bytes must be PNG or JPEG"
            if detected is None
            else "image bytes do not match format"
        )
        raise fail_system_one(
            INVALID_PARAMS,
            f"asset '{label}': {detail}",
            f"bad-asset name={label}",
        )
    if detected == "png" and _is_animated_png(raw):
        raise fail_system_one(
            INVALID_PARAMS,
            f"asset '{label}': animated PNG is not accepted",
            f"bad-asset name={label}",
        )
    return raw


def _image_kind(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    return None


def _is_animated_png(data: bytes) -> bool:
    """True when a PNG contains an acTL chunk (APNG). Stills have none."""
    offset = 8
    limit = len(data)
    while offset + 8 <= limit:
        length = int.from_bytes(data[offset : offset + 4], "big")
        kind = data[offset + 4 : offset + 8]
        if kind == b"acTL":
            return True
        if kind == b"IEND":
            return False
        offset += 12 + length
    return False


def _asset_is_referenced(name: str, state: Any, questions: Mapping[str, Any]) -> bool:
    """True when name appears in a string value. Object keys do not count."""
    if any(name in text for text in _iter_strings(state)):
        return True
    for question in questions.values():
        if not isinstance(question, dict):
            continue
        for field in ("instructions", "criteria"):
            if any(name in text for text in _iter_strings(question.get(field))):
                return True
    return False


def _iter_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
        return
    if isinstance(value, dict):
        for item in value.values():
            yield from _iter_strings(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_strings(item)


def _asset_label(name: str) -> str:
    cleaned = " ".join(name.split())
    if len(cleaned) > 80:
        return cleaned[:79] + "."
    return cleaned


def _require_instructions(qid: str, instructions: Any) -> None:
    if not _is_non_empty_entry(instructions):
        raise fail_system_one(
            INVALID_PARAMS,
            f"question '{qid}': instructions must be a non-empty string|object|array",
            f"bad-instructions id={qid}",
        )


def _noul_describes_outcome(criteria: Any) -> bool:
    """True when criteria carries a non-null true or false description.

    Matches ``normalize_questions`` in typesafe-sdk 0.7.5: ``instructions is
    None`` is legal only when some criteria value is not None.
    """
    return isinstance(criteria, dict) and any(
        value is not None for value in criteria.values()
    )


def _is_non_empty_entry(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return isinstance(value, (dict, list)) and bool(value)


def _validate_choice(qid: str, criteria: Any) -> None:
    max_options = config.MAX_CHOICE_OPTIONS
    if not isinstance(criteria, dict) or not criteria or len(criteria) > max_options:
        raise fail_system_one(
            INVALID_PARAMS,
            f"question '{qid}': choice criteria must be a non-empty map "
            f"of <={max_options} options",
            f"choice-criteria id={qid}",
        )
    # Note: JSON object keys are always strings; blankness is still checked.
    # Parenthesized deliberately: `and` binds tighter than `or`, and this
    # predicate must read as "bad name, or (bad value and not null)".
    bad = any(
        (not isinstance(k, str) or not k.strip())
        or (not isinstance(v, (str, dict, list)) and v is not None)
        for k, v in criteria.items()
    )
    if bad:
        raise fail_system_one(
            INVALID_PARAMS,
            f"question '{qid}': choice options need non-blank names and "
            "str|object|array|null values",
            f"choice-values id={qid}",
        )


def _validate_score(qid: str, criteria: Any) -> None:
    lo, hi = config.MIN_SCORE_LEVELS, config.MAX_SCORE_LEVELS
    if not isinstance(criteria, list) or not (lo <= len(criteria) <= hi):
        raise fail_system_one(
            INVALID_PARAMS,
            f"question '{qid}': score criteria must be a list of {lo}-{hi} levels",
            f"score-levels id={qid}",
        )
    # Note: empty objects/arrays are accepted as levels (only strings are
    # checked for blankness); null/numbers/bools are not.
    bad = any(
        (isinstance(v, str) and not v.strip()) or not isinstance(v, (str, dict, list))
        for v in criteria
    )
    if bad:
        raise fail_system_one(
            INVALID_PARAMS,
            f"question '{qid}': score levels must be non-blank str|object|array",
            f"score-levels id={qid}",
        )


def _validate_noul(qid: str, criteria: Any) -> None:
    if criteria is None:
        return
    if not isinstance(criteria, dict):
        raise fail_system_one(
            INVALID_PARAMS,
            f"question '{qid}': noul criteria keys must be only true/false",
            f"noul-criteria id={qid}",
        )
    if any(k != "true" and k != "false" for k in criteria):
        raise fail_system_one(
            INVALID_PARAMS,
            f"question '{qid}': noul criteria keys must be only true/false",
            f"noul-criteria id={qid}",
        )
    bad = any(
        not isinstance(v, (str, dict, list)) and v is not None
        for v in criteria.values()
    )
    if bad:
        raise fail_system_one(
            INVALID_PARAMS,
            f"question '{qid}': noul criteria values must be str|object|array|null",
            f"noul-values id={qid}",
        )


# ---------------------------------------------------------------------------
# Evaluator — validate → budget → fetch (SDK) → shape
# ---------------------------------------------------------------------------


# Process-wide SDK client: one connection pool for the server's lifetime
# instead of a TLS+TCP handshake per call. Created lazily (no import-time
# I/O, no key required to import this module) and closed once at shutdown
# via close_shared_client(). `_create_lock` guards construction only.
# Upstream calls are NOT serialized: concurrent calls share the pool.
# Thread-safety verified against typesafe-sdk 0.7.5 + httpx2 (the 0.7.3
# note was httpx2 2.13.1). httpx2's sync Client pool multiplexes concurrent
# threads; see test_real_client_shared_pool_is_thread_safe. Re-verify on
# every typesafe-sdk/httpx2 bump — a pool that serializes would queue
# parallel MCP tool calls outside every timeout budget (a queue wait is
# covered by neither the SDK retry budget, the server deadline, nor the
# host timeout).
_create_lock = threading.Lock()
_shared_client: TypeSafeClient | None = None


def _http_timeout() -> httpx2.Timeout:
    """Phase timeouts whose sum stays inside the retry budget.

    A float timeout is copied onto pool, connect, write, and read, and
    those waits run one after another. The retry policy does not cancel
    the attempt that is already running, so the four limits are set
    explicitly and their sum is ``RETRY_TIMEOUT_S``.
    """
    timeout = httpx2.Timeout(
        connect=config.HTTP_CONNECT_TIMEOUT_S,
        read=config.HTTP_READ_TIMEOUT_S,
        write=config.HTTP_WRITE_TIMEOUT_S,
        pool=config.HTTP_POOL_TIMEOUT_S,
    )
    raw_phases = (timeout.pool, timeout.connect, timeout.write, timeout.read)
    phases: list[float] = []
    for phase in raw_phases:
        if phase is None or not math.isfinite(phase) or phase <= 0:
            raise RuntimeError("HTTP phase timeouts must be positive and finite")
        phases.append(phase)
    if sum(phases) > config.RETRY_TIMEOUT_S:
        raise RuntimeError(
            "HTTP phase timeouts sum past the retry budget; "
            "one attempt would outlive RETRY_TIMEOUT_S"
        )
    return timeout


def _compression_for_base_url() -> Literal["zstd", False]:
    """zstd on the official API; uncompressed on any other base URL.

    typesafe-sdk 0.7.5 compresses bodies of 1 KiB or more when zstd is
    installed. The official API accepts that encoding. The changelog says
    non-official APIs may not, and a 415 there is not a bad question.
    ``TYPESAFE_BASE_URL`` is the only way this server retargets the host.
    """
    raw = os.environ.get("TYPESAFE_BASE_URL", "").strip().rstrip("/")
    official = DEFAULT_BASE_URL.strip().rstrip("/")
    if not raw or raw == official:
        return "zstd"
    return False


def _get_shared_client() -> TypeSafeClient:
    global _shared_client
    if _shared_client is None:
        with _create_lock:
            if _shared_client is None:
                _shared_client = TypeSafeClient(
                    retry=RetryPolicy(timeout=config.RETRY_TIMEOUT_S),
                    timeout=_http_timeout(),
                    compression=_compression_for_base_url(),
                )
    return _shared_client


def close_shared_client() -> None:
    """Drop the shared client (shutdown path; tests use it for isolation)."""
    global _shared_client
    with _create_lock:
        client, _shared_client = _shared_client, None
    if client is not None:
        client.close()


@contextlib.contextmanager
def _shared_session() -> Iterator[TypeSafeClient]:
    """Yield the shared client.

    No lock is held across the yield: the client is shared concurrently and
    httpx multiplexes the pool. Calls that never touch the network
    (validation, ping, tools/list) never needed the lock either.
    """
    yield _get_shared_client()


def _default_client_factory() -> AbstractContextManager:
    """Create the production SDK session.

    ``RetryPolicy(timeout=20.0)`` keeps every other SDK default
    (``max_retries=2``, backoff ``0.5s`` doubling to ``5.0s`` with ``0.25``
    jitter, retried statuses ``{408, 429, 500..=599}``, connection/timeout
    retries, ``Retry-After`` honored) while holding the total retry budget
    inside ``HOST_TOOL_TIMEOUT_S``.
    """
    return _shared_session()


class Evaluator:
    """Validate-then-fetch pipeline for ``system_one`` calls.

    ``client_factory`` is a zero-arg callable returning a context manager
    yielding an object with ``system_one(state, questions, model)`` and
    ``models.list()`` (the SDK client shape). Tests inject fakes; production
    uses the official SDK client.
    """

    def __init__(
        self,
        client_factory: Callable[[], AbstractContextManager] | None = None,
    ) -> None:
        self._factory = client_factory or _default_client_factory

    def evaluate(
        self,
        state: Any,
        questions: Any,
        model: Any,
        long_context: Any = False,
        assets: Any = None,
    ) -> dict[str, Any]:
        started = time.monotonic()
        call = _next_call_id()
        n = len(questions) if isinstance(questions, dict) else 0
        try:
            validate_state(state)
            questions_map = validate_questions(questions)
            model_str = validate_model(model)
            use_long_context = validate_long_context(long_context)
            images = _prepare_assets(state, questions_map, model_str, assets)
            _check_budgets(
                state,
                questions,
                questions_map,
                model_str,
                long_context=use_long_context,
            )
            headers: dict[str, str] = {}
            if use_long_context:
                headers[config.LONG_CONTEXT_HEADER] = "true"
            if images:
                headers[config.IMAGES_HEADER] = "true"
            body = self._fetch(
                state,
                questions_map,
                model_str,
                config.TOOL_NAME,
                extra_headers=headers or None,
                assets=images,
            )
            out = shape_response(questions_map, body)
        except McpError as exc:
            _log_fail(config.TOOL_NAME, exc, started, n, call)
            raise
        logger.info(
            "system_one ok call=%d questions=%d model=%s duration_ms=%.0f",
            call,
            n,
            _log_safe(out["model"]),
            (time.monotonic() - started) * 1000,
        )
        return out

    def list_models(self) -> dict[str, Any]:
        started = time.monotonic()
        call = _next_call_id()
        try:
            out = shape_models(self._fetch_models())
        except McpError as exc:
            _log_fail(config.LIST_MODELS_TOOL, exc, started, 0, call)
            raise
        logger.info(
            "list_models ok call=%d models=%d duration_ms=%.0f",
            call,
            len(out["models"]),
            (time.monotonic() - started) * 1000,
        )
        return out

    # -- fetching ------------------------------------------------------

    def _fetch(
        self,
        state: Any,
        questions: Mapping[str, Any],
        model: str,
        tool: str,
        extra_headers: Mapping[str, str] | None = None,
        assets: Mapping[str, Image] | None = None,
    ) -> Any:
        try:
            with self._factory() as client:
                # "" is the published default. Send that name explicitly so
                # TYPESAFE_DEFAULT_MODEL cannot retarget an omitted model.
                # Callers who want another model pass it on the tool call.
                # extra_headers and assets are omitted when empty so test
                # fakes that only accept state/questions/model keep working.
                # The SDK turns each Image into a multipart part and the
                # asset key is the reference the API substitutes in strings.
                call: dict[str, Any] = {
                    "state": state,
                    "questions": dict(questions),
                    "model": model or DEFAULT_MODEL,
                }
                if extra_headers:
                    call["extra_headers"] = dict(extra_headers)
                if assets:
                    call["assets"] = dict(assets)
                return client.system_one(**call)
        except McpError:
            raise
        except Exception as exc:  # noqa: BLE001 — mapped below, never leaks raw
            raise _map_fetch_error(exc, tool) from exc

    def _fetch_models(self) -> Any:
        tool = config.LIST_MODELS_TOOL
        try:
            with self._factory() as client:
                return client.models.list()
        except McpError:
            raise
        except Exception as exc:  # noqa: BLE001 — mapped below, never leaks raw
            raise _map_fetch_error(exc, tool) from exc


# ---------------------------------------------------------------------------
# SDK exception → tagged taxonomy
# ---------------------------------------------------------------------------


def _check_budgets(
    state: Any,
    questions: Any,
    questions_map: dict[str, Any],
    model_str: str,
    *,
    long_context: bool = False,
) -> None:
    # Budget guards measure with json.dump, which raises TypeError on
    # non-JSON-serializable values, ValueError on circular structures, and
    # RecursionError on deeply nested ones (all reachable only via direct
    # Python use — the MCP wire is always JSON). That is caller fault, not
    # an upstream failure, so it maps to INVALID_PARAMS, not INTERNAL_ERROR.
    # Nesting is rejected first so a 64-deep payload never reaches json or
    # the API's 400.
    try:
        _reject_nonfinite(state, questions, model_str)
        _reject_nesting(state, questions_map)
        if long_context:
            request_cap = config.LONG_CONTEXT_BUDGET_CHARS
            question_cap = config.LONG_CONTEXT_BUDGET_CHARS
        else:
            request_cap = config.BUDGET_CHARS
            question_cap = config.STATE_BUDGET_CHARS
        check_budget(state, questions, model_str, budget_chars=request_cap)
        check_state_budget(state, questions_map, budget_chars=question_cap)
    except McpError:
        raise
    except (TypeError, ValueError, RecursionError) as exc:
        raise fail_system_one(
            INVALID_PARAMS,
            "state/questions/model: not JSON-serializable; send JSON values only",
            f"bad-serializable {type(exc).__name__}",
        ) from exc


def _nesting_exceeds(value: Any, limit: int) -> bool:
    """True when objects/arrays nest deeper than ``limit`` levels.

    The root container is level 1. Cycles are skipped; ``json.dump`` reports
    those as ``ValueError``. Tuples count because ``json.dump`` emits them
    as arrays.
    """
    seen: set[int] = set()
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        node, depth = stack.pop()
        if not isinstance(node, (dict, list, tuple)):
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        nxt = depth + 1
        if nxt > limit:
            return True
        if isinstance(node, dict):
            stack.extend((item, nxt) for item in node.values())
        else:
            stack.extend((item, nxt) for item in node)
    return False


def _reject_nesting(state: Any, questions: Mapping[str, Any]) -> None:
    """API rule: 64 levels in each of state, instructions, and criteria."""
    limit = config.MAX_NESTING
    if _nesting_exceeds(state, limit):
        raise fail_system_one(
            INVALID_PARAMS,
            f"state nesting exceeds {limit} levels; flatten it",
            "bad-nesting",
        )
    for raw_id, question in questions.items():
        if not isinstance(question, dict):
            continue
        qid = sanitize_qid(raw_id) or "?"
        for field in ("instructions", "criteria"):
            if _nesting_exceeds(question.get(field), limit):
                raise fail_system_one(
                    INVALID_PARAMS,
                    f"question '{qid}': {field} nesting exceeds {limit} levels; "
                    "flatten it",
                    f"bad-nesting id={qid}",
                )


def _reject_nonfinite(*values: Any) -> None:
    """Reject NaN/Infinity before budgeting (symmetric with responses).

    Responses fail loud on non-finite floats via ``allow_nan=False`` in
    ``server._ok``; requests use ``allow_nan=True`` by default in ``json``,
    which would emit invalid ``NaN`` text. Iterative walk (no recursion, so
    deep input cannot overflow this check itself); circular refs are left
    for ``json.dump`` to report as ``ValueError`` below.
    """
    seen: set[int] = set()
    stack: list[Any] = list(values)
    while stack:
        v = stack.pop()
        if isinstance(v, float):
            if not math.isfinite(v):
                raise fail_system_one(
                    INVALID_PARAMS,
                    "state/questions/model: non-finite numbers not allowed; "
                    "send JSON values only",
                    "bad-nonfinite",
                )
        elif isinstance(v, dict):
            if id(v) in seen:
                continue
            seen.add(id(v))
            stack.extend(v.values())
        elif isinstance(v, (list, tuple)):
            if id(v) in seen:
                continue
            seen.add(id(v))
            stack.extend(v)


def _log_fail(
    tool: str, exc: McpError, started: float, n_questions: int, call: int
) -> None:
    """One log line per failed call: tag, rule/status detail, never values."""
    level = logging.WARNING if exc.code == INVALID_PARAMS else logging.ERROR
    logger.log(
        level,
        "%s fail call=%d code=%s detail=%s questions=%d duration_ms=%.0f",
        tool,
        call,
        exc.code,
        _log_safe(exc.detail),
        n_questions,
        (time.monotonic() - started) * 1000,
    )


def _map_fetch_error(exc: Exception, tool: str) -> McpError:
    if isinstance(exc, TypeSafeAPIResponseValidationError):
        return fail(
            INTERNAL_ERROR,
            "upstream response malformed",
            tool,
            f"bad-upstream: response validation ({exc.field_path})"
            if hasattr(exc, "field_path")
            else "bad-upstream: response validation",
        )
    if isinstance(exc, TypeSafeAPIError):
        return _map_api_error(
            getattr(exc, "status", None), getattr(exc, "body", None), tool
        )
    # Timeouts are a subclass of connection errors, so they are named first:
    # the client text stays "timed out". Any other connection error may
    # already have left the machine (a read, write, or protocol failure
    # does, and the SDK does not say which), so the client text treats the
    # attempt as quota that may have been spent and names only the class.
    # A missing or illegal API key is a bare TypeSafeError raised before any
    # socket; that one is not retryable. A body the SDK cannot encode is
    # caller fault and its sentence stays off the wire. Other bare
    # TypeSafeErrors (a bad timeout value, for example) stay on the
    # pre-request path. SDK strings stay in the log-only detail, never the
    # client text.
    if isinstance(exc, TypeSafeAPITimeoutError):
        transport = truncate_detail(str(exc) or type(exc).__name__)
        return fail(
            INTERNAL_ERROR,
            "request to TypeSafe timed out; back off and retry "
            "(quota may have been spent)",
            tool,
            f"timeout {type(exc).__name__} {transport}",
        )
    transport = truncate_detail(str(exc) or type(exc).__name__)
    if isinstance(exc, TypeSafeAPIConnectionError):
        return fail(
            INTERNAL_ERROR,
            "request attempt failed "
            f"({type(exc).__name__}); back off and retry "
            "(quota may have been spent)",
            tool,
            f"client-failure {transport}",
        )
    if _is_api_key_config_error(exc):
        return fail(
            INTERNAL_ERROR,
            "TypeSafe rejected the server credentials; check TYPESAFE_API_KEY; "
            "do not retry without fixing credentials",
            tool,
            "client-failure: api key configuration",
        )
    if _is_sdk_shape_error(exc):
        return fail(
            INVALID_PARAMS,
            "TypeSafe rejected the question shape before the request; "
            "fix state or questions",
            tool,
            "client-failure: question shape",
        )
    if _is_unencodable_body(exc):
        return fail(
            INVALID_PARAMS,
            "state/questions/model: body is not encodable JSON; send JSON values only",
            tool,
            "client-failure: unencodable body",
        )
    kind = "client-failure" if isinstance(exc, TypeSafeError) else "internal-failure"
    return fail(
        INTERNAL_ERROR,
        f"request failed before reaching TypeSafe: {type(exc).__name__}",
        tool,
        f"{kind} {transport}",
    )


def _is_unencodable_body(exc: Exception) -> bool:
    """True for the SDK encode refusal in typesafe-sdk 0.7.5.

    ``_encode_body`` raises this exact sentence when pydantic-core rejects
    a body stdlib ``json`` accepts (about 100 levels of nesting, or a lone
    surrogate). Nothing was sent. Do not copy ``str(exc)`` onto the wire.
    """
    if type(exc) is not TypeSafeError:
        return False
    return str(exc) == "The request body could not be encoded as JSON"


def _is_sdk_shape_error(exc: Exception) -> bool:
    """True for the pre-request shape checks in typesafe-sdk 0.7.5.

    Match the message prefixes ``prepare_system_one`` and
    ``normalize_questions`` raise. The question id stays in the log-only
    detail path by not copying ``str(exc)`` onto the wire.
    """
    if type(exc) is not TypeSafeError:
        return False
    text = str(exc)
    return text.startswith(
        (
            "State is required.",
            "At least one question is required.",
            'Question "',
            'Score question "',
            'Choice question "',
            'Noul question "',
        )
    )


def _is_api_key_config_error(exc: Exception) -> bool:
    """True only for the SDK's pre-socket key checks.

    Match the two message prefixes ``resolve_and_validate_api_key`` raises.
    Do not treat every bare ``TypeSafeError`` as a credential failure, and
    do not put ``str(exc)`` on the wire: a future wording could echo the key.
    """
    if type(exc) is not TypeSafeError:
        return False
    text = str(exc)
    return text.startswith("No API key") or text.startswith("API key must")


def _map_api_error(status: Any, body: Any, tool: str) -> McpError:
    status_detail = (
        f"api-error status={status}" if status is not None else "api-error status=None"
    )

    def err(code: str, message: str) -> McpError:
        # detail is status-only log context (the client message already
        # carries the field detail); never state/question values.
        return fail(code, message, tool, status_detail)

    if status == 401:
        return err(
            INTERNAL_ERROR,
            "TypeSafe rejected the server credentials (status 401); "
            "check TYPESAFE_API_KEY; do not retry without fixing credentials",
        )
    if status == 403:
        return err(
            INTERNAL_ERROR,
            "TypeSafe denied access (status 403); check TYPESAFE_API_KEY "
            "permissions; do not retry without fixing access",
        )
    if status == 402:
        return err(
            INTERNAL_ERROR,
            "TypeSafe refused the request for billing (status 402); "
            "check the account; do not retry without fixing billing",
        )
    if status in (408, 429):
        return err(
            INTERNAL_ERROR,
            f"TypeSafe throttled (status {status}); back off and retry",
        )
    if status == 529:
        return err(
            INTERNAL_ERROR,
            "TypeSafe overloaded (status 529); back off and retry",
        )
    if status == 415:
        return err(
            INTERNAL_ERROR,
            "TypeSafe rejected the content encoding (status 415); "
            "do not retry by rewriting the question",
        )
    if status in (404, 405):
        return err(
            INTERNAL_ERROR,
            f"TypeSafe endpoint error (status {status}); check "
            "TYPESAFE_BASE_URL / server version",
        )
    if isinstance(status, int) and not isinstance(status, bool) and status < 500:
        # 400/413/422 are request-shape failures. Any other remaining 4xx
        # (409, for example) is not fixed by rewriting state or questions.
        if status in (400, 413, 422):
            suffix = _upstream_detail_suffix(body)
            return err(
                INVALID_PARAMS,
                f"TypeSafe rejected the request (status {status}); "
                f"fix state/questions/model{suffix}",
            )
        return err(
            INTERNAL_ERROR,
            f"TypeSafe returned status {status}; do not retry without "
            "reading the status; this is not a malformed question",
        )
    if status is None:
        return err(INTERNAL_ERROR, "TypeSafe API error (status ?)")
    return err(INTERNAL_ERROR, f"TypeSafe API error (status {status})")


# -- upstream field-detail extraction ----------------------------------------


def _upstream_detail_suffix(body: Any) -> str:
    detail = extract_message(body)
    return f"; upstream detail: {detail}" if detail else ""


def extract_message(body: Any) -> str | None:
    msg = _extract_message_raw(body)
    return msg if msg else None


def _extract_message_raw(body: Any) -> str | None:
    if isinstance(body, str):
        return truncate_detail(body) if body else None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, str) and error:
            return truncate_detail(error)
        if isinstance(error, dict):
            nested = error.get("message")
            if isinstance(nested, str) and nested:
                return truncate_detail(nested)
        message = body.get("message")
        if isinstance(message, str) and message:
            return truncate_detail(message)
        detail = body.get("detail")
        if isinstance(detail, str) and detail:
            return truncate_detail(detail)
        if isinstance(detail, dict):
            nested = detail.get("message")
            if isinstance(nested, str) and nested:
                return truncate_detail(nested)
            return None
        if isinstance(detail, list):
            parts: list[str] = []
            for entry in detail:
                if not isinstance(entry, dict):
                    continue
                msg = entry.get("msg")
                if not isinstance(msg, str) or not msg:
                    continue
                loc = entry.get("loc")
                if isinstance(loc, list):
                    # Rebuild faithfully: skip "body", render the rest.
                    segments: list[str] = []
                    for item in loc:
                        if isinstance(item, str):
                            if item != "body":
                                segments.append(item)
                        elif isinstance(item, bool):
                            segments.append(str(item))
                        elif isinstance(item, (int, float)):
                            segments.append(str(item))
                        elif item is None:
                            segments.append("None")
                    path = ".".join(segments)
                else:
                    path = ""
                parts.append(f"{path}: {msg}" if path else msg)
            if parts:
                return truncate_detail("; ".join(parts))
            return None
        return None
    return None


def truncate_detail(text: str) -> str:
    # Total is exactly _DETAIL_MAX chars: 199 kept + 1 ellipsis dot.
    chars = list(text)
    if len(chars) > _DETAIL_MAX:
        return "".join(chars[: _DETAIL_MAX - 1]) + "."
    return text


def _log_safe(value: Any) -> str:
    """Single-line log rendering: no newlines from upstream/exception text."""
    return str(value).replace("\r", " ").replace("\n", " ")


# ---------------------------------------------------------------------------
# Response shaping — exactly {model, answers, usage} / {models: [...]}
# ---------------------------------------------------------------------------


def _dump_answer(answer: Any) -> Any:
    # Non-dict, non-dumpable values pass through untouched; the type checks
    # in shape_response reject them as mismatched — never silent passthrough.
    if isinstance(answer, dict):
        return answer
    dump = getattr(answer, "model_dump", None)
    if callable(dump):
        data = dump()
        return _stringify_score_keys(data) if isinstance(data, dict) else data
    return answer


def _stringify_score_keys(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize SDK int legend/probability keys to JSON string keys."""
    out = dict(data)
    for key in ("legend", "probabilities"):
        mapping = out.get(key)
        if isinstance(mapping, dict):
            out[key] = {str(k): v for k, v in mapping.items()}
    return out


def _response_envelope(body: Any) -> tuple[Any, Any, Any]:
    """Return (model, answers, usage) from an SDK object or raw dict."""
    if isinstance(body, dict):
        model, answers, usage = (
            body.get("model"),
            body.get("answers"),
            body.get("usage"),
        )
    else:
        model = getattr(body, "model", None)
        answers = getattr(body, "answers", None)
        usage = getattr(body, "usage", None)
        if not isinstance(answers, dict):
            answers = None
        else:
            answers = {k: _dump_answer(v) for k, v in answers.items()}
        if usage is not None and not isinstance(usage, dict):
            dump = getattr(usage, "model_dump", None)
            if callable(dump):
                usage = dump()
            elif hasattr(usage, "input_tokens") or hasattr(usage, "output_tokens"):
                usage = {
                    "input_tokens": getattr(usage, "input_tokens", None),
                    "output_tokens": getattr(usage, "output_tokens", None),
                }
            else:
                usage = None
    if (
        not isinstance(model, str)
        or not isinstance(answers, dict)
        or not isinstance(usage, dict)
    ):
        return None, None, None
    answers = {k: _dump_answer(v) for k, v in answers.items()}
    return model, answers, usage


def shape_response(questions: Mapping[str, Any], body: Any) -> dict[str, Any]:
    """Project a response to exactly {model, answers, usage}.

    Upstream extras are dropped; missing ids and type-mismatched answers
    are tagged rejections (INTERNAL_ERROR), never silent passthrough.
    Key insertion order is model, answers, usage.
    """
    model, answers, usage = _response_envelope(body)
    if model is None or answers is None or usage is None:
        raise _shape_malformed("upstream body is not {model, answers, usage}")
    missing = [sanitize_qid(qid) for qid in questions if qid not in answers]
    if missing:
        raise _shape_malformed(f"upstream answers missing ids: {missing!r}")
    mismatched = [
        sanitize_qid(qid)
        for qid, q in questions.items()
        if not isinstance(answers.get(qid), dict)
        or answers[qid].get("type") != (q.get("type") if isinstance(q, dict) else None)
    ]
    if mismatched:
        raise _shape_malformed(f"upstream answers type-mismatched ids: {mismatched!r}")
    shaped = {qid: answers[qid] for qid in questions}
    return {"model": model, "answers": shaped, "usage": usage}


def _shape_malformed(detail: str) -> McpError:
    # The detail names which ids mismatched so the caller can fix the batch
    # without another round trip. Ids are sanitized; no state or question values.
    return fail_system_one(
        INTERNAL_ERROR,
        f"upstream response malformed or incomplete: {detail}",
        f"bad-upstream: {detail}",
    )


def shape_models(raw: Any) -> dict[str, Any]:
    """Project a models payload to {models: [{name, description, release_date}]}."""
    entries = _models_entries(raw)
    if entries is None:
        raise fail_list_models(
            INTERNAL_ERROR,
            "upstream response malformed or incomplete",
            "bad-upstream: models payload is not {models: [...]}",
        )
    cards = []
    for entry in entries:
        data = entry
        if not isinstance(data, dict):
            dump = getattr(entry, "model_dump", None)
            data = dump() if callable(dump) else None
        if not isinstance(data, dict):
            raise fail_list_models(
                INTERNAL_ERROR,
                "upstream response malformed or incomplete",
                "bad-upstream: model entry is not an object",
            )
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            raise fail_list_models(
                INTERNAL_ERROR,
                "upstream response malformed or incomplete",
                "bad-upstream: model entry is missing its name",
            )
        description = _or_empty(data.get("description"))
        release_date = _or_empty(data.get("release_date"))
        if description is None or release_date is None:
            raise fail_list_models(
                INTERNAL_ERROR,
                "upstream response malformed or incomplete",
                "bad-upstream: model description/release_date is not a string",
            )
        cards.append(
            {"name": name, "description": description, "release_date": release_date}
        )
    return {"models": cards}


def _models_entries(raw: Any) -> list[Any] | tuple[Any, ...] | None:
    if isinstance(raw, dict):
        models = raw.get("models")
        return models if isinstance(models, (list, tuple)) else None
    models = getattr(raw, "models", None)
    if isinstance(models, (list, tuple)):
        return models
    if isinstance(raw, (list, tuple)):
        return raw
    return None


def _or_empty(value: Any) -> str | None:
    """Null becomes ""; strings pass through; anything else fails.

    Upstream ``description``/``release_date`` are strings or null. Coercing
    other falsy JSON (``false``/``0``/``[]``/``{}``) to ``""`` would hide an
    upstream type error, so only ``None`` maps to empty.
    """
    if value is None:
        return ""
    return value if isinstance(value, str) else None
