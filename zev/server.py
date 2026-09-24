"""MCP stdio server: ``system_one`` + ``list_models`` via the official SDK.

Transport, auth, retries, and response typing all come from
``typesafe-sdk``. Slow ``system_one`` calls run in a worker thread so
``ping`` and ``tools/list`` stay responsive. Tool schemas and the
instruction text carry the question-design rules a caller must follow.
"""

import json
import logging
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from . import __version__, config
from .errors import INTERNAL_ERROR, McpError, fail, fail_list_models, fail_system_one
from .service import Evaluator, close_shared_client

logger = logging.getLogger("zev")

server = MCPServer(
    name=config.SERVER_NAME,
    instructions=config.INSTRUCTIONS,
    version=__version__,
)

_evaluator = Evaluator()

# Admission gate for quota-spending calls (see config.MAX_CONCURRENT_SYSTEM_ONE).
# A threading semaphore (not anyio's): try-acquire is loop-independent and
# atomic, and the object never binds to one test/server event loop. Created
# once from config at import; tests may monkeypatch this object to resize
# the gate. Held only across the async admission window — an abandoned
# worker thread may still be spending upstream after release, which callers
# must already treat as ambiguous (same caveat as the server deadline).
_system_one_slots = threading.Semaphore(config.MAX_CONCURRENT_SYSTEM_ONE)


def _ok(result: dict) -> CallToolResult:
    # Text mirrors zevimpl byte-for-byte (indent=2 JSON) so hosts that only
    # read text see the identical contract; structured_content is a bonus
    # for hosts that consume typed results. No outputSchema is declared
    # (mcp 2.x `structured_output` left at default): text is the contract,
    # structured_content mirrors it best-effort. Revisit if a typed client
    # requires validated structured output.
    # allow_nan=False: a non-finite float from upstream must fail loudly,
    # never emit corrupt `NaN` text.
    return CallToolResult(
        content=[
            TextContent(
                type="text",
                text=json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
            )
        ],
        structured_content=result,
    )


def _tool_error(exc: McpError) -> CallToolResult:
    # Returned (not raised) so the tagged "[INVALID_PARAMS]"/"[INTERNAL_ERROR]"
    # text reaches the client verbatim. Raising would wrap the failure as a
    # generic "Error executing tool <name>" with the detail stripped — and
    # the tag is the client's retry signal.
    return CallToolResult(
        content=[TextContent(type="text", text=str(exc))], is_error=True
    )


_inflight_lock = threading.Lock()
_inflight_workers = 0


def _tracked_call(fn: Callable[[], Any]) -> Any:
    """Count live worker threads (increment in-thread, decrement on exit).

    Counted in the worker itself — not around the await — so a deadline that
    abandons the await still counts the thread until it actually finishes.
    Pool, connect, write, and read are 1s, 5s, 4s, and 10s, in that order.
    Their sum is the 20s retry budget. An abandoned thread runs out that
    attempt, which ends within the budget.
    """
    global _inflight_workers
    with _inflight_lock:
        _inflight_workers += 1
    try:
        return fn()
    finally:
        with _inflight_lock:
            _inflight_workers -= 1


def _current_inflight() -> int:
    with _inflight_lock:
        return _inflight_workers


async def _run_with_deadline(fn: Callable[[], Any], tool: str) -> Any:
    """Run a blocking evaluator call with the MCP-layer deadline.

    The SDK retry budget uses tenacity ``stop_before_delay``. That check
    includes the upcoming ``Retry-After`` wait and aborts before sleeping,
    so a ``Retry-After`` does not run on past the 20s budget. The attempt
    already in flight runs until its phase timeouts fire: pool 1s, connect
    5s, write 4s, read 10s, summing to that same budget. This deadline
    keeps the caller's response inside ``HOST_TOOL_TIMEOUT_S`` and
    returns a tagged retry signal instead of an untagged host kill. Read
    from ``config`` at call time so tests can shorten it.

    A timed-out or cancelled call may still complete upstream and spend
    quota — inherent to sync-in-thread; the caller must treat timeouts as
    ambiguous, not as proof nothing happened.
    """
    started = time.monotonic()
    try:
        with anyio.fail_after(config.MCP_CALL_TIMEOUT_S) as scope:
            # abandon_on_cancel=True is load-bearing: without it the await
            # absorbs the deadline cancellation and waits out the thread,
            # defeating the deadline entirely (fail_after only converts a
            # delivered cancellation into TimeoutError).
            return await anyio.to_thread.run_sync(
                lambda: _tracked_call(fn), abandon_on_cancel=True
            )
    except TimeoutError:
        # anyio.fail_after raises builtin TimeoutError (not Cancelled), so
        # genuine cancellation still propagates. scope.cancel_called
        # distinguishes the deadline from a builtin TimeoutError raised
        # inside the worker itself (the SDK raises typed errors, so the
        # latter is near-impossible — re-raised untouched if it happens).
        if not scope.cancel_called:
            raise
        elapsed_ms = (time.monotonic() - started) * 1000
        logger.warning(
            "%s deadline-exceeded elapsed_ms=%.0f inflight=%d",
            tool,
            elapsed_ms,
            _current_inflight(),
        )
        raise fail(
            INTERNAL_ERROR,
            "upstream call exceeded the server deadline; back off and retry "
            "(quota may have been spent)",
            tool,
            "deadline-exceeded",
        ) from None


@server.tool(
    name="system_one",
    description=(
        "Evaluate state against typed questions. Each call spends input-token "
        "quota (output tokens are free).\n\n"
        "state: the content to judge — a non-empty string, object, or array. "
        "Send only the fields each question needs; reference nested values "
        "with backticked paths.\n"
        'questions: {"id": {"type": "noul|choice|score|box", '
        '"instructions": "...", "criteria": ...}}. '
        "Ask atomic questions and batch them in one call — questions run in "
        "parallel in isolation. The size limit is the token budget, not a "
        "question count. noul criteria: optional {true,false} descriptions. "
        "A noul needs instructions or a described true/false outcome. "
        "choice and score instructions may be omitted; a value that is "
        "present must be a non-empty string, object, or array. "
        "choice criteria: non-empty map of <=255 options "
        "(null for a self-evident option). score criteria: ordered list of "
        "2-10 level descriptions. The score can fall between levels; do not "
        "treat it as an exact magnitude. box locates one target in an image "
        "and takes no criteria. Box needs model jev-preview or jev-1.14.0 "
        "and an image. Images and Box are dreamer-ready: the format can "
        "change. jev-latest accepts images on noul, choice, and score.\n"
        "assets: omit it for a text call. Otherwise "
        '{reference: {"format": "png"|"jpg"|"jpeg", "data_base64": "..."}}. '
        "Place each reference inside a string in state, instructions, or "
        "criteria. Object keys are not references. PNG or JPEG only, at "
        "most 16 MiB decoded, width and height 256 to 1568. Send pixels "
        "upright; the API strips EXIF and does not rotate. A call with "
        "assets or a box question sends TypeSafe-Danger-Zone-Images. Image "
        "tokens are input tokens and can still exceed the context limit; "
        "there is no published estimator.\n"
        "model: sent on every request. Omit the key or send "
        '"" and jev-latest is sent. jev-latest currently selects jev-1.13.0. '
        "jev-preview currently selects jev-1.14.0 and is not the default. "
        "TYPESAFE_DEFAULT_MODEL does not retarget "
        "an omitted model. Pin the versioned ID from a response when "
        "thresholds are tuned, because aliases move. Explicit null is "
        "rejected (INVALID_PARAMS).\n"
        "long_context: false by default. true sends "
        "TypeSafe-Danger-Zone-Long-Context and raises both budgets to 262k "
        "tokens. Slower and less accurate; leave it off unless the state "
        "needs it.\n"
        f"At most {config.MAX_CONCURRENT_SYSTEM_ONE} system_one calls run "
        "at once (this server's admission limit, so a call returns inside "
        "the host timeout). Excess calls fail fast with a tagged busy "
        "[INTERNAL_ERROR] — back off and retry.\n"
        "Returns exactly {model, answers, usage} for the requested ids. "
        "noul answers carry noul 0..1. The worked example sets "
        "YES = 0.8 and NO = 0.2. NO < value < YES goes to a reviewer. "
        "value > YES is yes. Every other value is no, including a value "
        "equal to YES or NO. choice and score carry probabilities and "
        "confidence. The confidence page sends confidence < 0.5 to a "
        "person and proceeds on a high-stakes action when confidence > 0.9. "
        "The routing pattern sends confidence < 0.6 to a person and "
        "proceeds on a high-stakes action when confidence > 0.85. A cutoff "
        "tuned on one type does not transfer to another. "
        "Keep arithmetic, counting, and date math in code. Jev does not "
        "generate text.\n"
        "The next call's state is the evidence that call needs. Leave prior "
        "answers, confidences, and probabilities out of it."
    ),
    annotations=ToolAnnotations(
        title="Evaluate with TypeSafe Jev",
        read_only_hint=False,
        destructive_hint=False,  # spends quota but modifies nothing
        open_world_hint=True,  # calls the external TypeSafe API
        idempotent_hint=False,  # every call spends input-token quota
    ),
)
async def system_one(
    state: Any,
    # Any, not dict: a non-object must reach validate_questions and return
    # tagged [INVALID_PARAMS]. A dict annotation fails in the framework
    # first, as an untagged error that echoes the caller's input.
    questions: Any,
    model: str | None = "",
    long_context: bool | None = False,
    assets: Any = None,
) -> CallToolResult:
    # model passes through untouched (including None): an explicit null is
    # caller fault and validate_model maps it to tagged INVALID_PARAMS
    # instead of silently substituting the default. long_context is the
    # same: only an explicit true opts into the 262k danger-zone header.
    try:
        if not _system_one_slots.acquire(blocking=False):
            return _tool_error(
                fail(
                    INTERNAL_ERROR,
                    "server busy: too many concurrent system_one calls; "
                    "back off and retry (no quota spent)",
                    config.TOOL_NAME,
                    "busy: admission saturated",
                )
            )
        try:
            # Cancellation abandons the worker thread, not the upstream request:
            # a cancelled call may still spend quota. Inherent to sync-in-thread.
            result = await _run_with_deadline(
                lambda: _evaluator.evaluate(
                    state, questions, model, long_context, assets
                ),
                config.TOOL_NAME,
            )
        finally:
            _system_one_slots.release()
        return _ok(result)
    except McpError as exc:
        return _tool_error(exc)
    except (ValueError, TypeError, RecursionError):
        # _ok serialization failed on an upstream value (e.g. non-finite
        # float with allow_nan=False, or a deeply nested payload).
        # Safe generic text, no values echoed.
        return _tool_error(
            fail_system_one(
                INTERNAL_ERROR,
                "upstream response malformed or incomplete",
                "bad-upstream: unserializable",
            )
        )


def _text_state_node(value: Any) -> bool:
    """True for text, an object, or an array of those.

    The state page allows a string, an object, or an array of text. A
    number, bool, or null is the scalar-array case (``"[1]"``) that stays
    judgeable text.
    """
    if isinstance(value, str):
        return True
    if isinstance(value, dict):
        return True
    if isinstance(value, list):
        return all(_text_state_node(item) for item in value)
    return False


def _host_structured_state(value: Any) -> bool:
    """Parsed JSON a stringifying host meant as state, not as text.

    Empty containers stay text: ``"{}"`` and ``"[]"`` are judgeable
    strings, and an empty array would fail validation. A non-empty object,
    or a non-empty array of text, objects, or such arrays, is structured
    state. ``"[1]"`` stays text.
    """
    if isinstance(value, dict):
        return bool(value)
    if isinstance(value, list) and value:
        return all(_text_state_node(item) for item in value)
    return False


def _preserve_json_looking_strings(meta: Any, keys: tuple[str, ...]) -> None:
    """Keep scalar strings that only look like JSON.

    mcp ``pre_parse_json`` runs ``json.loads`` on every argument whose
    annotation is not exactly ``str``. ``state`` stays ``Any`` because hosts
    also send objects and arrays, and ``model`` is ``str | None``, so the
    strings ``"null"``, ``"[]"``, ``"[1]"``, ``"{}"``, ``"true"``, and
    ``"0"`` would become ``None``, a list, a dict, or a bool before
    validation. Put those strings back.

    A non-empty object or a text array is different. Hosts that stringify
    every non-scalar argument (Claude Desktop does this) send structured
    state as a JSON string. Leaving that as text makes the model judge the
    serialization. The state page's array is a sequence of messages, so
    ``["Hi", "My card was charged twice."]`` stays an array.
    ``questions`` stays on the parse path: hosts send question maps as
    JSON strings.
    """
    original = meta.pre_parse_json

    def pre_parse_json(data: dict[str, Any]) -> dict[str, Any]:
        parsed: dict[str, Any] = original(data)
        for key in keys:
            value = data.get(key)
            if not isinstance(value, str):
                continue
            if key == "state" and _host_structured_state(parsed.get(key)):
                continue
            parsed[key] = value
        return parsed

    # Not a pydantic field, so model ``__setattr__`` would reject this.
    object.__setattr__(meta, "pre_parse_json", pre_parse_json)


_system_one_tool = server._tool_manager.get_tool("system_one")
if _system_one_tool is None:
    raise RuntimeError("system_one was not registered")
_preserve_json_looking_strings(_system_one_tool.fn_metadata, ("state", "model"))


@server.tool(
    name="list_models",
    description=(
        "List the TypeSafe models this account can name. Spends no inference "
        "quota.\n\nReturns {models: [{name, description, release_date}]}. "
        "The list currently returns aliases. jev-latest is the stable alias "
        "and currently selects jev-1.13.0. jev-preview currently selects "
        "jev-1.14.0 and is not the system_one default. system_one accepts a "
        "versioned ID whether or not it appears here. The system_one "
        "response model field is the versioned ID that answered; pin that "
        "when thresholds are tuned, because an alias can move. Otherwise "
        "jev-latest applies."
    ),
    annotations=ToolAnnotations(
        title="List TypeSafe models",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,  # spends no quota, safe to retry
        open_world_hint=True,  # calls the external TypeSafe API
    ),
)
async def list_models() -> CallToolResult:
    try:
        return _ok(
            await _run_with_deadline(_evaluator.list_models, config.LIST_MODELS_TOOL)
        )
    except McpError as exc:
        return _tool_error(exc)
    except (ValueError, TypeError, RecursionError):
        return _tool_error(
            fail_list_models(
                INTERNAL_ERROR,
                "upstream response malformed or incomplete",
                "bad-upstream: unserializable",
            )
        )


def main() -> None:
    # Stderr only: stdout is the JSON-RPC wire on stdio and must never
    # carry log text. basicConfig is a no-op when the host already
    # configured logging, so host-level setup always wins. Without this,
    # the per-call INFO lines this server emits would be silently dropped
    # under a default interpreter (last-resort handler shows WARNING+ only).
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    try:
        server.run(transport="stdio")
    finally:
        close_shared_client()


if __name__ == "__main__":
    main()
