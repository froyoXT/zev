"""MCP-protocol tests: discovery + invocation through the real framework.

Drives zev.server's MCPServer over in-memory streams with a real
ClientSession, so tool registration, CallToolResult shaping, is_error
semantics, and annotations are covered — not just the service layer.
Hermetic (FakeClient, no network, no key).
"""

import json

import anyio
import pytest
from mcp.client.session import ClientSession
from mcp.shared.memory import create_client_server_memory_streams

import zev.server as zev_server
from tests.fakes import FakeClient, noul_body
from zev.service import Evaluator

pytestmark = pytest.mark.anyio


async def _session_with(monkeypatch, evaluator, test_fn):
    """Run the real server over memory streams; test_fn(session) does calls."""
    monkeypatch.setattr(zev_server, "_evaluator", evaluator)
    async with create_client_server_memory_streams() as (
        client_streams,
        server_streams,
    ):
        server_read, server_write = server_streams
        # Private SDK seam: no public helper runs an MCPServer over
        # memory streams (pinned to mcp>=2,<3; recheck on major bumps).
        lowlevel = zev_server.server._lowlevel_server
        async with anyio.create_task_group() as tg:
            tg.start_soon(
                lowlevel.run,
                server_read,
                server_write,
                lowlevel.create_initialization_options(),
            )
            client_read, client_write = client_streams
            async with ClientSession(client_read, client_write) as session:
                await session.initialize()
                await test_fn(session)
            tg.cancel_scope.cancel()


def _ev(client):
    return Evaluator(client_factory=lambda: client)


async def test_discovery_names_descriptions_annotations(monkeypatch):
    async def check(session):
        tools = (await session.list_tools()).tools
        by_name = {t.name: t for t in tools}
        assert set(by_name) == {"system_one", "list_models"}
        assert "quota" in by_name["system_one"].description
        assert "quota" in by_name["list_models"].description
        assert by_name["system_one"].annotations.read_only_hint is False
        assert by_name["system_one"].annotations.destructive_hint is False
        assert by_name["system_one"].annotations.open_world_hint is True
        assert by_name["system_one"].annotations.idempotent_hint is False
        assert by_name["list_models"].annotations.read_only_hint is True
        assert by_name["list_models"].annotations.destructive_hint is False
        assert by_name["list_models"].annotations.open_world_hint is True

    await _session_with(monkeypatch, _ev(FakeClient(response=noul_body())), check)


async def test_invalid_call_returns_tagged_is_error(monkeypatch):
    async def check(session):
        result = await session.call_tool("system_one", {"state": "", "questions": {}})
        assert result.is_error
        text = result.content[0].text
        assert text.startswith("Error executing tool system_one: [INVALID_PARAMS]")
        assert "state: missing" in text

    await _session_with(monkeypatch, _ev(FakeClient(response=noul_body())), check)


async def test_success_returns_text_and_structured_content(monkeypatch):
    async def check(session):
        result = await session.call_tool(
            "system_one",
            {"state": "x", "questions": {"q": {"type": "noul", "instructions": "?"}}},
        )
        assert not result.is_error
        text_body = json.loads(result.content[0].text)
        assert list(text_body) == ["model", "answers", "usage"]
        assert text_body["answers"]["q"]["noul"] == 0.1
        assert result.structured_content["answers"]["q"]["noul"] == 0.1

    await _session_with(monkeypatch, _ev(FakeClient(response=noul_body())), check)


async def test_unknown_tool_is_error(monkeypatch):
    async def check(session):
        result = await session.call_tool("nope", {})
        assert result.is_error
        assert "Unknown tool" in result.content[0].text

    await _session_with(monkeypatch, _ev(FakeClient(response=noul_body())), check)


async def test_nonfinite_upstream_float_returns_tagged_is_error(monkeypatch):
    body = {
        "model": "m",
        "answers": {"q": {"type": "noul", "noul": float("nan")}},
        "usage": {},
    }

    async def check(session):
        result = await session.call_tool(
            "system_one",
            {"state": "x", "questions": {"q": {"type": "noul", "instructions": "?"}}},
        )
        assert result.is_error
        assert "[INTERNAL_ERROR]" in result.content[0].text
        assert "malformed" in result.content[0].text

    await _session_with(monkeypatch, _ev(FakeClient(response=body)), check)


async def test_deadline_exceeded_returns_tagged_is_error(monkeypatch):
    import time

    import zev.config as zev_config

    class SlowClient(FakeClient):
        def system_one(self, *, state, questions, model=None):
            time.sleep(1)
            return self.response

    monkeypatch.setattr(zev_config, "MCP_CALL_TIMEOUT_S", 0.05)

    async def check(session):
        result = await session.call_tool(
            "system_one",
            {"state": "x", "questions": {"q": {"type": "noul", "instructions": "?"}}},
        )
        assert result.is_error
        assert "[INTERNAL_ERROR]" in result.content[0].text
        assert "deadline" in result.content[0].text

    await _session_with(monkeypatch, _ev(SlowClient(response=noul_body())), check)


async def test_explicit_null_model_is_invalid_params_without_fetch(monkeypatch):
    seen: list = []

    async def check(session):
        result = await session.call_tool(
            "system_one",
            {
                "state": "x",
                "questions": {"q": {"type": "noul", "instructions": "?"}},
                "model": None,
            },
        )
        assert result.is_error
        assert "[INVALID_PARAMS]" in result.content[0].text
        assert "model: must be a string" in result.content[0].text
        assert seen == []

    await _session_with(
        monkeypatch, _ev(FakeClient(response=noul_body(), seen=seen)), check
    )


async def test_admission_saturated_returns_busy_without_fetch(monkeypatch):
    import threading

    seen: list = []
    monkeypatch.setattr(zev_server, "_system_one_slots", threading.Semaphore(0))

    async def check(session):
        result = await session.call_tool(
            "system_one",
            {"state": "x", "questions": {"q": {"type": "noul", "instructions": "?"}}},
        )
        assert result.is_error
        assert "[INTERNAL_ERROR]" in result.content[0].text
        assert "busy" in result.content[0].text
        assert seen == []

    await _session_with(
        monkeypatch, _ev(FakeClient(response=noul_body(), seen=seen)), check
    )


async def test_serialization_failures_map_to_tagged_is_error(monkeypatch):
    # Wiring: whatever json failure _ok raises (ValueError/TypeError from
    # malformed floats, RecursionError from pathological nesting) must
    # surface as tagged INTERNAL_ERROR, never an untagged framework error.
    for error in (ValueError("bad"), TypeError("bad"), RecursionError("bad")):

        def _raise(_result, _error=error):
            raise _error

        monkeypatch.setattr(zev_server, "_ok", _raise)

        async def check(session, _error=error):
            result = await session.call_tool(
                "system_one",
                {
                    "state": "x",
                    "questions": {"q": {"type": "noul", "instructions": "?"}},
                },
            )
            assert result.is_error, _error
            assert "[INTERNAL_ERROR]" in result.content[0].text, _error
            assert "malformed" in result.content[0].text, _error

        await _session_with(monkeypatch, _ev(FakeClient(response=noul_body())), check)


async def test_assets_are_passed_to_system_one(monkeypatch):
    import base64

    from typesafe_sdk import Image

    seen: list = []
    encoded = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")

    async def check(session):
        result = await session.call_tool(
            "system_one",
            {
                "state": "see photo",
                "questions": {"q": {"type": "noul", "instructions": "?"}},
                "assets": {"photo": {"format": "png", "data_base64": encoded}},
            },
        )
        assert not result.is_error, result.content[0].text
        assert seen[0]["extra_headers"]["TypeSafe-Danger-Zone-Images"] == "true"
        assert isinstance(seen[0]["assets"]["photo"], Image)

    client = FakeClient(response=noul_body(), seen=seen)
    await _session_with(monkeypatch, _ev(client), check)


async def test_tool_schema_snapshot(monkeypatch):
    # Wire contract: required inputs, model nullability/default, titles,
    # and annotation truthfulness. Fails on accidental signature changes.
    async def check(session):
        tools = (await session.list_tools()).tools
        by_name = {t.name: t for t in tools}
        assert set(by_name) == {"system_one", "list_models"}

        system_one = by_name["system_one"]
        assert system_one.input_schema["required"] == ["state", "questions"]
        assert set(system_one.input_schema["properties"]) == {
            "state",
            "questions",
            "model",
            "long_context",
            "assets",
        }
        assert "assets" not in system_one.input_schema["required"]
        assert system_one.input_schema["properties"]["long_context"]["default"] is False
        model_schema = system_one.input_schema["properties"]["model"]
        assert model_schema["default"] == ""
        assert {"type": "null"} in model_schema["anyOf"]
        assert system_one.annotations.title == "Evaluate with TypeSafe Jev"
        assert system_one.annotations.idempotent_hint is False

        list_models = by_name["list_models"]
        assert list_models.input_schema["properties"] == {}
        assert list_models.annotations.title == "List TypeSafe models"
        assert list_models.annotations.read_only_hint is True
        assert list_models.annotations.idempotent_hint is True
        assert list_models.annotations.open_world_hint is True

    await _session_with(monkeypatch, _ev(FakeClient(response=noul_body())), check)


async def test_json_looking_strings_reach_validation_unchanged(monkeypatch):
    # mcp pre_parse_json json.loads any non-str annotation. These strings
    # must stay strings: "[1]" is state text, not a one-element list, and
    # model "null" is an id, not a missing model.
    seen: list = []
    question = {"q": {"type": "noul", "instructions": "?"}}
    states = ("null", "[]", "[1]", "{}", "true", "false", "0", "NaN")

    async def check(session):
        for state in states:
            result = await session.call_tool(
                "system_one",
                {"state": state, "questions": question},
            )
            assert not result.is_error, (state, result.content[0].text)
        result = await session.call_tool(
            "system_one",
            {"state": "x", "questions": question, "model": "null"},
        )
        assert not result.is_error, result.content[0].text
        result = await session.call_tool(
            "system_one",
            {"state": ["kept"], "questions": question},
        )
        assert not result.is_error, result.content[0].text
        result = await session.call_tool(
            "system_one",
            {"state": "x", "questions": json.dumps(question)},
        )
        assert not result.is_error, result.content[0].text
        # A host that stringifies structured state must not leave it as
        # text. Scalars and empty containers above stay strings. An array
        # of text is state (the state page's message sequence), as is an
        # array of records. "[1]" above stays the string.
        structured = {"ticket": {"subject": "refund"}}
        messages = ["Hi", "My card was charged twice."]
        records = [{"from": "customer", "text": "refund"}]
        nested = [["Hi", "there"]]
        for state in (
            json.dumps(structured),
            json.dumps(messages),
            json.dumps(records),
            json.dumps(nested),
            json.dumps(["Hi", 1]),
        ):
            result = await session.call_tool(
                "system_one",
                {"state": state, "questions": question},
            )
            assert not result.is_error, result.content[0].text

    await _session_with(
        monkeypatch, _ev(FakeClient(response=noul_body(), seen=seen)), check
    )
    assert [call["state"] for call in seen[:8]] == list(states)
    assert all(call["model"] == "jev-latest" for call in seen[:8])
    assert seen[8]["state"] == "x"
    assert seen[8]["model"] == "null"
    assert seen[9]["state"] == ["kept"]
    assert seen[10]["questions"] == question
    assert seen[11]["state"] == {"ticket": {"subject": "refund"}}
    assert seen[12]["state"] == ["Hi", "My card was charged twice."]
    assert seen[13]["state"] == [{"from": "customer", "text": "refund"}]
    assert seen[14]["state"] == [["Hi", "there"]]
    assert seen[15]["state"] == '["Hi", 1]'
    assert len(seen) == 16


async def test_non_object_questions_is_tagged_invalid_params(monkeypatch):
    seen: list = []

    async def check(session):
        result = await session.call_tool(
            "system_one",
            {"state": "x", "questions": ["not", "a", "dict"]},
        )
        assert result.is_error
        text = result.content[0].text
        assert "[INVALID_PARAMS]" in text
        assert "questions must be a non-empty object" in text
        assert "input_value" not in text
        assert "not" not in text
        assert seen == []

    await _session_with(
        monkeypatch, _ev(FakeClient(response=noul_body(), seen=seen)), check
    )
