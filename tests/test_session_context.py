"""Per-connection session context: a connect token is exchanged server to server for identity and
product context, which voice copies into each TurnInput without interpreting it."""

import asyncio
from queue import Queue
from threading import Event as ThreadingEvent

import httpx
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import speech_to_speech.api.openai_realtime.websocket_router as router_module
from speech_to_speech.api.openai_realtime import session_config
from speech_to_speech.api.openai_realtime.pipeline_unit import PipelineUnit
from speech_to_speech.api.openai_realtime.service import RealtimeService
from speech_to_speech.api.openai_realtime.websocket_router import create_app
from speech_to_speech.LLM.chat import Chat, make_user_message
from speech_to_speech.pipeline.cancel_scope import CancelScope
from tests.test_companion_runtime_backend import _handler

CTX = {
    "user_id": "user_1",
    "companion_id": "bloom",
    "timezone": "America/New_York",
    "constitution": "You are Bluum. Reflection core.",
}


def _chat() -> Chat:
    chat = Chat(10)
    chat.add_item(make_user_message("hi"))
    return chat


def test_turn_input_without_context_uses_launch_defaults():
    payload = _handler()._serialize(_chat())
    assert payload["companion_id"] == "sophie"
    assert payload["trusted_user_context"] == {"user_id": "local-user", "timezone": "Europe/London"}
    assert "application_context" not in payload


def test_turn_input_carries_session_context():
    payload = _handler(_req_session_context=dict(CTX))._serialize(_chat())
    assert payload["companion_id"] == "bloom"
    assert payload["trusted_user_context"] == {"user_id": "user_1", "timezone": "America/New_York"}
    assert payload["application_context"] == {
        "context_type": "product-context-v1",
        "character_constitution": "You are Bluum. Reflection core.",
    }


def test_turn_input_without_constitution_omits_application_context():
    ctx = {k: v for k, v in CTX.items() if k != "constitution"}
    payload = _handler(_req_session_context=ctx)._serialize(_chat())
    assert payload["companion_id"] == "bloom"
    assert "application_context" not in payload


def _client_for(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv(session_config.CONFIG_URL_ENV, "https://bff.example/api/bluum/voice/session-config")
    monkeypatch.setenv(session_config.CONFIG_KEY_ENV, "svc-key")


def test_fetch_exchanges_token_with_service_key(configured):
    seen = {}

    def handle(request: httpx.Request) -> httpx.Response:
        seen["key"] = request.headers.get("x-voice-service-key")
        seen["body"] = request.content
        return httpx.Response(
            200,
            json={
                "sessionId": "s1",
                "userId": "user_1",
                "companionId": "bloom",
                "timezone": "America/New_York",
                "constitution": "prompt text",
                "flow": "first_reflection_core",
            },
        )

    ctx = asyncio.run(session_config.fetch_session_context("tok", client=_client_for(handle)))
    assert seen["key"] == "svc-key"
    assert b'"token":"tok"' in seen["body"].replace(b" ", b"")
    assert ctx == {
        "user_id": "user_1",
        "companion_id": "bloom",
        "timezone": "America/New_York",
        "constitution": "prompt text",
        "session_id": "s1",
    }


def test_fetch_rejects_bad_status_and_malformed_payload(configured):
    assert asyncio.run(session_config.fetch_session_context("t", client=_client_for(lambda r: httpx.Response(401)))) is None
    bad = lambda r: httpx.Response(200, json={"userId": "u"})  # noqa: E731
    assert asyncio.run(session_config.fetch_session_context("t", client=_client_for(bad))) is None


def test_fetch_fails_closed_when_unconfigured(monkeypatch):
    monkeypatch.delenv(session_config.CONFIG_URL_ENV, raising=False)
    monkeypatch.delenv(session_config.CONFIG_KEY_ENV, raising=False)
    assert asyncio.run(session_config.fetch_session_context("t")) is None


@pytest.fixture
def app_and_service(monkeypatch):
    monkeypatch.setattr(router_module, "SESSION_END_DRAIN_TIMEOUT_S", 0.1)
    queue: Queue = Queue()
    should_listen = ThreadingEvent()
    should_listen.set()
    service = RealtimeService(text_prompt_queue=queue, should_listen=should_listen)
    unit = PipelineUnit(
        index=0,
        service=service,
        cancel_scope=CancelScope(),
        should_listen=should_listen,
        response_playing=ThreadingEvent(),
        input_queue=Queue(),
        output_queue=Queue(),
        text_output_queue=Queue(),
        text_prompt_queue=queue,
        handlers=[],
    )
    return create_app(pool=[unit], stop_event=ThreadingEvent()), service, unit


def test_valid_token_attaches_context_to_the_connection(monkeypatch, app_and_service):
    app, service, unit = app_and_service

    async def fake_fetch(token: str):
        assert token == "good"
        return dict(CTX)

    monkeypatch.setattr(router_module, "fetch_session_context", fake_fetch)
    with TestClient(app) as client, client.websocket_connect("/v1/realtime?token=good") as ws:
        assert ws.receive_json()["type"] == "session.created"
        assert service._state(unit.session.session_id).session_context == CTX


def test_invalid_token_is_rejected_before_claiming_a_slot(monkeypatch, app_and_service):
    app, service, unit = app_and_service

    async def fake_fetch(token: str):
        return None

    monkeypatch.setattr(router_module, "fetch_session_context", fake_fetch)
    with TestClient(app) as client, client.websocket_connect("/v1/realtime?token=bad") as ws:
        event = ws.receive_json()
        assert event["type"] == "error"
        assert event["error"]["type"] == "invalid_session_token"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert unit.session is None


def test_missing_token_allowed_by_default_and_rejected_when_required(monkeypatch, app_and_service):
    app, _, _ = app_and_service
    with TestClient(app) as client, client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"

    monkeypatch.setenv(session_config.REQUIRE_TOKEN_ENV, "1")
    with TestClient(app) as client, client.websocket_connect("/v1/realtime") as ws:
        event = ws.receive_json()
        assert event["error"]["type"] == "session_token_required"
