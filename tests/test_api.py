"""API and frontend smoke tests for F01."""

import json
import logging
from collections.abc import AsyncIterator
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError, APITimeoutError, AuthenticationError, RateLimitError

from app import agent
from app.agent import AgentStreamEvent
from app.config import Settings
from app.main import create_app, public_error
from app.observability import log_event


def client_for(
    settings: Settings | None = None,
    *,
    database_path: str | None = None,
) -> TestClient:
    app_settings = settings or Settings(openai_api_key="test-key")
    if database_path is not None:
        app_settings = app_settings.model_copy(update={"database_path": database_path})
    return TestClient(create_app(app_settings))


def test_health_endpoint_is_available() -> None:
    response = client_for().get("/health", headers={"X-Request-ID": "demo-request.123"})

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["X-Request-ID"] == "demo-request.123"


def test_health_endpoint_replaces_invalid_request_id() -> None:
    response = client_for().get("/health", headers={"X-Request-ID": "bad\r\nid"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] != "bad\r\nid"
    assert len(response.headers["X-Request-ID"]) == 32


def test_request_id_is_returned_and_written_to_json_log(caplog) -> None:
    caplog.set_level(logging.INFO, logger="agentic_assistant.chat")
    response = client_for().get("/health", headers={"X-Request-ID": "trace-abc"})

    entries = [json.loads(record.message) for record in caplog.records
               if record.name == "agentic_assistant.chat" and record.message.startswith("{")]
    assert response.headers["X-Request-ID"] == "trace-abc"
    assert any(entry["event"] == "http.request" and entry["request_id"] == "trace-abc"
               for entry in entries)


def test_request_id_context_reaches_tool_execution_log(caplog) -> None:
    caplog.set_level(logging.INFO, logger="agentic_assistant.tools")
    from app.observability import reset_request_id, set_request_id

    token = set_request_id("trace-tool")
    try:
        log_event(logging.getLogger("agentic_assistant.tools"), logging.INFO,
                  "agent.tool", tool="calculator", status="completed")
    finally:
        reset_request_id(token)

    entry = json.loads(caplog.records[-1].message)
    assert entry == {
        "event": "agent.tool", "tool": "calculator", "status": "completed",
        "request_id": "trace-tool",
    }


def test_request_id_reaches_tool_log_while_chat_streams(monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO, logger="agentic_assistant.tools")

    async def no_summary(*_args, **_kwargs):
        return "", None

    async def fake_stream(*_args, **_kwargs):
        log_event(logging.getLogger("agentic_assistant.tools"), logging.INFO,
                  "agent.tool", tool="calculator", status="completed")
        yield AgentStreamEvent("token", {"text": "Kết quả."})

    monkeypatch.setattr(agent, "summarize_history_if_needed", no_summary)
    monkeypatch.setattr(agent, "stream_conversation_response", fake_stream)
    client = client_for()
    conversation = client.post("/api/conversations", json={}).json()
    response = client.post(
        "/api/chat/stream",
        headers={"X-Request-ID": "trace-stream"},
        json={"message": "Tính thử", "conversation_id": conversation["id"]},
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "trace-stream"
    tool_events = [json.loads(record.message) for record in caplog.records
                   if record.name == "agentic_assistant.tools"]
    assert tool_events[-1]["request_id"] == "trace-stream"


@pytest.mark.parametrize(
    ("message", "tokens", "provider"),
    [
        ("Xin chào", ("Xin ", "chào!"), "cloud"),
        ("Hello", ("Hello", " there!"), "local"),
    ],
)
def test_chat_stream_returns_sse_tokens(monkeypatch, message, tokens, provider, tmp_path) -> None:
    async def fake_stream(
        _message: str,
        settings: Settings,
        selected_provider: str,
        **_kwargs,
    ) -> AsyncIterator[AgentStreamEvent]:
        assert settings.openai_api_key is not None
        assert selected_provider == provider
        yield AgentStreamEvent("token", {"text": tokens[0]})
        yield AgentStreamEvent("token", {"text": tokens[1]})

    monkeypatch.setattr(agent, "stream_conversation_response", fake_stream)

    response = client_for(database_path=str(tmp_path / "app.db")).post(
        "/api/chat/stream",
        json={"message": message, "provider": provider},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache, no-transform"
    assert f'"status":"started","provider":"{provider}"' in response.text
    token_payloads = [
        json.loads(line.removeprefix("data: "))
        for frame in response.text.strip().split("\n\n")
        for line in frame.splitlines()
        if line.startswith("data: ") and '"text"' in line
    ]
    assert token_payloads == [{"text": token} for token in tokens]
    assert 'event: done\ndata: {"status":"complete"}' in response.text


def test_blank_message_is_rejected() -> None:
    response = client_for().post("/api/chat/stream", json={"message": "   "})

    assert response.status_code == 422


def test_message_over_limit_is_rejected() -> None:
    response = client_for().post(
        "/api/chat/stream",
        json={"message": "x" * 20_001},
    )

    assert response.status_code == 422


def test_unknown_provider_is_rejected() -> None:
    response = client_for().post(
        "/api/chat/stream",
        json={"message": "Hello", "provider": "unknown"},
    )

    assert response.status_code == 422


def test_public_config_lists_available_gemini_models() -> None:
    response = client_for(Settings(gemini_model="gemini-3.6-flash")).get("/api/config")

    assert response.status_code == 200
    config = response.json()
    assert config["gemini_default_model"] == "gemini-3.6-flash"
    assert {item["id"] for item in config["gemini_models"]} >= {
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.1-flash-lite",
    }


def test_selected_gemini_model_is_used_for_summary_and_response(
    monkeypatch, tmp_path
) -> None:
    seen: dict[str, str | None] = {}

    async def fake_summary(*_args, **kwargs):
        seen["summary_model"] = kwargs["model_name"]
        return "", None

    async def fake_stream(
        _message: str,
        _settings: Settings,
        _provider: str,
        **kwargs,
    ) -> AsyncIterator[AgentStreamEvent]:
        seen["response_model"] = kwargs["model_name"]
        yield AgentStreamEvent("token", {"text": "Xin chào!"})

    monkeypatch.setattr(agent, "summarize_history_if_needed", fake_summary)
    monkeypatch.setattr(agent, "stream_conversation_response", fake_stream)
    client = client_for(
        Settings(gemini_api_key="test-key"),
        database_path=str(tmp_path / "app.db"),
    )

    response = client.post(
        "/api/chat/stream",
        json={
            "message": "Xin chào",
            "provider": "gemini",
            "model": "gemini-3.6-flash",
        },
    )

    assert response.status_code == 200
    assert seen == {"summary_model": "gemini-3.6-flash", "response_model": "gemini-3.6-flash"}


def test_unknown_gemini_model_is_rejected(tmp_path) -> None:
    response = client_for(
        Settings(gemini_api_key="test-key"),
        database_path=str(tmp_path / "app.db"),
    ).post(
        "/api/chat/stream",
        json={"message": "Xin chào", "provider": "gemini", "model": "unknown-model"},
    )

    assert response.status_code == 422


def test_missing_api_key_is_returned_as_a_stream_error(tmp_path) -> None:
    response = client_for(
        Settings(openai_api_key=None), database_path=str(tmp_path / "app.db")
    ).post(
        "/api/chat/stream",
        json={"message": "Hello"},
    )

    assert response.status_code == 200
    assert 'event: error\ndata: {"code":"missing_api_key"' in response.text
    assert "OPENAI_API_KEY" in response.text


def test_error_does_not_include_provider_details(monkeypatch, tmp_path) -> None:
    async def failing_stream(
        message: str,
        settings: Settings,
        provider: str,
        **_kwargs,
    ) -> AsyncIterator[AgentStreamEvent]:
        raise RuntimeError("secret provider response")
        yield AgentStreamEvent("token", {"text": "unreachable"})

    monkeypatch.setattr(agent, "stream_conversation_response", failing_stream)
    response = client_for(database_path=str(tmp_path / "app.db")).post(
        "/api/chat/stream", json={"message": "Hello"}
    )

    assert '"code":"provider_error"' in response.text
    assert "secret provider response" not in response.text


@pytest.mark.parametrize(
    ("error_kind", "expected_code"),
    [
        ("authentication", "invalid_api_key"),
        ("rate_limit", "rate_limited"),
        ("timeout", "timeout"),
        ("connection", "network_error"),
    ],
)
def test_openai_errors_are_mapped_to_safe_messages(error_kind, expected_code) -> None:
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    if error_kind == "authentication":
        error = AuthenticationError(
            "secret provider detail",
            response=httpx.Response(401, request=request),
            body={"detail": "secret provider detail"},
        )
    elif error_kind == "rate_limit":
        error = RateLimitError(
            "secret provider detail",
            response=httpx.Response(429, request=request),
            body={"detail": "secret provider detail"},
        )
    elif error_kind == "timeout":
        error = APITimeoutError(request=request)
    else:
        error = APIConnectionError(request=request)

    code, message = public_error(error)

    assert code == expected_code
    assert "secret provider detail" not in message


def test_local_provider_error_messages_point_to_vllm_configuration() -> None:
    request = httpx.Request("POST", "http://127.0.0.1:8001/v1/chat/completions")
    error = APIConnectionError(request=request)

    code, message = public_error(error, provider="local")

    assert code == "local_unavailable"
    assert "VLLM_BASE_URL" in message


def test_chat_page_serves_the_single_page_interface() -> None:
    response = client_for().get("/")

    assert response.status_code == 200
    assert 'id="chat-form"' in response.text
    assert 'id="message-input"' in response.text
    assert 'id="stop-icon"' in response.text
    assert 'id="provider-select"' in response.text
    assert 'value="cloud"' in response.text
    assert 'value="local"' in response.text
    assert 'fetch("/api/chat/stream"' in response.text
    assert "AbortController" in response.text
    assert "activeController?.abort()" in response.text
    assert "renderMarkdown" in response.text
    assert "OPENAI_API_KEY" not in response.text


def test_text_extractor_handles_text_content_blocks() -> None:
    chunk = SimpleNamespace(
        content=[{"type": "text", "text": "first"}, {"type": "image", "url": "hidden"}]
    )

    assert agent._text_from_chunk(chunk) == "first"
