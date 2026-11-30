"""Model stream lifecycle tests for F01."""

import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage

from app import agent
from app.config import Settings


class CloseAwareModel:
    def __init__(self) -> None:
        self.closed = False

    async def astream(self, _messages):
        try:
            yield SimpleNamespace(content="first token")
            await asyncio.Event().wait()
        finally:
            self.closed = True


def test_tool_failure_payload_is_detected() -> None:
    failed = ToolMessage(
        content='{"ok":false,"error":{"code":"search_not_configured"}}',
        tool_call_id="call-1",
    )
    succeeded = ToolMessage(content='{"ok":true,"sources":[]}', tool_call_id="call-2")

    assert agent.ToolExecutionMiddleware._tool_result_failed(failed) is True
    assert agent.ToolExecutionMiddleware._tool_result_failed(succeeded) is False


def test_gemini_thought_signature_is_preserved_on_stream_and_replay() -> None:
    model = agent.GeminiChatOpenAI(
        api_key="test-key",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        model="gemini-3.8-flash",
    )
    tool_call = {
        "id": "call-1",
        "type": "function",
        "function": {"name": "web_search", "arguments": '{"query":"coffee"}'},
        "extra_content": {"google": {"thought_signature": "signature-1"}},
    }
    stream_chunk = {
        "choices": [{"delta": {"role": "assistant", "tool_calls": [tool_call]}}]
    }

    generation_chunk = model._convert_chunk_to_generation_chunk(
        stream_chunk, AIMessageChunk, {}
    )

    assert generation_chunk is not None
    signature_key = agent._GEMINI_SIGNATURES_KEY
    assert generation_chunk.message.additional_kwargs[signature_key] == {
        "call-1": "signature-1"
    }

    response = {
        "model": "gemini-3.8-flash",
        "choices": [
            {
                "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                "finish_reason": "tool_calls",
            }
        ],
    }
    message = model._create_chat_result(response).generations[0].message
    request = model._get_request_payload(
        [
            HumanMessage(content="Find today's coffee price."),
            message,
            ToolMessage(content="Search results", tool_call_id="call-1", name="web_search"),
        ]
    )

    assert request["messages"][1]["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "signature-1"}
    }


async def test_closing_response_stream_closes_model_stream(monkeypatch) -> None:
    model = CloseAwareModel()
    monkeypatch.setattr(agent, "build_chat_model", lambda _settings, _provider: model)
    stream = agent.stream_chat_response("hello", Settings(openai_api_key="test-key"))

    assert await anext(stream) == "first token"
    await stream.aclose()

    assert model.closed is True


def test_model_uses_configured_provider_settings(monkeypatch) -> None:
    captured = {}

    def fake_chat_openai(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(agent, "ChatOpenAI", fake_chat_openai)
    settings = Settings(
        openai_api_key="secret-test-key",
        openai_model="configured-model",
        temperature=0.25,
        llm_timeout_seconds=12,
    )

    model = agent.build_chat_model(settings)

    assert model is not None
    assert captured == {
        "api_key": "secret-test-key",
        "model": "configured-model",
        "temperature": 0.25,
        "timeout": 12,
        "max_retries": 0,
    }


def test_local_model_uses_vllm_openai_compatible_endpoint(monkeypatch) -> None:
    captured = {}

    def fake_chat_openai(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(agent, "ChatOpenAI", fake_chat_openai)
    settings = Settings(
        vllm_base_url="http://127.0.0.1:8001/v1/",
        vllm_api_key="local-token",
        vllm_model="test/local-model",
    )

    agent.build_chat_model(settings, "local")

    assert captured == {
        "api_key": "local-token",
        "base_url": "http://127.0.0.1:8001/v1",
        "model": "test/local-model",
        "timeout": 60,
        "max_retries": 0,
        "stream_usage": False,
    }


def test_settings_read_environment_without_exposing_key(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "environment-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "environment-model")
    monkeypatch.setenv("TEMPERATURE", "0.4")
    monkeypatch.setenv("VLLM_MODEL", "environment/local-model")
    monkeypatch.setenv("VLLM_BASE_URL", "http://localhost:8001/v1/")

    settings = Settings(_env_file=None)

    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "environment-test-key"
    assert settings.openai_model == "environment-model"
    assert settings.vllm_model == "environment/local-model"
    assert settings.vllm_base_url == "http://localhost:8001/v1"
    assert settings.temperature == 0.4
    assert "environment-test-key" not in repr(settings)
