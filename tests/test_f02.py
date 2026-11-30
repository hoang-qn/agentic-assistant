"""Tool loop, validation, limits, and progress streaming coverage for F02."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from pydantic import PrivateAttr

from app import agent, main
from app.config import Settings
from app.main import create_app
from app.tools import ToolRegistry

pytestmark = pytest.mark.usefixtures("without_tool_router")


class ScriptedChatModel(BaseChatModel):
    """Deterministic model used to exercise create_agent without network calls."""

    _responses: list[AIMessage] = PrivateAttr()
    _seen_messages: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    def __init__(self, responses: list[AIMessage]) -> None:
        super().__init__()
        self._responses = list(responses)

    @property
    def _llm_type(self) -> str:
        return "scripted-test-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {}

    def bind_tools(self, tools, **kwargs):
        del tools, kwargs
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        del stop, run_manager, kwargs
        self._seen_messages.append(list(messages))
        if not self._responses:
            raise AssertionError("The agent called the model more times than the test scripted.")
        return ChatResult(generations=[ChatGeneration(message=self._responses.pop(0))])


def tool_call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def tool_message_from_model(messages: list[BaseMessage]) -> list[ToolMessage]:
    return [message for message in messages if isinstance(message, ToolMessage)]


async def run_stream(
    monkeypatch,
    tmp_path: Path,
    model: ScriptedChatModel,
    tools,
    settings: Settings | None = None,
    message: str = "Run the requested operation",
):
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: model)
    monkeypatch.setattr(agent, "get_agent_tools", lambda: tuple(tools))
    configured = settings or Settings(openai_api_key="test-key")
    stream = agent.stream_conversation_response(
        message,
        configured,
        "cloud",
        thread_id="f02-test-thread",
        database_path=str(tmp_path / "data" / "app.db"),
        history=[],
        user_message_id="user-message-1",
        assistant_message_id="assistant-message-1",
    )
    return [event async for event in stream]


@pytest.mark.asyncio
async def test_simple_question_does_not_call_tools(monkeypatch, tmp_path) -> None:
    model = ScriptedChatModel([AIMessage(content="Chào bạn!")])
    events = await run_stream(monkeypatch, tmp_path, model, tools=[])

    assert "".join(event.data["text"] for event in events if event.event == "token") == "Chào bạn!"
    assert not [event for event in events if event.event == "tool"]


@pytest.mark.asyncio
async def test_configured_mcp_tool_is_available_for_normal_language_request(
    monkeypatch, tmp_path
) -> None:
    from app import mcp_integration

    calls = []

    @tool
    def mcp_demo_get_project_status(project: str) -> str:
        """Get the status of a configured project."""
        calls.append(project)
        return "active"

    async def configured_tools(_path):
        return [mcp_demo_get_project_status]

    monkeypatch.setattr(mcp_integration, "agent_mcp_tools", configured_tools)
    model = ScriptedChatModel([
        tool_call("mcp_demo_get_project_status", {"project": "Aurora"}, "mcp-call"),
        AIMessage(content="Dự án Aurora đang hoạt động."),
    ])
    events = await run_stream(
        monkeypatch, tmp_path, model, tools=[],
        settings=Settings(_env_file=None, openai_api_key="test-key"),
        message="Check the status of project Aurora",
    )

    assert calls == ["Aurora"]
    assert any(event.event == "token" for event in events)


@pytest.mark.asyncio
async def test_agent_runs_two_tools_sequentially_then_answers(monkeypatch, tmp_path) -> None:
    calls: list[str] = []

    @tool
    def add(left: int, right: int) -> int:
        """Add two integers."""
        calls.append("add")
        return left + right

    @tool
    def double(value: int) -> int:
        """Double an integer."""
        calls.append("double")
        return value * 2

    model = ScriptedChatModel(
        [
            tool_call("add", {"left": 2, "right": 3}, "call-add"),
            tool_call("double", {"value": 5}, "call-double"),
            AIMessage(content="Kết quả là 10."),
        ]
    )
    events = await run_stream(monkeypatch, tmp_path, model, [add, double])

    assert calls == ["add", "double"]
    assert [event.data["status"] for event in events if event.event == "tool"] == [
        "started",
        "completed",
        "started",
        "completed",
    ]
    tool_results = tool_message_from_model(model._seen_messages[2])
    assert [message.content for message in tool_results] == ["5", "10"]


@pytest.mark.asyncio
async def test_invalid_arguments_are_rejected_by_tool_schema(monkeypatch, tmp_path) -> None:
    calls: list[int] = []

    @tool
    def count_items(count: int) -> int:
        """Return the number passed in."""
        calls.append(count)
        return count

    model = ScriptedChatModel(
        [
            tool_call("count_items", {"count": "not-an-integer"}, "call-invalid"),
            AIMessage(content="I could not validate those arguments."),
        ]
    )
    events = await run_stream(monkeypatch, tmp_path, model, [count_items])
    tool_messages = tool_message_from_model(model._seen_messages[1])

    assert calls == []
    assert tool_messages and tool_messages[0].status == "error"
    assert json.loads(tool_messages[0].content)["error"]["code"] == "invalid_arguments"
    assert events[-1].event == "token", [(event.event, event.data) for event in events]


@pytest.mark.asyncio
async def test_tool_exception_returns_structured_error(monkeypatch, tmp_path) -> None:
    @tool
    def fail_safely(value: str) -> str:
        """A test tool that raises an exception."""
        del value
        raise RuntimeError("private backend detail")

    model = ScriptedChatModel(
        [
            tool_call("fail_safely", {"value": "x"}, "call-fail"),
            AIMessage(content="The operation failed."),
        ]
    )
    events = await run_stream(monkeypatch, tmp_path, model, [fail_safely])
    tool_messages = tool_message_from_model(model._seen_messages[1])

    assert json.loads(tool_messages[0].content) == {
        "ok": False,
        "error": {
            "code": "tool_execution_failed",
            "message": "The tool failed to execute. Do not assume it succeeded.",
        },
    }
    assert "private backend detail" not in tool_messages[0].content
    assert {"name": "fail_safely", "status": "error"} in [
        event.data for event in events if event.event == "tool"
    ]


@pytest.mark.asyncio
async def test_slow_async_tool_times_out_and_agent_finishes(monkeypatch, tmp_path) -> None:
    @tool
    async def slow_lookup(value: str) -> str:
        """Simulate a slow async operation."""
        del value
        await asyncio.sleep(0.2)
        return "too late"

    model = ScriptedChatModel(
        [
            tool_call("slow_lookup", {"value": "x"}, "call-slow"),
            AIMessage(content="The lookup timed out."),
        ]
    )
    settings = Settings(openai_api_key="test-key", tool_timeout_seconds=0.02)
    events = await run_stream(monkeypatch, tmp_path, model, [slow_lookup], settings)
    tool_messages = tool_message_from_model(model._seen_messages[1])

    assert json.loads(tool_messages[0].content)["error"]["code"] == "tool_timeout"
    assert [event.data["status"] for event in events if event.event == "tool"] == [
        "started",
        "error",
    ]


@pytest.mark.asyncio
async def test_max_tool_calls_prevents_further_execution(monkeypatch, tmp_path) -> None:
    calls: list[str] = []

    @tool
    def first_tool(value: str) -> str:
        """Run the first operation."""
        calls.append("first")
        return value

    @tool
    def second_tool(value: str) -> str:
        """Run the second operation."""
        calls.append("second")
        return value

    model = ScriptedChatModel(
        [
            tool_call("first_tool", {"value": "one"}, "call-one"),
            tool_call("second_tool", {"value": "two"}, "call-two"),
            AIMessage(content="I stopped because the tool limit was reached."),
        ]
    )
    events = await run_stream(
        monkeypatch,
        tmp_path,
        model,
        [first_tool, second_tool],
        Settings(openai_api_key="test-key", max_tool_calls=1),
    )

    assert calls == ["first"]
    assert events[-1].event == "token"
    limit_result = tool_message_from_model(model._seen_messages[2])
    assert json.loads(limit_result[-1].content)["error"]["code"] == "tool_call_limit"


@pytest.mark.asyncio
async def test_repeated_tool_requests_stop_at_graph_safety_limit(monkeypatch, tmp_path) -> None:
    calls = 0

    @tool
    def repeat(value: str) -> str:
        """Return a value for a repeated-call limit test."""
        nonlocal calls
        calls += 1
        return value

    model = ScriptedChatModel(
        [
            tool_call("repeat", {"value": str(index)}, f"call-{index}")
            for index in range(20)
        ]
    )
    events = await run_stream(
        monkeypatch,
        tmp_path,
        model,
        [repeat],
        Settings(openai_api_key="test-key", max_tool_calls=1),
    )

    assert calls == 1
    assert events[-1].event == "token"
    assert "đạt giới hạn an toàn" in events[-1].data["text"]


@pytest.mark.asyncio
async def test_unknown_tool_is_rejected_and_not_executed(monkeypatch, tmp_path) -> None:
    calls: list[str] = []

    @tool
    def known_tool(value: str) -> str:
        """A tool that is known to the registry."""
        calls.append(value)
        return value

    model = ScriptedChatModel(
        [
            tool_call("not_registered", {"value": "secret"}, "call-unknown"),
            AIMessage(content="The requested tool is unavailable."),
        ]
    )
    events = await run_stream(monkeypatch, tmp_path, model, [known_tool])

    assert calls == []
    error_messages = tool_message_from_model(model._seen_messages[1])
    assert error_messages
    assert error_messages[0].status == "error"
    assert json.loads(error_messages[0].content)["error"]["code"] == "unknown_tool"
    assert events[-1].event == "token"


@pytest.mark.asyncio
async def test_configured_retry_retries_a_failed_tool(monkeypatch, tmp_path) -> None:
    attempts = 0

    @tool
    def flaky(value: str) -> str:
        """Fail once, then return a result."""
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("temporary failure")
        return value

    model = ScriptedChatModel(
        [tool_call("flaky", {"value": "ready"}, "call-flaky"), AIMessage(content="Done.")]
    )
    await run_stream(
        monkeypatch,
        tmp_path,
        model,
        [flaky],
        Settings(openai_api_key="test-key", tool_max_retries=1),
    )

    assert attempts == 2


def test_tool_registry_rejects_duplicate_names() -> None:
    registry = ToolRegistry()

    def tool_one(value: str) -> str:
        """First registration."""
        return value

    def tool_two(value: str) -> str:
        """Second registration with the same name."""
        return value

    tool_two.__name__ = tool_one.__name__
    registry.register(tool_one)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(tool_two)


def test_chat_api_streams_tool_progress_to_browser(tmp_path, monkeypatch) -> None:
    @tool
    def echo(value: str) -> str:
        """Return the supplied value."""
        return value

    model = ScriptedChatModel(
        [tool_call("echo", {"value": "ok"}, "call-echo"), AIMessage(content="Đã xong.")]
    )
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: model)
    monkeypatch.setattr(agent, "get_agent_tools", lambda: (echo,))

    async def no_summary(*_args, **_kwargs):
        return "", None

    monkeypatch.setattr(main.agent, "summarize_history_if_needed", no_summary)
    client = TestClient(
        create_app(Settings(openai_api_key="test-key", database_path=str(tmp_path / "app.db")))
    )
    conversation = client.post("/api/conversations", json={}).json()
    response = client.post(
        "/api/chat/stream",
        json={"message": "Run echo", "conversation_id": conversation["id"]},
    )

    assert response.status_code == 200
    assert 'event: tool\ndata: {"name":"echo","status":"started"}' in response.text
    assert 'event: tool\ndata: {"name":"echo","status":"completed"}' in response.text
    assert 'event: token\ndata: {"text":"Đã xong."}' in response.text
    assert 'event: done\ndata: {"status":"complete"}' in response.text
