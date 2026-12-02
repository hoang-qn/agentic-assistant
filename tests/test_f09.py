"""Persistence, thread-memory, and lifecycle coverage for F09."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import PrivateAttr

from app import agent, main
from app.config import Settings
from app.main import create_app
from app.storage import ConversationStore

pytestmark = pytest.mark.usefixtures("without_tool_router")


def make_client(database_path) -> TestClient:
    return TestClient(
        create_app(
            Settings(
                openai_api_key="test-key",
                database_path=str(database_path),
            )
        )
    )


def new_id() -> str:
    return str(uuid.uuid4())


async def collect(stream: AsyncIterator[str]) -> str:
    chunks: list[str] = []
    async for event in stream:
        if isinstance(event, str):
            chunks.append(event)
        elif event.event == "token":
            chunks.append(event.data["text"])
    return "".join(chunks)


class RecordingModel(BaseChatModel):
    """Chat model fake that records agent prompts and returns a fixed response."""

    _sink: list[list[object]] = PrivateAttr()
    _answer: str = PrivateAttr()

    def __init__(self, sink: list[list[object]], answer: str = "answer") -> None:
        super().__init__()
        self._sink = sink
        self._answer = answer

    def bind_tools(self, tools, **kwargs):
        del tools, kwargs
        return self

    @property
    def _llm_type(self) -> str:
        return "f09-recording-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {}

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        del stop, run_manager, kwargs
        self._sink.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self._answer))])


@pytest.mark.asyncio
async def test_sqlite_conversations_persist_and_delete_messages(tmp_path) -> None:
    database_path = tmp_path / "app.db"
    first_store = ConversationStore(str(database_path))
    conversation = await first_store.create_conversation()
    user_id = await first_store.add_message(
        conversation["id"], "user", "Nhớ giúp tôi tên là Hoàng", "complete"
    )
    assistant_id = await first_store.add_message(
        conversation["id"], "assistant", "Mình sẽ nhớ trong cuộc trò chuyện này.", "pending"
    )
    await first_store.finish_message(
        assistant_id,
        conversation["id"],
        "Mình sẽ nhớ trong cuộc trò chuyện này.",
        "complete",
    )

    restarted_store = ConversationStore(str(database_path))
    restored = await restarted_store.get_conversation(conversation["id"])
    messages = await restarted_store.list_messages(conversation["id"])

    assert restored is not None
    assert restored["thread_id"] == conversation["thread_id"]
    assert [message["id"] for message in messages] == [user_id, assistant_id]
    assert [message["status"] for message in messages] == ["complete", "complete"]

    assert await restarted_store.rename_conversation(conversation["id"], "Tên mới")
    assert (await restarted_store.get_conversation(conversation["id"]))["title"] == "Tên mới"
    deleted_thread = await restarted_store.delete_conversation(conversation["id"])
    assert deleted_thread == conversation["thread_id"]
    assert await restarted_store.get_conversation(conversation["id"]) is None
    assert await restarted_store.list_messages(conversation["id"]) == []


@pytest.mark.asyncio
async def test_pending_assistant_message_is_recovered_as_interrupted(tmp_path) -> None:
    database_path = tmp_path / "app.db"
    store = ConversationStore(str(database_path))
    conversation = await store.create_conversation()
    await store.add_message(conversation["id"], "user", "Xin chào", "complete")
    assistant_id = await store.add_message(conversation["id"], "assistant", "", "pending")

    restarted_store = ConversationStore(str(database_path))
    messages = await restarted_store.list_messages(conversation["id"])

    assert messages[-1]["id"] == assistant_id
    assert messages[-1]["status"] == "interrupted"


def test_conversation_api_crud_and_checkpoint_cleanup(tmp_path, monkeypatch) -> None:
    client = make_client(tmp_path / "app.db")
    deleted_threads: list[tuple[str, str]] = []

    async def fake_delete_checkpoint(database_path: str, thread_id: str) -> None:
        deleted_threads.append((database_path, thread_id))

    monkeypatch.setattr(main.agent, "delete_conversation_checkpoint", fake_delete_checkpoint)

    created = client.post("/api/conversations", json={"title": "  Dự án  "})
    assert created.status_code == 201
    conversation = created.json()
    assert conversation["title"] == "Dự án"
    assert "thread_id" not in conversation

    listed = client.get("/api/conversations")
    assert listed.status_code == 200
    assert listed.json()[0]["id"] == conversation["id"]

    renamed = client.patch(f"/api/conversations/{conversation['id']}", json={"title": "Lịch sử"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Lịch sử"

    deleted = client.delete(f"/api/conversations/{conversation['id']}")
    assert deleted.status_code == 204
    assert deleted_threads
    assert deleted_threads[0][0] == str((tmp_path / "app.db").resolve())
    assert client.get(f"/api/conversations/{conversation['id']}/messages").status_code == 404


def test_chat_stream_persists_turns_and_uses_conversation_thread(tmp_path, monkeypatch) -> None:
    client = make_client(tmp_path / "app.db")
    conversation = client.post("/api/conversations", json={}).json()
    seen: list[dict[str, object]] = []

    async def fake_summary(*_args, **_kwargs):
        return "", None

    async def fake_stream(
        _message: str,
        _settings: Settings,
        _provider: str,
        **kwargs,
    ) -> AsyncIterator[str]:
        seen.append(kwargs)
        yield "Có, mình nhớ."

    monkeypatch.setattr(main.agent, "summarize_history_if_needed", fake_summary)
    monkeypatch.setattr(main.agent, "stream_conversation_response", fake_stream)

    for message in ("Tên tôi là Hoàng.", "Tôi vừa nói tên gì?"):
        response = client.post(
            "/api/chat/stream",
            json={
                "message": message,
                "provider": "cloud",
                "conversation_id": conversation["id"],
            },
        )
        assert response.status_code == 200
        assert 'event: done\ndata: {"status":"complete"}' in response.text

    messages = client.get(f"/api/conversations/{conversation['id']}/messages").json()
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert all(message["status"] == "complete" for message in messages)
    assert seen[0]["thread_id"] == seen[1]["thread_id"]
    assert seen[1]["history"] == messages[:2]


@pytest.mark.asyncio
async def test_langgraph_checkpoint_restores_context_and_isolates_threads(
    tmp_path, monkeypatch
) -> None:
    database_path = tmp_path / "data" / "app.db"
    calls: list[list[object]] = []

    monkeypatch.setattr(
        agent,
        "build_chat_model",
        lambda *_args: RecordingModel(calls),
    )
    settings = Settings(openai_api_key="test-key")

    async def ask(thread_id: str, question: str) -> None:
        await collect(
            agent.stream_conversation_response(
                question,
                settings,
                "cloud",
                thread_id=thread_id,
                database_path=str(database_path),
                history=[],
                user_message_id=new_id(),
                assistant_message_id=new_id(),
            )
        )

    await ask("thread-a", "Tên tôi là Hoàng.")
    await ask("thread-a", "Tôi tên gì?")
    await ask("thread-b", "Cuộc trò chuyện mới.")

    assert any(
        message.type == "human" and message.content == "Tên tôi là Hoàng." for message in calls[1]
    )
    assert not any(
        message.type == "human" and message.content == "Tên tôi là Hoàng." for message in calls[2]
    )
    await agent.delete_conversation_checkpoint(str(database_path), "thread-a")
    await ask("thread-a", "Bắt đầu lại nhé.")
    assert not any(
        message.type == "human" and message.content == "Tên tôi là Hoàng." for message in calls[3]
    )


@pytest.mark.asyncio
async def test_checkpoint_context_window_drops_old_turns(tmp_path, monkeypatch) -> None:
    database_path = tmp_path / "app.db"
    settings = Settings(openai_api_key="test-key", max_context_messages=4, max_context_chars=4_000)
    seen: list[list[object]] = []

    history = [
        {
            "id": f"history-{index}",
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"Turn {index}",
            "status": "complete",
        }
        for index in range(8)
    ]
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: RecordingModel(seen))
    await collect(
        agent.stream_conversation_response(
            "Current turn",
            settings,
            "cloud",
            thread_id="bounded-thread",
            database_path=str(database_path),
            history=history,
            user_message_id=new_id(),
            assistant_message_id=new_id(),
        )
    )

    context = seen[0][1:]
    assert len(context) <= settings.max_context_messages
    assert context[0].type == "human"
    assert context[-1].content == "Current turn"
    assert not any(message.content == "Turn 0" for message in context)


@pytest.mark.asyncio
async def test_checkpoint_context_is_bounded_and_old_turns_are_summarized(
    tmp_path, monkeypatch
) -> None:
    settings = Settings(openai_api_key="test-key", max_context_messages=4, max_context_chars=4_000)
    history = [
        {
            "id": f"message-{index}",
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"Nội dung lượt {index}",
            "status": "complete",
        }
        for index in range(8)
    ]
    summary_prompts: list[str] = []

    class SummaryModel:
        async def ainvoke(self, messages):
            summary_prompts.append(messages[1][1])
            return AIMessage(content=f"Bản tóm tắt {len(summary_prompts)}")

    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: SummaryModel())
    summary, through = await agent.summarize_history_if_needed(
        "Câu mới",
        settings,
        "cloud",
        history,
        existing_summary="",
        summarized_through_message_id=None,
    )

    assert summary.startswith("Bản tóm tắt")
    assert through == "message-5"
    assert summary_prompts
    assert "Nội dung lượt 0" in summary_prompts[0]

    updated_summary, updated_through = await agent.summarize_history_if_needed(
        "Câu tiếp",
        settings,
        "cloud",
        history,
        existing_summary=summary,
        summarized_through_message_id=through,
    )
    assert updated_summary == summary
    assert updated_through == through
    assert len(summary_prompts) == 1


@pytest.mark.asyncio
async def test_context_compacts_before_reaching_full_budget(monkeypatch) -> None:
    settings = Settings(
        openai_api_key="test-key",
        max_context_messages=10,
        max_context_chars=4_000,
        context_compact_threshold=0.8,
    )
    history = [
        {
            "id": f"message-{index}",
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"Turn {index}",
            "status": "complete",
        }
        for index in range(8)
    ]
    calls: list[list[object]] = []
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: RecordingModel(calls, "Summary"))

    summary, through = await agent.summarize_history_if_needed(
        "New turn",
        settings,
        "cloud",
        history,
        existing_summary="",
        summarized_through_message_id=None,
    )

    assert summary == "Summary"
    assert through == "message-1"
    assert len(history) + 1 < settings.max_context_messages


@pytest.mark.asyncio
async def test_context_compacts_at_eighty_percent_of_character_budget(monkeypatch) -> None:
    settings = Settings(
        openai_api_key="test-key",
        max_context_messages=20,
        max_context_chars=4_000,
        context_compact_threshold=0.8,
    )
    history = [
        {"id": "old-user", "role": "user", "content": "u" * 1_500, "status": "complete"},
        {
            "id": "old-assistant",
            "role": "assistant",
            "content": "a" * 1_500,
            "status": "complete",
        },
    ]
    calls: list[list[object]] = []
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: RecordingModel(calls, "Summary"))

    summary, through = await agent.summarize_history_if_needed(
        "x" * 200,
        settings,
        "cloud",
        history,
        existing_summary="",
        summarized_through_message_id=None,
    )

    assert summary == "Summary"
    assert through == "old-assistant"
    assert 3_200 < settings.max_context_chars


@pytest.mark.asyncio
async def test_summarized_turns_are_excluded_from_model_context(tmp_path, monkeypatch) -> None:
    seen: list[list[object]] = []
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: RecordingModel(seen))
    history = [
        {
            "id": f"history-{index}",
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"Turn {index}",
            "status": "complete",
        }
        for index in range(4)
    ]

    await collect(
        agent.stream_conversation_response(
            "Current turn",
            Settings(openai_api_key="test-key"),
            "cloud",
            thread_id="compacted-thread",
            database_path=str(tmp_path / "app.db"),
            history=history,
            user_message_id=new_id(),
            assistant_message_id=new_id(),
            summary="Earlier turns summarized",
            summarized_through_message_id="history-1",
        )
    )

    contents = [message.content for message in seen[0]]
    assert "Earlier turns summarized" in contents[0]
    assert "Turn 0" not in contents
    assert "Turn 1" not in contents
    assert "Turn 2" in contents
    assert "Turn 3" in contents


@pytest.mark.asyncio
async def test_cancelled_stream_does_not_checkpoint_partial_turn(tmp_path, monkeypatch) -> None:
    database_path = tmp_path / "app.db"
    closed = asyncio.Event()
    seen: list[list[object]] = []

    class BlockingModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "f09-blocking-model"

        @property
        def _identifying_params(self) -> dict[str, Any]:
            return {}

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            del messages, stop, run_manager, kwargs
            raise NotImplementedError

        def bind_tools(self, tools, **kwargs):
            del tools, kwargs
            return self

        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            del stop, run_manager, kwargs
            seen.append(messages)
            try:
                yield ChatGenerationChunk(message=AIMessageChunk(content="partial"))
                await asyncio.Event().wait()
            finally:
                closed.set()

    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: BlockingModel())

    async def select_no_tools(*_args, **_kwargs):
        return [], True

    monkeypatch.setattr(agent, "_select_tools_with_model", select_no_tools)
    stream = agent.stream_conversation_response(
        "Câu bị hủy",
        Settings(openai_api_key="test-key", database_path=str(database_path)),
        "cloud",
        thread_id="cancelled-thread",
        database_path=str(database_path),
        history=[],
        user_message_id=new_id(),
        assistant_message_id=new_id(),
    )

    first_event = await anext(stream)
    if first_event.event == "route":
        first_event = await anext(stream)
    assert first_event.event == "token"
    assert first_event.data["text"] == "partial"
    await stream.aclose()
    assert closed.is_set()

    monkeypatch.setattr(
        agent,
        "build_chat_model",
        lambda *_args: RecordingModel(seen, "fresh"),
    )
    await collect(
        agent.stream_conversation_response(
            "Câu tiếp theo",
            Settings(openai_api_key="test-key", database_path=str(database_path)),
            "cloud",
            thread_id="cancelled-thread",
            database_path=str(database_path),
            history=[],
            user_message_id=new_id(),
            assistant_message_id=new_id(),
        )
    )
    assert not any(
        message.type == "human" and message.content == "Câu bị hủy" for message in seen[-1]
    )
