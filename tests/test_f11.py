"""Opt-in memory persistence, privacy, UI/API, and cross-conversation coverage for F11."""

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from app import agent
from app.config import Settings, reset_settings_context, set_settings_context
from app.main import create_app
from app.memory import (
    MemoryRepository,
    SensitiveMemoryError,
    forget_user_memory,
    save_user_memory,
    validate_memory_content,
)

pytestmark = pytest.mark.usefixtures("without_tool_router")


def test_memory_store_updates_by_key_scopes_and_searches_relevant_items(tmp_path) -> None:
    database = str(tmp_path / "memories.db")
    repository = MemoryRepository(database)
    preference = repository.upsert_memory(
        "response_language", "Prefers technical explanations in Vietnamese.", "preference"
    )
    unrelated = repository.upsert_memory(
        "favorite_drink", "Likes iced coffee.", "fact"
    )
    updated = repository.upsert_memory(
        "response_language", "Prefers concise technical explanations in Vietnamese.", "preference"
    )

    assert updated["id"] == preference["id"]
    assert updated["created_at"] == preference["created_at"]
    assert updated["updated_at"] >= preference["updated_at"]
    assert len(repository.list_memories()) == 2
    relevant = repository.search_relevant("Explain a Transformer architecture")
    assert [item["key"] for item in relevant] == ["response_language"]
    assert unrelated["key"] not in {item["key"] for item in relevant}
    assert MemoryRepository(database, user_id="another-local-user").list_memories() == []


@pytest.mark.parametrize(
    "content",
    [
        "My password is hunter2",
        "API key: sk-example-secret",
        "Please keep my credit card number",
        "CVV is 123",
        "Số điện thoại là 0901234567",
        "-----BEGIN RSA PRIVATE KEY-----",
        "Số căn cước của tôi là 012345678901",
    ],
)
def test_memory_store_rejects_secrets_and_sensitive_identifiers(content, tmp_path) -> None:
    with pytest.raises(SensitiveMemoryError):
        validate_memory_content(content)
    with pytest.raises(SensitiveMemoryError):
        MemoryRepository(str(tmp_path / "private.db")).upsert_memory(
            "private_value", content, "fact"
        )


def test_memory_store_updates_and_deletes_only_owned_rows(tmp_path) -> None:
    database = str(tmp_path / "memory-delete.db")
    repository = MemoryRepository(database)
    item = repository.upsert_memory("project_name", "The project is Atlas.", "project")
    foreign = MemoryRepository(database, user_id="different-user")

    assert foreign.delete_memory(item["id"]) is False
    changed = repository.update_memory(
        item["id"], "project_name", "The project is Atlas Assistant.", "project"
    )
    assert changed is not None
    assert changed["id"] == item["id"]
    assert changed["content"] == "The project is Atlas Assistant."
    assert repository.delete_memory(item["id"]) is True
    assert repository.delete_memory(item["id"]) is False
    assert repository.search_relevant("Atlas") == []


def test_memory_write_permission_requires_a_direct_positive_user_request() -> None:
    assert agent.memory_write_requested("Hãy ghi nhớ tôi thích câu trả lời bằng tiếng Việt.")
    assert agent.memory_write_requested("Remember that I prefer concise answers.")
    assert agent.memory_write_requested("Can you remember that I prefer Vietnamese?")
    assert not agent.memory_write_requested("Do you remember my preferred language?")
    assert not agent.memory_write_requested("Đừng ghi nhớ mật khẩu này.")
    assert not agent.memory_write_requested("Explain how long-term memory works.")


class NoopIndex:
    def index_document(self, _document: dict[str, Any]) -> list[Any]:
        return []

    def delete_document(self, _document_id: str) -> None:
        return None


def test_memory_api_supports_create_list_update_delete_and_privacy_rejection(tmp_path) -> None:
    settings = Settings(
        database_path=str(tmp_path / "api.db"), upload_dir=str(tmp_path / "uploads")
    )
    client = TestClient(create_app(settings, rag_index=NoopIndex()))

    assert client.get("/api/memories").json() == []
    created = client.post(
        "/api/memories",
        json={
            "key": "response_language",
            "category": "preference",
            "content": "Prefers technical answers in Vietnamese.",
        },
    )
    assert created.status_code == 201
    item = created.json()
    assert item["key"] == "response_language"
    assert item["category"] == "preference"

    duplicate = client.post(
        "/api/memories",
        json={
            "key": "response_language",
            "category": "preference",
            "content": "Prefers concise technical answers in Vietnamese.",
        },
    )
    assert duplicate.status_code == 201
    assert duplicate.json()["id"] == item["id"]
    assert len(client.get("/api/memories").json()) == 1

    other = client.post(
        "/api/memories",
        json={"key": "favorite_drink", "category": "fact", "content": "Likes iced coffee."},
    )
    assert other.status_code == 201
    collision = client.patch(
        f"/api/memories/{item['id']}",
        json={"key": "favorite_drink", "category": "fact", "content": "Conflicting key."},
    )
    assert collision.status_code == 409
    assert len(client.get("/api/memories").json()) == 2

    edited = client.patch(
        f"/api/memories/{item['id']}",
        json={
            "key": "response_language",
            "category": "preference",
            "content": "Prefers technical answers in English.",
        },
    )
    assert edited.status_code == 200
    assert edited.json()["content"].endswith("English.")
    assert client.delete(f"/api/memories/{item['id']}").status_code == 204
    assert client.delete(f"/api/memories/{other.json()['id']}").status_code == 204
    assert client.get("/api/memories").json() == []
    assert client.delete(f"/api/memories/{item['id']}").status_code == 404
    assert client.patch(
        f"/api/memories/{'f' * 32}",
        json={"key": "x", "category": "fact", "content": "Missing."},
    ).status_code == 404
    sensitive = client.post(
        "/api/memories",
        json={"key": "credential", "category": "fact", "content": "My password is hunter2"},
    )
    assert sensitive.status_code == 422

    page = client.get("/")
    assert page.status_code == 200
    assert 'id="memory-list"' in page.text
    assert 'id="memory-form"' in page.text
    assert 'id="memory-add-button"' in page.text


def test_application_lifespan_initializes_all_tables_for_a_fresh_database(tmp_path) -> None:
    settings = Settings(
        database_path=str(tmp_path / "fresh-start.db"),
        upload_dir=str(tmp_path / "fresh-uploads"),
    )
    with TestClient(create_app(settings, rag_index=NoopIndex())) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/memories").json() == []
        assert client.get("/api/files").json() == []


@pytest.mark.asyncio
async def test_agent_memory_tools_require_consent_and_support_upsert_and_forget(
    tmp_path,
) -> None:
    database = str(tmp_path / "tool.db")
    settings = Settings(database_path=database, upload_dir=str(tmp_path / "uploads"))
    settings_token = set_settings_context(settings)
    denied = await save_user_memory.ainvoke(
        {
            "memory_key": "response_language",
            "category": "preference",
            "content": "Prefers Vietnamese answers.",
        }
    )
    assert json.loads(denied)["ok"] is False
    assert MemoryRepository(database).list_memories() == []

    permission = agent.set_memory_write_permission(True)
    try:
        saved = json.loads(
            await save_user_memory.ainvoke(
                {
                    "memory_key": "response_language",
                    "category": "preference",
                    "content": "Prefers Vietnamese answers.",
                }
            )
        )
        assert saved["ok"] is True
        updated = json.loads(
            await save_user_memory.ainvoke(
                {
                    "memory_key": "response_language",
                    "category": "preference",
                    "content": "Prefers concise Vietnamese answers.",
                }
            )
        )
        assert updated["memory"]["id"] == saved["memory"]["id"]
        forgotten = json.loads(
            await forget_user_memory.ainvoke({"memory_key": "response_language"})
        )
        assert forgotten == {"ok": True, "deleted": True}
        assert MemoryRepository(database).list_memories() == []
    finally:
        agent.reset_memory_write_permission(permission)
        reset_settings_context(settings_token)


class MemoryContextModel(BaseChatModel):
    _seen_messages: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "f11-memory-context-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {}

    def bind_tools(self, tools, **kwargs):
        del tools, kwargs
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        del stop, run_manager, kwargs
        self._seen_messages.append(list(messages))
        answer = AIMessage(content="I will follow the saved preference.")
        return ChatResult(generations=[ChatGeneration(message=answer)])


class MemoryWriteModel(BaseChatModel):
    _responses: list[AIMessage] = PrivateAttr()

    def __init__(self) -> None:
        super().__init__()
        self._responses = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "save_user_memory",
                        "args": {
                            "memory_key": "response_language",
                            "category": "preference",
                            "content": "Prefers technical responses in Vietnamese.",
                        },
                        "id": "save-memory-one",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Đã cập nhật ghi nhớ."),
        ]

    @property
    def _llm_type(self) -> str:
        return "f11-memory-write-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {}

    def bind_tools(self, tools, **kwargs):
        del tools, kwargs
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        del messages, stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=self._responses.pop(0))])


@pytest.mark.asyncio
async def test_new_conversation_receives_relevant_persisted_memory(monkeypatch, tmp_path) -> None:
    database = str(tmp_path / "cross-conversation.db")
    MemoryRepository(database).upsert_memory(
        "response_language", "Prefers technical explanations in Vietnamese.", "preference"
    )
    model = MemoryContextModel()
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: model)
    settings = Settings(database_path=database, upload_dir=str(tmp_path / "uploads"))

    events = [
        event
        async for event in agent.stream_conversation_response(
            "Explain the Transformer architecture.",
            settings,
            "cloud",
            thread_id="different-conversation-thread",
            database_path=database,
            history=[],
            user_message_id="new-user-message",
            assistant_message_id="new-assistant-message",
        )
    ]

    system_messages = [item for item in model._seen_messages[0] if item.type == "system"]
    assert system_messages
    assert any(
        "technical explanations in Vietnamese" in str(item.content)
        for item in system_messages
    )
    assert any(event.event == "token" for event in events)


@pytest.mark.asyncio
async def test_agent_can_write_memory_only_when_current_turn_requests_it(
    monkeypatch, tmp_path
) -> None:
    database = str(tmp_path / "consent-flow.db")
    settings = Settings(database_path=database, upload_dir=str(tmp_path / "uploads"))

    async def run_agent_turn(message: str, thread_id: str) -> None:
        model = MemoryWriteModel()
        monkeypatch.setattr(agent, "build_chat_model", lambda *_args: model)
        async for _event in agent.stream_conversation_response(
            message,
            settings,
            "cloud",
            thread_id=thread_id,
            database_path=database,
            history=[],
            user_message_id=f"{thread_id}-user",
            assistant_message_id=f"{thread_id}-assistant",
        ):
            pass

    await run_agent_turn(
        "Hãy ghi nhớ tôi thích phản hồi bằng tiếng Việt.", "authorized-memory-thread"
    )
    repository = MemoryRepository(database)
    assert len(repository.list_memories()) == 1

    await run_agent_turn(
        "Can you explain how long-term memory works?", "unauthorized-memory-thread"
    )
    assert len(repository.list_memories()) == 1
