"""Search API, source citation, migration, and chat integration coverage for F03."""

import json
import sqlite3
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr, ValidationError

from app import agent, config, knowledge, main, search
from app.agent import AgentStreamEvent
from app.config import Settings
from app.documents import DocumentRepository, extract_document
from app.main import create_app
from app.search import WebSearchArguments, WebSearchError, search_tavily, web_search
from app.storage import ConversationStore
from app.tools import get_agent_tools

SEARCH_RESULTS = {
    "results": [
        {
            "title": "Agentic RAG overview",
            "url": "https://example.com/agentic-rag",
            "content": "  A useful   summary of agentic retrieval. ",
            "published_date": "2026-11-18",
            "score": 0.91,
        },
        {
            "title": "Duplicate URL is ignored",
            "url": "https://example.com/agentic-rag",
            "content": "duplicate",
        },
        {"title": "Unsafe scheme is ignored", "url": "javascript:alert(1)", "content": "bad"},
        {"title": "Credentials are ignored", "url": "https://user:pass@example.com/x"},
        {"title": "Second source", "url": "https://example.org/news", "content": "Second."},
    ]
}


@pytest.mark.parametrize(
    "arguments",
    [
        {"query": "  "},
        {"query": "x"},
        {"query": "recent articles", "max_results": 11},
        {"query": "recent articles", "include_domains": ["https://example.com/path"]},
        {"query": "recent articles", "exclude_domains": ["example.com/path"]},
        {"query": "recent articles", "start_date": "2026-02-30"},
        {"query": "recent articles", "start_date": "2026-11-20", "end_date": "2026-11-01"},
        {"query": "recent articles", "time_range": "week", "start_date": "2026-11-01"},
    ],
)
def test_search_arguments_reject_invalid_query_filters_and_limits(arguments) -> None:
    with pytest.raises(ValidationError):
        WebSearchArguments(**arguments)


def test_search_arguments_normalize_query_and_domain_filters() -> None:
    parsed = WebSearchArguments(
        query="  Agentic RAG  ", include_domains=[" Docs.Example.com. "], max_results=3
    )
    assert parsed.query == "Agentic RAG"
    assert parsed.include_domains == ["docs.example.com"]
    assert parsed.max_results == 3


def test_live_price_search_keeps_the_original_request_and_its_freshness_intent() -> None:
    user_request = "giá vàng hôm nay là bao nhiêu"

    assert search.query_for_user_request(
        "hồ sơ TS Ngô Khắc Hoàng", user_request
    ) == user_request
    assert search.query_for_user_request(
        "Agentic RAG overview", "What is Agentic RAG?"
    ) == "Agentic RAG overview"


def test_response_normalization_deduplicates_and_rejects_unsafe_urls() -> None:
    normalized = search.normalize_search_response(SEARCH_RESULTS, "Agentic RAG", "news", 5)

    assert normalized["ok"] is True
    assert normalized["query"] == "Agentic RAG"
    assert normalized["topic"] == "news"
    assert [source["citation_number"] for source in normalized["sources"]] == [1, 2]
    assert [source["url"] for source in normalized["sources"]] == [
        "https://example.com/agentic-rag",
        "https://example.org/news",
    ]
    assert normalized["sources"][0]["snippet"] == "A useful summary of agentic retrieval."
    assert normalized["sources"][0]["published_date"] == "2026-11-18"
    assert normalized["sources"][0]["score"] == 0.91


def test_response_normalization_applies_requested_result_limit() -> None:
    normalized = search.normalize_search_response(SEARCH_RESULTS, "query", "general", 1)
    assert len(normalized["sources"]) == 1


def test_search_snippets_are_bounded_before_they_enter_model_context() -> None:
    payload = {
        "results": [
            {
                "title": "Long page",
                "url": "https://example.com/long",
                "content": "x" * (search.MAX_SNIPPET_LENGTH + 100),
            }
        ]
    }
    result = search.normalize_search_response(payload, "query", "general")
    assert len(result["sources"][0]["snippet"]) == search.MAX_SNIPPET_LENGTH


def test_response_normalization_handles_empty_and_invalid_payloads() -> None:
    assert search.normalize_search_response({"results": []}, "query", "general")["sources"] == []
    with pytest.raises(WebSearchError, match="invalid response"):
        search.normalize_search_response({"not_results": []}, "query", "general")


@pytest.mark.asyncio
async def test_search_tavily_sends_auth_filters_and_normalizes_response() -> None:
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=SEARCH_RESULTS)

    result = await search_tavily(
        WebSearchArguments(
            query="Agentic RAG",
            max_results=4,
            topic="news",
            start_date="2026-11-01",
            end_date="2026-11-30",
            filter_by_published_date=True,
            include_domains=["example.com"],
            exclude_domains=["spam.example"],
        ),
        api_key="test-tavily-secret",
        transport=httpx.MockTransport(handler),
    )

    assert captured["url"] == search.TAVILY_SEARCH_URL
    assert captured["authorization"] == "Bearer test-tavily-secret"
    assert captured["body"] == {
        "query": "Agentic RAG",
        "search_depth": "basic",
        "max_results": 4,
        "topic": "news",
        "include_answer": False,
        "include_raw_content": False,
        "include_published_date": True,
        "filter_by_published_date": True,
        "include_domains": ["example.com"],
        "exclude_domains": ["spam.example"],
        "start_date": "2026-11-01",
        "end_date": "2026-11-30",
    }
    # The mock includes malformed URLs ahead of a later valid hit; the API's
    # requested result limit still bounds the response and unsafe links are dropped.
    assert len(result["sources"]) == 1


@pytest.mark.asyncio
async def test_current_price_search_uses_recent_news_without_exact_day_filter() -> None:
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"results": []})

    await search_tavily(
        WebSearchArguments(query="giá vàng hôm nay là bao nhiêu"),
        api_key="key",
        transport=httpx.MockTransport(handler),
    )

    assert captured["body"]["query"] == "giá vàng hôm nay là bao nhiêu"
    assert captured["body"]["topic"] == "news"
    assert captured["body"]["time_range"] == "week"
    assert captured["body"]["filter_by_published_date"] is False
    assert "start_date" not in captured["body"]
    assert "end_date" not in captured["body"]


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "search_request_rejected"),
        (401, "search_invalid_api_key"),
        (429, "search_rate_limited"),
        (432, "search_quota_exceeded"),
        (433, "search_quota_exceeded"),
        (434, "search_temporarily_unavailable"),
        (500, "search_provider_unavailable"),
    ],
)
@pytest.mark.asyncio
async def test_search_tavily_maps_provider_statuses_to_safe_errors(status, code) -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="provider-private-detail")

    with pytest.raises(WebSearchError) as raised:
        await search_tavily(
            WebSearchArguments(query="Agentic RAG"),
            api_key="key",
            transport=httpx.MockTransport(handler),
        )
    assert raised.value.code == code
    assert "provider-private-detail" not in str(raised.value)


@pytest.mark.asyncio
async def test_search_tavily_handles_timeout_connection_and_invalid_json() -> None:
    async def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("private timeout detail")

    with pytest.raises(WebSearchError) as timeout:
        await search_tavily(
            WebSearchArguments(query="Agentic RAG"),
            api_key="key",
            transport=httpx.MockTransport(timeout_handler),
        )
    assert timeout.value.code == "search_timeout"

    async def connection_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("private connection detail")

    with pytest.raises(WebSearchError) as connection:
        await search_tavily(
            WebSearchArguments(query="Agentic RAG"),
            api_key="key",
            transport=httpx.MockTransport(connection_handler),
        )
    assert connection.value.code == "search_connection_failed"

    async def invalid_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    with pytest.raises(WebSearchError) as invalid:
        await search_tavily(
            WebSearchArguments(query="Agentic RAG"),
            api_key="key",
            transport=httpx.MockTransport(invalid_json_handler),
        )
    assert invalid.value.code == "search_invalid_response"


@pytest.mark.asyncio
async def test_web_search_returns_actionable_error_when_key_is_missing(monkeypatch) -> None:
    monkeypatch.setattr(config, "get_settings", lambda: Settings(tavily_api_key=None))

    result = json.loads(await web_search.ainvoke({"query": "Agentic RAG"}))

    assert result["ok"] is False
    assert result["error"]["code"] == "search_not_configured"
    assert "TAVILY_API_KEY" in result["error"]["message"]


def test_web_search_is_registered_as_an_agent_builtin() -> None:
    assert "web_search" in {tool.name for tool in get_agent_tools()}


def test_source_numbers_remain_stable_across_search_calls() -> None:
    middleware = agent.ToolExecutionMiddleware(Settings(openai_api_key="test-key"))
    emitted: list[dict[str, Any]] = []

    first = ToolMessage(
        name="web_search",
        tool_call_id="first",
        content=json.dumps(search.normalize_search_response(SEARCH_RESULTS, "first", "news")),
    )
    first_result = middleware._capture_sources("web_search", first, emitted.append)
    second_payload = {
        "ok": True,
        "sources": [
            {"title": "Agentic RAG overview", "url": "https://example.com/agentic-rag"},
            {"title": "A new source", "url": "https://example.net/new"},
        ],
    }
    second = ToolMessage(
        name="web_search",
        tool_call_id="second",
        content=json.dumps(second_payload),
    )
    second_result = middleware._capture_sources("web_search", second, emitted.append)

    assert [item["citation_number"] for item in json.loads(first_result.content)["sources"]] == [
        1,
        2,
    ]
    assert [item["citation_number"] for item in json.loads(second_result.content)["sources"]] == [
        1,
        3,
    ]
    assert [item["citation_number"] for item in emitted[-1]["sources"]] == [1, 2, 3]


class SearchSelectingModel(BaseChatModel):
    """Deterministic model that invokes web search and then cites its result."""

    _responses: list[AIMessage] = PrivateAttr()
    _seen_messages: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    def __init__(self) -> None:
        super().__init__()
        self._responses = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "web_search",
                        "args": {"query": "Agentic RAG", "topic": "news"},
                        "id": "search-call",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Đây là kết quả đã kiểm chứng [1]."),
            AIMessage(content="Agentic RAG kết hợp truy xuất tài liệu với sinh câu trả lời [1]."),
        ]

    @property
    def _llm_type(self) -> str:
        return "f03-search-test-model"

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
            raise AssertionError("The search agent made more model calls than expected.")
        return ChatResult(generations=[ChatGeneration(message=self._responses.pop(0))])


@pytest.mark.asyncio
async def test_agent_runs_web_search_numbers_sources_and_streams_citation(
    monkeypatch, tmp_path
) -> None:
    model = SearchSelectingModel()
    async def select_search(
        _model, _message, tools, _history, *, allow_memory_write, max_tool_selections=5
    ):
        del allow_memory_write, max_tool_selections
        return [item for item in tools if item.name == "web_search"], True

    monkeypatch.setattr(agent, "_select_tools_with_model", select_search)
    search_result = search.normalize_search_response(SEARCH_RESULTS, "Agentic RAG", "news", 5)
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: model)

    async def fake_search(*_args, **_kwargs):
        return search_result

    monkeypatch.setattr(search, "search_tavily", fake_search)
    stream = agent.stream_conversation_response(
        "Tìm tin mới về Agentic RAG",
        Settings(openai_api_key="test-key", tavily_api_key="test-key"),
        "cloud",
        thread_id="f03-agent-thread",
        database_path=str(tmp_path / "data" / "app.db"),
        history=[],
        user_message_id="f03-user",
        assistant_message_id="f03-assistant",
    )
    events = [event async for event in stream]

    tool_messages = [
        message for message in model._seen_messages[1] if isinstance(message, ToolMessage)
    ]
    assert len(tool_messages) == 1
    returned = json.loads(tool_messages[0].content)
    assert [source["citation_number"] for source in returned["sources"]] == [1, 2]
    assert [event.event for event in events].count("tool") == 2
    source_events = [event for event in events if event.event == "sources"]
    assert source_events and len(source_events[0].data["sources"]) == 2
    assert "[1]" in "".join(event.data["text"] for event in events if event.event == "token")


@pytest.mark.asyncio
async def test_current_price_query_does_not_also_search_uploaded_documents(
    monkeypatch, tmp_path
) -> None:
    class DirectAnswerModel(BaseChatModel):
        def __init__(self) -> None:
            super().__init__()
            self._responses = [
                AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "web_search",
                        "args": {"query": "giá vàng hôm nay"},
                        "id": "price-search-call",
                        "type": "tool_call",
                    }],
                ),
                AIMessage(content="Chưa có nguồn web phù hợp."),
            ]

        @property
        def _llm_type(self) -> str:
            return "f03-direct-answer-test-model"

        @property
        def _identifying_params(self) -> dict[str, Any]:
            return {}

        def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
            del messages, stop, run_manager, kwargs
            return ChatResult(generations=[ChatGeneration(message=self._responses.pop(0))])

        def bind_tools(self, tools, **kwargs):
            del tools, kwargs
            return self

    class RecordingKnowledgeSearch:
        name = "search_knowledge_base"

        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, _arguments):
            self.calls += 1
            return json.dumps({"ok": True, "results": [], "sources": []})

    database_path = str(tmp_path / "data" / "app.db")
    upload_dir = str(tmp_path / "uploads")
    document_store = DocumentRepository(database_path, upload_dir)
    sample = extract_document("handbook.txt", b"Sample handbook text", "text/plain")
    stored = document_store.save_document(sample, b"Sample handbook text")
    document_store.set_rag_status(stored["id"], "indexed")

    knowledge_search = RecordingKnowledgeSearch()
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: DirectAnswerModel())
    async def failed_search(*_args, **_kwargs):
        raise search.WebSearchError("search_failed", "Search unavailable")

    async def select_search(_model, _message, tools, _history, *, allow_memory_write,
                            max_tool_selections=5):
        del allow_memory_write, max_tool_selections
        return [item for item in tools if item.name == "web_search"], True

    monkeypatch.setattr(search, "search_tavily", failed_search)
    monkeypatch.setattr(agent, "_select_tools_with_model", select_search)
    monkeypatch.setattr(knowledge, "search_knowledge_base", knowledge_search)
    monkeypatch.setattr(
        agent, "get_agent_tools", lambda: [search.web_search, knowledge.search_knowledge_base]
    )
    settings = Settings(
        openai_api_key="test-key",
        tavily_api_key="test-key",
        database_path=database_path,
        upload_dir=upload_dir,
    )
    events = [event async for event in agent.stream_conversation_response(
        "giá vàng hôm nay là bao nhiêu",
        settings,
        "cloud",
        thread_id="f03-live-price-no-rag",
        database_path=database_path,
        history=[],
        user_message_id="f03-live-price-user",
        assistant_message_id="f03-live-price-assistant",
    )]

    tool_events = [event.data for event in events if event.event == "tool"]
    assert [event["name"] for event in tool_events] == ["web_search", "web_search"]
    assert [event["status"] for event in tool_events] == ["started", "error"]
    assert knowledge_search.calls == 0


def test_chat_stream_sends_and_persists_sources_for_history(tmp_path, monkeypatch) -> None:
    client = TestClient(
        create_app(Settings(openai_api_key="test-key", database_path=str(tmp_path / "app.db")))
    )
    conversation = client.post("/api/conversations", json={}).json()
    sources = [
        {
            "citation_number": 1,
            "title": "Agentic RAG overview",
            "url": "https://example.com/agentic-rag",
            "snippet": "A useful summary.",
            "published_date": "2026-11-18",
        }
    ]

    async def fake_summary(*_args, **_kwargs):
        return "", None

    async def fake_stream(*_args, **_kwargs) -> AsyncIterator[AgentStreamEvent]:
        yield AgentStreamEvent("token", {"text": "Đã tìm thấy nguồn [1]."})
        yield AgentStreamEvent("sources", {"sources": sources})

    monkeypatch.setattr(main.agent, "summarize_history_if_needed", fake_summary)
    monkeypatch.setattr(main.agent, "stream_conversation_response", fake_stream)
    response = client.post(
        "/api/chat/stream",
        json={
            "message": "Tìm về Agentic RAG",
            "provider": "cloud",
            "conversation_id": conversation["id"],
        },
    )

    assert "event: sources" in response.text
    restored = client.get(f"/api/conversations/{conversation['id']}/messages").json()
    assert restored[-1]["content"] == "Đã tìm thấy nguồn [1]."
    assert restored[-1]["sources"] == sources


@pytest.mark.asyncio
async def test_existing_database_migrates_message_sources_column(tmp_path) -> None:
    database_path = tmp_path / "legacy.db"
    connection = sqlite3.connect(database_path)
    connection.executescript(
        """
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY,
            thread_id TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            summary TEXT NOT NULL DEFAULT '',
            summary_through_message_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL CHECK (status IN ('pending', 'complete', 'interrupted', 'error')),
            created_at TEXT NOT NULL
        );
        INSERT INTO conversations
        VALUES ('conversation', 'thread', 'Legacy', '', NULL, 'now', 'now');
        INSERT INTO messages
        VALUES ('message', 'conversation', 'assistant', 'Legacy answer', 'complete', 'now');
        """
    )
    connection.close()

    messages = await ConversationStore(str(database_path)).list_messages("conversation")

    assert messages == [
        {
            "id": "message",
            "role": "assistant",
            "content": "Legacy answer",
            "status": "complete",
            "created_at": "now",
            "sources": [],
        }
    ]
