"""SSRF, redirect, extraction, and agent integration coverage for F04."""

import asyncio
import json
import socket
from typing import Any

import httpcore
import httpx
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr, ValidationError

from app import agent, fetch, search
from app.config import Settings
from app.fetch import WebFetchError, fetch_page, validate_fetch_url
from app.tools import get_agent_tools


@pytest.mark.parametrize(
    ("url", "code"),
    [
        ("", "fetch_invalid_url"),
        ("ftp://example.com/file", "fetch_invalid_url"),
        ("file:///etc/passwd", "fetch_invalid_url"),
        ("https://user:pass@example.com/path", "fetch_invalid_url"),
        ("http://localhost/admin", "fetch_destination_blocked"),
        ("http://metadata.google.internal/computeMetadata/v1", "fetch_destination_blocked"),
        ("http://127.0.0.1/", "fetch_destination_blocked"),
        ("http://10.0.0.8/", "fetch_destination_blocked"),
        ("http://169.254.169.254/latest/meta-data/", "fetch_destination_blocked"),
        ("http://[::1]/", "fetch_destination_blocked"),
        ("https://example.com:8443/", "fetch_destination_blocked"),
        ("https://example.com:0/", "fetch_destination_blocked"),
    ],
)
def test_fetch_url_validation_blocks_unsafe_destinations(url, code) -> None:
    with pytest.raises(WebFetchError) as raised:
        validate_fetch_url(url)
    assert raised.value.code == code


def test_fetch_url_validation_canonicalizes_public_domain_and_drops_fragment() -> None:
    validated = validate_fetch_url(" HTTPS://ExAmPlE.com/articles?id=7#section ")
    assert validated.request_url == "https://example.com/articles?id=7"
    assert validated.hostname == "example.com"
    assert validated.port == 443


@pytest.mark.parametrize(
    "arguments",
    [
        {"url": "https://example.com", "max_chars": 99},
        {"url": "https://example.com", "max_chars": 12_001},
        {"url": "https://example.com", "extra": "unexpected"},
    ],
)
def test_fetch_tool_arguments_enforce_output_bounds(arguments) -> None:
    with pytest.raises(ValidationError):
        fetch.WebFetchArguments(**arguments)


@pytest.mark.asyncio
async def test_dns_resolution_rejects_private_or_mixed_answers(monkeypatch) -> None:
    class FakeLoop:
        def __init__(self, addresses: list[str]) -> None:
            self.addresses = addresses

        async def getaddrinfo(self, *_args, **_kwargs):
            records = []
            for address in self.addresses:
                family = socket.AF_INET6 if ":" in address else socket.AF_INET
                records.append((family, socket.SOCK_STREAM, 6, "", (address, 0)))
            return records

    monkeypatch.setattr(asyncio, "get_running_loop", lambda: FakeLoop(["93.184.216.34"]))
    assert await fetch.resolve_public_addresses("public.example", 443) == ("93.184.216.34",)

    monkeypatch.setattr(
        asyncio,
        "get_running_loop",
        lambda: FakeLoop(["93.184.216.34", "10.0.0.5"]),
    )
    with pytest.raises(WebFetchError) as mixed:
        await fetch.resolve_public_addresses("mixed.example", 443)
    assert mixed.value.code == "fetch_destination_blocked"

    for address in (
        "127.0.0.1",
        "169.254.169.254",
        "::1",
        "::ffff:127.0.0.1",
        "64:ff9b::a00:1",
    ):
        with pytest.raises(WebFetchError) as blocked:
            fetch._public_ip(address)
        assert blocked.value.code == "fetch_destination_blocked"


@pytest.mark.asyncio
async def test_pinned_backend_connects_only_to_the_validated_address(monkeypatch) -> None:
    called: list[tuple[str, int]] = []
    reader = object()
    writer = object()

    async def fake_open_connection(host, port, local_addr=None):
        del local_addr
        called.append((host, port))
        return reader, writer

    monkeypatch.setattr(asyncio, "open_connection", fake_open_connection)
    backend = fetch._PinnedNetworkBackend()
    backend.add_pin("example.com", 443, ("93.184.216.34",))

    stream = await backend.connect_tcp("example.com", 443, timeout=1)

    assert called == [("93.184.216.34", 443)]
    assert stream.reader is reader
    with pytest.raises(httpcore.ConnectError):
        await backend.connect_tcp("127.0.0.1", 80, timeout=1)
    assert called == [("93.184.216.34", 443)]


@pytest.mark.asyncio
async def test_pinned_http_transport_adapts_httpcore_response(monkeypatch) -> None:
    class FakeStream:
        async def __aiter__(self):
            yield b"hello"

        async def aclose(self) -> None:
            return None

    class FakePool:
        async def handle_async_request(self, request: httpcore.Request) -> httpcore.Response:
            assert request.url.host == b"example.com"
            assert request.url.port is None
            return httpcore.Response(
                200,
                headers=[(b"content-length", b"5")],
                content=FakeStream(),
            )

        async def aclose(self) -> None:
            return None

    validated = fetch.ValidatedURL("http://example.com/", "example.com", 80)
    transport = fetch._PinnedHTTPTransport(validated, ("93.184.216.34",))
    monkeypatch.setattr(transport, "pool", FakePool())

    async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
        response = await client.get(validated.request_url)

    assert response.status_code == 200
    assert response.text == "hello"


def test_html_extraction_removes_navigation_ads_scripts_and_footer() -> None:
    html = """
    <html><head><title>Research Article</title><script>secret head script</script></head>
    <body><header>Site masthead</header><nav>Home Menu</nav>
      <main><h1>Agentic RAG</h1><p>Useful <strong>research</strong> content.</p>
      <div class="ad-banner">Commercial ad</div><ul><li>First point</li><li>Second point</li></ul>
      <aside id="sidebar">Related links</aside></main><footer>Copyright noise</footer>
      <script>secret body script</script>
    </body></html>
    """

    text, title = fetch._parse_html(html)

    assert title == "Research Article"
    assert "# Agentic RAG" in text
    assert "Useful research content." in text
    assert "- First point" in text and "- Second point" in text
    for noise in (
        "Site masthead",
        "Home Menu",
        "Commercial ad",
        "Related links",
        "Copyright",
        "secret",
    ):
        assert noise not in text


def public_resolver(calls: list[tuple[str, int]] | None = None):
    async def resolve(hostname: str, port: int) -> tuple[str, ...]:
        if calls is not None:
            calls.append((hostname, port))
        return ("93.184.216.34",)

    return resolve


@pytest.mark.asyncio
async def test_fetch_page_extracts_html_and_returns_bounded_metadata() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={
                "content-type": "text/html; charset=utf-8",
                "last-modified": "Tue, 18 Nov 2026 12:00:00 GMT",
            },
            text=(
                "<html><head><title>Agentic RAG</title></head><body><nav>Menu</nav>"
                "<main><h1>Overview</h1><p>Research result and key detail.</p>"
                "<div class='advertisement'>ignore this</div></main></body></html>"
            ),
        )

    result = await fetch_page(
        "https://example.com/article#top",
        max_chars=100,
        transport=httpx.MockTransport(handler),
        resolver=public_resolver(),
    )

    assert result["ok"] is True
    assert result["source"]["url"] == "https://example.com/article#top"
    assert result["source"]["final_url"] == "https://example.com/article"
    assert result["source"]["title"] == "Agentic RAG"
    assert result["source"]["last_modified"] == "Tue, 18 Nov 2026 12:00:00 GMT"
    assert result["source"]["retrieved_at"]
    assert result["source"]["content_type"] == "text/html"
    assert len(result["content"]) <= 100
    assert "Overview" in result["content"]
    assert "Menu" not in result["content"] and "ignore this" not in result["content"]
    assert requests[0].headers["user-agent"] == fetch.FETCH_USER_AGENT


@pytest.mark.asyncio
async def test_fetch_page_follows_safe_redirect_and_resolves_each_host() -> None:
    requests: list[str] = []
    dns_calls: list[tuple[str, int]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        if request.url.host == "example.com":
            return httpx.Response(302, headers={"location": "https://www.example.org/story"})
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            text="A fetched story with enough readable content.",
        )

    result = await fetch_page(
        "https://example.com/start",
        transport=httpx.MockTransport(handler),
        resolver=public_resolver(dns_calls),
    )

    assert requests == ["https://example.com/start", "https://www.example.org/story"]
    assert dns_calls == [("example.com", 443), ("www.example.org", 443)]
    assert result["source"]["final_url"] == "https://www.example.org/story"
    assert "A fetched story" in result["content"]


@pytest.mark.asyncio
async def test_fetch_page_blocks_redirects_to_private_and_https_downgrade() -> None:
    async def private_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://127.0.0.1/admin"})

    with pytest.raises(WebFetchError) as private:
        await fetch_page(
            "https://example.com/start",
            transport=httpx.MockTransport(private_handler),
            resolver=public_resolver(),
        )
    assert private.value.code == "fetch_destination_blocked"

    async def downgrade_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://example.org/article"})

    with pytest.raises(WebFetchError) as downgrade:
        await fetch_page(
            "https://example.com/start",
            transport=httpx.MockTransport(downgrade_handler),
            resolver=public_resolver(),
        )
    assert downgrade.value.code == "fetch_redirect_blocked"


@pytest.mark.asyncio
async def test_fetch_page_stops_redirect_loops_at_configured_limit() -> None:
    requests: list[str] = []

    async def loop_handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return httpx.Response(302, headers={"location": str(request.url)})

    with pytest.raises(WebFetchError) as raised:
        await fetch_page(
            "https://example.com/loop",
            transport=httpx.MockTransport(loop_handler),
            resolver=public_resolver(),
        )
    assert raised.value.code == "fetch_redirect_limit"
    assert len(requests) == fetch.MAX_REDIRECTS + 1


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (403, "fetch_forbidden"),
        (404, "fetch_not_found"),
        (429, "fetch_rate_limited"),
        (502, "fetch_upstream_error"),
    ],
)
@pytest.mark.asyncio
async def test_fetch_page_maps_http_failures_to_actionable_errors(status, code) -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="private upstream body")

    with pytest.raises(WebFetchError) as raised:
        await fetch_page(
            "https://example.com/page",
            transport=httpx.MockTransport(handler),
            resolver=public_resolver(),
        )
    assert raised.value.code == code
    assert "private upstream body" not in str(raised.value)


@pytest.mark.asyncio
async def test_fetch_page_rejects_unsupported_empty_and_oversized_pages() -> None:
    async def pdf_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF")

    with pytest.raises(WebFetchError) as unsupported:
        await fetch_page(
            "https://example.com/file.pdf",
            transport=httpx.MockTransport(pdf_handler),
            resolver=public_resolver(),
        )
    assert unsupported.value.code == "fetch_unsupported_content_type"

    async def empty_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"}, text="<html></html>")

    with pytest.raises(WebFetchError) as empty:
        await fetch_page(
            "https://example.com/empty",
            transport=httpx.MockTransport(empty_handler),
            resolver=public_resolver(),
        )
    assert empty.value.code == "fetch_empty_content"


@pytest.mark.asyncio
async def test_fetch_page_maps_timeouts_and_caps_download_bytes() -> None:
    async def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("private timeout details")

    with pytest.raises(WebFetchError) as timeout:
        await fetch_page(
            "https://example.com/slow",
            transport=httpx.MockTransport(timeout_handler),
            resolver=public_resolver(),
        )
    assert timeout.value.code == "fetch_timeout"

    async def large_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            content=(b"word " * (fetch.MAX_DOWNLOAD_BYTES // 5 + 1)),
        )

    result = await fetch_page(
        "https://example.com/large",
        max_chars=1_000,
        transport=httpx.MockTransport(large_handler),
        resolver=public_resolver(),
    )
    assert len(result["content"]) <= 1_000
    assert result["source"]["truncated"] is True


def test_web_fetch_is_registered_as_an_agent_builtin() -> None:
    assert "web_fetch" in {tool.name for tool in get_agent_tools()}


class SearchThenFetchModel(BaseChatModel):
    """Choose search, fetch a result, then answer with its citation."""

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
                        "args": {"query": "agentic RAG paper", "topic": "news"},
                        "id": "search-one",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "web_fetch",
                        "args": {"url": "https://example.com/paper"},
                        "id": "fetch-one",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Bài viết mô tả kiến trúc retrieval nhiều bước [1]."),
            AIMessage(content="Bài viết đề xuất kiến trúc retrieval nhiều bước [1]."),
        ]

    @property
    def _llm_type(self) -> str:
        return "f04-search-fetch-test-model"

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
            raise AssertionError("The search/fetch agent made too many model calls.")
        return ChatResult(generations=[ChatGeneration(message=self._responses.pop(0))])


@pytest.mark.asyncio
async def test_agent_searches_then_fetches_and_reuses_citation_number(
    monkeypatch, tmp_path
) -> None:
    model = SearchThenFetchModel()
    search_result = search.normalize_search_response(
        {
            "results": [
                {
                    "title": "Agentic RAG paper",
                    "url": "https://example.com/paper",
                    "content": "Overview snippet",
                    "published_date": "2026-11-18",
                }
            ]
        },
        "agentic RAG paper",
        "news",
    )
    fetched_result = {
        "ok": True,
        "source": {
            "url": "https://example.com/paper",
            "final_url": "https://www.example.com/paper",
            "title": "Full Paper",
            "retrieved_at": "2026-11-20T10:00:00+07:00",
            "content_type": "text/html",
            "snippet": "Fetched page excerpt",
            "content_chars": 100,
            "truncated": False,
        },
        "content": "Full article content for the model to analyze.",
    }
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: model)

    async def select_search_and_fetch(
        _model, _message, tools, _history, *, allow_memory_write, max_tool_selections=5
    ):
        del allow_memory_write, max_tool_selections
        return [item for item in tools if item.name in {"web_search", "web_fetch"}], True

    monkeypatch.setattr(agent, "_select_tools_with_model", select_search_and_fetch)

    async def fake_search(*_args, **_kwargs):
        return search_result

    async def fake_fetch(*_args, **_kwargs):
        return fetched_result

    monkeypatch.setattr(search, "search_tavily", fake_search)
    monkeypatch.setattr(fetch, "fetch_page", fake_fetch)
    stream = agent.stream_conversation_response(
        "Đọc bài và tóm tắt đóng góp chính",
        Settings(openai_api_key="test-key", tavily_api_key="test-key"),
        "cloud",
        thread_id="f04-search-fetch-thread",
        database_path=str(tmp_path / "data" / "app.db"),
        history=[],
        user_message_id="f04-user",
        assistant_message_id="f04-assistant",
    )

    events = [event async for event in stream]

    second_tool_messages = [
        message
        for message in model._seen_messages[2]
        if isinstance(message, ToolMessage) and message.name == "web_fetch"
    ]
    fetched_tool = json.loads(second_tool_messages[0].content)
    assert fetched_tool["content"] == fetched_result["content"]
    assert fetched_tool["source"]["citation_number"] == 1
    sources_event = [event for event in events if event.event == "sources"][-1]
    assert len(sources_event.data["sources"]) == 1
    assert sources_event.data["sources"][0]["final_url"] == "https://www.example.com/paper"
    assert sources_event.data["sources"][0]["retrieved_at"]
    assert "[1]" in "".join(event.data["text"] for event in events if event.event == "token")
    assert "web_search" in {tool.name for tool in get_agent_tools()}
    assert "web_fetch" in {tool.name for tool in get_agent_tools()}
