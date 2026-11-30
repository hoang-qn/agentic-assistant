import asyncio
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.actions import ActionStore, approve_action
from app.browser import BrowserSessions, _allowed
from app.collaboration import (
    AgentResult,
    aggregate_evidence,
    needs_collaboration,
    plan_delegation,
)
from app.config import Settings
from app.integrations import currency_convert, weather_lookup
from app.mcp_integration import (
    MCPServerConfig,
    agent_mcp_tools,
    discover_tools,
    execute_tool,
    load_mcp_servers,
)


def test_mcp_config_accepts_local_and_remote_but_rejects_unapproved_http(tmp_path: Path):
    path = tmp_path / "servers.json"
    path.write_text(json.dumps([
        {"name": "local", "transport": "stdio", "command": "python",
         "args": ["server.py"], "allowed_tools": ["read"]},
        {"name": "remote", "transport": "http", "url": "https://example.org/mcp",
         "allowed_tools": ["search"]},
    ]))
    servers = load_mcp_servers(path)
    assert [server.name for server in servers] == ["local", "remote"]
    assert servers[0].allowed_tools == {"read"}
    path.write_text(json.dumps([{"name": "bad", "transport": "http",
                                 "url": "http://example.org/mcp", "allowed_tools": []}]))
    with pytest.raises(ValueError, match="HTTPS"):
        load_mcp_servers(path)


def test_mcp_config_rejects_oversized_files_and_tool_allowlists(tmp_path: Path):
    path = tmp_path / "servers.json"
    path.write_text(" " * 64_001)
    with pytest.raises(ValueError, match="64 KB"):
        load_mcp_servers(path)
    path.write_text(json.dumps([{
        "name": "oversized", "transport": "stdio", "command": "python",
        "allowed_tools": [f"tool-{number}" for number in range(31)],
    }]))
    with pytest.raises(ValueError, match="allowlist"):
        load_mcp_servers(path)


@pytest.mark.asyncio
async def test_mcp_stdio_discovery_execution_and_permission():
    pytest.importorskip("mcp")
    server = MCPServerConfig(
        "demo", "stdio", frozenset({"echo"}), frozenset({"echo"}),
        command=sys.executable,
        args=(str(Path(__file__).parent / "fixtures" / "mcp_demo_server.py"),),
        timeout_seconds=10,
    )
    tools = await discover_tools(server)
    assert tools[0]["name"] == "echo"
    assert tools[0]["input_schema"]["properties"]["text"]["type"] == "string"
    result = json.loads(await execute_tool(server, "echo", {"text": "hello"}))
    assert result["ok"] is True
    assert "echo:hello" in str(result["result"])
    with pytest.raises(PermissionError):
        await execute_tool(server, "other", {})


@pytest.mark.asyncio
async def test_mcp_adapter_exposes_allowed_schema(tmp_path: Path):
    pytest.importorskip("mcp")
    path = tmp_path / "servers.json"
    path.write_text(json.dumps([{
        "name": "demo", "transport": "stdio", "command": sys.executable,
        "args": [str(Path(__file__).parent / "fixtures" / "mcp_demo_server.py")],
        "allowed_tools": ["echo"], "read_only_tools": ["echo"],
    }]))
    tools = await agent_mcp_tools(path)
    assert [tool.name for tool in tools] == ["mcp_demo_echo"]
    result = json.loads(await tools[0].ainvoke({"text": "adapter"}))
    assert result["ok"] is True
    assert "echo:adapter" in str(result["result"])


@pytest.mark.asyncio
async def test_mcp_adapter_caches_schema_discovery_briefly(tmp_path: Path, monkeypatch):
    import app.mcp_integration as mcp

    path = tmp_path / "servers.json"
    path.write_text(json.dumps([{
        "name": "cached", "transport": "stdio", "command": sys.executable,
        "args": ["unused"], "allowed_tools": ["echo"], "read_only_tools": ["echo"],
    }]))
    calls = 0

    async def fake_discover(_server):
        nonlocal calls
        calls += 1
        return [{"name": "echo", "description": "Echo text", "input_schema": {
            "type": "object", "properties": {"text": {"type": "string"}},
        }}]

    monkeypatch.setattr(mcp, "discover_tools", fake_discover)
    assert [tool.name for tool in await agent_mcp_tools(path)] == ["mcp_cached_echo"]
    assert [tool.name for tool in await agent_mcp_tools(path)] == ["mcp_cached_echo"]
    assert calls == 1


@pytest.mark.asyncio
async def test_mcp_adapter_fails_closed_on_invalid_config(tmp_path: Path):
    path = tmp_path / "servers.json"
    path.write_text("not json")
    assert await agent_mcp_tools(path) == []


@pytest.mark.asyncio
async def test_mcp_large_result_is_bounded_and_remains_valid_json(monkeypatch):
    import app.mcp_integration as mcp

    class FakeResult:
        is_error = False
        structured_content = {"text": "x" * 20_000}
        content = []

    class FakeClient:
        async def call_tool(self, _name, _arguments):
            return FakeResult()

    async def invoke(_server, operation):
        return await operation(FakeClient())

    monkeypatch.setattr(mcp, "_with_client", invoke)
    server = MCPServerConfig("large", "stdio", frozenset({"read"}), frozenset({"read"}))
    raw = await execute_tool(server, "read", {})
    payload = json.loads(raw)

    assert payload["ok"] is True
    assert payload["truncated"] is True
    assert len(raw) < 16_000


@pytest.mark.asyncio
async def test_mcp_remote_streamable_http_protocol():
    pytest.importorskip("mcp")
    import httpx2
    from mcp.client import Client
    from mcp.client.streamable_http import streamable_http_client
    from mcp.server.mcpserver import MCPServer
    from mcp.server.transport_security import TransportSecuritySettings

    server = MCPServer("remote-demo")

    @server.tool()
    def echo(text: str) -> str:
        return f"remote:{text}"

    app = server.streamable_http_app(
        stateless_http=True, json_response=True,
        transport_security=TransportSecuritySettings(allowed_hosts=["127.0.0.1"]),
    )
    async with app.router.lifespan_context(app):
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as http_client:
            transport = streamable_http_client(
                "http://127.0.0.1/mcp", http_client=http_client
            )
            async with Client(transport) as client:
                tools = await client.list_tools()
                assert tools.tools[0].name == "echo"
                result = await client.call_tool("echo", {"text": "hello"})
                assert result.is_error is False
                assert result.content[0].text == "remote:hello"


@pytest.mark.asyncio
async def test_action_approval_is_at_most_once(monkeypatch, tmp_path: Path):
    from app import actions

    store = ActionStore(str(tmp_path / "actions.db"))
    proposal = store.propose("telegram_send", {"text": "Hello"})
    calls = []

    async def fake_execute(kind, payload, settings, action_id):
        calls.append((kind, payload, action_id))
        await asyncio.sleep(0)
        return {"ok": True}

    monkeypatch.setattr(actions, "execute_action", fake_execute)
    settings = Settings(_env_file=None, database_path=str(tmp_path / "actions.db"))
    result = await approve_action(store, proposal["id"], settings)
    assert result["status"] == "completed"
    with pytest.raises(ValueError, match="already handled"):
        await approve_action(store, proposal["id"], settings)
    assert len(calls) == 1
    assert store.get(proposal["id"])["status"] == "completed"


@pytest.mark.asyncio
async def test_action_uncertainty_does_not_retry(monkeypatch, tmp_path: Path):
    from app import actions

    store = ActionStore(str(tmp_path / "actions.db"))
    proposal = store.propose("email_send", {"to": "a@example.org"})

    async def fail(*args):
        raise TimeoutError("unknown whether provider accepted it")

    monkeypatch.setattr(actions, "execute_action", fail)
    settings = Settings(_env_file=None, database_path=str(tmp_path / "actions.db"))
    result = await approve_action(store, proposal["id"], settings)
    assert result["status"] == "uncertain"
    assert store.claim(proposal["id"]) is None


@pytest.mark.asyncio
async def test_external_dispatch_uses_expected_scoped_endpoints(monkeypatch, tmp_path: Path):
    import httpx

    from app import actions

    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"id": "done", "ok": True})

    transport = httpx.MockTransport(handler)
    original_client = httpx.AsyncClient
    monkeypatch.setattr(actions.httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=transport, **kwargs
    ))
    settings = Settings(
        _env_file=None, database_path=str(tmp_path / "x.db"),
        google_access_token="fake-google", github_token="fake-github",
        github_task_repo="owner/repo", telegram_bot_token="fake-telegram",
        telegram_chat_id="123",
    )
    await actions.execute_action(
        "email_send", {"to": "a@example.org", "subject": "Hello", "body": "Body"},
        settings, "a" * 32,
    )
    await actions.execute_action(
        "calendar_create", {"title": "Meeting", "start": "2026-11-21T10:00:00+07:00",
                            "end": "2026-11-21T11:00:00+07:00"}, settings, "b" * 32,
    )
    await actions.execute_action(
        "task_create", {"title": "Task", "body": "Details"}, settings, "c" * 32,
    )
    await actions.execute_action(
        "telegram_send", {"text": "Notify"}, settings, "d" * 32,
    )
    assert [path for _, path, _ in seen] == [
        "/gmail/v1/users/me/messages/send",
        "/calendar/v3/calendars/primary/events",
        "/repos/owner/repo/issues",
        "/botfake-telegram/sendMessage",
    ]
    assert seen[1][2]["id"] == "b" * 24


def test_browser_domain_policy_blocks_other_sites_and_credentials():
    domains = frozenset({"example.org"})
    assert _allowed("https://example.org/page", domains)
    assert _allowed("https://sub.example.org/page", domains)
    assert not _allowed("http://example.org/page", domains)
    assert _allowed("http://127.0.0.1:8000/", frozenset({"127.0.0.1"}))
    assert not _allowed("https://example.org.evil.test/", domains)
    assert not _allowed("https://user:secret@example.org/", domains)
    assert not _allowed("file:///etc/passwd", domains)
    assert not _allowed("https://example.org/", frozenset())


@pytest.mark.asyncio
async def test_browser_rejects_changed_form_before_approved_click(monkeypatch):
    sessions = BrowserSessions()
    calls = []

    class FakeLocator:
        @property
        def first(self):
            return self

        async def click(self, **_):
            calls.append("clicked")

    class FakePage:
        url = "https://example.org/form"

        def locator(self, _):
            return FakeLocator()

    sessions._sessions["thread"] = (None, FakePage())

    async def changed_preview(thread_id, selector):
        return {"thread_id": thread_id, "url": FakePage.url,
                "selector": selector, "element": "Send",
                "form_fields": [{"name": "value", "value": "changed"}]}

    monkeypatch.setattr(sessions, "preview_click", changed_preview)
    with pytest.raises(ValueError, match="form changed"):
        await sessions.approved_click({
            "thread_id": "thread", "url": FakePage.url, "selector": "#send",
            "element": "Send", "form_fields": [{"name": "value", "value": "approved"}],
        })
    assert not calls


def test_approval_endpoint_requires_explicit_browser_header(tmp_path: Path):
    from app.main import create_app

    class FakeIndex:
        pass

    settings = Settings(_env_file=None, database_path=str(tmp_path / "actions.db"),
                        upload_dir=str(tmp_path / "uploads"),
                        skills_dir=str(Path(__file__).parents[1] / "skills"),
                        mcp_servers_file=str(tmp_path / "absent.json"))
    app = create_app(settings, rag_index=FakeIndex())
    with TestClient(app) as client:
        proposal = ActionStore(settings.database_path).propose(
            "telegram_send", {"text": "test"}
        )
        response = client.post(f"/api/actions/{proposal['id']}/approve")
        assert response.status_code == 403
        assert ActionStore(settings.database_path).get(proposal["id"])["status"] == "proposed"
        assert {skill["name"] for skill in client.get("/api/skills").json()} == {
            "document_qa", "web_research"
        }


def test_collaboration_routes_and_preserves_both_evidence_types():
    assert needs_collaboration("So sánh nghiên cứu mới nhất với tài liệu tôi upload")
    assert not needs_collaboration("Tóm tắt tài liệu tôi upload")
    tasks = plan_delegation(
        "Tìm những phương pháp Agentic RAG mới nhất và so sánh với tài liệu tôi upload"
    )
    assert "Agentic RAG" in tasks[0].query
    assert "upload" not in tasks[0].query
    assert tasks[0].role == "research" and tasks[1].role == "knowledge"
    web = AgentResult("research", "complete", tuple({"title": str(i),
        "url": f"https://example.org/{i}", "snippet": "web"} for i in range(5)), ())
    docs = AgentResult("knowledge", "complete", ({"title": "Doc",
        "url": "http://localhost/api/files/" + "a" * 32,
        "document_id": "a" * 32, "snippet": "internal"},), ())
    prompt, sources = aggregate_evidence((web, docs), 100)
    assert len(sources) == 4
    assert sources[-1]["citation_number"] == 4
    assert '"role": "knowledge"' in prompt


@pytest.mark.asyncio
async def test_weather_and_currency_preserve_provider_units_and_dates(monkeypatch):
    from app import integrations

    async def fake_get(url, **kwargs):
        if "geocoding" in url:
            return {"results": [{"name": "Hanoi", "country": "Vietnam",
                                 "latitude": 21, "longitude": 105, "timezone": "Asia/Ho_Chi_Minh"}]}
        if "open-meteo.com/v1/forecast" in url:
            return {"current": {"time": "2026-11-20T17:00", "temperature_2m": 25},
                    "current_units": {"temperature_2m": "°C"}}
        return {"rate": 25000, "date": "2026-11-20"}

    monkeypatch.setattr(integrations, "_get", fake_get)
    weather = json.loads(await weather_lookup.ainvoke({"location": "Hanoi"}))
    currency = json.loads(await currency_convert.ainvoke(
        {"base": "USD", "quote": "VND", "amount": 2}
    ))
    assert weather["units"]["temperature_2m"] == "°C"
    assert currency["converted"] == 50000
    assert currency["date"] == "2026-11-20"
