"""Allowlisted MCP tool discovery and adapter for local and remote servers."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from urllib.parse import urlsplit

from langchain_core.tools import StructuredTool

from app.observability import log_event

logger = logging.getLogger("agentic_assistant.mcp")

MAX_MCP_CONFIG_BYTES = 64_000
MAX_MCP_TOOLS_PER_SERVER = 30
MAX_MCP_SCHEMA_BYTES = 8_000
_DISCOVERY_CACHE_TTL_SECONDS = 15
_adapted_tool_cache: dict[tuple[str, int, int], tuple[float, tuple[StructuredTool, ...]]] = {}
_adapted_tool_cache_lock = RLock()


@dataclass(frozen=True)
class MCPServerConfig:
    name: str
    transport: str
    allowed_tools: frozenset[str]
    read_only_tools: frozenset[str] = frozenset()
    command: str = ""
    args: tuple[str, ...] = ()
    url: str = ""
    timeout_seconds: float = 15
    env: dict[str, str] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)


def load_mcp_servers(path: Path) -> tuple[MCPServerConfig, ...]:
    if not path.exists():
        return ()
    if path.stat().st_size > MAX_MCP_CONFIG_BYTES:
        raise ValueError("MCP config exceeds the 64 KB limit.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) > 10:
        raise ValueError("MCP config must be a list of at most 10 servers.")
    servers = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Invalid MCP server entry.")
        name = item.get("name")
        transport = item.get("transport")
        allowed = item.get("allowed_tools")
        read_only = item.get("read_only_tools", [])
        if (not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", name)
                or transport not in {"stdio", "http"}
                or not isinstance(allowed, list)
                or len(allowed) > MAX_MCP_TOOLS_PER_SERVER
                or not isinstance(read_only, list)
                or not all(isinstance(value, str) and re.fullmatch(r"[\w.-]+", value)
                           for value in [*allowed, *read_only])
                or not set(read_only).issubset(set(allowed))):
            raise ValueError("Invalid MCP server metadata or tool allowlist.")
        command, args, url = "", (), ""
        if transport == "stdio":
            command = item.get("command", "")
            arguments = item.get("args", [])
            if (not isinstance(command, str) or not command.strip()
                    or not isinstance(arguments, list)
                    or not all(isinstance(arg, str) for arg in arguments)):
                raise ValueError("MCP stdio server requires a command and string args.")
            args = tuple(arguments)
        else:
            url = item.get("url", "")
            parsed = urlsplit(url)
            if (not parsed.hostname or parsed.username or parsed.password or parsed.fragment
                    or (parsed.scheme != "https" and
                        not (parsed.scheme == "http" and parsed.hostname in
                             {"localhost", "127.0.0.1", "::1"}))):
                raise ValueError("Remote MCP URLs require HTTPS; HTTP is limited to loopback.")
        timeout = float(item.get("timeout_seconds", 15))
        if not 1 <= timeout <= 60:
            raise ValueError("MCP timeout must be between 1 and 60 seconds.")
        env = item.get("env", {})
        headers = item.get("headers", {})
        if not all(isinstance(value, dict) and len(value) <= 20
                   and all(isinstance(key, str) and isinstance(item_value, str)
                           for key, item_value in value.items())
                   for value in (env, headers)):
            raise ValueError("MCP env and headers must be small string maps.")
        servers.append(MCPServerConfig(name, transport, frozenset(allowed),
                                       frozenset(read_only), command, args, url, timeout,
                                       env, headers))
    if len({server.name for server in servers}) != len(servers):
        raise ValueError("MCP server names must be unique.")
    return tuple(servers)


async def _with_client(server: MCPServerConfig, operation):
    try:
        from mcp.client import Client
        from mcp.client.stdio import StdioServerParameters
        from mcp.client.streamable_http import streamable_http_client
    except ImportError as error:
        raise RuntimeError("Install the mcp optional dependency to enable MCP servers.") from error
    async with asyncio.timeout(server.timeout_seconds):
        if server.transport == "stdio":
            parameters = StdioServerParameters(
                command=server.command, args=list(server.args), env=server.env
            )
            async with Client(parameters) as client:
                return await operation(client)
        import httpx2

        async with httpx2.AsyncClient(
            headers=server.headers, timeout=server.timeout_seconds
        ) as http_client:
            transport = streamable_http_client(server.url, http_client=http_client)
            async with Client(transport) as client:
                return await operation(client)


async def discover_tools(server: MCPServerConfig) -> list[dict]:
    """Return only tools explicitly approved in the config file."""

    async def discover(client):
        found = []
        cursor = None
        seen_cursors: set[str] = set()
        for _page_number in range(10):
            page = await client.list_tools(cursor=cursor)
            for item in page.tools:
                if item.name in server.allowed_tools:
                    schema = item.input_schema
                    if not isinstance(schema, dict):
                        continue
                    if len(json.dumps(schema)) > MAX_MCP_SCHEMA_BYTES:
                        continue
                    found.append({"name": item.name,
                                  "description": (item.description or item.name)[:500],
                                  "input_schema": schema})
            cursor = page.next_cursor
            if cursor is None or len(found) >= MAX_MCP_TOOLS_PER_SERVER:
                return found[:30]
            if not isinstance(cursor, str) or cursor in seen_cursors:
                return found[:MAX_MCP_TOOLS_PER_SERVER]
            seen_cursors.add(cursor)
        return found[:MAX_MCP_TOOLS_PER_SERVER]

    return await _with_client(server, discover)


async def execute_tool(server: MCPServerConfig, name: str, arguments: dict) -> str:
    if name not in server.allowed_tools:
        raise PermissionError("MCP tool is not in the server allowlist.")

    async def execute(client):
        result = await client.call_tool(name, arguments)
        if result.is_error:
            return json.dumps({"ok": False, "error": "MCP tool failed"})
        if result.structured_content is not None:
            payload = result.structured_content
        else:
            payload = [block.text for block in result.content if hasattr(block, "text")]
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if len(encoded) > 15_000:
            return json.dumps({
                "ok": True,
                "result_preview": encoded[:14_500],
                "truncated": True,
            }, ensure_ascii=False, separators=(",", ":"))
        return json.dumps({"ok": True, "result": payload}, ensure_ascii=False)

    return await _with_client(server, execute)


async def agent_mcp_tools(path: Path) -> list[StructuredTool]:
    """Build allowed tools, caching discovery briefly while reconnecting per call."""

    try:
        resolved_path = path.expanduser().resolve()
        stat = resolved_path.stat()
    except FileNotFoundError:
        return []
    cache_key = (str(resolved_path), stat.st_mtime_ns, stat.st_size)
    now = time.monotonic()
    with _adapted_tool_cache_lock:
        cached = _adapted_tool_cache.get(cache_key)
        if cached and now - cached[0] < _DISCOVERY_CACHE_TTL_SECONDS:
            return list(cached[1])

    try:
        servers = load_mcp_servers(resolved_path)
    except Exception as error:
        log_event(
            logger, logging.ERROR, "mcp.config", status="invalid",
            error=type(error).__name__,
        )
        with _adapted_tool_cache_lock:
            _adapted_tool_cache.clear()
            _adapted_tool_cache[cache_key] = (now, ())
        return []

    adapted = []
    seen_names = set()
    for server in servers:
        try:
            definitions = await discover_tools(server)
        except Exception as error:
            log_event(
                logger, logging.WARNING, "mcp.discovery", server=server.name,
                status="unavailable", error=type(error).__name__,
            )
            continue
        for definition in definitions:
            name = definition["name"]
            adapted_name = f"mcp_{server.name}_{name}".replace("-", "_").replace(".", "_")
            if adapted_name in seen_names:
                continue
            seen_names.add(adapted_name)

            async def call(_server=server, _name=name, **arguments):
                if _name not in _server.read_only_tools:
                    from app.actions import ActionStore
                    from app.config import database_location, get_settings

                    proposal = ActionStore(database_location(get_settings())).propose(
                        "mcp_call", {"server": _server.name, "tool": _name,
                                     "arguments": arguments}
                    )
                    return json.dumps({"ok": True, "action": proposal}, ensure_ascii=False)
                return await execute_tool(_server, _name, arguments)

            adapted.append(StructuredTool.from_function(
                coroutine=call,
                name=adapted_name,
                description=f"{server.name}: {definition['description']}",
                args_schema=definition["input_schema"],
            ))
    with _adapted_tool_cache_lock:
        _adapted_tool_cache.clear()
        _adapted_tool_cache[cache_key] = (now, tuple(adapted))
    return adapted
