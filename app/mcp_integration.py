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
from pydantic import BaseModel, Field

from app.observability import log_event

logger = logging.getLogger("agentic_assistant.mcp")

MAX_MCP_CONFIG_BYTES = 64_000
MAX_MCP_TOOLS_PER_SERVER = 30
MAX_MCP_SCHEMA_BYTES = 8_000
GOOGLE_DRIVE_READ_ONLY_TOOLS = frozenset({
    "get_file_metadata",
    "list_recent_files",
    "read_file_content",
    "search_files",
})
_DISCOVERY_CACHE_TTL_SECONDS = 15
DRIVE_FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"
DRIVE_FOLDER_PAGE_SIZE = 100
DRIVE_FOLDER_MAX_PAGES = 10
_adapted_tool_cache: dict[tuple, tuple[float, tuple[StructuredTool, ...]]] = {}
_adapted_tool_cache_lock = RLock()


class GoogleDriveFolderListArguments(BaseModel):
    """Options for a paginated inventory of accessible Drive folders."""

    include_nested: bool = Field(
        default=True,
        description=(
            "Include folders at every depth. Set false to list only folders directly "
            "inside My Drive."
        ),
    )
    max_folders: int = Field(
        default=500,
        ge=1,
        le=1000,
        description="Maximum folder records to return in this call.",
    )
    page_token: str | None = Field(
        default=None,
        description=(
            "Continue from next_page_token returned by a prior incomplete listing."
        ),
    )


class GoogleDriveFileListArguments(BaseModel):
    """Options for a paginated inventory of accessible Drive files."""

    folder_id: str | None = Field(
        default=None,
        description=(
            "Optional Drive folder ID. Lists files directly inside that folder; "
            "use include_nested to include descendants."
        ),
    )
    include_nested: bool = Field(
        default=False,
        description=(
            "When folder_id is set, include files under all nested subfolders. "
            "By default only direct children are listed."
        ),
    )
    max_files: int = Field(
        default=500,
        ge=1,
        le=1000,
        description="Maximum file records to return in this call.",
    )
    page_token: str | None = Field(
        default=None,
        description=(
            "Continue from next_page_token returned by a prior incomplete listing."
        ),
    )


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
    auth_provider: str = "none"
    admin_only: bool = False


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
        auth_provider = item.get("auth_provider", "none")
        admin_only = item.get("admin_only", False)
        if auth_provider not in {"none", "google_drive_oauth"} or not isinstance(
            admin_only, bool
        ):
            raise ValueError("Invalid MCP authentication or access metadata.")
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
        if name == "google_drive" or auth_provider == "google_drive_oauth":
            if (auth_provider != "google_drive_oauth" or transport != "http"
                    or not admin_only
                    or url != "https://drivemcp.googleapis.com/mcp/v1self"
                    or not set(allowed).issubset(GOOGLE_DRIVE_READ_ONLY_TOOLS)
                    or set(read_only) != set(allowed)
                    or any(key.lower() == "authorization" for key in headers)):
                raise ValueError("Google Drive MCP must use the admin-only read-only endpoint.")
        servers.append(MCPServerConfig(name, transport, frozenset(allowed),
                                       frozenset(read_only), command, args, url, timeout,
                                       env, headers, auth_provider, admin_only))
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

        headers = dict(server.headers)
        if server.auth_provider == "google_drive_oauth":
            from app.integrations import get_google_drive_access_token

            headers["Authorization"] = f"Bearer {await get_google_drive_access_token()}"
        async with httpx2.AsyncClient(
            headers=headers, timeout=server.timeout_seconds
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


def _drive_search_page_payload(result) -> dict:
    if result.is_error:
        raise RuntimeError("Google Drive MCP folder search failed.")
    payload = result.structured_content
    if payload is None:
        for block in result.content:
            text = getattr(block, "text", None)
            if not isinstance(text, str):
                continue
            try:
                payload = json.loads(text)
                break
            except json.JSONDecodeError:
                continue
    if isinstance(payload, dict) and "files" not in payload:
        payload = payload.get("result", payload.get("data", payload))
    if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
        raise RuntimeError("Google Drive MCP returned an invalid folder search result.")
    return payload


async def _list_google_drive_folders(
    server: MCPServerConfig,
    *,
    include_nested: bool,
    max_folders: int,
    page_token: str | None,
) -> str:
    if "search_files" not in server.allowed_tools:
        raise PermissionError("Google Drive folder search is not in the server allowlist.")

    query = f"mimeType = '{DRIVE_FOLDER_MIME_TYPE}'"
    if not include_nested:
        query += " and parentId = 'root'"

    async def list_pages(client):
        folders: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        seen_tokens: set[str] = set()
        cursor = page_token
        pages_read = 0
        while pages_read < DRIVE_FOLDER_MAX_PAGES and len(folders) < max_folders:
            remaining = max_folders - len(folders)
            arguments = {
                "query": query,
                "pageSize": min(DRIVE_FOLDER_PAGE_SIZE, remaining),
                "excludeContentSnippets": True,
            }
            if cursor:
                arguments["pageToken"] = cursor
            result = await client.call_tool("search_files", arguments)
            payload = _drive_search_page_payload(result)
            pages_read += 1
            for item in payload["files"]:
                if not isinstance(item, dict):
                    continue
                folder_id = item.get("id")
                title = item.get("title")
                if (not isinstance(folder_id, str) or not folder_id
                        or folder_id in seen_ids or not isinstance(title, str)):
                    continue
                seen_ids.add(folder_id)
                folder = {"id": folder_id, "name": title}
                parent_id = item.get("parentId")
                if isinstance(parent_id, str) and parent_id:
                    folder["parent_id"] = parent_id
                folders.append(folder)

            next_token = payload.get("nextPageToken")
            if not isinstance(next_token, str) or not next_token:
                cursor = None
                break
            if next_token == cursor or next_token in seen_tokens:
                cursor = next_token
                break
            seen_tokens.add(next_token)
            cursor = next_token

        complete = cursor is None
        return json.dumps(
            {
                "ok": True,
                "folders": folders,
                "count": len(folders),
                "complete": complete,
                "next_page_token": None if complete else cursor,
                "message": (
                    "All matching Drive folders were retrieved."
                    if complete
                    else "More folders remain; continue with next_page_token."
                ),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

    return await _with_client(server, list_pages)


async def _list_google_drive_files(
    server: MCPServerConfig,
    *,
    folder_id: str | None,
    include_nested: bool,
    max_files: int,
    page_token: str | None,
) -> str:
    if "search_files" not in server.allowed_tools:
        raise PermissionError("Google Drive file search is not in the server allowlist.")

    query = f"mimeType != '{DRIVE_FOLDER_MIME_TYPE}'"
    if folder_id:
        escaped_folder_id = folder_id.replace("\\", "\\\\").replace("'", "\\'")
        if include_nested:
            query += f" and '{escaped_folder_id}' in ancestors"
        else:
            query += f" and parentId = '{escaped_folder_id}'"

    async def list_pages(client):
        files: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        seen_tokens: set[str] = set()
        cursor = page_token
        pages_read = 0
        while pages_read < DRIVE_FOLDER_MAX_PAGES and len(files) < max_files:
            remaining = max_files - len(files)
            arguments = {
                "query": query,
                "pageSize": min(DRIVE_FOLDER_PAGE_SIZE, remaining),
                "excludeContentSnippets": True,
            }
            if cursor:
                arguments["pageToken"] = cursor
            result = await client.call_tool("search_files", arguments)
            payload = _drive_search_page_payload(result)
            pages_read += 1
            for item in payload["files"]:
                if not isinstance(item, dict):
                    continue
                file_id = item.get("id")
                title = item.get("title")
                mime_type = item.get("mimeType")
                if (not isinstance(file_id, str) or not file_id
                        or file_id in seen_ids or not isinstance(title, str)
                        or mime_type == DRIVE_FOLDER_MIME_TYPE):
                    continue
                seen_ids.add(file_id)
                file_record = {"id": file_id, "name": title}
                for source_key, target_key in (
                    ("parentId", "parent_id"),
                    ("mimeType", "mime_type"),
                    ("fileSize", "size_bytes"),
                    ("modifiedTime", "modified_time"),
                    ("viewUrl", "url"),
                ):
                    value = item.get(source_key)
                    if isinstance(value, str) and value:
                        file_record[target_key] = value
                files.append(file_record)

            next_token = payload.get("nextPageToken")
            if not isinstance(next_token, str) or not next_token:
                cursor = None
                break
            if next_token == cursor or next_token in seen_tokens:
                cursor = next_token
                break
            seen_tokens.add(next_token)
            cursor = next_token

        complete = cursor is None
        return json.dumps(
            {
                "ok": True,
                "files": files,
                "count": len(files),
                "complete": complete,
                "next_page_token": None if complete else cursor,
                "message": (
                    "All matching Drive files were retrieved."
                    if complete
                    else "More files remain; continue with next_page_token."
                ),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

    return await _with_client(server, list_pages)


def _google_drive_folder_tool(server: MCPServerConfig) -> StructuredTool:
    async def list_drive_folders(
        include_nested: bool = True,
        max_folders: int = 500,
        page_token: str | None = None,
    ) -> str:
        return await _list_google_drive_folders(
            server,
            include_nested=include_nested,
            max_folders=max_folders,
            page_token=page_token,
        )

    return StructuredTool.from_function(
        coroutine=list_drive_folders,
        name="mcp_google_drive_list_folders",
        description=(
            "List Google Drive folders rather than perform a relevance search. "
            "Automatically follows pagination for up to 10 pages. Use for folder "
            "inventory requests; if complete is false, continue with next_page_token."
        ),
        args_schema=GoogleDriveFolderListArguments,
    )


def _google_drive_file_tool(server: MCPServerConfig) -> StructuredTool:
    async def list_drive_files(
        folder_id: str | None = None,
        include_nested: bool = False,
        max_files: int = 500,
        page_token: str | None = None,
    ) -> str:
        return await _list_google_drive_files(
            server,
            folder_id=folder_id,
            include_nested=include_nested,
            max_files=max_files,
            page_token=page_token,
        )

    return StructuredTool.from_function(
        coroutine=list_drive_files,
        name="mcp_google_drive_list_files",
        description=(
            "List Google Drive files rather than perform a relevance search. "
            "Lists all accessible files when folder_id is omitted; when supplied, "
            "lists direct children or descendants. Automatically follows pagination "
            "for up to 10 pages. If complete is false, continue with next_page_token."
        ),
        args_schema=GoogleDriveFileListArguments,
    )


async def agent_mcp_tools(
    path: Path,
    *,
    allow_admin: bool = False,
    server_names: frozenset[str] | None = None,
) -> list[StructuredTool]:
    """Build allowed tools, caching discovery briefly while reconnecting per call."""

    try:
        resolved_path = path.expanduser().resolve()
        stat = resolved_path.stat()
    except FileNotFoundError:
        return []
    cache_key = (
        str(resolved_path), stat.st_mtime_ns, stat.st_size, allow_admin,
        tuple(sorted(server_names)) if server_names is not None else None,
    )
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
        if (server.admin_only and not allow_admin) or (
            server_names is not None and server.name not in server_names
        ):
            continue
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
        if (server.name == "google_drive"
                and "search_files" in server.allowed_tools
                and "search_files" in server.read_only_tools):
            adapted.append(_google_drive_folder_tool(server))
            adapted.append(_google_drive_file_tool(server))
    with _adapted_tool_cache_lock:
        _adapted_tool_cache.clear()
        _adapted_tool_cache[cache_key] = (now, tuple(adapted))
    return adapted
