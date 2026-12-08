"""Human-approved external mutations with durable, at-most-once dispatch."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import httpx
import psycopg
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.config import Settings, database_location, get_settings


class ActionStore:
    def __init__(self, path: str):
        self.database_url = path if path.startswith(("postgres://", "postgresql://")) else None
        self.path = None if self.database_url else Path(path)

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        if self.database_url:
            connection = psycopg.connect(self.database_url, connect_timeout=10)
            try:
                yield connection
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                connection.close()
            return
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as connection:
            yield connection

    def _execute(self, connection: Any, query: str, params: tuple = ()) -> Any:
        if self.database_url:
            query = query.replace("?", "%s")
        return connection.execute(query, params)

    def initialize(self) -> None:
        with self._connection() as connection:
            self._execute(connection, """CREATE TABLE IF NOT EXISTS pending_actions (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL,
                status TEXT NOT NULL, created_at TEXT NOT NULL,
                result TEXT NOT NULL DEFAULT ''
            )""")

    def propose(self, kind: str, payload: dict) -> dict:
        self.initialize()
        action_id = uuid.uuid4().hex
        with self._connection() as connection:
            self._execute(
                connection,
                "INSERT INTO pending_actions (id,kind,payload,status,created_at) "
                "VALUES (?,?,?,?,?)",
                (action_id, kind, json.dumps(payload, ensure_ascii=False),
                 "proposed", datetime.now().astimezone().isoformat()),
            )
        return {"id": action_id, "kind": kind, "preview": payload, "status": "proposed"}

    def list_actions(self) -> list[dict]:
        self.initialize()
        with self._connection() as connection:
            rows = self._execute(
                connection,
                "SELECT id,kind,payload,status,created_at,result FROM pending_actions "
                "ORDER BY created_at DESC LIMIT 50"
            ).fetchall()
        return [self._row(row) for row in rows]

    def get(self, action_id: str) -> dict | None:
        self.initialize()
        with self._connection() as connection:
            row = self._execute(
                connection,
                "SELECT id,kind,payload,status,created_at,result FROM pending_actions WHERE id=?",
                (action_id,),
            ).fetchone()
        return self._row(row) if row else None

    @staticmethod
    def _row(row: tuple) -> dict:
        return {"id": row[0], "kind": row[1], "preview": json.loads(row[2]),
                "status": row[3], "created_at": row[4], "result": row[5]}

    def claim(self, action_id: str) -> dict | None:
        """Atomically consume approval before any external call, preventing duplicate sends."""

        self.initialize()
        with self._connection() as connection:
            row = self._execute(
                connection,
                "SELECT kind,payload FROM pending_actions WHERE id=? AND status='proposed'",
                (action_id,),
            ).fetchone()
            if not row:
                return None
            changed = self._execute(
                connection,
                "UPDATE pending_actions SET status='executing' "
                "WHERE id=? AND status='proposed'", (action_id,),
            ).rowcount
        return {"kind": row[0], "payload": json.loads(row[1])} if changed else None

    def finish(self, action_id: str, status: str, result: str) -> None:
        with self._connection() as connection:
            self._execute(
                connection,
                "UPDATE pending_actions SET status=?,result=? WHERE id=? AND status='executing'",
                (status, result[:1000], action_id),
            )

    def reject(self, action_id: str) -> bool:
        with self._connection() as connection:
            return bool(self._execute(
                connection,
                "UPDATE pending_actions SET status='rejected' "
                "WHERE id=? AND status='proposed'", (action_id,),
            ).rowcount)

    def reject_browser_thread(self, thread_id: str) -> None:
        self.initialize()
        with self._connection() as connection:
            rows = self._execute(
                connection,
                "SELECT id,payload FROM pending_actions "
                "WHERE kind='browser_click' AND status='proposed'"
            ).fetchall()
            for action_id, raw in rows:
                if json.loads(raw).get("thread_id") == thread_id:
                    self._execute(
                        connection,
                        "UPDATE pending_actions SET status='rejected' WHERE id=?", (action_id,)
                    )


def _secret(value):
    if value is None:
        raise RuntimeError("The service credential is not configured.")
    return value.get_secret_value()


def _google_configured(settings: Settings) -> bool:
    return bool(settings.google_access_token or (
        settings.google_client_id and settings.google_client_secret
        and settings.google_refresh_token
    ))


async def execute_action(kind: str, payload: dict, settings: Settings, action_id: str) -> dict:
    """Dispatch one approved action; callers must never retry a claimed action."""

    if kind == "browser_click":
        from app.browser import browser_sessions

        observed = await browser_sessions.approved_click(payload)
        return {"url": observed["url"], "title": observed["title"],
                "text": observed["text"][:1000]}
    if kind == "mcp_call":
        from app.mcp_integration import execute_tool, load_mcp_servers

        server = next((item for item in load_mcp_servers(Path(settings.mcp_servers_file))
                       if item.name == payload["server"]), None)
        if server is None:
            raise RuntimeError("MCP server is no longer configured.")
        raw = await execute_tool(server, payload["tool"], payload["arguments"])
        return json.loads(raw)

    headers = {"Accept": "application/json"}
    method = "POST"
    body: dict = {}
    if kind in {"email_send", "email_draft"}:
        from app.integrations import get_google_access_token

        message = EmailMessage()
        message["To"] = payload["to"]
        message["Subject"] = payload["subject"]
        message["Message-ID"] = f"<{action_id}@agentic-assistant.local>"
        message.set_content(payload["body"])
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        endpoint = "messages/send" if kind == "email_send" else "drafts"
        url = f"https://gmail.googleapis.com/gmail/v1/users/me/{endpoint}"
        body = {"raw": raw} if kind == "email_send" else {"message": {"raw": raw}}
        headers["Authorization"] = f"Bearer {await get_google_access_token(settings)}"
    elif kind == "calendar_create":
        from app.integrations import get_google_access_token

        url = "https://www.googleapis.com/calendar/v3/calendars/primary/events"
        body = {"id": action_id[:24], "summary": payload["title"],
                "start": {"dateTime": payload["start"]},
                "end": {"dateTime": payload["end"]},
                "description": payload.get("description", "")}
        headers["Authorization"] = f"Bearer {await get_google_access_token(settings)}"
    elif kind in {"task_create", "task_update"}:
        repo = settings.github_task_repo or ""
        if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", repo):
            raise RuntimeError("GITHUB_TASK_REPO is not configured.")
        headers["Authorization"] = f"Bearer {_secret(settings.github_token)}"
        headers["Accept"] = "application/vnd.github+json"
        if kind == "task_create":
            url = f"https://api.github.com/repos/{repo}/issues"
            body = {"title": payload["title"], "body": payload.get("body", "")}
        else:
            method = "PATCH"
            url = f"https://api.github.com/repos/{repo}/issues/{payload['number']}"
            body = {key: payload[key] for key in ("title", "body", "state") if key in payload}
    elif kind == "telegram_send":
        if not settings.telegram_chat_id:
            raise RuntimeError("TELEGRAM_CHAT_ID is not configured.")
        token = _secret(settings.telegram_bot_token)
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        body = {"chat_id": settings.telegram_chat_id, "text": payload["text"]}
    else:
        raise ValueError("Unknown action kind.")
    async with httpx.AsyncClient(timeout=settings.tool_timeout_seconds) as client:
        response = await client.request(method, url, json=body, headers=headers)
        response.raise_for_status()
        data = response.json()
    return {key: data.get(key) for key in ("id", "html_url", "number", "ok") if key in data}


async def approve_action(store: ActionStore, action_id: str, settings: Settings) -> dict:
    claimed = await asyncio.to_thread(store.claim, action_id)
    if claimed is None:
        raise ValueError("Action is missing or was already handled.")
    try:
        result = await execute_action(claimed["kind"], claimed["payload"], settings, action_id)
    except (ValueError, PermissionError) as error:
        await asyncio.to_thread(store.finish, action_id, "failed", type(error).__name__)
        return {"id": action_id, "status": "failed",
                "message": "Thao tác bị dừng trước khi gửi vì dữ liệu hoặc quyền đã thay đổi."}
    except Exception as error:
        await asyncio.to_thread(store.finish, action_id, "uncertain", type(error).__name__)
        return {"id": action_id, "status": "uncertain",
                "message": "Không xác nhận được kết quả; hệ thống sẽ không tự gửi lại."}
    if result.get("ok") is False:
        await asyncio.to_thread(store.finish, action_id, "uncertain", json.dumps(result))
        return {"id": action_id, "status": "uncertain",
                "message": "Dịch vụ báo lỗi; hệ thống sẽ không tự thử lại thao tác này."}
    await asyncio.to_thread(store.finish, action_id, "completed", json.dumps(result))
    return {"id": action_id, "status": "completed", "result": result}


class EmailProposal(BaseModel):
    to: str = Field(min_length=3, max_length=254)
    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=10_000)


@tool(args_schema=EmailProposal)
def propose_email_send(to: str, subject: str, body: str) -> str:
    """Prepare an email for user approval. Does not send it."""

    if (not re.fullmatch(r"[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+", to)
            or "\n" in subject or "\r" in subject):
        return json.dumps({"ok": False, "error": "Invalid recipient address."})
    if not _google_configured(get_settings()):
        return json.dumps({"ok": False, "error": "Google OAuth is not configured."})
    proposal = ActionStore(database_location(get_settings())).propose(
        "email_send", {"to": to, "subject": subject, "body": body}
    )
    return json.dumps({"ok": True, "action": proposal}, ensure_ascii=False)


@tool(args_schema=EmailProposal)
def propose_email_draft(to: str, subject: str, body: str) -> str:
    """Prepare a Gmail draft for approval before writing it to the mailbox."""

    if (not re.fullmatch(r"[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+", to)
            or "\n" in subject or "\r" in subject):
        return json.dumps({"ok": False, "error": "Invalid recipient address."})
    if not _google_configured(get_settings()):
        return json.dumps({"ok": False, "error": "Google OAuth is not configured."})
    proposal = ActionStore(database_location(get_settings())).propose(
        "email_draft", {"to": to, "subject": subject, "body": body}
    )
    return json.dumps({"ok": True, "action": proposal}, ensure_ascii=False)


class CalendarProposal(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    start: datetime
    end: datetime
    description: str = Field(default="", max_length=5000)


@tool(args_schema=CalendarProposal)
async def propose_calendar_event(title: str, start: datetime, end: datetime,
                                 description: str = "") -> str:
    """Check calendar conflicts and prepare an event for user approval."""

    if start.tzinfo is None or end.tzinfo is None or start >= end:
        return json.dumps({"ok": False, "error": "Use valid timezone-aware start/end."})
    from app.integrations import calendar_events

    conflicts = json.loads(await calendar_events.ainvoke(
        {"time_min": start, "time_max": end}
    ))
    if not conflicts.get("ok"):
        return json.dumps({"ok": False, "error": "Could not check calendar conflicts."})
    proposal = ActionStore(database_location(get_settings())).propose(
        "calendar_create", {"title": title, "start": start.isoformat(),
                            "end": end.isoformat(), "description": description}
    )
    return json.dumps({"ok": True, "action": proposal,
                       "conflicts": conflicts.get("items", [])}, ensure_ascii=False)


class TaskProposal(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(default="", max_length=5000)


@tool(args_schema=TaskProposal)
def propose_task_create(title: str, body: str = "") -> str:
    """Prepare a GitHub issue task for user approval."""

    settings = get_settings()
    if not settings.github_token or not settings.github_task_repo:
        return json.dumps({"ok": False, "error": "GitHub task settings are not configured."})
    proposal = ActionStore(database_location(settings)).propose(
        "task_create", {"title": title, "body": body}
    )
    return json.dumps({"ok": True, "action": proposal}, ensure_ascii=False)


class TaskUpdateProposal(BaseModel):
    number: int = Field(ge=1)
    title: str | None = Field(default=None, max_length=200)
    body: str | None = Field(default=None, max_length=5000)
    state: str | None = Field(default=None, pattern=r"^(open|closed)$")


@tool(args_schema=TaskUpdateProposal)
def propose_task_update(number: int, title: str | None = None,
                        body: str | None = None, state: str | None = None) -> str:
    """Prepare a GitHub issue task update for user approval."""

    values = {key: value for key, value in
              {"number": number, "title": title, "body": body, "state": state}.items()
              if value is not None}
    if len(values) == 1:
        return json.dumps({"ok": False, "error": "No task changes provided."})
    settings = get_settings()
    if not settings.github_token or not settings.github_task_repo:
        return json.dumps({"ok": False, "error": "GitHub task settings are not configured."})
    proposal = ActionStore(database_location(settings)).propose("task_update", values)
    return json.dumps({"ok": True, "action": proposal}, ensure_ascii=False)


class NotificationProposal(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


@tool(args_schema=NotificationProposal)
def propose_telegram_notification(text: str) -> str:
    """Prepare a Telegram notification for user approval."""

    settings = get_settings()
    if not settings.telegram_bot_token or not settings.telegram_chat_id:
        return json.dumps({"ok": False, "error": "Telegram settings are not configured."})
    proposal = ActionStore(database_location(settings)).propose(
        "telegram_send", {"text": text}
    )
    return json.dumps({"ok": True, "action": proposal}, ensure_ascii=False)
