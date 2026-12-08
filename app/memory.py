"""Private, opt-in long-term memory stored in SQLite locally or PostgreSQL in cloud."""

from __future__ import annotations

import asyncio
import re
import sqlite3
import unicodedata
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import psycopg
from langchain_core.tools import tool
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field, field_validator

MemoryCategory = Literal["preference", "fact", "project", "context"]
LOCAL_USER_ID = "local-user"
_MEMORY_KEY = re.compile(r"^[a-z][a-z0-9_.-]{0,79}$")
_TOKENS = re.compile(r"[^\W_]+", re.UNICODE)
_SENSITIVE_PATTERNS = (
    re.compile(
        r"(?i)\b(?:password|passphrase|api[ _-]?key|secret|access token|refresh token|bearer)"
        r"\b\s*(?:is|:|=)?\s*\S+"
    ),
    re.compile(
        r"(?i)\b(?:mật khẩu|mã cvv|số thẻ tín dụng|khóa bí mật|api key|access token)"
        r"\b\s*(?:là|:|=)?\s*\S+"
    ),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(
        r"(?i)\b(?:credit card|debit card|cvv|cvc|security code|social security|"
        r"passport|national id|tax id|bank account|phone number|medical diagnosis|"
        r"số căn cước|số cmnd|số cccd|số điện thoại|tài khoản ngân hàng|"
        r"số tài khoản|mã số thuế|bệnh án|chẩn đoán)\b"
    ),
)


class SensitiveMemoryError(ValueError):
    """Raised when a memory looks like a credential or highly sensitive identifier."""


class _PostgresMemoryConnection:
    def __init__(self, url: str) -> None:
        self.raw = psycopg.connect(url, row_factory=dict_row, connect_timeout=10)

    def execute(self, query: str, params: Any = None) -> Any:
        return self.raw.execute(query.replace("?", "%s"), params)

    def commit(self) -> None:
        self.raw.commit()

    def rollback(self) -> None:
        self.raw.rollback()

    def close(self) -> None:
        self.raw.close()


def validate_memory_key(value: str) -> str:
    key = value.strip().lower()
    if not _MEMORY_KEY.fullmatch(key):
        raise ValueError(
            "Memory key must use lowercase letters, numbers, dots, dashes, or underscores."
        )
    return key


def validate_memory_content(value: str) -> str:
    content = " ".join(value.split())
    if not content:
        raise ValueError("Memory content cannot be blank.")
    if len(content) > 1_000:
        raise ValueError("Memory content cannot exceed 1,000 characters.")
    if any(pattern.search(content) for pattern in _SENSITIVE_PATTERNS):
        raise SensitiveMemoryError(
            "Không thể lưu mật khẩu, khóa truy cập, thông tin thanh toán "
            "hoặc mã định danh nhạy cảm."
        )
    return content


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _tokens(value: str) -> set[str]:
    normalized = unicodedata.normalize("NFKD", value.casefold())
    unaccented = "".join(char for char in normalized if not unicodedata.combining(char))
    return {token for token in _TOKENS.findall(unaccented) if len(token) > 1}


class MemoryRepository:
    """Persist explicitly approved memories with a stable per-key update path."""

    def __init__(self, database_path: str, *, user_id: str = LOCAL_USER_ID) -> None:
        self.database_url = (
            database_path
            if database_path.startswith(("postgres://", "postgresql://"))
            else None
        )
        if self.database_url:
            self.database_path = None
        else:
            path = Path(database_path).expanduser()
            if not path.is_absolute():
                path = Path(__file__).resolve().parent.parent / path
            self.database_path = path.resolve()
        self.user_id = user_id

    def _connect(self) -> Any:
        if self.database_url:
            return _PostgresMemoryConnection(self.database_url)
        assert self.database_path is not None
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connection() as connection:
            if not self.database_url:
                connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    memory_key TEXT NOT NULL,
                    category TEXT NOT NULL CHECK (
                        category IN ('preference', 'fact', 'project', 'context')
                    ),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, memory_key)
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_user_updated "
                "ON memories(user_id, updated_at DESC)"
            )

    @staticmethod
    def _public(row: Any) -> dict[str, Any]:
        return {
            "id": row["id"],
            "key": row["memory_key"],
            "category": row["category"],
            "content": row["content"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_memories(self) -> list[dict[str, Any]]:
        self.initialize()
        ordering = "LOWER(memory_key)" if self.database_url else "memory_key COLLATE NOCASE"
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM memories WHERE user_id = ? "
                f"ORDER BY updated_at DESC, {ordering}",
                (self.user_id,),
            ).fetchall()
        return [self._public(row) for row in rows]

    def upsert_memory(
        self, memory_key: str, content: str, category: MemoryCategory
    ) -> dict[str, Any]:
        key = validate_memory_key(memory_key)
        clean_content = validate_memory_content(content)
        if category not in {"preference", "fact", "project", "context"}:
            raise ValueError("Unsupported memory category.")
        self.initialize()
        now = _now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO memories (
                    id, user_id, memory_key, category, content, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, memory_key) DO UPDATE SET
                    category = excluded.category,
                    content = excluded.content,
                    updated_at = excluded.updated_at
                """,
                (uuid.uuid4().hex, self.user_id, key, category, clean_content, now, now),
            )
            row = connection.execute(
                "SELECT * FROM memories WHERE user_id = ? AND memory_key = ?",
                (self.user_id, key),
            ).fetchone()
        assert row is not None
        return self._public(row)

    def update_memory(
        self, memory_id: str, memory_key: str, content: str, category: MemoryCategory
    ) -> dict[str, Any] | None:
        key = validate_memory_key(memory_key)
        clean_content = validate_memory_content(content)
        if category not in {"preference", "fact", "project", "context"}:
            raise ValueError("Unsupported memory category.")
        self.initialize()
        now = _now()
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE memories SET memory_key = ?, category = ?, content = ?, updated_at = ? "
                "WHERE id = ? AND user_id = ?",
                (key, category, clean_content, now, memory_id, self.user_id),
            )
            if cursor.rowcount != 1:
                return None
            row = connection.execute(
                "SELECT * FROM memories WHERE id = ? AND user_id = ?",
                (memory_id, self.user_id),
            ).fetchone()
        assert row is not None
        return self._public(row)

    def delete_memory(self, memory_id: str) -> bool:
        self.initialize()
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM memories WHERE id = ? AND user_id = ?",
                (memory_id, self.user_id),
            )
        return cursor.rowcount == 1

    def delete_memory_by_key(self, memory_key: str) -> bool:
        key = validate_memory_key(memory_key)
        self.initialize()
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM memories WHERE memory_key = ? AND user_id = ?",
                (key, self.user_id),
            )
        return cursor.rowcount == 1

    def search_relevant(
        self,
        query: str,
        *,
        max_items: int = 8,
        max_chars: int = 2_000,
    ) -> list[dict[str, Any]]:
        query_tokens = _tokens(query)
        memories = self.list_memories()
        ranked: list[tuple[float, str, dict[str, Any]]] = []
        for memory in memories:
            memory_tokens = _tokens(f"{memory['key']} {memory['content']}")
            overlap = len(query_tokens & memory_tokens) / max(1, len(query_tokens))
            priority = 2.0 if memory["category"] == "preference" else 0.0
            score = priority + overlap
            if memory["category"] == "preference" or overlap > 0:
                ranked.append((score, memory["updated_at"], memory))
        ranked.sort(key=lambda item: item[1], reverse=True)
        ranked.sort(key=lambda item: item[0], reverse=True)
        selected: list[dict[str, Any]] = []
        used_chars = 0
        for _score, _updated, memory in ranked:
            cost = len(memory["key"]) + len(memory["content"]) + 40
            if len(selected) >= max_items or used_chars + cost > max_chars:
                continue
            selected.append(memory)
            used_chars += cost
        return selected


class SaveMemoryArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    memory_key: str = Field(min_length=1, max_length=80)
    category: MemoryCategory
    content: str = Field(min_length=1, max_length=1_000)

    @field_validator("memory_key")
    @classmethod
    def key_must_be_valid(cls, value: str) -> str:
        return validate_memory_key(value)

    @field_validator("content")
    @classmethod
    def content_must_be_safe(cls, value: str) -> str:
        return validate_memory_content(value)


class ForgetMemoryArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    memory_key: str = Field(min_length=1, max_length=80)

    @field_validator("memory_key")
    @classmethod
    def key_must_be_valid(cls, value: str) -> str:
        return validate_memory_key(value)


class MemoryPayload(BaseModel):
    """Validated local API payload for creating or editing one memory."""

    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1, max_length=80)
    category: MemoryCategory
    content: str = Field(min_length=1, max_length=1_000)

    @field_validator("key")
    @classmethod
    def key_must_be_valid(cls, value: str) -> str:
        return validate_memory_key(value)

    @field_validator("content")
    @classmethod
    def content_must_be_safe(cls, value: str) -> str:
        return validate_memory_content(value)


async def _memory_write_authorized() -> bool:
    from app.agent import memory_write_is_authorized

    return memory_write_is_authorized()


@tool(args_schema=SaveMemoryArguments)
async def save_user_memory(memory_key: str, category: MemoryCategory, content: str) -> str:
    """Save or update a user-approved preference or fact for future conversations."""

    import json

    from app.config import database_location, get_settings

    if not await _memory_write_authorized():
        return json.dumps(
            {"ok": False, "error": "Memory changes require a direct user request."},
            ensure_ascii=False,
        )
    try:
        settings = get_settings()
        saved = await asyncio.to_thread(
            MemoryRepository(database_location(settings)).upsert_memory,
            memory_key,
            content,
            category,
        )
        return json.dumps({"ok": True, "memory": saved}, ensure_ascii=False)
    except (ValueError, SensitiveMemoryError) as error:
        return json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False)


@tool(args_schema=ForgetMemoryArguments)
async def forget_user_memory(memory_key: str) -> str:
    """Delete a saved memory when the user asks you to forget it."""

    import json

    from app.config import database_location, get_settings

    if not await _memory_write_authorized():
        return json.dumps(
            {"ok": False, "error": "Memory changes require a direct user request."},
            ensure_ascii=False,
        )
    try:
        settings = get_settings()
        deleted = await asyncio.to_thread(
            MemoryRepository(database_location(settings)).delete_memory_by_key, memory_key
        )
        return json.dumps({"ok": True, "deleted": deleted}, ensure_ascii=False)
    except ValueError as error:
        return json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False)
