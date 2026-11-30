"""SQLite storage for conversations and their visible message history."""

import asyncio
import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

DEFAULT_CONVERSATION_TITLE = "Cuộc trò chuyện mới"
MessageRole = Literal["user", "assistant"]
MessageStatus = Literal["pending", "complete", "interrupted", "error"]


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


class ConversationStore:
    """Small async facade over SQLite, using a short-lived connection per operation."""

    def __init__(self, database_path: str) -> None:
        configured_path = Path(database_path).expanduser()
        if not configured_path.is_absolute():
            configured_path = Path(__file__).resolve().parent.parent / configured_path
        self.database_path = configured_path
        self._initialized = False
        self._initialize_lock = asyncio.Lock()

    async def initialize(self) -> None:
        if self._initialized:
            return
        async with self._initialize_lock:
            if not self._initialized:
                await asyncio.to_thread(self._initialize_sync)
                self._initialized = True

    def _connect(self) -> sqlite3.Connection:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize_sync(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    summary_through_message_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL DEFAULT '',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL CHECK (
                        status IN ('pending', 'complete', 'interrupted', 'error')
                    ),
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversations_updated
                    ON conversations(updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                    ON messages(conversation_id, created_at);
                """
            )
            conversation_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(conversations)").fetchall()
            }
            if "summary" not in conversation_columns:
                connection.execute(
                    "ALTER TABLE conversations ADD COLUMN summary TEXT NOT NULL DEFAULT ''"
                )
            if "summary_through_message_id" not in conversation_columns:
                connection.execute(
                    "ALTER TABLE conversations ADD COLUMN summary_through_message_id TEXT"
                )
            message_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "sources_json" not in message_columns:
                connection.execute(
                    "ALTER TABLE messages ADD COLUMN sources_json TEXT NOT NULL DEFAULT '[]'"
                )
            # A process restart must not leave an assistant response looking active forever.
            connection.execute(
                "UPDATE messages SET status = 'interrupted' "
                "WHERE role = 'assistant' AND status = 'pending'"
            )

    async def create_conversation(self, title: str = DEFAULT_CONVERSATION_TITLE) -> dict[str, Any]:
        await self.initialize()
        return await asyncio.to_thread(self._create_conversation_sync, title)

    def _create_conversation_sync(self, title: str) -> dict[str, Any]:
        now = utc_now()
        conversation = {
            "id": str(uuid.uuid4()),
            "thread_id": str(uuid.uuid4()),
            "title": title,
            "created_at": now,
            "updated_at": now,
        }
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO conversations (id, thread_id, title, created_at, updated_at) "
                "VALUES (:id, :thread_id, :title, :created_at, :updated_at)",
                conversation,
            )
        return conversation

    async def list_conversations(self) -> list[dict[str, Any]]:
        await self.initialize()
        return await asyncio.to_thread(self._list_conversations_sync)

    def _list_conversations_sync(self) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT c.id, c.title, c.created_at, c.updated_at,
                       COUNT(m.id) AS message_count,
                       (SELECT content FROM messages preview
                        WHERE preview.conversation_id = c.id AND preview.role = 'user'
                        ORDER BY preview.created_at DESC, preview.id DESC LIMIT 1) AS preview
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.id DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    async def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        await self.initialize()
        return await asyncio.to_thread(self._get_conversation_sync, conversation_id)

    def _get_conversation_sync(self, conversation_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id, thread_id, title, summary, summary_through_message_id, "
                "created_at, updated_at "
                "FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        return dict(row) if row else None

    async def rename_conversation(self, conversation_id: str, title: str) -> bool:
        await self.initialize()
        return await asyncio.to_thread(self._rename_conversation_sync, conversation_id, title)

    def _rename_conversation_sync(self, conversation_id: str, title: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title, utc_now(), conversation_id),
            )
        return cursor.rowcount > 0

    async def update_summary(
        self,
        conversation_id: str,
        summary: str,
        through_message_id: str,
    ) -> None:
        await self.initialize()
        await asyncio.to_thread(
            self._update_summary_sync,
            conversation_id,
            summary,
            through_message_id,
        )

    def _update_summary_sync(
        self,
        conversation_id: str,
        summary: str,
        through_message_id: str,
    ) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE conversations SET summary = ?, summary_through_message_id = ? WHERE id = ?",
                (summary, through_message_id, conversation_id),
            )

    async def set_title_from_first_message(self, conversation_id: str, title: str) -> bool:
        await self.initialize()
        return await asyncio.to_thread(
            self._set_title_from_first_message_sync, conversation_id, title
        )

    def _set_title_from_first_message_sync(self, conversation_id: str, title: str) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ? AND title = ?
                  AND NOT EXISTS (
                    SELECT 1 FROM messages WHERE conversation_id = ? AND role = 'user'
                  )
                """,
                (title, utc_now(), conversation_id, DEFAULT_CONVERSATION_TITLE, conversation_id),
            )
        return cursor.rowcount > 0

    async def delete_conversation(self, conversation_id: str) -> str | None:
        await self.initialize()
        return await asyncio.to_thread(self._delete_conversation_sync, conversation_id)

    def _delete_conversation_sync(self, conversation_id: str) -> str | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT thread_id FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if row is None:
                return None
            connection.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return str(row["thread_id"])

    async def list_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        await self.initialize()
        return await asyncio.to_thread(self._list_messages_sync, conversation_id)

    def _list_messages_sync(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, role, content, status, created_at, sources_json FROM messages "
                "WHERE conversation_id = ? ORDER BY created_at, id",
                (conversation_id,),
            ).fetchall()
        messages: list[dict[str, Any]] = []
        for row in rows:
            message = dict(row)
            try:
                sources = json.loads(message.pop("sources_json"))
            except (TypeError, json.JSONDecodeError):
                sources = []
            message["sources"] = sources if isinstance(sources, list) else []
            messages.append(message)
        return messages

    async def add_message(
        self,
        conversation_id: str,
        role: MessageRole,
        content: str,
        status: MessageStatus,
    ) -> str:
        await self.initialize()
        return await asyncio.to_thread(
            self._add_message_sync, conversation_id, role, content, status
        )

    def _add_message_sync(
        self,
        conversation_id: str,
        role: MessageRole,
        content: str,
        status: MessageStatus,
    ) -> str:
        message_id = str(uuid.uuid4())
        now = utc_now()
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO messages "
                "(id, conversation_id, role, content, status, created_at, sources_json) "
                "VALUES (?, ?, ?, ?, ?, ?, '[]')",
                (message_id, conversation_id, role, content, status, now),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
        return message_id

    async def finish_message(
        self,
        message_id: str,
        conversation_id: str,
        content: str,
        status: MessageStatus,
        sources: list[dict[str, Any]] | None = None,
    ) -> None:
        await self.initialize()
        await asyncio.to_thread(
            self._finish_message_sync, message_id, conversation_id, content, status, sources
        )

    def _finish_message_sync(
        self,
        message_id: str,
        conversation_id: str,
        content: str,
        status: MessageStatus,
        sources: list[dict[str, Any]] | None = None,
    ) -> None:
        now = utc_now()
        with self._connection() as connection:
            connection.execute(
                "UPDATE messages SET content = ?, status = ?, sources_json = ? WHERE id = ?",
                (
                    content,
                    status,
                    json.dumps(sources or [], ensure_ascii=False, separators=(",", ":")),
                    message_id,
                ),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
