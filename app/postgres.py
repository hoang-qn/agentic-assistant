"""PostgreSQL persistence for the small public Cloud Run demo."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

import psycopg
from psycopg.rows import dict_row

from app.storage import ConversationStore


class _Connection:
    """Translate the conversation store's SQLite parameter style to psycopg."""

    def __init__(self, url: str) -> None:
        self.raw = psycopg.connect(url, row_factory=dict_row, connect_timeout=10)

    def execute(self, query: str, params: Any = None) -> Any:
        if isinstance(params, dict):
            query = re.sub(r":([a-z_]+)", r"%(\1)s", query)
        else:
            query = query.replace("?", "%s")
        return self.raw.execute(query, params)

    def commit(self) -> None:
        self.raw.commit()

    def rollback(self) -> None:
        self.raw.rollback()

    def close(self) -> None:
        self.raw.close()


class PostgresConversationStore(ConversationStore):
    """Use Cloud SQL for visible history while keeping the existing async store API."""

    def __init__(self, database_url: str) -> None:
        self.database_path = database_url
        self._initialized = False
        self._initialize_lock = asyncio.Lock()

    @contextmanager
    def _connection(self) -> Iterator[_Connection]:
        connection = _Connection(self.database_path)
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
            connection.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    summary_through_message_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            connection.execute("""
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
                )
            """)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversations_updated "
                "ON conversations(updated_at DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_conversation "
                "ON messages(conversation_id, created_at)"
            )
            connection.execute(
                "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS summary "
                "TEXT NOT NULL DEFAULT ''"
            )
            connection.execute(
                "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS summary_through_message_id TEXT"
            )
            connection.execute(
                "ALTER TABLE messages ADD COLUMN IF NOT EXISTS sources_json "
                "TEXT NOT NULL DEFAULT '[]'"
            )
            connection.execute(
                "UPDATE messages SET status = 'interrupted' "
                "WHERE role = 'assistant' AND status = 'pending'"
            )


class PostgresDemoStore:
    """Shared visitor ownership and atomic quotas across Cloud Run instances."""

    def __init__(self, database_url: str) -> None:
        self.url = database_url

    @contextmanager
    def _connection(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(self.url, connect_timeout=10) as connection:
            yield connection

    def initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS demo_conversation_owners (
                    conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
                    visitor_hash TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_demo_owners_visitor "
                "ON demo_conversation_owners(visitor_hash)"
            )
            for table in ("demo_usage", "demo_creations"):
                connection.execute(f"""
                    CREATE TABLE IF NOT EXISTS {table} (
                        day DATE NOT NULL,
                        visitor_hash TEXT NOT NULL,
                        count INTEGER NOT NULL,
                        PRIMARY KEY(day, visitor_hash)
                    )
                """)

    def assign(self, conversation_id: str, owner: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO demo_conversation_owners(conversation_id, visitor_hash) "
                "VALUES (%s, %s)",
                (conversation_id, owner),
            )

    def owns(self, conversation_id: str, owner: str) -> bool:
        with self._connection() as connection:
            return (
                connection.execute(
                    "SELECT 1 FROM demo_conversation_owners "
                    "WHERE conversation_id = %s AND visitor_hash = %s",
                    (conversation_id, owner),
                ).fetchone()
                is not None
            )

    def ids_for(self, owner: str) -> set[str]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT conversation_id FROM demo_conversation_owners WHERE visitor_hash = %s",
                (owner,),
            ).fetchall()
        return {row[0] for row in rows}

    def remove(self, conversation_id: str, owner: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM demo_conversation_owners "
                "WHERE conversation_id = %s AND visitor_hash = %s",
                (conversation_id, owner),
            )

    def expired_ids(self) -> list[str]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT conversation_id FROM demo_conversation_owners "
                "WHERE created_at < NOW() - INTERVAL '7 days' "
                "AND visitor_hash NOT LIKE 'user:%'"
            ).fetchall()
        return [row[0] for row in rows]

    def remove_expired(self, conversation_id: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM demo_conversation_owners WHERE conversation_id = %s",
                (conversation_id,),
            )

    def remove_owner(self, owner: str) -> None:
        with self._connection() as connection:
            for table in ("demo_conversation_owners", "demo_usage", "demo_creations"):
                connection.execute(f"DELETE FROM {table} WHERE visitor_hash = %s", (owner,))

    def _consume(self, table: str, owner: str, per_visitor: int, global_limit: int) -> bool:
        day = datetime.now(UTC).date()
        with self._connection() as connection:
            # Serialize the count and insert across all Cloud Run instances.
            connection.execute("SELECT pg_advisory_xact_lock(714201)")
            row = connection.execute(
                f"SELECT count FROM {table} WHERE day = %s AND visitor_hash = %s",
                (day, owner),
            ).fetchone()
            total = connection.execute(
                f"SELECT COALESCE(SUM(count), 0) FROM {table} WHERE day = %s", (day,)
            ).fetchone()[0]
            if (row and row[0] >= per_visitor) or total >= global_limit:
                return False
            connection.execute(
                f"INSERT INTO {table}(day, visitor_hash, count) VALUES (%s, %s, 1) "
                "ON CONFLICT(day, visitor_hash) DO UPDATE SET count = " + table + ".count + 1",
                (day, owner),
            )
            connection.execute(f"DELETE FROM {table} WHERE day < CURRENT_DATE - 30")
        return True

    def consume_creation(self, owner: str, per_visitor: int, global_limit: int) -> bool:
        return self._consume("demo_creations", owner, per_visitor, global_limit)

    def consume_chat(self, owner: str, per_visitor: int, global_limit: int) -> bool:
        return self._consume("demo_usage", owner, per_visitor, global_limit)

    def consume_chat_request(
        self, owner: str, limits: dict[str, int], create_conversation: bool
    ) -> str:
        """Charge a chat and its new conversation in one serialized transaction."""
        day = datetime.now(UTC).date()
        with self._connection() as connection:
            connection.execute("SELECT pg_advisory_xact_lock(714201)")
            for table, personal_limit, global_limit, failure in (
                ("demo_usage", limits["chats"], limits["global_chats"], "chat_limit"),
                ("demo_creations", limits["conversations"],
                 limits["global_conversations"], "conversation_limit"),
            ):
                if table == "demo_creations" and not create_conversation:
                    continue
                used = connection.execute(
                    f"SELECT count FROM {table} WHERE day = %s AND visitor_hash = %s",
                    (day, owner),
                ).fetchone()
                total = connection.execute(
                    f"SELECT COALESCE(SUM(count), 0) FROM {table} WHERE day = %s", (day,)
                ).fetchone()[0]
                if (used and used[0] >= personal_limit) or total >= global_limit:
                    return failure
            for table in ("demo_usage", "demo_creations"):
                if table == "demo_creations" and not create_conversation:
                    continue
                connection.execute(
                    f"INSERT INTO {table}(day, visitor_hash, count) VALUES (%s, %s, 1) "
                    f"ON CONFLICT(day, visitor_hash) DO UPDATE SET count = {table}.count + 1",
                    (day, owner),
                )
                connection.execute(f"DELETE FROM {table} WHERE day < CURRENT_DATE - 30")
        return "ok"
