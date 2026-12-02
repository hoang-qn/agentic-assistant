"""Small SQLite-backed visitor isolation and usage caps for a public demo."""

import hashlib
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


def visitor_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class DemoStore:
    def __init__(self, database_path: str) -> None:
        self.path = Path(database_path).expanduser()
        if not self.path.is_absolute():
            self.path = Path(__file__).resolve().parent.parent / self.path

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.execute("PRAGMA busy_timeout = 15000")
        return connection

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS demo_conversation_owners (
                    conversation_id TEXT PRIMARY KEY,
                    visitor_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_demo_owners_visitor
                    ON demo_conversation_owners(visitor_hash);
                CREATE TABLE IF NOT EXISTS demo_usage (
                    day TEXT NOT NULL,
                    visitor_hash TEXT NOT NULL,
                    count INTEGER NOT NULL,
                    PRIMARY KEY(day, visitor_hash)
                );
                CREATE TABLE IF NOT EXISTS demo_creations (
                    day TEXT NOT NULL,
                    visitor_hash TEXT NOT NULL,
                    count INTEGER NOT NULL,
                    PRIMARY KEY(day, visitor_hash)
                );
            """)
            columns = {
                row[1] for row in connection.execute(
                    "PRAGMA table_info(demo_conversation_owners)"
                ).fetchall()
            }
            if "created_at" not in columns:
                connection.execute(
                    "ALTER TABLE demo_conversation_owners "
                    "ADD COLUMN created_at TEXT NOT NULL DEFAULT ''"
                )
                connection.execute(
                    "UPDATE demo_conversation_owners SET created_at = CURRENT_TIMESTAMP "
                    "WHERE created_at = ''"
                )

    def assign(self, conversation_id: str, owner: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO demo_conversation_owners(conversation_id, visitor_hash) "
                "VALUES (?, ?)",
                (conversation_id, owner),
            )

    def owns(self, conversation_id: str, owner: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM demo_conversation_owners "
                "WHERE conversation_id = ? AND visitor_hash = ?",
                (conversation_id, owner),
            ).fetchone()
        return row is not None

    def ids_for(self, owner: str) -> set[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT conversation_id FROM demo_conversation_owners WHERE visitor_hash = ?",
                (owner,),
            ).fetchall()
        return {row[0] for row in rows}

    def remove(self, conversation_id: str, owner: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM demo_conversation_owners "
                "WHERE conversation_id = ? AND visitor_hash = ?",
                (conversation_id, owner),
            )

    def expired_ids(self) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT conversation_id FROM demo_conversation_owners "
                "WHERE created_at < datetime('now', '-7 days') "
                "AND visitor_hash NOT LIKE 'user:%'"
            ).fetchall()
        return [row[0] for row in rows]

    def remove_expired(self, conversation_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM demo_conversation_owners WHERE conversation_id = ?",
                (conversation_id,),
            )

    def remove_owner(self, owner: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM demo_conversation_owners WHERE visitor_hash = ?", (owner,)
            )
            connection.execute("DELETE FROM demo_usage WHERE visitor_hash = ?", (owner,))
            connection.execute("DELETE FROM demo_creations WHERE visitor_hash = ?", (owner,))

    def consume_creation(self, owner: str, per_visitor: int, global_limit: int) -> bool:
        day = datetime.now(UTC).date().isoformat()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            visitor_count = connection.execute(
                "SELECT count FROM demo_creations WHERE day = ? AND visitor_hash = ?",
                (day, owner),
            ).fetchone()
            total = connection.execute(
                "SELECT COALESCE(SUM(count), 0) FROM demo_creations WHERE day = ?", (day,)
            ).fetchone()[0]
            if (visitor_count and visitor_count[0] >= per_visitor) or total >= global_limit:
                return False
            connection.execute(
                "INSERT INTO demo_creations(day, visitor_hash, count) VALUES (?, ?, 1) "
                "ON CONFLICT(day, visitor_hash) DO UPDATE SET count = count + 1",
                (day, owner),
            )
            connection.execute("DELETE FROM demo_creations WHERE day < date('now', '-30 days')")
            connection.commit()
        return True

    def consume_chat(self, owner: str, per_visitor: int, global_limit: int) -> bool:
        day = datetime.now(UTC).date().isoformat()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            visitor_count = connection.execute(
                "SELECT count FROM demo_usage WHERE day = ? AND visitor_hash = ?",
                (day, owner),
            ).fetchone()
            total = connection.execute(
                "SELECT COALESCE(SUM(count), 0) FROM demo_usage WHERE day = ?", (day,)
            ).fetchone()[0]
            if (visitor_count and visitor_count[0] >= per_visitor) or total >= global_limit:
                return False
            connection.execute(
                "INSERT INTO demo_usage(day, visitor_hash, count) VALUES (?, ?, 1) "
                "ON CONFLICT(day, visitor_hash) DO UPDATE SET count = count + 1",
                (day, owner),
            )
            connection.execute("DELETE FROM demo_usage WHERE day < date('now', '-30 days')")
            connection.commit()
        return True

    def consume_chat_request(
        self, owner: str, limits: dict[str, int], create_conversation: bool
    ) -> str:
        """Charge a chat and its new conversation together, or charge neither."""
        day = datetime.now(UTC).date().isoformat()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            for table, personal_limit, global_limit, failure in (
                ("demo_usage", limits["chats"], limits["global_chats"], "chat_limit"),
                ("demo_creations", limits["conversations"],
                 limits["global_conversations"], "conversation_limit"),
            ):
                if table == "demo_creations" and not create_conversation:
                    continue
                used = connection.execute(
                    f"SELECT count FROM {table} WHERE day = ? AND visitor_hash = ?",
                    (day, owner),
                ).fetchone()
                total = connection.execute(
                    f"SELECT COALESCE(SUM(count), 0) FROM {table} WHERE day = ?", (day,)
                ).fetchone()[0]
                if (used and used[0] >= personal_limit) or total >= global_limit:
                    return failure
            for table in ("demo_usage", "demo_creations"):
                if table == "demo_creations" and not create_conversation:
                    continue
                connection.execute(
                    f"INSERT INTO {table}(day, visitor_hash, count) VALUES (?, ?, 1) "
                    "ON CONFLICT(day, visitor_hash) DO UPDATE SET count = count + 1",
                    (day, owner),
                )
                connection.execute(f"DELETE FROM {table} WHERE day < date('now', '-30 days')")
            connection.commit()
        return "ok"
