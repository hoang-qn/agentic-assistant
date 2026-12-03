"""Admin dashboard persistence for public demo quotas and audit history."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg


class AdminRepository:
    """Persist editable demo limits and admin actions in the shared application database."""

    SETTING_KEYS = frozenset({
        "guest_daily_chats",
        "user_daily_chats",
        "global_daily_chats",
        "guest_daily_conversations",
        "user_daily_conversations",
        "global_daily_conversations",
    })

    def __init__(self, database: str) -> None:
        self.database = database
        self.postgres = database.startswith(("postgres://", "postgresql://"))

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        if self.postgres:
            with psycopg.connect(self.database, connect_timeout=10) as connection:
                yield connection
            return
        path = Path(self.database).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parent.parent / path
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path, timeout=15) as connection:
            connection.execute("PRAGMA busy_timeout = 15000")
            yield connection

    def _execute(self, connection: Any, query: str, params: tuple = ()) -> Any:
        if self.postgres:
            return connection.execute(query.replace("?", "%s"), params)
        return connection.execute(query, params)

    def initialize(self) -> None:
        with self._connection() as connection:
            if self.postgres:
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS demo_admin_settings (
                        setting_key TEXT PRIMARY KEY,
                        setting_value INTEGER NOT NULL
                    )
                """)
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS demo_quota_overrides (
                        owner_id TEXT PRIMARY KEY,
                        daily_chats INTEGER,
                        daily_conversations INTEGER,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                """)
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS demo_admin_audit (
                        id BIGSERIAL PRIMARY KEY,
                        admin_uid TEXT NOT NULL,
                        action TEXT NOT NULL,
                        target TEXT NOT NULL,
                        details TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                """)
            else:
                connection.executescript("""
                    CREATE TABLE IF NOT EXISTS demo_admin_settings (
                        setting_key TEXT PRIMARY KEY,
                        setting_value INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS demo_quota_overrides (
                        owner_id TEXT PRIMARY KEY,
                        daily_chats INTEGER,
                        daily_conversations INTEGER,
                        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE IF NOT EXISTS demo_admin_audit (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        admin_uid TEXT NOT NULL,
                        action TEXT NOT NULL,
                        target TEXT NOT NULL,
                        details TEXT NOT NULL,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                """)

    def get_settings(self, defaults: dict[str, int]) -> dict[str, int]:
        values = dict(defaults)
        with self._connection() as connection:
            rows = self._execute(
                connection,
                "SELECT setting_key, setting_value FROM demo_admin_settings",
            ).fetchall()
        for key, value in rows:
            if key in self.SETTING_KEYS:
                values[key] = int(value)
        return values

    def effective_limits(
        self, owner_id: str, is_user: bool, defaults: dict[str, int]
    ) -> dict[str, int]:
        settings = dict(defaults)
        override = None
        with self._connection() as connection:
            rows = self._execute(
                connection, "SELECT setting_key, setting_value FROM demo_admin_settings"
            ).fetchall()
            if is_user:
                override = self._execute(
                    connection,
                    "SELECT daily_chats, daily_conversations FROM demo_quota_overrides "
                    "WHERE owner_id = ?",
                    (owner_id,),
                ).fetchone()
        for key, value in rows:
            if key in self.SETTING_KEYS:
                settings[key] = int(value)
        limits = {
            "chats": settings["user_daily_chats" if is_user else "guest_daily_chats"],
            "conversations": settings[
                "user_daily_conversations" if is_user else "guest_daily_conversations"
            ],
            "global_chats": settings["global_daily_chats"],
            "global_conversations": settings["global_daily_conversations"],
        }
        if override:
            if override[0] is not None:
                limits["chats"] = int(override[0])
            if override[1] is not None:
                limits["conversations"] = int(override[1])
        return limits

    def _audit(
        self, connection: Any, admin_uid: str, action: str, target: str, details: dict[str, Any]
    ) -> None:
        now = datetime.now(UTC).isoformat()
        self._execute(
            connection,
            "INSERT INTO demo_admin_audit(admin_uid, action, target, details, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (admin_uid, action, target, json.dumps(details, ensure_ascii=False), now),
        )

    def update_settings(self, updates: dict[str, int], admin_uid: str) -> None:
        if not updates or not set(updates).issubset(self.SETTING_KEYS):
            raise ValueError("Invalid demo quota setting")
        with self._connection() as connection:
            for key, value in updates.items():
                self._execute(
                    connection,
                    "INSERT INTO demo_admin_settings(setting_key, setting_value) VALUES (?, ?) "
                    "ON CONFLICT(setting_key) DO UPDATE SET setting_value = excluded.setting_value",
                    (key, value),
                )
            self._audit(connection, admin_uid, "update_role_quotas", "demo", updates)

    def set_user_override(
        self, uid: str, chats: int, conversations: int, admin_uid: str
    ) -> bool:
        owner_id = f"user:{uid}"
        with self._connection() as connection:
            user = self._execute(
                connection, "SELECT 1 FROM auth_users WHERE uid = ?", (uid,)
            ).fetchone()
            if user is None:
                return False
            self._execute(
                connection,
                "INSERT INTO demo_quota_overrides(owner_id, daily_chats, daily_conversations, "
                "updated_at) VALUES (?, ?, ?, ?) ON CONFLICT(owner_id) DO UPDATE SET "
                "daily_chats = excluded.daily_chats, "
                "daily_conversations = excluded.daily_conversations, "
                "updated_at = excluded.updated_at",
                (owner_id, chats, conversations, datetime.now(UTC).isoformat()),
            )
            self._audit(connection, admin_uid, "set_user_quota", uid, {
                "daily_chats": chats, "daily_conversations": conversations,
            })
        return True

    def clear_user_override(self, uid: str, admin_uid: str) -> None:
        with self._connection() as connection:
            self._execute(
                connection, "DELETE FROM demo_quota_overrides WHERE owner_id = ?", (f"user:{uid}",)
            )
            self._audit(connection, admin_uid, "clear_user_quota", uid, {})

    def reset_usage(
        self,
        owner_id: str,
        reset_chats: bool,
        reset_conversations: bool,
        admin_uid: str,
    ) -> None:
        today = datetime.now(UTC).date()
        if not self.postgres:
            today = today.isoformat()
        with self._connection() as connection:
            if self.postgres:
                connection.execute("SELECT pg_advisory_xact_lock(714201)")
            else:
                connection.execute("BEGIN IMMEDIATE")
            if reset_chats:
                self._execute(
                    connection,
                    "UPDATE demo_usage SET count = 0 WHERE day = ? AND visitor_hash = ?",
                    (today, owner_id),
                )
            if reset_conversations:
                self._execute(
                    connection,
                    "UPDATE demo_creations SET count = 0 WHERE day = ? AND visitor_hash = ?",
                    (today, owner_id),
                )
            self._audit(connection, admin_uid, "reset_usage", owner_id, {
                "chats": reset_chats, "conversations": reset_conversations,
                "day_utc": datetime.now(UTC).date().isoformat(),
            })

    def overview(self, defaults: dict[str, int], owner_uid: str) -> dict[str, Any]:
        today = datetime.now(UTC).date()
        day: Any = today if self.postgres else today.isoformat()
        settings = self.get_settings(defaults)
        with self._connection() as connection:
            total_chats = self._execute(
                connection, "SELECT COALESCE(SUM(count), 0) FROM demo_usage WHERE day = ?", (day,)
            ).fetchone()[0]
            total_conversations = self._execute(
                connection,
                "SELECT COALESCE(SUM(count), 0) FROM demo_creations WHERE day = ?", (day,),
            ).fetchone()[0]
            user_chats = self._execute(
                connection,
                "SELECT COALESCE(SUM(count), 0) FROM demo_usage WHERE day = ? "
                "AND visitor_hash LIKE ?", (day, "user:%"),
            ).fetchone()[0]
            user_conversations = self._execute(
                connection,
                "SELECT COALESCE(SUM(count), 0) FROM demo_creations WHERE day = ? "
                "AND visitor_hash LIKE ?", (day, "user:%"),
            ).fetchone()[0]
            users = self._execute(connection, """
                SELECT u.uid, u.email, u.last_seen_at,
                       COALESCE(ch.count, 0), COALESCE(cv.count, 0),
                       qo.daily_chats, qo.daily_conversations
                FROM auth_users u
                LEFT JOIN demo_usage ch ON ch.day = ? AND ch.visitor_hash = 'user:' || u.uid
                LEFT JOIN demo_creations cv ON cv.day = ? AND cv.visitor_hash = 'user:' || u.uid
                LEFT JOIN demo_quota_overrides qo ON qo.owner_id = 'user:' || u.uid
                ORDER BY u.last_seen_at DESC LIMIT 200
            """, (day, day)).fetchall()
            guests = self._execute(connection, """
                SELECT owners.owner_id, COALESCE(ch.count, 0), COALESCE(cv.count, 0),
                       MAX(co.created_at)
                FROM (
                    SELECT visitor_hash AS owner_id FROM demo_usage
                    WHERE day = ? AND visitor_hash NOT LIKE ?
                    UNION
                    SELECT visitor_hash AS owner_id FROM demo_creations
                    WHERE day = ? AND visitor_hash NOT LIKE ?
                ) owners
                LEFT JOIN demo_usage ch ON ch.day = ? AND ch.visitor_hash = owners.owner_id
                LEFT JOIN demo_creations cv ON cv.day = ? AND cv.visitor_hash = owners.owner_id
                LEFT JOIN demo_conversation_owners co ON co.visitor_hash = owners.owner_id
                GROUP BY owners.owner_id, ch.count, cv.count
                ORDER BY MAX(co.created_at) DESC NULLS LAST LIMIT 200
            """, (day, "user:%", day, "user:%", day, day, day, day)).fetchall()
            audits = self._execute(connection, """
                SELECT admin_uid, action, target, details, created_at
                FROM demo_admin_audit ORDER BY id DESC LIMIT 30
            """).fetchall()

        def iso(value: Any) -> str | None:
            if hasattr(value, "isoformat"):
                return value.isoformat()
            if isinstance(value, str) and "T" not in value and "+" not in value:
                return value.replace(" ", "T") + "Z"
            return value

        return {
            "date_utc": today.isoformat(),
            "settings": settings,
            "usage": {
                "chats_total": int(total_chats),
                "conversations_total": int(total_conversations),
                "chats_users": int(user_chats),
                "conversations_users": int(user_conversations),
                "chats_guests": int(total_chats - user_chats),
                "conversations_guests": int(total_conversations - user_conversations),
            },
            "users": [
                {
                    "uid": row[0], "email": row[1], "last_seen_at": row[2],
                    "chats_used": int(row[3]), "conversations_used": int(row[4]),
                    "chat_override": row[5], "conversation_override": row[6],
                    "role": "owner" if row[0] == owner_uid else "user",
                }
                for row in users
            ],
            "guests": [
                {
                    "owner_id": row[0], "label": str(row[0])[:12],
                    "chats_used": int(row[1]), "conversations_used": int(row[2]),
                    "last_seen_at": iso(row[3]),
                }
                for row in guests
            ],
            "audit": [
                {
                    "admin_uid": row[0], "action": row[1], "target": row[2],
                    "details": row[3], "created_at": iso(row[4]),
                }
                for row in audits
            ],
        }
