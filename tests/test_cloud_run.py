"""Cloud demo wiring and PostgreSQL adapter boundaries."""

from collections.abc import Iterator

import pytest
from pydantic import ValidationError

from app.agent import delete_conversation_checkpoint, open_checkpointer
from app.config import Settings
from app.main import create_app
from app.postgres import PostgresConversationStore, PostgresDemoStore, _Connection


def cloud_settings(tmp_path, **overrides):
    values = {
        "demo_mode": True,
        "gemini_api_key": "test-key",
        "database_url": "postgresql://user:password@example.com/demo?sslmode=require",
        "database_path": str(tmp_path / "app.db"),
        "upload_dir": str(tmp_path / "uploads"),
        "rag_store_dir": str(tmp_path / "chroma"),
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_postgres_url_is_supported_outside_demo_mode(tmp_path) -> None:
    settings = cloud_settings(tmp_path)
    assert "password" not in repr(settings)
    non_demo = Settings(_env_file=None, database_url="postgresql://user@host/db")
    assert non_demo.demo_mode is False
    assert non_demo.database_url is not None
    with pytest.raises(ValidationError, match="PostgreSQL"):
        cloud_settings(tmp_path, database_url="sqlite:///tmp/app.db")


def test_cloud_app_chooses_postgres_for_history_and_quotas(tmp_path, monkeypatch) -> None:
    import app.postgres as postgres

    class MarkedConversationStore(PostgresConversationStore):
        pass

    class MarkedDemoStore(PostgresDemoStore):
        pass

    monkeypatch.setattr(postgres, "PostgresConversationStore", MarkedConversationStore)
    monkeypatch.setattr(postgres, "PostgresDemoStore", MarkedDemoStore)
    app = create_app(cloud_settings(tmp_path))
    assert isinstance(app.state.conversation_store, MarkedConversationStore)
    assert app.state.conversation_store.database_path.startswith("postgresql://")


def test_postgres_adapter_parameterizes_named_and_positional_values(monkeypatch) -> None:
    seen = []

    class FakeRaw:
        def execute(self, query, params):
            seen.append((query, params))
            return self

        def close(self):
            pass

    monkeypatch.setattr("app.postgres.psycopg.connect", lambda *args, **kwargs: FakeRaw())
    connection = _Connection("postgresql://example")
    connection.execute("SELECT * FROM conversations WHERE id = ?", ("id-1",))
    connection.execute("INSERT INTO conversations(id, title) VALUES (:id, :title)",
                       {"id": "id-1", "title": "A"})
    connection.close()
    assert seen == [
        ("SELECT * FROM conversations WHERE id = %s", ("id-1",)),
        ("INSERT INTO conversations(id, title) VALUES (%(id)s, %(title)s)",
         {"id": "id-1", "title": "A"}),
    ]


@pytest.mark.asyncio
async def test_cloud_checkpoint_replays_history_and_has_no_local_file(tmp_path) -> None:
    url = "postgresql://user:password@example.com/demo"
    async with open_checkpointer(url) as checkpointer:
        assert await checkpointer.aget_tuple({"configurable": {"thread_id": "new"}}) is None
    await delete_conversation_checkpoint(url, "new")
    assert list(tmp_path.iterdir()) == []


def test_quota_rejection_does_not_increment(monkeypatch) -> None:
    queries = []

    class Cursor:
        def __init__(self, value):
            self.value = value

        def fetchone(self):
            return self.value

    class FakeConnection:
        def execute(self, query, params=None):
            queries.append(query)
            if "SELECT count FROM demo_usage" in query:
                return Cursor((5,))
            if "SUM(count)" in query:
                return Cursor((12,))
            return Cursor(None)

    from contextlib import contextmanager

    @contextmanager
    def fake_connection() -> Iterator[FakeConnection]:
        yield FakeConnection()

    store = PostgresDemoStore("postgresql://example")
    monkeypatch.setattr(store, "_connection", fake_connection)
    assert not store.consume_chat("visitor", per_visitor=5, global_limit=50)
    assert any("pg_advisory_xact_lock" in query for query in queries)
    assert not any("INSERT INTO demo_usage" in query for query in queries)


def test_new_chat_checks_both_postgres_quotas_before_charging(monkeypatch) -> None:
    queries = []

    class Cursor:
        def __init__(self, value):
            self.value = value

        def fetchone(self):
            return self.value

    class FakeConnection:
        def execute(self, query, params=None):
            queries.append(query)
            if "SELECT count FROM demo_usage" in query:
                return Cursor((0,))
            if "SELECT count FROM demo_creations" in query:
                return Cursor((1,))
            if "SUM(count)" in query:
                return Cursor((1,))
            return Cursor(None)

    from contextlib import contextmanager

    @contextmanager
    def fake_connection() -> Iterator[FakeConnection]:
        yield FakeConnection()

    store = PostgresDemoStore("postgresql://example")
    monkeypatch.setattr(store, "_connection", fake_connection)
    result = store.consume_chat_request(
        "visitor",
        {"chats": 5, "global_chats": 50,
         "conversations": 1, "global_conversations": 50},
        create_conversation=True,
    )
    assert result == "conversation_limit"
    assert not any("INSERT INTO" in query for query in queries)
