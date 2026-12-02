"""Public demo must isolate visitors and bound billable chat calls."""

from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import agent
from app.agent import AgentStreamEvent
from app.config import Settings
from app.demo_corpus import ensure_sample_handbook
from app.documents import DocumentRepository, extract_document
from app.main import create_app


def test_demo_requires_separate_data_and_gemini_key() -> None:
    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        Settings(_env_file=None, demo_mode=True, gemini_api_key=None)
    with pytest.raises(ValidationError, match="DATABASE_PATH"):
        Settings(_env_file=None, demo_mode=True, gemini_api_key="test-key")


def test_demo_handbook_seed_is_safe_during_concurrent_startup(tmp_path) -> None:
    repository = DocumentRepository(str(tmp_path / "demo.db"), str(tmp_path / "uploads"))
    repository.initialize()
    with ThreadPoolExecutor(max_workers=2) as executor:
        seeded = list(executor.map(lambda _: ensure_sample_handbook(repository), range(2)))

    documents = repository.list_documents()
    assert all(document is not None for document in seeded)
    assert [document["filename"] for document in documents] == [
        "sample_employee_handbook.md"
    ]


def test_demo_isolates_visitors_and_blocks_mutations(monkeypatch, tmp_path) -> None:
    async def fake_summary(*_args, **_kwargs):
        return "", None

    async def fake_stream(*_args, **_kwargs) -> AsyncIterator[AgentStreamEvent]:
        yield AgentStreamEvent("token", {"text": "Chào bạn"})

    monkeypatch.setattr(agent, "summarize_history_if_needed", fake_summary)
    monkeypatch.setattr(agent, "stream_conversation_response", fake_stream)
    settings = Settings(
        _env_file=None,
        demo_mode=True,
        demo_cookie_secure=False,
        gemini_api_key="test-key",
        database_path=str(tmp_path / "demo.db"),
        upload_dir=str(tmp_path / "uploads"),
        rag_store_dir=str(tmp_path / "chroma"),
        demo_daily_chats_per_visitor=1,
        demo_daily_chats_total=2,
        demo_daily_conversations_per_visitor=1,
    )
    class FakeRagIndex:
        def __init__(self):
            self.indexed = []

        def index_document(self, document):
            self.indexed.append(document["filename"])
            return [object()]

        def delete_document(self, _document_id):
            return None

    rag_index = FakeRagIndex()
    app = create_app(settings, rag_index=rag_index)
    with TestClient(app) as first, TestClient(app) as second:
        assert first.get("/").status_code == 200
        assert second.get("/").status_code == 200
        conversation = first.post("/api/conversations", json={}).json()
        conversation_id = conversation["id"]
        assert len(first.get("/api/conversations").json()) == 1
        assert first.post("/api/conversations", json={}).status_code == 429
        assert second.get("/api/conversations").json() == []
        assert second.get(f"/api/conversations/{conversation_id}/messages").status_code == 404
        assert second.delete(f"/api/conversations/{conversation_id}").status_code == 404
        assert second.post(
            "/api/chat/stream",
            json={"message": "Hello", "provider": "gemini", "conversation_id": conversation_id},
        ).status_code == 404
        assert first.post(
            "/api/chat/stream", json={"message": "Hello", "provider": "local"}
        ).status_code == 422
        assert first.post(
            "/api/chat/stream",
            json={"message": "Hello", "provider": "gemini", "conversation_id": conversation_id},
        ).status_code == 200
        assert first.post(
            "/api/chat/stream", json={"message": "Again", "provider": "gemini"}
        ).status_code == 429
        assert first.get("/api/actions").status_code == 403
        # Bundled examples are searchable context, not user-uploaded documents.
        assert first.get("/api/files").json() == []
        corpus_ids = {
            item["id"] for item in app.state.document_store.list_documents()
            if item.get("is_demo_corpus")
        }
        assert corpus_ids
        sample = extract_document("sample.txt", b"Public sample", "text/plain")
        stored = app.state.document_store.save_document(sample, b"Public sample")
        app.state.document_store.set_rag_status(stored["id"], "indexed")
        assert stored["id"] in {
            item["id"] for item in first.get("/api/files").json()
        }
        assert second.get(f"/api/files/{stored['id']}").json()["extracted_text"] == "Public sample"
        assert first.delete(f"/api/files/{stored['id']}").status_code == 403
        assert first.post(
            "/api/actions/fake/approve", headers={"X-Agentic-Approval": "yes"}
        ).status_code == 403
        upload = first.post("/api/files", files={"file": ("a.txt", b"Private content")})
        assert upload.status_code == 201
        uploaded_id = upload.json()["id"]
        assert uploaded_id in {item["id"] for item in first.get("/api/files").json()}
        assert uploaded_id not in {item["id"] for item in second.get("/api/files").json()}
        assert second.get(f"/api/files/{uploaded_id}").status_code == 404
        assert first.delete(f"/api/files/{uploaded_id}").status_code == 204
        assert first.post(
            "/api/memories", json={"key": "test", "content": "test", "category": "other"}
        ).status_code == 403
        assert second.post(
            "/api/chat/stream", json={"message": "Hello", "provider": "gemini"}
        ).status_code == 200
        with TestClient(app) as third:
            third.get("/")
            assert third.post(
                "/api/chat/stream", json={"message": "Hello", "provider": "gemini"}
            ).status_code == 429
    assert "sample_employee_handbook.md" in rag_index.indexed
    assert "a.txt" in rag_index.indexed
