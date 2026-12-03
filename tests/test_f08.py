"""Ingestion and retrieval-quality coverage for F08."""

import io
import json
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app import agent, knowledge
from app.config import Settings, reset_settings_context, set_settings_context
from app.documents import DocumentRepository, extract_document
from app.rag import (
    RagIndex,
    RetrievedChunk,
    _bm25_rank,
    _tokens,
    chunk_document_pages,
    select_relevant_chunks,
)
from app.rag_eval import RetrievalCase, evaluate_retrieval
from app.tools import get_agent_tools

pytestmark = pytest.mark.usefixtures("without_tool_router")


def make_pdf(*page_texts: str) -> bytes:
    writer = PdfWriter()
    font = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
    )
    for text in page_texts:
        page = writer.add_blank_page(width=300, height=300)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 40 200 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(content)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def test_chunking_cleans_unicode_whitespace_and_preserves_document_page_metadata() -> None:
    chunks = chunk_document_pages(
        {
            "id": "document-001",
            "filename": "guide.pdf",
            "pages": [
                {"page": 1, "text": "  Ca\u0300 phe\u0302 phin.\t\n  Pha chậm.  "},
                {"page": 2, "text": "\n\nTra đá.\n"},
            ],
        },
        chunk_size=100,
        overlap=10,
    )

    assert [chunk.text for chunk in chunks] == ["Cà phê phin. Pha chậm.", "Tra đá."]
    assert [(chunk.document_id, chunk.filename, chunk.page) for chunk in chunks] == [
        ("document-001", "guide.pdf", 1),
        ("document-001", "guide.pdf", 2),
    ]
    assert [chunk.page_label for chunk in chunks] == ["Trang 1", "Trang 2"]


def test_chunking_uses_overlap_without_losing_text_and_generates_stable_ids() -> None:
    text = " ".join(f"sentence{i} carries useful fact {i}." for i in range(20))
    document = {"id": "doc-a", "filename": "same-name.txt", "pages": [{"page": None, "text": text}]}

    first = chunk_document_pages(document, chunk_size=90, overlap=20)
    second = chunk_document_pages(document, chunk_size=90, overlap=20)

    assert len(first) > 1
    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
    assert len({chunk.id for chunk in first}) == len(first)
    assert all(len(chunk.text) <= 90 for chunk in first)
    for index in range(20):
        assert any(f"sentence{index} carries useful fact {index}." in chunk.text for chunk in first)
    assert first[0].page is None
    assert first[0].page_label == "Tài liệu"


def test_chunking_keeps_pages_separate_and_skips_empty_page_text() -> None:
    chunks = chunk_document_pages(
        {
            "id": "doc-b",
            "filename": "report.pdf",
            "pages": [
                {"page": 1, "text": "First page only."},
                {"page": 2, "text": "  "},
                {"page": 3, "text": "Third page only."},
            ],
        },
        chunk_size=6,
        overlap=1,
    )

    assert chunks
    assert {chunk.page for chunk in chunks} == {1, 3}
    assert all("First page" not in chunk.text or chunk.page == 1 for chunk in chunks)
    assert all("Third page" not in chunk.text or chunk.page == 3 for chunk in chunks)


@pytest.mark.parametrize(
    ("document", "chunk_size", "overlap"),
    [
        ({"filename": "x.txt", "pages": []}, 100, 10),
        ({"id": "id", "pages": []}, 100, 10),
        ({"id": "id", "filename": "x.txt"}, 100, 10),
        ({"id": "id", "filename": "x.txt", "pages": []}, 0, 0),
        ({"id": "id", "filename": "x.txt", "pages": []}, 10, -1),
        ({"id": "id", "filename": "x.txt", "pages": []}, 10, 10),
    ],
)
def test_chunking_rejects_invalid_documents_and_split_parameters(
    document, chunk_size, overlap
) -> None:
    with pytest.raises(ValueError):
        chunk_document_pages(document, chunk_size=chunk_size, overlap=overlap)


class TinyDeterministicEmbedder:
    """A stable test double that keeps persistence tests independent of downloads."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0]


class TopicEmbedder:
    """A transparent vector space for deterministic dense-retrieval tests."""

    terms = ("planet", "vitamin", "salary", "coffee")

    def _embed(self, text: str) -> list[float]:
        lowered = text.casefold()
        return [float(lowered.count(term)) for term in self.terms]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class RareTermBlindEmbedder:
    """Simulate a dense model that misses an exact rare term found by BM25."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.8, 0.6] if "quasar" in text else [1.0, 0.0] for text in texts]

    def embed_query(self, _text: str) -> list[float]:
        return [1.0, 0.0]


class OsloReranker:
    def rerank_scores(self, _query: str, documents: list[str]) -> list[float]:
        return [10.0 if "Oslo" in text else 0.0 for text in documents]


def test_chroma_index_persists_chunks_with_provenance_and_deduplicates_on_reindex(tmp_path) -> None:
    index = RagIndex(
        str(tmp_path / "chroma"),
        embedding_model="fake/multilingual-test-model",
        chunk_size=200,
        chunk_overlap=20,
        embedder=TinyDeterministicEmbedder(),
    )
    long_document = {
        "id": "a" * 32,
        "filename": "same-name.txt",
        "pages": [{"page": None, "text": "An earlier text. " * 40}],
    }

    initial_chunks = index.index_document(long_document)
    assert len(initial_chunks) > 1
    assert index.store.count() == len(initial_chunks)
    assert all(
        item["metadata"]["document_id"] == long_document["id"]
        for item in index.store.get_document_chunks(long_document["id"])
    )

    updated_document = {
        **long_document,
        "pages": [{"page": None, "text": "Updated current text."}],
    }
    updated_chunks = index.index_document(updated_document)
    assert len(updated_chunks) == 1
    assert index.store.count() == 1
    assert (
        index.store.get_document_chunks(long_document["id"])[0]["text"] == "Updated current text."
    )

    same_name_document = {
        "id": "b" * 32,
        "filename": "same-name.txt",
        "pages": [{"page": None, "text": "Another person's document."}],
    }
    index.index_document(same_name_document)
    assert index.store.count() == 2
    assert len(index.store.get_document_chunks(same_name_document["id"])) == 1

    reopened = RagIndex(
        str(tmp_path / "chroma"),
        embedding_model="fake/multilingual-test-model",
        chunk_size=200,
        chunk_overlap=20,
        embedder=TinyDeterministicEmbedder(),
    )
    assert reopened.store.count() == 2
    reopened.delete_document(long_document["id"])
    assert reopened.store.count() == 1
    assert reopened.store.get_document_chunks(long_document["id"]) == []
    assert reopened.search_dense("earlier text", document_ids=[long_document["id"]]) == []


def test_dense_retrieval_ranks_relevant_chunks_and_enforces_document_scope(tmp_path) -> None:
    index = RagIndex(
        str(tmp_path / "dense-chroma"),
        embedding_model="fake/topic-model",
        chunk_size=400,
        chunk_overlap=20,
        embedder=TopicEmbedder(),
    )
    documents = [
        {
            "id": "planet" * 4 + "0000",
            "filename": "shared-name.txt",
            "pages": [{"page": 3, "text": "The planet Mars has two moons."}],
        },
        {
            "id": "vitamin" * 4 + "0000",
            "filename": "shared-name.txt",
            "pages": [{"page": 1, "text": "Vitamin C supports a healthy immune system."}],
        },
    ]
    for document in documents:
        index.index_document(document)

    found = index.search_dense("planet moons", top_k=2)
    scoped = index.search_dense("planet moons", top_k=2, document_ids=[documents[1]["id"]])
    no_access = index.search_dense("planet moons", top_k=2, document_ids=[])

    assert found[0].filename == "shared-name.txt"
    assert found[0].document_id == documents[0]["id"]
    assert found[0].page == 3
    assert found[0].source_url == f"/api/files/{documents[0]['id']}#page=3"
    assert len(scoped) == 1 and scoped[0].document_id == documents[1]["id"]
    assert no_access == []


@pytest.mark.parametrize(
    ("query", "top_k"),
    [(" ", 5), ("planet", 0), ("planet", 101)],
)
def test_dense_retrieval_rejects_blank_queries_and_invalid_limits(tmp_path, query, top_k) -> None:
    index = RagIndex(
        str(tmp_path / "invalid-search"),
        embedding_model="fake/topic-model",
        embedder=TopicEmbedder(),
    )

    with pytest.raises(ValueError):
        index.search_dense(query, top_k=top_k)


def test_hybrid_rrf_recovers_a_rare_exact_match_missed_by_dense_ranking(tmp_path) -> None:
    index = RagIndex(
        str(tmp_path / "hybrid-chroma"),
        embedding_model="fake/rare-term-blind-model",
        chunk_size=400,
        chunk_overlap=20,
        embedder=RareTermBlindEmbedder(),
    )
    rare_term = {
        "id": "c" * 32,
        "filename": "rare.txt",
        "pages": [{"page": 1, "text": "The planet report names a quasar as the key discovery."}],
    }
    dense_match = {
        "id": "d" * 32,
        "filename": "general.txt",
        "pages": [{"page": 2, "text": "Planet details cover the orbit and moons."}],
    }
    third_document = {
        "id": "e" * 32,
        "filename": "background.txt",
        "pages": [{"page": 3, "text": "The general report reviews many planet facts."}],
    }
    index.index_document(rare_term)
    index.index_document(dense_match)
    index.index_document(third_document)

    dense = index.search_dense("planet quasar", top_k=2)
    hybrid = index.search_hybrid(
        "planet quasar",
        top_k=2,
        dense_candidates=1,
        sparse_candidates=2,
    )

    assert dense[0].document_id == dense_match["id"]
    rare_hit = next(hit for hit in hybrid if hit.document_id == rare_term["id"])
    assert rare_hit.retrieval_method == "hybrid"
    assert rare_hit.rrf_score is not None
    assert rare_hit.sparse_score == pytest.approx(1.0)
    assert rare_hit.dense_score == pytest.approx(0.8)


def test_bm25_tokenizes_unicode_words_and_ignores_unmatched_queries() -> None:
    assert _tokens("Độ dài, tài liệu—ENGLISH!") == ["độ", "dài", "tài", "liệu", "english"]
    rows = [{"id": "1", "text": "Tài liệu về độ dài trang."}]
    ranked = _bm25_rank("độ dài", rows)
    assert len(ranked) == 1 and ranked[0][0] == "1" and ranked[0][1] > 0
    assert _bm25_rank("không có từ nào", rows) == []


def test_late_interaction_reranking_reorders_hybrid_candidates_and_keeps_scores(tmp_path) -> None:
    index = RagIndex(
        str(tmp_path / "rerank-chroma"),
        embedding_model="fake/rerank-model",
        chunk_size=400,
        chunk_overlap=20,
        embedder=TopicEmbedder(),
        reranker=OsloReranker(),
    )
    for document_id, filename, text in (
        ("e" * 32, "bergen.txt", "The planet survey says the office opened in Bergen."),
        ("f" * 32, "oslo.txt", "The planet survey says the office opened in Oslo."),
    ):
        index.index_document(
            {"id": document_id, "filename": filename, "pages": [{"page": 1, "text": text}]}
        )

    hybrid = index.search_hybrid("planet office city", top_k=2)
    reranked = index.search_reranked("planet office city", top_k=2)

    assert len(hybrid) == len(reranked) == 2
    assert reranked[0].filename == "oslo.txt"
    assert reranked[0].retrieval_method == "hybrid_reranked"
    assert reranked[0].rerank_score == 10.0
    assert reranked[0].rrf_score is not None


def test_reranker_is_not_loaded_when_retrieval_has_no_candidates(tmp_path) -> None:
    class MustNotRunReranker:
        def rerank_scores(self, *_args):
            raise AssertionError("No candidate should be reranked.")

    index = RagIndex(
        str(tmp_path / "empty-rerank"),
        embedding_model="fake/empty-model",
        embedder=TopicEmbedder(),
        reranker=MustNotRunReranker(),
    )

    assert index.search_reranked("planet unknown") == []


def test_document_index_status_migrates_and_tracks_retries(tmp_path) -> None:
    database_path = tmp_path / "legacy-documents.db"
    import sqlite3

    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                storage_name TEXT NOT NULL UNIQUE,
                extension TEXT NOT NULL,
                media_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL CHECK (size_bytes > 0),
                status TEXT NOT NULL CHECK (status IN ('ready')),
                page_count INTEGER,
                pages_json TEXT NOT NULL,
                truncated INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            """INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, 'ready', ?, ?, ?, ?, ?)""",
            (
                "a" * 32,
                "legacy.txt",
                f"{'a' * 32}.txt",
                ".txt",
                "text/plain",
                4,
                None,
                '[{"page":null,"text":"data"}]',
                0,
                "2026-11-20T00:00:00+00:00",
                "2026-11-20T00:00:00+00:00",
            ),
        )

    repository = DocumentRepository(str(database_path), str(tmp_path / "uploads"))
    assert repository.get_document("a" * 32)["rag_status"] == "pending"
    assert repository.set_rag_status("a" * 32, "indexing") is True
    assert repository.set_rag_status("a" * 32, "indexed") is True
    indexed = repository.get_document("a" * 32)
    assert indexed["rag_status"] == "indexed"
    assert indexed["rag_indexed_at"]
    assert repository.set_rag_status("a" * 32, "error", error="safe failure") is True
    assert repository.get_document("a" * 32)["rag_error"] == "safe failure"


class StaticSearchIndex:
    def __init__(self, results: list[RetrievedChunk]) -> None:
        self.results = results
        self.document_scopes: list[list[str]] = []

    def search_reranked(self, _query: str, **kwargs: Any) -> list[RetrievedChunk]:
        self.document_scopes.append(kwargs["document_ids"])
        return self.results


@pytest.mark.asyncio
async def test_knowledge_tool_searches_only_indexed_documents_and_abstains_on_low_score(
    monkeypatch, tmp_path
) -> None:
    repository = DocumentRepository(str(tmp_path / "knowledge.db"), str(tmp_path / "uploads"))
    indexed_bytes = b"The English report states the answer is 42."
    indexed = repository.save_document(extract_document("shared.txt", indexed_bytes), indexed_bytes)
    pending_bytes = b"This document is not indexed."
    pending = repository.save_document(extract_document("shared.txt", pending_bytes), pending_bytes)
    repository.set_rag_status(indexed["id"], "indexed")
    fake_index = StaticSearchIndex(
        [
            RetrievedChunk(
                id="chunk-1",
                document_id=indexed["id"],
                filename="shared.txt",
                page=None,
                chunk_index=1,
                text="The English report states the answer is 42.",
                score=0.82,
                dense_score=0.82,
                rerank_score=4.2,
                retrieval_method="hybrid_reranked",
            )
        ]
    )
    monkeypatch.setattr(knowledge, "get_rag_index", lambda _settings: fake_index)
    settings = Settings(
        database_path=str(tmp_path / "knowledge.db"),
        upload_dir=str(tmp_path / "uploads"),
        rag_min_relevance_score=0.35,
    )
    token = set_settings_context(settings)
    try:
        raw = await knowledge.search_knowledge_base.ainvoke({"query": "Đáp án là gì?"})
    finally:
        reset_settings_context(token)

    result = json.loads(raw)
    assert result["ok"] is True
    assert result["results"][0]["document_id"] == indexed["id"]
    assert fake_index.document_scopes == [[indexed["id"]]]
    assert pending["id"] not in fake_index.document_scopes[0]

    low_score_index = StaticSearchIndex(
        [
            RetrievedChunk(
                id="weak-chunk",
                document_id=indexed["id"],
                filename="shared.txt",
                page=None,
                chunk_index=1,
                text="Unrelated evidence.",
                score=0.2,
                dense_score=0.2,
            )
        ]
    )
    monkeypatch.setattr(knowledge, "get_rag_index", lambda _settings: low_score_index)
    token = set_settings_context(settings)
    try:
        low_raw = await knowledge.search_knowledge_base.ainvoke({"query": "Mars summit date"})
    finally:
        reset_settings_context(token)
    low_result = json.loads(low_raw)
    assert low_result["ok"] is True
    assert low_result["results"] == []
    assert low_result["sources"] == []
    assert "Do not guess" in low_result["message"]


class KnowledgeToolModel(BaseChatModel):
    _responses: list[AIMessage] = PrivateAttr()
    _seen_messages: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    def __init__(self) -> None:
        super().__init__()
        self._responses = [
            AIMessage(content="Trong shared.pdf, dự án kéo dài 14 tháng [1]."),
            AIMessage(content="Dự án trong shared.pdf kéo dài 14 tháng [1]."),
        ]

    @property
    def _llm_type(self) -> str:
        return "f08-knowledge-tool-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {}

    def bind_tools(self, tools, **kwargs):
        del tools, kwargs
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        del stop, run_manager, kwargs
        self._seen_messages.append(list(messages))
        if not self._responses:
            raise AssertionError("The knowledge agent made too many model calls.")
        return ChatResult(generations=[ChatGeneration(message=self._responses.pop(0))])


@pytest.mark.asyncio
async def test_agent_knowledge_search_emits_page_citation_and_links_to_preview(
    monkeypatch, tmp_path
) -> None:
    repository = DocumentRepository(str(tmp_path / "agent-knowledge.db"), str(tmp_path / "uploads"))
    data = make_pdf(
        "First page background.", "English source text states the project lasted 14 months."
    )
    document = repository.save_document(extract_document("shared.pdf", data), data)
    repository.set_rag_status(document["id"], "indexed")
    fake_index = StaticSearchIndex(
        [
            RetrievedChunk(
                id="chunk-knowledge-1",
                document_id=document["id"],
                filename="shared.pdf",
                page=2,
                chunk_index=1,
                text="The project lasted 14 months.",
                score=0.91,
                dense_score=0.91,
                rerank_score=7.2,
                retrieval_method="hybrid_reranked",
            )
        ]
    )
    monkeypatch.setattr(knowledge, "get_rag_index", lambda _settings: fake_index)
    model = KnowledgeToolModel()
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: model)

    async def select_knowledge(
        _model, _message, tools, _history, *, allow_memory_write, max_tool_selections=5
    ):
        del allow_memory_write, max_tool_selections
        return [item for item in tools if item.name == "search_knowledge_base"], True

    monkeypatch.setattr(agent, "_select_tools_with_model", select_knowledge)
    settings = Settings(
        openai_api_key="test-key",
        database_path=str(tmp_path / "agent-knowledge.db"),
        upload_dir=str(tmp_path / "uploads"),
    )

    events = [
        event
        async for event in agent.stream_conversation_response(
            "How long did the project last?",
            settings,
            "cloud",
            thread_id="f08-knowledge-thread",
            database_path=str(tmp_path / "agent-knowledge.db"),
            history=[],
            user_message_id="f08-knowledge-user",
            assistant_message_id="f08-knowledge-assistant",
        )
    ]

    sources = [event.data["sources"] for event in events if event.event == "sources"][-1]
    answer = "".join(event.data["text"] for event in events if event.event == "token")
    assert any(
        "14 months" in str(message.content)
        for call_messages in model._seen_messages
        for message in call_messages
    )
    assert [event.data["status"] for event in events if event.event == "tool"] == [
        "started",
        "completed",
    ]
    assert sources[0]["document_id"] == document["id"]
    assert sources[0]["page"] == 2
    assert sources[0]["url"] == f"/api/files/{document['id']}#page=2"
    assert "[1]" in answer
    assert "14 tháng" in answer
    assert "search_knowledge_base" in {tool.name for tool in get_agent_tools()}


def test_retrieval_metrics_measure_recall_mrr_citations_evidence_and_abstention() -> None:
    relevant = RetrievedChunk(
        id="correct",
        document_id="a" * 32,
        filename="source.pdf",
        page=1,
        chunk_index=1,
        text="The project began in 2021.",
        score=0.8,
        dense_score=0.8,
    )
    unrelated = RetrievedChunk(
        id="unrelated",
        document_id="b" * 32,
        filename="other.pdf",
        page=1,
        chunk_index=1,
        text="A different document with unrelated content.",
        score=0.2,
        dense_score=0.2,
    )
    report = evaluate_retrieval(
        [
            RetrievalCase(
                "known", "when did it begin", frozenset({("a" * 32, 1)}), ("2021",), "single"
            ),
            RetrievalCase("unknown", "where was mars summit", frozenset(), (), "unanswerable"),
        ],
        lambda query, _k: [relevant] if query.startswith("when") else [unrelated],
    )

    assert {
        key: value
        for key, value in report["metrics"].items()
        if not key.startswith("search_latency_") and key != "category_metrics"
    } == {
        "recall_at_1": 1.0,
        "recall_at_3": 1.0,
        "recall_at_5": 1.0,
        "mrr": 1.0,
        "citation_precision_at_1": 1.0,
        "citation_precision_at_3": 1.0,
        "citation_precision_at_5": 1.0,
        "answer_evidence_coverage": 1.0,
        "abstention_accuracy": 1.0,
    }
    assert report["metrics"]["category_metrics"]["single"]["recall_at_5"] == 1.0
    assert report["metrics"]["category_metrics"]["unanswerable"]["abstention_accuracy"] == 1.0
    assert report["metrics"]["search_latency_mean_ms"] >= 0
    assert report["metrics"]["search_latency_p95_ms"] >= 0


def test_confidence_filter_uses_dense_threshold_and_rerank_margin() -> None:
    chunks = [
        RetrievedChunk(
            "best", "a" * 32, "a.pdf", 1, 0, "best", 0.9, dense_score=0.8, rerank_score=9.0
        ),
        RetrievedChunk(
            "near", "a" * 32, "a.pdf", 2, 0, "near", 0.8, dense_score=0.7, rerank_score=8.7
        ),
        RetrievedChunk(
            "weak-rerank",
            "b" * 32,
            "b.pdf",
            1,
            0,
            "weak",
            0.8,
            dense_score=0.7,
            rerank_score=8.4,
        ),
        RetrievedChunk(
            "weak-dense",
            "c" * 32,
            "c.pdf",
            1,
            0,
            "weak",
            0.4,
            dense_score=0.4,
            rerank_score=9.0,
        ),
    ]

    kept = select_relevant_chunks(chunks, min_dense_score=0.55, rerank_score_margin=0.5)

    assert [chunk.id for chunk in kept] == ["best", "near"]
