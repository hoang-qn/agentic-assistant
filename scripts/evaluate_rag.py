"""Compare dense, hybrid, and reranked retrieval on one bilingual fixture corpus."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from app.config import Settings
from app.rag import RagIndex, select_relevant_chunks
from app.rag_eval import RetrievalCase, evaluate_retrieval


def evaluation_documents() -> list[dict[str, Any]]:
    return [
        {
            "id": "a" * 32,
            "filename": "shared-report.pdf",
            "page_count": 2,
            "pages": [
                {
                    "page": 1,
                    "text": (
                        "The Aurora initiative began in 2021. It is an infrastructure upgrade "
                        "sponsored by the operations team."
                    ),
                },
                {
                    "page": 2,
                    "text": (
                        "The approved budget for Aurora was 2.4 million dollars from the "
                        "innovation fund."
                    ),
                },
            ],
        },
        {
            "id": "b" * 32,
            "filename": "shared-report.pdf",
            "page_count": 1,
            "pages": [
                {
                    "page": 1,
                    "text": (
                        "The Aurora field rollout lasted 14 months, and the Operations Council "
                        "approved final deployment."
                    ),
                }
            ],
        },
        {
            "id": "c" * 32,
            "filename": "lighthouse-notes.txt",
            "page_count": None,
            "pages": [
                {
                    "page": None,
                    "text": (
                        "The Lighthouse project uses five research teams to test multilingual "
                        "document retrieval."
                    ),
                }
            ],
        },
    ]


def evaluation_cases() -> list[RetrievalCase]:
    return [
        RetrievalCase(
            name="pdf_single_page",
            query="What year did the Aurora initiative begin?",
            expected_sources=frozenset({("a" * 32, 1)}),
            required_evidence=("2021",),
        ),
        RetrievalCase(
            name="pdf_multiple_pages",
            query="When did Aurora begin and what was the approved budget?",
            expected_sources=frozenset({("a" * 32, 1), ("a" * 32, 2)}),
            required_evidence=("2021", "2.4 million dollars"),
        ),
        RetrievalCase(
            name="synthesize_two_documents_with_duplicate_filenames",
            query="Compare Aurora's approved budget with its field rollout duration.",
            expected_sources=frozenset({("a" * 32, 2), ("b" * 32, 1)}),
            required_evidence=("2.4 million dollars", "14 months"),
        ),
        RetrievalCase(
            name="vietnamese_question_english_document",
            query="Dự án Aurora bắt đầu vào năm nào?",
            expected_sources=frozenset({("a" * 32, 1)}),
            required_evidence=("2021",),
        ),
        RetrievalCase(
            name="question_absent_from_documents",
            query="Which city hosted the Mars summit?",
            expected_sources=frozenset(),
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index-dir",
        type=Path,
        help="Keep the evaluation Chroma index at this path instead of using a temporary one.",
    )
    parser.add_argument(
        "--model-cache-dir",
        type=Path,
        help="Local FastEmbed model cache; defaults to RAG_STORE_DIR/models.",
    )
    arguments = parser.parse_args()
    settings = Settings()
    project_root = Path(__file__).resolve().parent.parent
    if arguments.model_cache_dir is not None:
        cache_dir = arguments.model_cache_dir.expanduser().resolve()
    else:
        cache_dir = Path(settings.rag_store_dir).expanduser()
        if not cache_dir.is_absolute():
            cache_dir = project_root / cache_dir
        cache_dir = cache_dir.resolve() / "models"

    temporary_index: tempfile.TemporaryDirectory[str] | None = None
    if arguments.index_dir is None:
        temporary_index = tempfile.TemporaryDirectory(prefix="agentic-rag-eval-")
        index_dir = Path(temporary_index.name)
    else:
        index_dir = arguments.index_dir.expanduser().resolve()
    try:
        index = RagIndex(
            str(index_dir),
            embedding_model=settings.rag_embedding_model,
            reranker_model=settings.rag_reranker_model,
            chunk_size=settings.rag_chunk_size,
            chunk_overlap=settings.rag_chunk_overlap,
            model_cache_dir=str(cache_dir),
        )
        for document in evaluation_documents():
            index.index_document(document)

        cases = evaluation_cases()
        dense = evaluate_retrieval(
            cases,
            lambda query, k: index.search_dense(query, top_k=k),
            relevance_threshold=settings.rag_min_relevance_score,
        )
        hybrid = evaluate_retrieval(
            cases,
            lambda query, k: index.search_hybrid(
                query,
                top_k=k,
                dense_candidates=settings.rag_dense_candidates,
                sparse_candidates=settings.rag_sparse_candidates,
            ),
            relevance_threshold=settings.rag_min_relevance_score,
        )
        reranked = evaluate_retrieval(
            cases,
            lambda query, k: index.search_reranked(
                query,
                top_k=k,
                dense_candidates=settings.rag_dense_candidates,
                sparse_candidates=settings.rag_sparse_candidates,
            ),
            relevance_threshold=settings.rag_min_relevance_score,
        )
        confident_reranked = evaluate_retrieval(
            cases,
            lambda query, k: select_relevant_chunks(
                index.search_reranked(
                    query,
                    top_k=k,
                    dense_candidates=settings.rag_dense_candidates,
                    sparse_candidates=settings.rag_sparse_candidates,
                ),
                min_dense_score=settings.rag_min_relevance_score,
                rerank_score_margin=settings.rag_rerank_score_margin,
            ),
            relevance_threshold=settings.rag_min_relevance_score,
        )
        report = {
            "embedding_model": settings.rag_embedding_model,
            "reranker_model": settings.rag_reranker_model,
            "relevance_threshold": settings.rag_min_relevance_score,
            "rerank_score_margin": settings.rag_rerank_score_margin,
            "metrics_note": (
                "answer_evidence_coverage checks fixed expected phrases in retrieved chunks; "
                "it is a retrieval support proxy, not an LLM faithfulness judgment."
            ),
            "dense": dense,
            "hybrid_rrf": hybrid,
            "hybrid_reranked": reranked,
            "hybrid_reranked_confident": confident_reranked,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        if temporary_index is not None:
            temporary_index.cleanup()


if __name__ == "__main__":
    main()
