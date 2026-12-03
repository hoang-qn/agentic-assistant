"""Compare dense, hybrid, and reranked retrieval on one bilingual fixture corpus."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from app.evaluation_config import EvaluationSettings
from app.rag import RagIndex, select_relevant_chunks
from app.rag_eval import evaluate_retrieval
from benchmarks.rag_fixture import evaluation_cases, evaluation_documents, validate_fixture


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
    parser.add_argument("--split", choices=("all", "dev", "holdout"), default="all")
    parser.add_argument(
        "--methods",
        choices=("base", "all"),
        default="all",
        help="Use base for dense and hybrid only; all also runs the reranker.",
    )
    arguments = parser.parse_args()
    benchmark = validate_fixture()
    cases = evaluation_cases(arguments.split)
    settings = EvaluationSettings()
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
        report = {
            "benchmark": {
                **benchmark,
                "split": arguments.split,
                "methods": arguments.methods,
                "evaluated_cases": len(cases),
            },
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
        }
        if arguments.methods == "all":
            report["hybrid_reranked"] = evaluate_retrieval(
                cases,
                lambda query, k: index.search_reranked(
                    query,
                    top_k=k,
                    dense_candidates=settings.rag_dense_candidates,
                    sparse_candidates=settings.rag_sparse_candidates,
                ),
                relevance_threshold=settings.rag_min_relevance_score,
            )
            report["hybrid_reranked_confident"] = evaluate_retrieval(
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
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        if temporary_index is not None:
            temporary_index.cleanup()


if __name__ == "__main__":
    main()
