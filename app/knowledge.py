"""Agent tool for searching indexed user and demo knowledge with citations."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.documents import (
    DocumentRepository,
    document_database_location,
    filter_accessible_documents,
)
from app.rag import RagError, RetrievedChunk, get_rag_index, select_relevant_chunks


class KnowledgeSearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=1_200)
    top_k: int | None = Field(default=None, ge=1, le=10)
    document_ids: list[str] | None = Field(default=None, max_length=50)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value

    @field_validator("document_ids")
    @classmethod
    def document_ids_must_be_safe(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        if any(not re.fullmatch(r"[0-9a-f]{32}", value) for value in values):
            raise ValueError("document IDs must be lowercase 32-character hex IDs")
        return list(dict.fromkeys(values))


def _source_for_chunk(chunk: RetrievedChunk) -> dict[str, Any]:
    title = f"{chunk.filename} · {chunk.page_label}" if chunk.page is not None else chunk.filename
    return {
        "title": title,
        "url": chunk.source_url,
        "document_id": chunk.document_id,
        "page": chunk.page,
        "snippet": chunk.text[:500],
    }


def _format_result(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.id,
        "document_id": chunk.document_id,
        "filename": chunk.filename,
        "page": chunk.page,
        "page_label": chunk.page_label,
        "source_url": chunk.source_url,
        "text": chunk.text,
        "dense_score": chunk.dense_score,
        "sparse_score": chunk.sparse_score,
        "rerank_score": chunk.rerank_score,
    }


@tool(args_schema=KnowledgeSearchArguments)
async def search_knowledge_base(
    query: str,
    top_k: int | None = None,
    document_ids: list[str] | None = None,
) -> str:
    """Search accessible uploaded files and the hidden public-demo corpus for evidence.

    Use this when the user asks what a file they uploaded says, requests a summary,
    or asks for a fact from those files or the demo collection. This is not a public
    Internet search and cannot provide newly changing facts. Accepts a natural-language
    query and may be limited to explicit user-uploaded document IDs.
    """

    from app.config import get_settings

    settings = get_settings()
    repository = DocumentRepository(
        document_database_location(settings),
        settings.upload_dir,
        gcs_bucket=settings.gcs_bucket,
    )
    try:
        available = await asyncio.to_thread(repository.list_documents_by_rag_status, ("indexed",))
        available = filter_accessible_documents(available)
        allowed_ids = {document["id"] for document in available if document["status"] == "ready"}
        if document_ids is not None:
            allowed_ids.intersection_update(document_ids)
        if not allowed_ids:
            pending = await asyncio.to_thread(
                repository.list_documents_by_rag_status, ("pending", "indexing")
            )
            pending = filter_accessible_documents(pending)
            message = (
                "Uploaded documents are still being indexed. Retry the search in a moment."
                if pending
                else "There are no indexed accessible documents in the knowledge base."
            )
            return json.dumps(
                {"ok": True, "results": [], "sources": [], "message": message},
                ensure_ascii=False,
                separators=(",", ":"),
            )

        index = get_rag_index(settings)
        search = index.search_reranked if settings.rag_rerank_enabled else index.search_hybrid
        search_top_k = top_k or settings.rag_top_k
        hits = await asyncio.to_thread(
            search,
            query,
            top_k=search_top_k,
            dense_candidates=settings.rag_dense_candidates,
            sparse_candidates=settings.rag_sparse_candidates,
            document_ids=sorted(allowed_ids),
        )
        relevant = select_relevant_chunks(
            hits,
            min_dense_score=settings.rag_min_relevance_score,
            rerank_score_margin=settings.rag_rerank_score_margin,
        )
        if not relevant:
            return json.dumps(
                {
                    "ok": True,
                    "results": [],
                    "sources": [],
                    "message": (
                        "No accessible document chunk met the relevance threshold. "
                        "Do not guess an answer from unrelated content."
                    ),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        sources_by_url: dict[str, dict[str, Any]] = {}
        for hit in relevant:
            source = _source_for_chunk(hit)
            sources_by_url.setdefault(source["url"], source)
        return json.dumps(
            {
                "ok": True,
                "retrieval_method": relevant[0].retrieval_method,
                "results": [_format_result(hit) for hit in relevant],
                "sources": list(sources_by_url.values()),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    except RagError:
        return json.dumps(
            {
                "ok": False,
                "error": {
                    "code": "knowledge_base_unavailable",
                    "message": (
                        "The local document index is unavailable. "
                        "Do not claim the search succeeded."
                    ),
                },
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    except Exception:
        return json.dumps(
            {
                "ok": False,
                "error": {
                    "code": "knowledge_search_failed",
                    "message": "The knowledge base search failed. Do not guess a result.",
                },
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
