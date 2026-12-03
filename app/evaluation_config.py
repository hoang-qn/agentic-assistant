"""Narrow environment settings for optional model and retrieval evaluations."""

from __future__ import annotations

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class EvaluationSettings(BaseSettings):
    """Read only evaluation-related values, ignoring unrelated app validations."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    openai_model: str = "gpt-5-nano"
    gemini_model: str = "gemini-3.1-flash-lite"
    temperature: float | None = Field(default=None, ge=0, le=2)
    llm_timeout_seconds: float = Field(default=60, gt=0)
    demo_mode: bool = False

    rag_store_dir: str = "data/chroma"
    rag_embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    rag_reranker_model: str = "BAAI/bge-reranker-v2-m3-int8"
    rag_chunk_size: int = Field(default=900, ge=200, le=5_000)
    rag_chunk_overlap: int = Field(default=120, ge=0, le=2_000)
    rag_dense_candidates: int = Field(default=20, ge=1, le=100)
    rag_sparse_candidates: int = Field(default=20, ge=1, le=100)
    rag_min_relevance_score: float = Field(default=0.55, ge=0, le=1)
    rag_rerank_score_margin: float = Field(default=0.5, ge=0)
