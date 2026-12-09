"""Application settings loaded from the environment and an optional .env file."""

from __future__ import annotations

from contextvars import ContextVar, Token
from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

GEMINI_CHAT_MODELS: tuple[tuple[str, str], ...] = (
    ("gemini-3.8-flash", "Gemini 3.8 Flash"),
    ("gemini-3.6-flash", "Gemini 3.6 Flash"),
    ("gemini-3.1-flash-lite", "Gemini 3.1 Flash Lite"),
)


def gemini_chat_model_options(default_model: str) -> list[dict[str, str]]:
    """Return supported chat models and preserve a custom configured default."""

    options = [{"id": model_id, "label": label} for model_id, label in GEMINI_CHAT_MODELS]
    if default_model not in {option["id"] for option in options}:
        options.insert(0, {"id": default_model, "label": f"{default_model} (đang cấu hình)"})
    return options


class Settings(BaseSettings):
    """Runtime configuration for the API and model provider."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Agentic Assistant"
    demo_mode: bool = False
    demo_cookie_secure: bool = True
    firebase_project_id: str | None = None
    firebase_web_api_key: str | None = None
    firebase_auth_domain: str | None = None
    owner_firebase_uid: str | None = None
    demo_daily_chats_per_visitor: int = Field(default=10, ge=1, le=1000)
    demo_daily_chats_total: int = Field(default=200, ge=1, le=100000)
    demo_daily_conversations_per_visitor: int = Field(default=10, ge=1, le=1000)
    demo_daily_conversations_total: int = Field(default=200, ge=1, le=100000)
    demo_max_documents_per_owner: int = Field(default=5, ge=1, le=50)
    auth_daily_chats_per_user: int = Field(default=30, ge=1, le=1000)
    auth_daily_conversations_per_user: int = Field(default=30, ge=1, le=1000)
    openai_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    github_token: SecretStr | None = None
    google_access_token: SecretStr | None = None
    google_client_id: str | None = None
    google_client_secret: SecretStr | None = None
    google_refresh_token: SecretStr | None = None
    google_drive_client_id: str | None = None
    google_drive_client_secret: SecretStr | None = None
    google_drive_refresh_token: SecretStr | None = None
    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None
    github_task_repo: str | None = None
    openai_model: str = "gpt-5-nano"
    gemini_model: str = "gemini-3.1-flash-lite"
    temperature: float | None = Field(default=None, ge=0, le=2)
    llm_timeout_seconds: float = Field(default=60, gt=0)
    database_path: str = "data/app.db"
    database_url: SecretStr | None = None
    gcs_bucket: str | None = None
    cloud_tasks_project: str | None = None
    cloud_tasks_location: str = "asia-southeast1"
    cloud_tasks_queue: str | None = None
    cloud_tasks_target_url: str | None = None
    cloud_tasks_service_account: str | None = None
    skills_dir: str = "skills"
    mcp_servers_file: str = "config/mcp_servers.json"
    browser_allowed_domains: str = ""
    upload_dir: str = "data/uploads"
    max_upload_bytes: int = Field(default=10_000_000, ge=1, le=100_000_000)
    rag_store_dir: str = "data/chroma"
    rag_vector_backend: Literal["auto", "chroma", "pgvector"] = "auto"
    rag_embedding_dimensions: int = Field(default=384, ge=1, le=2_000)
    rag_embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    rag_reranker_model: str = "BAAI/bge-reranker-v2-m3-int8"
    rag_chunk_size: int = Field(default=900, ge=200, le=5_000)
    rag_chunk_overlap: int = Field(default=120, ge=0, le=2_000)
    rag_dense_candidates: int = Field(default=20, ge=1, le=100)
    rag_sparse_candidates: int = Field(default=20, ge=1, le=100)
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_min_relevance_score: float = Field(default=0.55, ge=0, le=1)
    rag_rerank_enabled: bool = True
    rag_rerank_score_margin: float = Field(default=0.5, ge=0)
    rag_search_timeout_seconds: float = Field(default=90, gt=0, le=300)
    ocr_engine: str = "auto"
    max_context_messages: int = Field(default=24, ge=4, le=200)
    max_context_chars: int = Field(default=6_000, ge=4_000, le=120_000)
    context_compact_threshold: float = Field(default=0.8, gt=0, lt=1)
    max_input_chars: int = Field(default=3_000, ge=1_000, le=20_000)
    max_tool_calls: int = Field(default=5, ge=1, le=20)
    tool_timeout_seconds: float = Field(default=15, gt=0, le=300)
    tool_max_retries: int = Field(default=0, ge=0, le=3)
    default_timezone: str = "Asia/Ho_Chi_Minh"

    @field_validator(
        "openai_api_key", "gemini_api_key", "tavily_api_key",
        "github_token", "google_access_token", "google_client_secret",
        "google_refresh_token", "google_drive_client_secret",
        "google_drive_refresh_token", "telegram_bot_token", "database_url", mode="before"
    )
    @classmethod
    def blank_api_key_is_missing(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value

    @field_validator("ocr_engine")
    @classmethod
    def normalize_ocr_engine(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in {"auto", "paddle", "tesseract"}:
            raise ValueError("OCR_ENGINE must be auto, paddle, or tesseract.")
        return value

    @field_validator("default_timezone")
    @classmethod
    def timezone_must_be_valid(cls, value: str) -> str:
        value = value.strip()
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError("DEFAULT_TIMEZONE must be a valid IANA timezone.") from error
        return value

    @model_validator(mode="after")
    def rag_overlap_must_be_smaller_than_chunk(self) -> Settings:
        if bool(self.firebase_project_id) != bool(self.firebase_web_api_key):
            raise ValueError("FIREBASE_PROJECT_ID and FIREBASE_WEB_API_KEY must be set together.")
        if self.firebase_project_id and not self.demo_mode:
            raise ValueError("Firebase login currently requires DEMO_MODE=true.")
        if self.rag_chunk_overlap >= self.rag_chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE.")
        google_drive_oauth = (
            self.google_drive_client_id,
            self.google_drive_client_secret,
            self.google_drive_refresh_token,
        )
        if any(google_drive_oauth) and not all(google_drive_oauth):
            raise ValueError(
                "GOOGLE_DRIVE_CLIENT_ID, GOOGLE_DRIVE_CLIENT_SECRET, and "
                "GOOGLE_DRIVE_REFRESH_TOKEN must be configured together."
            )
        database_url = self.database_url.get_secret_value() if self.database_url else None
        if database_url is not None and not database_url.startswith(
            ("postgresql://", "postgres://")
        ):
            raise ValueError("DATABASE_URL must be a PostgreSQL connection URL.")
        if self.rag_vector_backend == "pgvector" and database_url is None:
            raise ValueError("RAG_VECTOR_BACKEND=pgvector requires DATABASE_URL.")
        task_settings = (
            self.cloud_tasks_project,
            self.cloud_tasks_queue,
            self.cloud_tasks_target_url,
            self.cloud_tasks_service_account,
        )
        if any(task_settings) and not all(task_settings):
            raise ValueError(
                "CLOUD_TASKS_PROJECT, CLOUD_TASKS_QUEUE, CLOUD_TASKS_TARGET_URL, and "
                "CLOUD_TASKS_SERVICE_ACCOUNT must be configured together."
            )
        if self.cloud_tasks_target_url and not self.cloud_tasks_target_url.startswith("https://"):
            raise ValueError("CLOUD_TASKS_TARGET_URL must use HTTPS.")
        if self.demo_mode:
            if self.gemini_api_key is None:
                raise ValueError("GEMINI_API_KEY is required when DEMO_MODE=true.")
            project = Path(__file__).resolve().parent.parent
            private_locations = {
                "DATABASE_PATH": (self.database_path, "data/app.db"),
                "UPLOAD_DIR": (self.upload_dir, "data/uploads"),
                "RAG_STORE_DIR": (self.rag_store_dir, "data/chroma"),
            }
            for name, (configured, private) in private_locations.items():
                if name == "DATABASE_PATH" and self.database_url is not None:
                    continue
                if (project / configured).resolve() == (project / private).resolve():
                    raise ValueError(f"{name} must use a separate demo path when DEMO_MODE=true.")
        return self


_runtime_settings: ContextVar[Settings | None] = ContextVar("runtime_settings", default=None)


def set_settings_context(settings: Settings) -> Token[Settings | None]:
    """Make injected app settings available to tools running in the current async task."""

    return _runtime_settings.set(settings)


def reset_settings_context(token: Token[Settings | None]) -> None:
    """Restore the previous settings context after a tool call."""

    _runtime_settings.reset(token)


@lru_cache
def _load_environment_settings() -> Settings:
    """Return the process-wide settings instance."""

    return Settings()


def get_settings() -> Settings:
    """Return injected request settings or the cached environment configuration."""

    return _runtime_settings.get() or _load_environment_settings()


def database_location(settings: Settings) -> str:
    """Return the shared PostgreSQL URL when configured, otherwise the local path."""

    if settings.database_url:
        return settings.database_url.get_secret_value()
    return settings.database_path
