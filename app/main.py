"""FastAPI application for chat and persisted conversation history."""

import asyncio
import json
import logging
import re
import secrets
import sqlite3
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import psycopg
from fastapi import BackgroundTasks, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)
from pydantic import BaseModel, Field, field_validator, model_validator

from app import agent
from app.actions import ActionStore, approve_action
from app.admin import AdminRepository
from app.agent import MissingAPIKeyError, MissingGeminiAPIKeyError
from app.auth import SESSION_SECONDS, AuthStore, FirebaseTokenVerifier
from app.browser import browser_sessions
from app.config import Settings, database_location, gemini_chat_model_options, get_settings
from app.demo import DemoStore, visitor_hash
from app.demo_corpus import ensure_demo_corpus
from app.documents import (
    MAX_DOCUMENT_PREVIEW_CHARS,
    DocumentProcessingError,
    DocumentRepository,
    document_database_location,
    extract_document,
    reset_document_access_scope,
    sanitize_filename,
    set_document_access_scope,
)
from app.gcp_tasks import CloudTasksQueue, verify_cloud_tasks_oidc
from app.gemini_media import (
    MAX_DIRECT_ATTACHMENTS,
    MAX_DIRECT_MEDIA_BYTES,
    GeminiMediaError,
    answer_from_media,
    can_read_directly,
)
from app.mcp_integration import discover_tools, load_mcp_servers
from app.memory import MemoryPayload, MemoryRepository, SensitiveMemoryError
from app.observability import log_event, reset_request_id, set_request_id
from app.rag import RagError, RagIndex, get_rag_index
from app.skills import load_skills
from app.storage import DEFAULT_CONVERSATION_TITLE, ConversationStore

logger = logging.getLogger("agentic_assistant.chat")
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
STATIC_DIR = Path(__file__).parent / "static"
MAX_MESSAGE_LENGTH = 20_000


class ChatRequest(BaseModel):
    """One user message, its provider/model, and an optional retry of the latest turn."""

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)
    provider: Literal["cloud", "gemini"] = "cloud"
    model: str | None = Field(default=None, min_length=1, max_length=120)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=64)
    retry_last: bool = False
    document_ids: list[str] = Field(default_factory=list, max_length=5)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message must contain at least one non-whitespace character.")
        return value

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)) or any(
            not re.fullmatch(r"[a-f0-9]{32}", value) for value in values
        ):
            raise ValueError("Danh sách tệp đính kèm không hợp lệ.")
        return values


class CreateConversationRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=100)

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Title must contain at least one non-whitespace character.")
        return value.strip() if value is not None else value


class RenameConversationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=100)

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title must contain at least one non-whitespace character.")
        return value.strip()


class SessionLoginRequest(BaseModel):
    id_token: str = Field(min_length=100, max_length=8192)


class AdminSettingsRequest(BaseModel):
    guest_daily_chats: int = Field(ge=1, le=1000)
    user_daily_chats: int = Field(ge=1, le=1000)
    global_daily_chats: int = Field(ge=1, le=100000)
    guest_daily_conversations: int = Field(ge=1, le=1000)
    user_daily_conversations: int = Field(ge=1, le=1000)
    global_daily_conversations: int = Field(ge=1, le=100000)


class AdminUserQuotaRequest(BaseModel):
    daily_chats: int = Field(ge=1, le=1000)
    daily_conversations: int = Field(ge=1, le=1000)


class AdminUsageResetRequest(BaseModel):
    owner_id: str = Field(min_length=1, max_length=140)
    reset_chats: bool = True
    reset_conversations: bool = False

    @field_validator("owner_id")
    @classmethod
    def validate_owner_id(cls, value: str) -> str:
        if value.startswith("user:"):
            uid = value[5:]
            if uid and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", uid):
                return value
        if re.fullmatch(r"[a-f0-9]{64}", value):
            return value
        raise ValueError("Mã người dùng không hợp lệ.")

    @model_validator(mode="after")
    def require_reset_action(self) -> "AdminUsageResetRequest":
        if not self.reset_chats and not self.reset_conversations:
            raise ValueError("Chọn ít nhất một loại lượt cần đặt lại.")
        return self


def encode_sse(event: str, payload: dict[str, Any]) -> str:
    """Encode a named Server-Sent Event frame."""

    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n"


def conversation_title(message: str) -> str:
    """Build a compact default title from the first user message."""

    title = " ".join(message.split())
    if len(title) > 52:
        title = f"{title[:51].rstrip()}…"
    return title or DEFAULT_CONVERSATION_TITLE


def public_conversation(conversation: dict[str, Any]) -> dict[str, Any]:
    """Return conversation metadata without exposing its internal thread ID."""

    return {
        key: value
        for key, value in conversation.items()
        if key not in {"thread_id", "summary", "summary_through_message_id"}
    }


def public_error(error: Exception, provider: str = "cloud") -> tuple[str, str]:
    """Map provider errors to safe, actionable UI messages."""

    if isinstance(error, MissingGeminiAPIKeyError):
        return (
            "missing_gemini_api_key",
            "Hãy thêm GEMINI_API_KEY vào file .env rồi khởi động lại ứng dụng.",
        )
    if isinstance(error, GeminiMediaError):
        return "gemini_media_error", str(error)
    if isinstance(error, MissingAPIKeyError):
        return (
            "missing_api_key",
            "Hãy cấu hình OPENAI_API_KEY trong file .env rồi khởi động lại ứng dụng.",
        )
    if isinstance(error, AuthenticationError):
        if provider == "gemini":
            return (
                "invalid_gemini_api_key",
                "Gemini từ chối API key. Hãy kiểm tra GEMINI_API_KEY trong file .env.",
            )
        return (
            "invalid_api_key",
            "OpenAI từ chối API key. Hãy kiểm tra OPENAI_API_KEY trong file .env.",
        )
    if isinstance(error, RateLimitError) or (
        isinstance(error, APIStatusError) and error.status_code == 429
    ):
        if provider == "gemini":
            return (
                "gemini_rate_limited",
                "Gemini đã chạm quota hoặc giới hạn tốc độ. Hãy thử lại sau.",
            )
        return "rate_limited", "OpenAI đang giới hạn yêu cầu. Vui lòng đợi một chút rồi thử lại."
    if isinstance(error, APITimeoutError):
        if provider == "gemini":
            return "gemini_timeout", "Gemini phản hồi quá thời gian chờ. Vui lòng thử lại."
        return "timeout", "OpenAI phản hồi quá thời gian chờ. Vui lòng thử lại."
    if isinstance(error, APIConnectionError):
        if provider == "gemini":
            return (
                "gemini_unavailable",
                "Không kết nối được tới Gemini API. Kiểm tra mạng rồi thử lại.",
            )
        return "network_error", "Không thể kết nối tới OpenAI. Hãy kiểm tra mạng rồi thử lại."
    if isinstance(error, APIStatusError) and error.status_code >= 500:
        if provider == "gemini":
            return "gemini_unavailable", "Gemini API đang gặp sự cố. Vui lòng thử lại sau."
        return "provider_unavailable", "Dịch vụ OpenAI đang gặp sự cố. Vui lòng thử lại sau."
    if isinstance(error, APIStatusError) and provider == "gemini":
        return (
            "gemini_request_error",
            "Gemini từ chối yêu cầu. Kiểm tra model Gemini và trạng thái quota của project.",
        )
    return "provider_error", "Không thể hoàn tất câu trả lời. Hãy kiểm tra cấu hình rồi thử lại."


def index_document_in_background(
    document_store: DocumentRepository,
    rag_index: RagIndex,
    document_id: str,
) -> bool:
    """Index one document and persist only a safe failure message."""

    try:
        if not document_store.set_rag_status(document_id, "indexing"):
            return True
        document = document_store.get_document(document_id, include_pages=True)
        if document is None:
            return True
        chunks = rag_index.index_document(document)
        if not chunks:
            raise RagError("The document contains no indexable text.")
        updated = document_store.set_rag_status(document_id, "indexed")
        if not updated:
            rag_index.delete_document(document_id)
        else:
            log_event(
                logger, logging.INFO, "rag.index", document_id=document_id,
                status="indexed", chunks=len(chunks),
            )
        return True
    except Exception:
        logger.exception("Could not index uploaded document %s", document_id)
        document_store.set_rag_status(
            document_id,
            "error",
            error="Không thể lập chỉ mục. Hãy thử lại hoặc kiểm tra cấu hình model embedding.",
        )
        return False


def process_uploaded_document(
    document_store: DocumentRepository,
    rag_index: RagIndex,
    document_id: str,
) -> bool:
    """Run OCR and index a stored document; safe to retry as a Cloud Tasks job."""

    document = document_store.get_document(document_id, include_pages=True)
    if document is None:
        return True
    if document.get("rag_status") == "indexed":
        return True
    document_store.set_rag_status(document_id, "indexing")
    try:
        contents = document_store.get_storage_bytes(document_id)
        if contents is not None:
            extracted = extract_document(document["filename"], contents, run_ocr=True)
            if not document_store.update_document_extraction(document_id, extracted):
                return True
        elif not any(str(page.get("text", "")).strip() for page in document.get("pages", [])):
            document_store.set_rag_status(
                document_id,
                "error",
                error="Không tìm thấy file gốc để OCR. Hãy tải tài liệu lên lại.",
            )
            return True
    except DocumentProcessingError as error:
        logger.warning("Document extraction failed for %s: %s", document_id, error.code)
        document_store.set_rag_status(
            document_id,
            "error",
            error="Không thể trích xuất nội dung tài liệu. Hãy tải bản rõ hơn lên.",
        )
        return True
    except Exception:
        logger.exception("Document extraction failed for %s", document_id)
        document_store.set_rag_status(
            document_id, "error", error="Không thể xử lý OCR cho tài liệu này."
        )
        return False
    return index_document_in_background(document_store, rag_index, document_id)


def create_app(settings: Settings | None = None, *, rag_index: RagIndex | None = None) -> FastAPI:
    """Build the application, allowing settings to be injected in tests."""

    app_settings = settings or get_settings()
    database_url = (
        app_settings.database_url.get_secret_value() if app_settings.database_url else None
    )
    if database_url:
        from app.postgres import PostgresConversationStore, PostgresDemoStore

        conversation_store = PostgresConversationStore(database_url)
        demo_store = PostgresDemoStore(database_url) if app_settings.demo_mode else None
    else:
        conversation_store = ConversationStore(app_settings.database_path)
        demo_store = DemoStore(app_settings.database_path) if app_settings.demo_mode else None
    admin_repository = (
        AdminRepository(database_url or app_settings.database_path) if demo_store else None
    )
    auth_enabled = bool(app_settings.firebase_project_id and app_settings.firebase_web_api_key)
    auth_store = AuthStore(database_url or app_settings.database_path) if auth_enabled else None
    firebase_verifier = (
        FirebaseTokenVerifier(app_settings.firebase_project_id)
        if auth_enabled and app_settings.firebase_project_id else None
    )
    document_store = DocumentRepository(
        document_database_location(app_settings),
        app_settings.upload_dir,
        gcs_bucket=app_settings.gcs_bucket,
    )
    document_index = rag_index or get_rag_index(app_settings)
    memory_store = MemoryRepository(database_location(app_settings))
    action_store = ActionStore(database_location(app_settings))
    task_queue = (
        CloudTasksQueue(
            project=app_settings.cloud_tasks_project or "",
            location=app_settings.cloud_tasks_location,
            queue=app_settings.cloud_tasks_queue or "",
            target_url=app_settings.cloud_tasks_target_url or "",
            service_account=app_settings.cloud_tasks_service_account or "",
        )
        if app_settings.cloud_tasks_queue else None
    )

    async def schedule_document_work(
        document_id: str, background_tasks: BackgroundTasks | None = None
    ) -> None:
        if task_queue:
            try:
                await asyncio.to_thread(task_queue.enqueue_document, document_id)
            except Exception as error:
                logger.exception("Could not queue processing for document %s", document_id)
                raise HTTPException(
                    status_code=503,
                    detail="Chưa thể đưa tài liệu vào hàng đợi xử lý. Hãy thử lại sau.",
                ) from error
        elif background_tasks is not None:
            background_tasks.add_task(
                process_uploaded_document, document_store, document_index, document_id
            )
        else:
            task = asyncio.create_task(asyncio.to_thread(
                process_uploaded_document, document_store, document_index, document_id
            ))
            application.state.document_index_tasks.add(task)
            application.state.document_index_ids.add(document_id)
            def clear_index_task(done_task, queued_id=document_id):
                application.state.document_index_tasks.discard(done_task)
                application.state.document_index_ids.discard(queued_id)
            task.add_done_callback(clear_index_task)

    async def cleanup_expired_demo_conversations() -> None:
        assert demo_store is not None
        for conversation_id in await asyncio.to_thread(demo_store.expired_ids):
            conversation = await conversation_store.get_conversation(conversation_id)
            if conversation:
                await agent.delete_conversation_checkpoint(
                    str(conversation_store.database_path), conversation["thread_id"]
                )
                await conversation_store.delete_conversation(conversation_id)
            await asyncio.to_thread(demo_store.remove_expired, conversation_id)

    def demo_owner(request: Request) -> str:
        return request.state.demo_owner

    def quota_defaults() -> dict[str, int]:
        return {
            "guest_daily_chats": app_settings.demo_daily_chats_per_visitor,
            "user_daily_chats": app_settings.auth_daily_chats_per_user,
            "global_daily_chats": app_settings.demo_daily_chats_total,
            "guest_daily_conversations": app_settings.demo_daily_conversations_per_visitor,
            "user_daily_conversations": app_settings.auth_daily_conversations_per_user,
            "global_daily_conversations": app_settings.demo_daily_conversations_total,
        }

    def is_admin_user(request: Request) -> bool:
        user = getattr(request.state, "auth_user", None)
        return bool(
            demo_store and user and app_settings.owner_firebase_uid
            and user.get("uid") == app_settings.owner_firebase_uid
        )

    def require_admin(request: Request) -> dict[str, Any]:
        user = getattr(request.state, "auth_user", None)
        if not is_admin_user(request):
            raise HTTPException(
                status_code=403,
                detail="Chỉ chủ dự án được dùng trang quản trị.",
            )
        return user

    def require_demo_owner(request: Request, conversation_id: str) -> None:
        if demo_store and not demo_store.owns(conversation_id, demo_owner(request)):
            raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")

    def deny_public_demo() -> None:
        if demo_store:
            raise HTTPException(status_code=403, detail="Chức năng này không có trong bản demo.")

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if not hasattr(application.state, "document_index_tasks"):
            application.state.document_index_tasks = set()
            application.state.document_index_ids = set()
        demo_cleanup_task = None
        await conversation_store.initialize()
        if auth_store:
            await asyncio.to_thread(auth_store.initialize)
        await asyncio.to_thread(document_store.initialize)
        if hasattr(document_index, "initialize"):
            await asyncio.to_thread(document_index.initialize)
        await asyncio.to_thread(memory_store.initialize)
        await asyncio.to_thread(action_store.initialize)
        if demo_store:
            await asyncio.to_thread(demo_store.initialize)
            if admin_repository:
                await asyncio.to_thread(admin_repository.initialize)
            # Seed the hidden, fictional RAG corpus; pending-document indexing below
            # makes it searchable while keeping it out of user document lists.
            await asyncio.to_thread(ensure_demo_corpus, document_store)
            await cleanup_expired_demo_conversations()

            async def periodic_demo_cleanup() -> None:
                while True:
                    await asyncio.sleep(6 * 3600)
                    try:
                        await cleanup_expired_demo_conversations()
                    except Exception:
                        logger.exception("Could not clean up expired demo conversations")

            demo_cleanup_task = asyncio.create_task(periodic_demo_cleanup())
        pending_statuses = ("pending",) if task_queue else ("pending", "indexing")
        pending = await asyncio.to_thread(
            document_store.list_documents_by_rag_status, pending_statuses
        )
        for stored in pending:
            if stored["id"] in application.state.document_index_ids:
                continue
            if not task_queue and stored["rag_status"] == "indexing":
                await asyncio.to_thread(document_store.set_rag_status, stored["id"], "pending")
            try:
                await schedule_document_work(stored["id"])
            except HTTPException:
                logger.exception("Could not enqueue pending document %s", stored["id"])
        try:
            yield
        finally:
            if demo_cleanup_task:
                demo_cleanup_task.cancel()
                await asyncio.gather(demo_cleanup_task, return_exceptions=True)
            await browser_sessions.close_all()
            if application.state.document_index_tasks:
                await asyncio.gather(
                    *application.state.document_index_tasks, return_exceptions=True
                )

    application = FastAPI(title=app_settings.app_name, lifespan=lifespan)
    application.state.conversation_store = conversation_store
    application.state.document_store = document_store
    application.state.rag_index = document_index
    application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @application.post("/internal/tasks/documents/{document_id}", tags=["internal"])
    async def process_document_task(document_id: str, request: Request) -> dict[str, str]:
        if task_queue is None:
            raise HTTPException(status_code=404, detail="Not found.")
        if not re.fullmatch(r"[a-f0-9]{32}", document_id):
            raise HTTPException(status_code=404, detail="Not found.")
        expected_queue = task_queue.queue_path
        if request.headers.get("x-cloudtasks-queuename") != expected_queue:
            raise HTTPException(status_code=403, detail="Invalid task source.")
        authorization = request.headers.get("authorization", "")
        scheme, _, token = authorization.partition(" ")
        valid_token = await asyncio.to_thread(
            verify_cloud_tasks_oidc,
            token if scheme.lower() == "bearer" else "",
            audience=task_queue.target_url,
            service_account=task_queue.service_account,
        )
        if not valid_token:
            raise HTTPException(status_code=401, detail="Invalid task identity.")
        succeeded = await asyncio.to_thread(
            process_uploaded_document, document_store, document_index, document_id
        )
        if not succeeded:
            raise HTTPException(status_code=503, detail="Document processing failed; retry task.")
        return {"id": document_id, "status": "processed"}

    @application.middleware("http")
    async def request_observability(request: Request, call_next):
        supplied_id = request.headers.get("x-request-id", "")
        request_id = supplied_id if _REQUEST_ID_PATTERN.fullmatch(supplied_id) else uuid.uuid4().hex
        request.state.request_id = request_id
        request_id_token = set_request_id(request_id)
        started_at = time.monotonic()
        response = None
        try:
            response = await call_next(request)
            return response
        finally:
            status_code = response.status_code if response is not None else 500
            route = request.scope.get("route")
            route_path = getattr(route, "path", request.url.path)
            log_event(
                logger, logging.INFO, "http.request", request_id=request_id,
                method=request.method, route=route_path, status=status_code,
                duration_ms=round((time.monotonic() - started_at) * 1000),
            )
            if response is not None:
                response.headers["X-Request-ID"] = request_id
            reset_request_id(request_id_token)

    if demo_store:
        @application.middleware("http")
        async def demo_visitor_cookie(request: Request, call_next):
            session = None
            if auth_store:
                session = await asyncio.to_thread(
                    auth_store.get, request.cookies.get("agentic_session", "")
                )
            request.state.auth_user = session
            if session and request.method not in {"GET", "HEAD", "OPTIONS"}:
                if request.url.path != "/api/auth/session":
                    supplied = request.headers.get("x-agentic-csrf", "")
                    if not secrets.compare_digest(supplied, session["csrf"]):
                        return JSONResponse({"detail": "Phiên thiếu mã bảo vệ."}, status_code=403)
            path = request.url.path
            admin_mcp_list = (
                path == "/api/mcp/servers" and request.method == "GET"
                and is_admin_user(request)
            )
            if (
                path.startswith("/api/actions")
                or (path.startswith("/api/mcp/") and not admin_mcp_list)
                or (path.startswith("/api/memories") and request.method != "GET")
            ):
                return JSONResponse(
                    {"detail": "Chức năng này không có trong bản demo."}, status_code=403
                )
            token = request.cookies.get("agentic_demo_visitor", "")
            fresh = len(token) != 43 or any(
                character not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
                for character in token
            )
            if fresh:
                token = secrets.token_urlsafe(32)
            request.state.demo_owner = (
                f"user:{session['uid']}" if session else visitor_hash(token)
            )
            response = await call_next(request)
            if fresh:
                response.set_cookie(
                    "agentic_demo_visitor", token, max_age=7 * 24 * 3600,
                    secure=app_settings.demo_cookie_secure, httponly=True, samesite="lax",
                )
            return response

    @application.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/api/config", tags=["system"])
    async def public_config() -> dict[str, Any]:
        limits = (
            await asyncio.to_thread(admin_repository.get_settings, quota_defaults())
            if admin_repository else quota_defaults()
        )
        return {
            "demo_mode": app_settings.demo_mode,
            "demo_daily_chats_per_visitor": limits["guest_daily_chats"],
            "demo_daily_conversations_per_visitor": limits["guest_daily_conversations"],
            "demo_daily_chats_total": limits["global_daily_chats"],
            "demo_daily_conversations_total": limits["global_daily_conversations"],
            "demo_max_documents_per_owner": app_settings.demo_max_documents_per_owner,
            "auth_daily_chats_per_user": limits["user_daily_chats"],
            "auth_daily_conversations_per_user": limits["user_daily_conversations"],
            "max_input_chars": app_settings.max_input_chars,
            "max_upload_bytes": app_settings.max_upload_bytes,
            "gemini_default_model": app_settings.gemini_model,
            "gemini_models": gemini_chat_model_options(app_settings.gemini_model),
            "auth_enabled": auth_enabled,
            "firebase_config": (
                {"apiKey": app_settings.firebase_web_api_key,
                 "authDomain": app_settings.firebase_auth_domain,
                 "projectId": app_settings.firebase_project_id}
                if auth_enabled else None
            ),
        }

    @application.get("/api/admin/overview", tags=["admin"])
    async def admin_overview(request: Request) -> dict[str, Any]:
        require_admin(request)
        assert admin_repository is not None
        return await asyncio.to_thread(
            admin_repository.overview, quota_defaults(), app_settings.owner_firebase_uid or ""
        )

    @application.patch("/api/admin/settings", tags=["admin"])
    async def admin_update_settings(
        payload: AdminSettingsRequest, request: Request
    ) -> dict[str, Any]:
        admin = require_admin(request)
        assert admin_repository is not None
        updates = payload.model_dump()
        await asyncio.to_thread(admin_repository.update_settings, updates, admin["uid"])
        settings = await asyncio.to_thread(
            admin_repository.get_settings, quota_defaults()
        )
        return {"settings": settings}

    @application.put("/api/admin/users/{uid}/quota", tags=["admin"])
    async def admin_set_user_quota(
        uid: str, payload: AdminUserQuotaRequest, request: Request
    ) -> dict[str, str]:
        admin = require_admin(request)
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", uid):
            raise HTTPException(status_code=422, detail="Firebase UID không hợp lệ.")
        if uid == app_settings.owner_firebase_uid:
            raise HTTPException(
                status_code=400,
                detail="Không thể đặt quota riêng cho chủ dự án.",
            )
        assert admin_repository is not None
        saved = await asyncio.to_thread(
            admin_repository.set_user_override,
            uid,
            payload.daily_chats,
            payload.daily_conversations,
            admin["uid"],
        )
        if not saved:
            raise HTTPException(
                status_code=404,
                detail="Không tìm thấy tài khoản đã đăng nhập.",
            )
        return {"status": "saved"}

    @application.delete("/api/admin/users/{uid}/quota", tags=["admin"])
    async def admin_clear_user_quota(uid: str, request: Request) -> dict[str, str]:
        admin = require_admin(request)
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", uid):
            raise HTTPException(status_code=422, detail="Firebase UID không hợp lệ.")
        if uid == app_settings.owner_firebase_uid:
            raise HTTPException(status_code=400, detail="Không thể chỉnh quota của chủ dự án.")
        assert admin_repository is not None
        await asyncio.to_thread(admin_repository.clear_user_override, uid, admin["uid"])
        return {"status": "cleared"}

    @application.post("/api/admin/usage/reset", tags=["admin"])
    async def admin_reset_usage(
        payload: AdminUsageResetRequest, request: Request
    ) -> dict[str, str]:
        admin = require_admin(request)
        if payload.owner_id == f"user:{admin['uid']}":
            raise HTTPException(
                status_code=400,
                detail="Không thể reset quota của chính admin.",
            )
        assert admin_repository is not None
        await asyncio.to_thread(
            admin_repository.reset_usage,
            payload.owner_id,
            payload.reset_chats,
            payload.reset_conversations,
            admin["uid"],
        )
        return {"status": "reset"}

    @application.get("/api/auth/me", tags=["auth"])
    async def auth_me(request: Request) -> dict[str, Any]:
        user = getattr(request.state, "auth_user", None)
        if not user:
            return {"role": "guest", "email": None}
        return {"role": "owner" if user["uid"] == app_settings.owner_firebase_uid else "user",
                "uid": user["uid"], "email": user["email"]}

    @application.post("/api/auth/session", tags=["auth"])
    async def create_auth_session(payload: SessionLoginRequest, request: Request) -> Response:
        if not auth_store or not firebase_verifier:
            raise HTTPException(status_code=503, detail="Đăng nhập chưa được cấu hình.")
        origin = request.headers.get("origin")
        expected_origin = (
            f"{'https' if app_settings.demo_cookie_secure else 'http'}://"
            f"{request.headers.get('host')}"
        )
        if origin and origin != expected_origin:
            raise HTTPException(status_code=403, detail="Nguồn yêu cầu không hợp lệ.")
        try:
            claims = await firebase_verifier.verify(payload.id_token)
        except ValueError as error:
            raise HTTPException(status_code=401, detail="Phiên đăng nhập không hợp lệ.") from error
        if not claims.get("email_verified"):
            raise HTTPException(status_code=403, detail="Hãy xác minh email trước khi đăng nhập.")
        auth_age = int(time.time()) - int(claims["auth_time"])
        if not 0 <= auth_age <= 300:
            raise HTTPException(status_code=401, detail="Hãy đăng nhập lại để tạo phiên mới.")
        token, csrf = await asyncio.to_thread(
            auth_store.create, claims["sub"], str(claims.get("email", ""))
        )
        old_token = request.cookies.get("agentic_session", "")
        if old_token:
            await asyncio.to_thread(auth_store.revoke, old_token)
        response = JSONResponse({"role": "owner" if claims["sub"] == app_settings.owner_firebase_uid
                                 else "user", "email": claims.get("email")})
        response.set_cookie("agentic_session", token, max_age=SESSION_SECONDS,
                            secure=app_settings.demo_cookie_secure, httponly=True, samesite="lax")
        response.set_cookie("agentic_csrf", csrf, max_age=SESSION_SECONDS,
                            secure=app_settings.demo_cookie_secure, httponly=False, samesite="lax")
        return response

    @application.delete("/api/auth/session", tags=["auth"])
    async def delete_auth_session(request: Request) -> Response:
        if auth_store:
            await asyncio.to_thread(auth_store.revoke, request.cookies.get("agentic_session", ""))
        response = Response(status_code=204)
        response.delete_cookie("agentic_session")
        response.delete_cookie("agentic_csrf")
        return response

    @application.delete("/api/auth/account", tags=["auth"], status_code=204)
    async def delete_auth_account(request: Request) -> Response:
        user = getattr(request.state, "auth_user", None)
        if not auth_store or not user:
            raise HTTPException(status_code=401, detail="Bạn cần đăng nhập để xóa tài khoản.")

        if demo_store:
            owner = f"user:{user['uid']}"
            owned_documents = await asyncio.to_thread(
                document_store.list_documents_for_owner, owner
            )
            for document in owned_documents:
                if not document["can_delete"]:
                    continue
                try:
                    await asyncio.to_thread(document_index.delete_document, document["id"])
                except Exception:
                    logger.exception(
                        "Could not remove RAG chunks for deleted account document %s",
                        document["id"],
                    )
                await asyncio.to_thread(document_store.delete_document, document["id"])
            conversation_ids = await asyncio.to_thread(demo_store.ids_for, owner)
            for conversation_id in conversation_ids:
                conversation = await conversation_store.get_conversation(conversation_id)
                if conversation is None:
                    continue
                await agent.delete_conversation_checkpoint(
                    str(conversation_store.database_path), conversation["thread_id"]
                )
                await browser_sessions.close(conversation["thread_id"])
                await asyncio.to_thread(
                    action_store.reject_browser_thread, conversation["thread_id"]
                )
                await conversation_store.delete_conversation(conversation_id)
            await asyncio.to_thread(demo_store.remove_owner, owner)

        await asyncio.to_thread(auth_store.delete_user, user["uid"])
        response = Response(status_code=204)
        response.delete_cookie("agentic_session")
        response.delete_cookie("agentic_csrf")
        return response

    @application.get("/api/skills", tags=["skills"])
    async def list_skills() -> list[dict[str, Any]]:
        return [
            {"name": skill.name, "description": skill.description, "triggers": skill.triggers}
            for skill in load_skills(Path(app_settings.skills_dir))
        ]

    @application.get("/api/mcp/servers", tags=["integrations"])
    async def list_mcp_server_tools(request: Request) -> list[dict[str, Any]]:
        if demo_store:
            require_admin(request)
        servers = load_mcp_servers(Path(app_settings.mcp_servers_file))
        if demo_store:
            servers = tuple(
                server for server in servers
                if server.admin_only and server.name == "google_drive"
            )
        elif any(server.admin_only for server in servers):
            raise HTTPException(status_code=403, detail="Admin login is required for MCP.")
        async def describe(server):
            try:
                return {"name": server.name, "transport": server.transport,
                        "tools": await discover_tools(server), "status": "connected"}
            except Exception as error:
                return {"name": server.name, "transport": server.transport,
                        "tools": [], "status": "unavailable", "error": type(error).__name__}
        return list(await asyncio.gather(*(describe(server) for server in servers)))

    @application.get("/api/actions", tags=["actions"])
    async def list_pending_actions() -> list[dict[str, Any]]:
        deny_public_demo()
        return await asyncio.to_thread(action_store.list_actions)

    @application.post("/api/actions/{action_id}/approve", tags=["actions"])
    async def approve_pending_action(
        action_id: str, x_agentic_approval: str = Header(default="")
    ) -> dict[str, Any]:
        deny_public_demo()
        if x_agentic_approval != "yes":
            raise HTTPException(status_code=403, detail="Approval header required.")
        try:
            return await approve_action(action_store, action_id, app_settings)
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @application.post("/api/actions/{action_id}/reject", tags=["actions"])
    async def reject_pending_action(
        action_id: str, x_agentic_approval: str = Header(default="")
    ) -> dict[str, Any]:
        deny_public_demo()
        if x_agentic_approval != "yes":
            raise HTTPException(status_code=403, detail="Approval header required.")
        if not await asyncio.to_thread(action_store.reject, action_id):
            raise HTTPException(status_code=409, detail="Action already handled or missing.")
        return {"id": action_id, "status": "rejected"}

    @application.get("/", include_in_schema=False)
    async def chat_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/reset-password", include_in_schema=False)
    async def reset_password_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "reset-password.html")

    @application.get("/admin", include_in_schema=False)
    async def admin_page(request: Request) -> FileResponse:
        require_admin(request)
        return FileResponse(STATIC_DIR / "admin.html")

    @application.get("/api/conversations", tags=["conversations"])
    async def list_conversations(request: Request) -> list[dict[str, Any]]:
        conversations = await conversation_store.list_conversations()
        if demo_store:
            owned = await asyncio.to_thread(demo_store.ids_for, demo_owner(request))
            conversations = [item for item in conversations if item["id"] in owned]
        return conversations

    @application.post("/api/conversations", tags=["conversations"], status_code=201)
    async def create_conversation(
        request: Request,
        payload: CreateConversationRequest | None = None,
    ) -> dict[str, Any]:
        if demo_store:
            assert admin_repository is not None
            limits = await asyncio.to_thread(
                admin_repository.effective_limits,
                demo_owner(request), bool(getattr(request.state, "auth_user", None)),
                quota_defaults(),
            )
            if not await asyncio.to_thread(
                demo_store.consume_creation, demo_owner(request),
                limits["conversations"], limits["global_conversations"],
            ):
                raise HTTPException(
                    status_code=429, detail="Đã hết lượt tạo hội thoại demo hôm nay."
                )
        title = payload.title if payload and payload.title else DEFAULT_CONVERSATION_TITLE
        conversation = await conversation_store.create_conversation(title)
        if demo_store:
            await asyncio.to_thread(demo_store.assign, conversation["id"], demo_owner(request))
        return public_conversation(conversation)

    @application.get("/api/conversations/{conversation_id}/messages", tags=["conversations"])
    async def get_conversation_messages(
        conversation_id: str, request: Request
    ) -> list[dict[str, Any]]:
        require_demo_owner(request, conversation_id)
        conversation = await conversation_store.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")
        return await conversation_store.list_messages(conversation_id)

    @application.post("/api/files", tags=["documents"], status_code=201)
    async def upload_document(
        request: Request,
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),  # noqa: B008
    ) -> dict[str, Any]:
        owner_id = demo_owner(request) if demo_store else None
        if demo_store:
            owned_documents = await asyncio.to_thread(
                document_store.list_documents_for_owner, owner_id
            )
            owned_count = sum(1 for item in owned_documents if item["can_delete"])
            if owned_count >= app_settings.demo_max_documents_per_owner:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "Đã đạt giới hạn "
                        f"{app_settings.demo_max_documents_per_owner} tài liệu cho "
                        "tài khoản/trình duyệt này. "
                        "Hãy xóa tài liệu cũ rồi thử lại."
                    ),
                )
        try:
            filename = sanitize_filename(file.filename)
            contents = bytearray()
            while chunk := await file.read(64 * 1024):
                if len(contents) + len(chunk) > app_settings.max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"Tệp vượt giới hạn {app_settings.max_upload_bytes} byte. "
                            "Hãy chọn tệp nhỏ hơn."
                        ),
                    )
                contents.extend(chunk)
            extracted = await asyncio.to_thread(
                extract_document,
                filename,
                bytes(contents),
                file.content_type,
                run_ocr=False,
            )
            stored = await asyncio.to_thread(
                document_store.save_document, extracted, bytes(contents), owner_id=owner_id
            )
            await schedule_document_work(stored["id"], background_tasks)
            return stored
        except DocumentProcessingError as error:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from error
        finally:
            await file.close()

    @application.get("/api/files", tags=["documents"])
    async def list_documents(request: Request) -> list[dict[str, Any]]:
        if demo_store:
            return await asyncio.to_thread(
                document_store.list_documents_for_owner, demo_owner(request)
            )
        return await asyncio.to_thread(document_store.list_documents)

    @application.get("/api/files/{document_id}", tags=["documents"])
    async def get_document(document_id: str, request: Request) -> dict[str, Any]:
        if demo_store:
            document = await asyncio.to_thread(
                document_store.get_document_for_owner,
                document_id,
                demo_owner(request),
                include_pages=True,
            )
        else:
            document = await asyncio.to_thread(
                document_store.get_document, document_id, include_pages=True
            )
        if document is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
        content_parts = []
        for page in document.pop("pages", []):
            text = str(page.get("text", "")).strip()
            if text:
                page_number = page.get("page")
                content_parts.append(f"[Trang {page_number}]\n{text}" if page_number else text)
        content = "\n\n".join(content_parts)
        document["extracted_text"] = content[:MAX_DOCUMENT_PREVIEW_CHARS]
        document["preview_truncated"] = len(content) > MAX_DOCUMENT_PREVIEW_CHARS
        return document

    @application.post(
        "/api/files/{document_id}/index",
        tags=["documents"],
        status_code=202,
    )
    async def reindex_document(
        document_id: str,
        background_tasks: BackgroundTasks,
        request: Request,
    ) -> dict[str, str]:
        if demo_store:
            document = await asyncio.to_thread(
                document_store.get_document_for_owner, document_id, demo_owner(request)
            )
            owner = await asyncio.to_thread(document_store.get_document_owner, document_id)
            if document is None:
                raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
            if owner != demo_owner(request):
                raise HTTPException(status_code=403, detail="Tài liệu mẫu chỉ có thể xem.")
        else:
            document = await asyncio.to_thread(document_store.get_document, document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
        await asyncio.to_thread(document_store.set_rag_status, document_id, "pending")
        await schedule_document_work(document_id, background_tasks)
        return {"id": document_id, "rag_status": "pending"}

    @application.delete("/api/files/{document_id}", tags=["documents"], status_code=204)
    async def delete_document(document_id: str, request: Request) -> Response:
        if demo_store:
            document = await asyncio.to_thread(
                document_store.get_document_for_owner, document_id, demo_owner(request)
            )
            owner = await asyncio.to_thread(document_store.get_document_owner, document_id)
            if document is None:
                raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
            if owner != demo_owner(request):
                raise HTTPException(status_code=403, detail="Tài liệu mẫu chỉ có thể xem.")
        else:
            document = await asyncio.to_thread(document_store.get_document, document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
        try:
            await asyncio.to_thread(document_index.delete_document, document_id)
        except RagError as error:
            raise HTTPException(
                status_code=503,
                detail="Chưa xóa được mục lục tài liệu. Hãy thử lại.",
            ) from error
        deleted = await asyncio.to_thread(document_store.delete_document, document_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
        return Response(status_code=204)

    @application.get("/api/memories", tags=["memory"])
    async def list_memories() -> list[dict[str, Any]]:
        if demo_store:
            return []
        return await asyncio.to_thread(memory_store.list_memories)

    @application.post("/api/memories", tags=["memory"], status_code=201)
    async def create_memory(payload: MemoryPayload) -> dict[str, Any]:
        deny_public_demo()
        try:
            return await asyncio.to_thread(
                memory_store.upsert_memory, payload.key, payload.content, payload.category
            )
        except SensitiveMemoryError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @application.patch("/api/memories/{memory_id}", tags=["memory"])
    async def update_memory(memory_id: str, payload: MemoryPayload) -> dict[str, Any]:
        deny_public_demo()
        try:
            memory = await asyncio.to_thread(
                memory_store.update_memory,
                memory_id,
                payload.key,
                payload.content,
                payload.category,
            )
        except (sqlite3.IntegrityError, psycopg.IntegrityError) as error:
            raise HTTPException(
                status_code=409, detail="Đã có một ghi nhớ khác dùng mã này."
            ) from error
        except SensitiveMemoryError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        if memory is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy ghi nhớ.")
        return memory

    @application.delete("/api/memories/{memory_id}", tags=["memory"], status_code=204)
    async def delete_memory(memory_id: str) -> Response:
        deny_public_demo()
        if not await asyncio.to_thread(memory_store.delete_memory, memory_id):
            raise HTTPException(status_code=404, detail="Không tìm thấy ghi nhớ.")
        return Response(status_code=204)

    @application.patch("/api/conversations/{conversation_id}", tags=["conversations"])
    async def rename_conversation(
        conversation_id: str,
        payload: RenameConversationRequest,
        request: Request,
    ) -> dict[str, Any]:
        require_demo_owner(request, conversation_id)
        if not await conversation_store.rename_conversation(conversation_id, payload.title):
            raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")
        conversation = await conversation_store.get_conversation(conversation_id)
        assert conversation is not None
        return public_conversation(conversation)

    @application.delete(
        "/api/conversations/{conversation_id}",
        tags=["conversations"],
        status_code=204,
    )
    async def delete_conversation(conversation_id: str, request: Request) -> Response:
        require_demo_owner(request, conversation_id)
        conversation = await conversation_store.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")
        await agent.delete_conversation_checkpoint(
            str(conversation_store.database_path), conversation["thread_id"]
        )
        await browser_sessions.close(conversation["thread_id"])
        await asyncio.to_thread(action_store.reject_browser_thread, conversation["thread_id"])
        await conversation_store.delete_conversation(conversation_id)
        if demo_store:
            await asyncio.to_thread(demo_store.remove, conversation_id, demo_owner(request))
        return Response(status_code=204)

    @application.post("/api/chat/stream", tags=["chat"])
    async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        if payload.retry_last and payload.conversation_id is None:
            raise HTTPException(status_code=422, detail="Không có lượt chat để tạo lại.")
        if demo_store and payload.provider != "gemini":
            raise HTTPException(status_code=403, detail="Bản demo chỉ sử dụng Gemini.")
        if len(payload.message) > app_settings.max_input_chars:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Tin nhắn vượt giới hạn {app_settings.max_input_chars} ký tự. "
                    "Hãy rút gọn hoặc tăng MAX_INPUT_CHARS trong .env."
                ),
            )
        selected_model = payload.model if payload.provider == "gemini" else None
        if payload.provider == "gemini":
            selected_model = selected_model or app_settings.gemini_model
            allowed_models = {
                option["id"] for option in gemini_chat_model_options(app_settings.gemini_model)
            }
            if selected_model not in allowed_models:
                raise HTTPException(status_code=422, detail="Model Gemini không được hỗ trợ.")
        attached_documents: list[dict[str, Any]] = []
        direct_media_documents: list[dict[str, Any]] = []
        if payload.document_ids:
            owner_id = demo_owner(request) if demo_store else None
            for document_id in payload.document_ids:
                document = (
                    await asyncio.to_thread(
                        document_store.get_document_for_owner,
                        document_id,
                        owner_id,
                        include_pages=False,
                    )
                    if demo_store
                    else await asyncio.to_thread(
                        document_store.get_document, document_id, include_pages=False
                    )
                )
                if document is None:
                    raise HTTPException(status_code=404, detail="Không tìm thấy tệp đính kèm.")
                attached_documents.append(document)
            candidate_documents = [
                item for item in attached_documents
                if can_read_directly(item)
            ]
            if (
                payload.provider == "gemini"
                and len(candidate_documents) == len(attached_documents)
                and len(candidate_documents) <= MAX_DIRECT_ATTACHMENTS
                and sum(int(item.get("size_bytes") or 0) for item in candidate_documents)
                <= MAX_DIRECT_MEDIA_BYTES
            ):
                for item in candidate_documents:
                    contents = await asyncio.to_thread(
                        document_store.get_storage_bytes, item["id"]
                    )
                    if contents is None:
                        raise HTTPException(
                            status_code=404, detail="Không tìm thấy nội dung tệp đính kèm."
                        )
                    item["content"] = contents
                direct_media_documents = candidate_documents
        if demo_store and payload.conversation_id:
            require_demo_owner(request, payload.conversation_id)
        conversation = (
            await conversation_store.get_conversation(payload.conversation_id)
            if payload.conversation_id else None
        )
        if payload.conversation_id and conversation is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")
        previous_messages = (
            await conversation_store.list_messages(conversation["id"])
            if conversation else []
        )
        if payload.retry_last:
            if len(previous_messages) < 2:
                raise HTTPException(status_code=409, detail="Không tìm thấy lượt chat để tạo lại.")
            previous_user, previous_assistant = previous_messages[-2:]
            if (
                previous_user.get("role") != "user"
                or previous_user.get("status") != "complete"
                or previous_assistant.get("role") != "assistant"
                or previous_assistant.get("status") not in {"complete", "interrupted", "error"}
                or previous_user.get("content") != payload.message
            ):
                raise HTTPException(status_code=409, detail="Lượt chat cuối không thể tạo lại.")
        if demo_store:
            assert admin_repository is not None
            limits = await asyncio.to_thread(
                admin_repository.effective_limits,
                demo_owner(request), bool(getattr(request.state, "auth_user", None)),
                quota_defaults(),
            )
            quota_result = await asyncio.to_thread(
                demo_store.consume_chat_request,
                demo_owner(request), limits, payload.conversation_id is None,
            )
            if quota_result == "chat_limit":
                raise HTTPException(status_code=429, detail="Đã hết lượt chat demo hôm nay.")
            if quota_result == "conversation_limit":
                raise HTTPException(
                    status_code=429, detail="Đã hết lượt tạo hội thoại demo hôm nay."
                )
        if conversation is None:
            conversation = await conversation_store.create_conversation()
            if demo_store:
                await asyncio.to_thread(demo_store.assign, conversation["id"], demo_owner(request))
        if payload.retry_last:
            previous_user, previous_assistant = previous_messages[-2:]
            user_message_id = previous_user["id"]
            assistant_message_id = previous_assistant["id"]
            previous_messages = previous_messages[:-2]
            await conversation_store.finish_message(
                assistant_message_id, conversation["id"], "", "pending", sources=[]
            )
        else:
            await conversation_store.set_title_from_first_message(
                conversation["id"], conversation_title(payload.message)
            )
            user_message_id = await conversation_store.add_message(
                conversation["id"], "user", payload.message, "complete"
            )
            assistant_message_id = await conversation_store.add_message(
                conversation["id"], "assistant", "", "pending"
            )
        current_conversation = await conversation_store.get_conversation(conversation["id"])
        assert current_conversation is not None

        async def events() -> AsyncIterator[str]:
            answer = ""
            sources: list[dict[str, Any]] = []
            yield encode_sse(
                "ready",
                {
                    "status": "started",
                    "provider": payload.provider,
                    "conversation_id": conversation["id"],
                    "title": current_conversation["title"],
                },
            )
            try:
                if direct_media_documents:
                    yield encode_sse("route", {
                        "tools": [],
                        "plan": "Gemini đọc trực tiếp tệp đính kèm",
                        "source": "attachment",
                    })
                    yield encode_sse("tool", {
                        "name": "Gemini đọc tệp đính kèm", "status": "started"
                    })
                    api_key = (
                        app_settings.gemini_api_key.get_secret_value()
                        if app_settings.gemini_api_key else ""
                    )
                    if not api_key:
                        raise MissingGeminiAPIKeyError()
                    answer = await answer_from_media(
                        api_key=api_key,
                        model=selected_model or app_settings.gemini_model,
                        question=payload.message,
                        documents=direct_media_documents,
                        timeout_seconds=app_settings.llm_timeout_seconds,
                    )
                    sources = [{
                        "title": item["filename"],
                        "url": f"/api/files/{item['id']}",
                        "document_id": item["id"],
                        "attachment": True,
                        "snippet": "Đọc trực tiếp bởi Gemini",
                    } for item in direct_media_documents]
                    yield encode_sse("tool", {
                        "name": "Gemini đọc tệp đính kèm", "status": "completed"
                    })
                    yield encode_sse("token", {"text": answer})
                    yield encode_sse("sources", {"sources": sources})
                    await conversation_store.finish_message(
                        assistant_message_id,
                        conversation["id"],
                        answer,
                        "complete",
                        sources=sources,
                    )
                    yield encode_sse("done", {"status": "complete"})
                    return
                summary = conversation.get("summary", "")
                summary_through = conversation.get("summary_through_message_id")
                try:
                    summary, summary_through = await agent.summarize_history_if_needed(
                        payload.message,
                        app_settings,
                        payload.provider,
                        previous_messages,
                        existing_summary=summary,
                        summarized_through_message_id=summary_through,
                        model_name=selected_model,
                    )
                    if summary and summary_through:
                        await conversation_store.update_summary(
                            conversation["id"], summary, summary_through
                        )
                except Exception:
                    logger.exception(
                        "Could not update summary for conversation %s; "
                        "continuing with the bounded recent context",
                        conversation["id"],
                    )
                stream = agent.stream_conversation_response(
                    payload.message,
                    app_settings,
                    payload.provider,
                    thread_id=conversation["thread_id"],
                    database_path=str(conversation_store.database_path),
                    history=previous_messages,
                    user_message_id=user_message_id,
                    assistant_message_id=assistant_message_id,
                    summary=summary,
                    summarized_through_message_id=summary_through,
                    model_name=selected_model,
                    replace_last_turn=payload.retry_last,
                    allow_admin_mcp=is_admin_user(request),
                    selected_document_ids=(
                        [item["id"] for item in attached_documents]
                        if attached_documents else None
                    ),
                )
                document_scope = None
                if demo_store:
                    allowed_document_ids = await asyncio.to_thread(
                        document_store.list_document_ids_for_owner, demo_owner(request)
                    )
                    document_scope = set_document_access_scope(allowed_document_ids)
                try:
                    async for token in stream:
                        if isinstance(token, agent.AgentStreamEvent):
                            if token.event == "token":
                                answer += str(token.data.get("text", ""))
                            elif token.event == "sources":
                                sources = [
                                    source
                                    for source in token.data.get("sources", [])
                                    if isinstance(source, dict)
                                ]
                            yield encode_sse(token.event, token.data)
                        else:
                            answer += token
                            yield encode_sse("token", {"text": token})
                finally:
                    if document_scope is not None:
                        reset_document_access_scope(document_scope)
                await conversation_store.finish_message(
                    assistant_message_id,
                    conversation["id"],
                    answer,
                    "complete",
                    sources=sources,
                )
                yield encode_sse("done", {"status": "complete"})
            except asyncio.CancelledError:
                await asyncio.shield(
                    conversation_store.finish_message(
                        assistant_message_id,
                        conversation["id"],
                        answer,
                        "interrupted",
                        sources=sources,
                    )
                )
                logger.info("Chat generation cancelled by the client")
                raise
            except Exception as error:
                await conversation_store.finish_message(
                    assistant_message_id,
                    conversation["id"],
                    answer,
                    "error",
                    sources=sources,
                )
                code, message = public_error(error, payload.provider)
                if isinstance(error, MissingAPIKeyError) and payload.provider == "cloud":
                    logger.warning("Chat request rejected because OPENAI_API_KEY is missing")
                elif isinstance(error, MissingGeminiAPIKeyError):
                    logger.warning("Chat request rejected because GEMINI_API_KEY is missing")
                else:
                    logger.exception(
                        "Chat request via %s provider failed (%s)", payload.provider, code
                    )
                yield encode_sse("error", {"code": code, "message": message})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    return application


app = create_app()
