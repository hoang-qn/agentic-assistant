"""Validated document extraction, private file storage, and agent read access."""

from __future__ import annotations

import asyncio
import io
import json
import re
import sqlite3
import uuid
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from docx import Document as DocxDocument
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader

MAX_PDF_PAGES = 500
MAX_EXTRACTED_CHARS = 200_000
MAX_DOCX_MEMBERS = 5_000
MAX_DOCX_UNCOMPRESSED_BYTES = 50_000_000
MAX_DOCX_COMPRESSION_RATIO = 200
MAX_DOCUMENT_PREVIEW_CHARS = 20_000
READ_DOCUMENT_MAX_CHARS = 16_000
READ_DOCUMENT_DEFAULT_CHARS = 8_000
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_STORAGE_NAME = re.compile(r"^[0-9a-f]{32}\.(?:pdf|docx|txt|md)$")
_DOCUMENT_ACCESS_SCOPE: ContextVar[frozenset[str] | None] = ContextVar(
    "document_access_scope", default=None
)


def set_document_access_scope(document_ids: set[str] | frozenset[str]) -> Token:
    """Limit document tools in the current request to explicitly accessible IDs."""

    return _DOCUMENT_ACCESS_SCOPE.set(frozenset(document_ids))


def reset_document_access_scope(token: Token) -> None:
    _DOCUMENT_ACCESS_SCOPE.reset(token)


def filter_accessible_documents(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply the request's document scope; None means unrestricted non-demo mode."""

    allowed_ids = _DOCUMENT_ACCESS_SCOPE.get()
    if allowed_ids is None:
        return documents
    return [document for document in documents if document.get("id") in allowed_ids]


def document_is_accessible(document_id: str) -> bool:
    allowed_ids = _DOCUMENT_ACCESS_SCOPE.get()
    return allowed_ids is None or document_id in allowed_ids


class DocumentProcessingError(ValueError):
    """A safe validation/extraction failure suitable for an API response."""

    def __init__(self, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sanitize_filename(filename: str | None) -> str:
    """Keep a display name while removing path components and control characters."""

    if not isinstance(filename, str) or not filename.strip():
        raise DocumentProcessingError("file_name_missing", "Chọn một tệp có tên hợp lệ.")
    leaf = filename.replace("\\", "/").split("/")[-1]
    leaf = "".join(
        character for character in leaf if ord(character) >= 32 and ord(character) != 127
    )
    leaf = leaf.strip().strip(".")[:255]
    if not leaf or Path(leaf).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise DocumentProcessingError(
            "unsupported_file_type", "Chỉ hỗ trợ tệp PDF, DOCX, TXT hoặc Markdown."
        )
    return leaf


def _media_type_for_extension(extension: str) -> str:
    return {
        ".pdf": "application/pdf",
        ".docx": DOCX_MEDIA_TYPE,
        ".txt": "text/plain",
        ".md": "text/markdown",
    }[extension]


def _validate_declared_media_type(extension: str, declared: str | None) -> None:
    media_type = (declared or "").split(";", 1)[0].strip().lower()
    if media_type in {"", "application/octet-stream", "binary/octet-stream"}:
        return
    accepted = {
        ".pdf": {"application/pdf", "application/x-pdf"},
        ".docx": {DOCX_MEDIA_TYPE, "application/zip"},
        ".txt": {"text/plain"},
        ".md": {"text/markdown", "text/x-markdown", "text/plain"},
    }[extension]
    if media_type not in accepted:
        raise DocumentProcessingError(
            "mime_type_mismatch", "Loại MIME của tệp không khớp với phần mở rộng."
        )


def _normalize_text(value: str) -> str:
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    lines = [" ".join(line.split()) for line in value.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _limit_pages(
    pages: list[dict[str, Any]], *, page_count: int | None
) -> tuple[list[dict[str, Any]], bool]:
    limited: list[dict[str, Any]] = []
    remaining = MAX_EXTRACTED_CHARS
    truncated = False
    for page in pages:
        text = _normalize_text(str(page.get("text", "")))
        if len(text) > remaining:
            text = text[:remaining].rstrip()
            truncated = True
        limited.append({"page": page.get("page"), "text": text})
        remaining -= len(text)
        if remaining <= 0:
            truncated = truncated or remaining < 0
            break
    if page_count is not None and len(limited) < page_count:
        truncated = True
    return limited, truncated


def _extract_pdf(data: bytes) -> tuple[list[dict[str, Any]], int | None, bool]:
    if not data.startswith(b"%PDF-"):
        raise DocumentProcessingError(
            "mime_type_mismatch", "Nội dung tệp không phải là PDF hợp lệ."
        )
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            raise DocumentProcessingError(
                "pdf_encrypted", "PDF có mật khẩu chưa được hỗ trợ. Hãy tải bản không khóa."
            )
        page_count = len(reader.pages)
        if page_count == 0:
            raise DocumentProcessingError("document_empty", "PDF không có trang nội dung.")
        if page_count > MAX_PDF_PAGES:
            raise DocumentProcessingError(
                "pdf_page_limit", f"PDF vượt giới hạn {MAX_PDF_PAGES} trang."
            )
        pages = [
            {"page": page_number, "text": page.extract_text() or ""}
            for page_number, page in enumerate(reader.pages, start=1)
        ]
    except DocumentProcessingError:
        raise
    except Exception as error:
        raise DocumentProcessingError(
            "pdf_parse_failed", "Không đọc được cấu trúc PDF này."
        ) from error
    pages, truncated = _limit_pages(pages, page_count=page_count)
    if not any(page["text"] for page in pages):
        raise DocumentProcessingError(
            "pdf_no_text", "PDF không có lớp văn bản đọc được; tệp scan cần OCR."
        )
    return pages, page_count, truncated


def _validate_docx_archive(data: bytes) -> None:
    if not data.startswith(b"PK\x03\x04"):
        raise DocumentProcessingError(
            "mime_type_mismatch", "Nội dung tệp không phải là DOCX hợp lệ."
        )
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            if len(members) > MAX_DOCX_MEMBERS:
                raise DocumentProcessingError(
                    "docx_member_limit", "DOCX có quá nhiều thành phần để xử lý an toàn."
                )
            names = {member.filename for member in members}
            if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                raise DocumentProcessingError(
                    "mime_type_mismatch", "Tệp ZIP không chứa cấu trúc tài liệu DOCX."
                )
            uncompressed_size = 0
            for member in members:
                path = PurePosixPath(member.filename)
                if path.is_absolute() or ".." in path.parts:
                    raise DocumentProcessingError(
                        "docx_invalid_archive", "DOCX chứa đường dẫn thành phần không hợp lệ."
                    )
                uncompressed_size += member.file_size
                if member.file_size > max(1, member.compress_size) * MAX_DOCX_COMPRESSION_RATIO:
                    raise DocumentProcessingError(
                        "docx_compression_limit", "DOCX có nội dung nén vượt giới hạn an toàn."
                    )
            if uncompressed_size > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise DocumentProcessingError(
                    "docx_size_limit", "DOCX giải nén vượt giới hạn xử lý an toàn."
                )
    except DocumentProcessingError:
        raise
    except (OSError, zipfile.BadZipFile) as error:
        raise DocumentProcessingError(
            "docx_parse_failed", "Không đọc được tệp DOCX này."
        ) from error


def _extract_docx(data: bytes) -> tuple[list[dict[str, Any]], int | None, bool]:
    _validate_docx_archive(data)
    try:
        document = DocxDocument(io.BytesIO(data))
        parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [" ".join(cell.text.split()) for cell in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
    except Exception as error:
        raise DocumentProcessingError(
            "docx_parse_failed", "Không đọc được tệp DOCX này."
        ) from error
    text = _normalize_text("\n".join(parts))
    pages, truncated = _limit_pages([{"page": None, "text": text}], page_count=None)
    if not text:
        raise DocumentProcessingError("document_empty", "Tài liệu DOCX không có văn bản đọc được.")
    return pages, None, truncated


def _extract_plain_text(data: bytes) -> tuple[list[dict[str, Any]], int | None, bool]:
    binary_signatures = (
        b"%PDF-",
        b"PK\x03\x04",
        b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",
        b"\x89PNG\r\n\x1a\n",
        b"\xff\xd8\xff",
        b"GIF87a",
        b"GIF89a",
        b"\x1f\x8b\x08",
    )
    if data.startswith(binary_signatures):
        raise DocumentProcessingError(
            "mime_type_mismatch",
            "Nội dung tệp có chữ ký của định dạng nhị phân, không phải TXT/MD.",
        )
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DocumentProcessingError(
            "text_encoding_unsupported", "TXT/MD cần được lưu dưới dạng UTF-8."
        ) from error
    if "\x00" in text or _CONTROL_CHARACTERS.search(text):
        raise DocumentProcessingError(
            "mime_type_mismatch", "Tệp văn bản có dấu hiệu chứa dữ liệu nhị phân."
        )
    text = _normalize_text(text)
    if not text:
        raise DocumentProcessingError("document_empty", "Tài liệu không có nội dung văn bản.")
    pages, truncated = _limit_pages([{"page": None, "text": text}], page_count=None)
    return pages, None, truncated


def extract_document(
    filename: str,
    data: bytes,
    declared_media_type: str | None = None,
) -> dict[str, Any]:
    """Validate extension and bytes, then extract bounded text with page metadata."""

    safe_filename = sanitize_filename(filename)
    extension = Path(safe_filename).suffix.lower()
    if not data:
        raise DocumentProcessingError("document_empty", "Tệp tải lên rỗng.")
    _validate_declared_media_type(extension, declared_media_type)
    if extension == ".pdf":
        pages, page_count, truncated = _extract_pdf(data)
    elif extension == ".docx":
        pages, page_count, truncated = _extract_docx(data)
    else:
        pages, page_count, truncated = _extract_plain_text(data)
    return {
        "filename": safe_filename,
        "extension": extension,
        "media_type": _media_type_for_extension(extension),
        "size_bytes": len(data),
        "page_count": page_count,
        "pages": pages,
        "truncated": truncated,
    }


class DocumentRepository:
    """Persist document metadata/text in SQLite and originals under random internal names."""

    def __init__(self, database_path: str, upload_dir: str) -> None:
        database = Path(database_path).expanduser()
        if not database.is_absolute():
            database = Path(__file__).resolve().parent.parent / database
        uploads = Path(upload_dir).expanduser()
        if not uploads.is_absolute():
            uploads = Path(__file__).resolve().parent.parent / uploads
        self.database_path = database.resolve()
        self.upload_dir = uploads.resolve()

    def _connect(self) -> sqlite3.Connection:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    storage_name TEXT NOT NULL UNIQUE,
                    extension TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL CHECK (size_bytes > 0),
                    status TEXT NOT NULL CHECK (status IN ('ready')),
                    rag_status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (rag_status IN ('pending', 'indexing', 'indexed', 'error')),
                    rag_error TEXT,
                    rag_indexed_at TEXT,
                    page_count INTEGER,
                    pages_json TEXT NOT NULL,
                    truncated INTEGER NOT NULL DEFAULT 0 CHECK (truncated IN (0, 1)),
                    owner_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "rag_status" not in columns:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN rag_status TEXT NOT NULL DEFAULT 'pending'"
                )
            if "rag_error" not in columns:
                connection.execute("ALTER TABLE documents ADD COLUMN rag_error TEXT")
            if "rag_indexed_at" not in columns:
                connection.execute("ALTER TABLE documents ADD COLUMN rag_indexed_at TEXT")
            if "owner_id" not in columns:
                connection.execute("ALTER TABLE documents ADD COLUMN owner_id TEXT")
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_created ON documents(created_at DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_rag_status "
                "ON documents(rag_status, created_at DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_owner "
                "ON documents(owner_id, created_at DESC)"
            )

    @staticmethod
    def _public_row(row: sqlite3.Row, *, include_pages: bool) -> dict[str, Any]:
        document = {
            "id": row["id"],
            "filename": row["filename"],
            "extension": row["extension"],
            "media_type": row["media_type"],
            "size_bytes": row["size_bytes"],
            "status": row["status"],
            "rag_status": row["rag_status"] if "rag_status" in row.keys() else "pending",
            "rag_error": row["rag_error"] if "rag_error" in row.keys() else None,
            "rag_indexed_at": row["rag_indexed_at"] if "rag_indexed_at" in row.keys() else None,
            "page_count": row["page_count"],
            "truncated": bool(row["truncated"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        if include_pages:
            try:
                pages = json.loads(row["pages_json"])
            except (TypeError, json.JSONDecodeError):
                pages = []
            document["pages"] = pages if isinstance(pages, list) else []
        return document

    def save_document(
        self, extracted: dict[str, Any], data: bytes, *, owner_id: str | None = None
    ) -> dict[str, Any]:
        self.initialize()
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        document_id = uuid.uuid4().hex
        storage_name = f"{document_id}{extracted['extension']}"
        final_path = self.upload_dir / storage_name
        temporary_path = self.upload_dir / f".{document_id}.upload"
        timestamp = utc_now()
        try:
            with temporary_path.open("xb") as file:
                file.write(data)
            temporary_path.replace(final_path)
            with self._connection() as connection:
                connection.execute(
                    """INSERT INTO documents
                    (id, filename, storage_name, extension, media_type, size_bytes, status,
                     page_count, pages_json, truncated, owner_id, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'ready', ?, ?, ?, ?, ?, ?)""",
                    (
                        document_id,
                        extracted["filename"],
                        storage_name,
                        extracted["extension"],
                        extracted["media_type"],
                        extracted["size_bytes"],
                        extracted["page_count"],
                        json.dumps(extracted["pages"], ensure_ascii=False, separators=(",", ":")),
                        int(extracted["truncated"]),
                        owner_id,
                        timestamp,
                        timestamp,
                    ),
                )
        except Exception:
            temporary_path.unlink(missing_ok=True)
            final_path.unlink(missing_ok=True)
            raise
        document = self.get_document(document_id, include_pages=False)
        assert document is not None
        return document

    def save_document_if_filename_missing(
        self, extracted: dict[str, Any], data: bytes
    ) -> dict[str, Any]:
        """Atomically create one shared seed document, even during concurrent startup."""

        self.initialize()
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        document_id = uuid.uuid4().hex
        storage_name = f"{document_id}{extracted['extension']}"
        final_path = self.upload_dir / storage_name
        temporary_path = self.upload_dir / f".{document_id}.upload"
        timestamp = utc_now()
        created = False
        try:
            with self._connection() as connection:
                # Serialize the check-and-insert across app workers sharing SQLite.
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM documents WHERE filename = ? ORDER BY created_at, id LIMIT 1",
                    (extracted["filename"],),
                ).fetchone()
                if row is not None:
                    return self._public_row(row, include_pages=False)
                with temporary_path.open("xb") as file:
                    file.write(data)
                temporary_path.replace(final_path)
                connection.execute(
                    """INSERT INTO documents
                    (id, filename, storage_name, extension, media_type, size_bytes, status,
                     page_count, pages_json, truncated, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'ready', ?, ?, ?, ?, ?)""",
                    (
                        document_id,
                        extracted["filename"],
                        storage_name,
                        extracted["extension"],
                        extracted["media_type"],
                        extracted["size_bytes"],
                        extracted["page_count"],
                        json.dumps(extracted["pages"], ensure_ascii=False, separators=(",", ":")),
                        int(extracted["truncated"]),
                        timestamp,
                        timestamp,
                    ),
                )
                created = True
        except Exception:
            temporary_path.unlink(missing_ok=True)
            final_path.unlink(missing_ok=True)
            raise
        if created:
            document = self.get_document(document_id, include_pages=False)
            assert document is not None
            return document
        raise RuntimeError("Seed document creation ended without a stored document.")

    def list_documents(self) -> list[dict[str, Any]]:
        self.initialize()
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM documents ORDER BY created_at DESC, id DESC"
            ).fetchall()
        return [self._public_row(row, include_pages=False) for row in rows]

    def list_documents_for_owner(self, owner_id: str) -> list[dict[str, Any]]:
        """List shared demo samples and documents owned by this visitor/account."""

        self.initialize()
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM documents WHERE owner_id IS NULL OR owner_id = ? "
                "ORDER BY created_at DESC, id DESC",
                (owner_id,),
            ).fetchall()
        documents = []
        for row in rows:
            document = self._public_row(row, include_pages=False)
            document["can_delete"] = row["owner_id"] == owner_id
            documents.append(document)
        return documents

    def list_document_ids_for_owner(self, owner_id: str) -> set[str]:
        self.initialize()
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id FROM documents WHERE owner_id IS NULL OR owner_id = ?",
                (owner_id,),
            ).fetchall()
        return {row["id"] for row in rows}

    def get_document_for_owner(
        self, document_id: str, owner_id: str, *, include_pages: bool = True
    ) -> dict[str, Any] | None:
        self.initialize()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ? AND (owner_id IS NULL OR owner_id = ?)",
                (document_id, owner_id),
            ).fetchone()
        return self._public_row(row, include_pages=include_pages) if row else None

    def get_document_owner(self, document_id: str) -> str | None:
        self.initialize()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT owner_id FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return row["owner_id"] if row else None

    def get_document(
        self, document_id: str, *, include_pages: bool = True
    ) -> dict[str, Any] | None:
        self.initialize()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return self._public_row(row, include_pages=include_pages) if row else None

    def get_storage_path(self, document_id: str) -> Path | None:
        self.initialize()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT storage_name FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        if row is None or not _STORAGE_NAME.fullmatch(row["storage_name"]):
            return None
        return self.upload_dir / row["storage_name"]

    def set_rag_status(
        self,
        document_id: str,
        status: str,
        *,
        error: str | None = None,
    ) -> bool:
        if status not in {"pending", "indexing", "indexed", "error"}:
            raise ValueError("Invalid document indexing status.")
        indexed_at = utc_now() if status == "indexed" else None
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE documents SET rag_status = ?, rag_error = ?, rag_indexed_at = ?, "
                "updated_at = ? WHERE id = ?",
                (status, error, indexed_at, utc_now(), document_id),
            )
        return cursor.rowcount > 0

    def list_documents_by_rag_status(self, statuses: tuple[str, ...]) -> list[dict[str, Any]]:
        allowed = {"pending", "indexing", "indexed", "error"}
        if not statuses or any(status not in allowed for status in statuses):
            raise ValueError("Invalid document indexing status filter.")
        placeholders = ",".join("?" for _ in statuses)
        with self._connection() as connection:
            rows = connection.execute(
                f"SELECT * FROM documents WHERE rag_status IN ({placeholders}) "
                "ORDER BY created_at DESC, id DESC",
                statuses,
            ).fetchall()
        return [self._public_row(row, include_pages=False) for row in rows]

    def delete_document(self, document_id: str) -> bool:
        self.initialize()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT storage_name FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if row is None:
                return False
            storage_name = row["storage_name"]
            connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        if _STORAGE_NAME.fullmatch(storage_name):
            (self.upload_dir / storage_name).unlink(missing_ok=True)
        return True


class ReadDocumentArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_id: str = Field(min_length=32, max_length=32, description="ID from the document list")
    max_chars: int = Field(
        default=READ_DOCUMENT_DEFAULT_CHARS,
        ge=100,
        le=READ_DOCUMENT_MAX_CHARS,
        description="Maximum extracted text returned to the model",
    )


def build_document_read_result(
    document: dict[str, Any] | None, *, max_chars: int
) -> dict[str, Any]:
    if document is None:
        return {
            "ok": False,
            "error": {"code": "document_not_found", "message": "The document was not found."},
        }
    if document.get("status") != "ready":
        return {
            "ok": False,
            "error": {
                "code": "document_not_ready",
                "message": "The document is not ready to read.",
            },
        }
    sections = []
    for page in document.get("pages", []):
        text = str(page.get("text", "")).strip()
        if not text:
            continue
        page_number = page.get("page")
        sections.append(f"[Trang {page_number}]\n{text}" if page_number else text)
    content = "\n\n".join(sections)
    excerpt = content[:max_chars]
    return {
        "ok": True,
        "document_id": document["id"],
        "filename": document["filename"],
        "page_count": document["page_count"],
        "content": excerpt,
        "truncated": bool(document.get("truncated")) or len(content) > max_chars,
    }


@tool(args_schema=ReadDocumentArguments)
async def read_uploaded_document(
    document_id: str, max_chars: int = READ_DOCUMENT_DEFAULT_CHARS
) -> str:
    """Read an uploaded PDF, DOCX, TXT, or Markdown document by its document ID."""

    from app.config import get_settings

    settings = get_settings()
    repository = DocumentRepository(settings.database_path, settings.upload_dir)
    try:
        if not document_is_accessible(document_id):
            return json.dumps(
                {
                    "ok": False,
                    "error": {
                        "code": "document_not_found",
                        "message": "The document could not be found.",
                    },
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        document = await asyncio.to_thread(
            repository.get_document, document_id, include_pages=True
        )
        result = build_document_read_result(document, max_chars=max_chars)
    except Exception:
        result = {
            "ok": False,
            "error": {"code": "document_read_failed", "message": "The document could not be read."},
        }
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


@tool
async def list_uploaded_documents() -> str:
    """List the current user's uploaded files with their display number and indexing status."""

    from app.config import get_settings

    settings = get_settings()
    repository = DocumentRepository(settings.database_path, settings.upload_dir)
    documents = filter_accessible_documents(
        await asyncio.to_thread(repository.list_documents)
    )
    result = {
        "ok": True,
        "count": len(documents),
        "documents": [
            {
                "document_number": index,
                "filename": item.get("filename", ""),
                "status": item.get("status", ""),
                "indexing_status": item.get("rag_status", ""),
            }
            for index, item in enumerate(documents, start=1)
        ],
    }
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
