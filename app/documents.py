"""Validated document extraction, private file storage, and agent read access."""

from __future__ import annotations

import asyncio
import difflib
import io
import json
import logging
import os
import re
import sqlite3
import threading
import unicodedata
import uuid
import warnings
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import psycopg
from docx import Document as DocxDocument
from langchain_core.tools import tool
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pypdf import PdfReader

from app.gcp_api import GCSObjectStore

register_heif_opener(thumbnails=False)

MAX_PDF_PAGES = 500
MAX_EXTRACTED_CHARS = 200_000
MAX_DOCX_MEMBERS = 5_000
MAX_DOCX_UNCOMPRESSED_BYTES = 50_000_000
MAX_DOCX_COMPRESSION_RATIO = 200
MAX_DOCUMENT_PREVIEW_CHARS = 20_000
READ_DOCUMENT_MAX_CHARS = 16_000
READ_DOCUMENT_DEFAULT_CHARS = 8_000
MAX_OCR_PDF_PAGES = 15
MAX_OCR_IMAGE_PIXELS = 40_000_000
MAX_OCR_IMAGE_EDGE = 3_000
OCR_PAGE_TIMEOUT_SECONDS = 12
logger = logging.getLogger(__name__)
_PADDLE_OCR = None
_PADDLE_OCR_LOCK = threading.Lock()
ALLOWED_EXTENSIONS = {
    ".pdf", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg", ".webp",
    ".tif", ".tiff", ".bmp", ".heic", ".heif",
}
DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_STORAGE_NAME = re.compile(
    r"^[0-9a-f]{32}\.(?:pdf|docx|txt|md|png|jpe?g|webp|tiff?|bmp|heic|heif)$"
)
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


class _DocumentPostgresConnection:
    """Keep DocumentRepository's SQLite-style placeholders on PostgreSQL."""

    def __init__(self, url: str) -> None:
        self.raw = psycopg.connect(url, row_factory=dict_row, connect_timeout=10)

    def execute(self, query: str, params: Any = None) -> Any:
        return self.raw.execute(query.replace("?", "%s"), params)

    def commit(self) -> None:
        self.raw.commit()

    def rollback(self) -> None:
        self.raw.rollback()

    def close(self) -> None:
        self.raw.close()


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
            "unsupported_file_type",
            "Chỉ hỗ trợ PDF, DOCX, TXT, Markdown và ảnh PNG, JPG, WEBP, TIFF, BMP, "
            "HEIC hoặc HEIF.",
        )
    return leaf


def _media_type_for_extension(extension: str) -> str:
    return {
        ".pdf": "application/pdf",
        ".docx": DOCX_MEDIA_TYPE,
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
        ".bmp": "image/bmp",
        ".heic": "image/heic",
        ".heif": "image/heif",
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
        ".png": {"image/png"},
        ".jpg": {"image/jpeg"},
        ".jpeg": {"image/jpeg"},
        ".webp": {"image/webp"},
        ".tif": {"image/tiff"},
        ".tiff": {"image/tiff"},
        ".bmp": {"image/bmp"},
        ".heic": {"image/heic", "image/heif"},
        ".heif": {"image/heif", "image/heic"},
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


def _ocr_with_tesseract(image: Image.Image) -> str:
    """Extract Vietnamese and English text with the lightweight local OCR engine."""

    try:
        import pytesseract
        from pytesseract import TesseractError, TesseractNotFoundError
    except ImportError as error:
        raise DocumentProcessingError(
            "ocr_unavailable", "Ứng dụng chưa cài thư viện OCR cần thiết."
        ) from error

    try:
        text = pytesseract.image_to_string(
            image,
            lang="vie+eng",
            config="--psm 3",
            timeout=OCR_PAGE_TIMEOUT_SECONDS,
        )
    except TesseractNotFoundError as error:
        raise DocumentProcessingError(
            "ocr_unavailable", "Máy chủ chưa cài OCR. Hãy báo quản trị viên kiểm tra cấu hình."
        ) from error
    except RuntimeError as error:
        raise DocumentProcessingError(
            "ocr_timeout", "OCR mất quá nhiều thời gian. Hãy thử ảnh rõ hơn hoặc tài liệu ngắn hơn."
        ) from error
    except TesseractError as error:
        detail = str(error).lower()
        if "failed loading language" in detail or "traineddata" in detail:
            message = "Máy chủ thiếu gói ngôn ngữ OCR tiếng Việt hoặc tiếng Anh."
            code = "ocr_language_unavailable"
        else:
            message = "Không thể nhận dạng chữ trong ảnh này. Hãy thử ảnh rõ hơn."
            code = "ocr_failed"
        raise DocumentProcessingError(code, message) from error
    return text


def _paddle_ocr_pipeline():
    """Load and reuse one CPU PaddleOCR pipeline per application process."""

    global _PADDLE_OCR
    if _PADDLE_OCR is not None:
        return _PADDLE_OCR
    with _PADDLE_OCR_LOCK:
        if _PADDLE_OCR is None:
            os.environ.setdefault("PADDLE_PDX_CACHE_HOME", "/tmp/paddlex")
            try:
                from paddleocr import PaddleOCR
            except ImportError as error:
                raise DocumentProcessingError(
                    "paddle_ocr_unavailable",
                    "PaddleOCR chưa được cài trên máy chủ. Hãy dùng OCR_ENGINE=tesseract "
                    "hoặc cài extra paddle-ocr.",
                ) from error
            try:
                _PADDLE_OCR = PaddleOCR(
                    lang="vi",
                    text_detection_model_name="PP-OCRv6_tiny_det",
                    text_recognition_model_name="PP-OCRv6_tiny_rec",
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                    device="cpu",
                    engine="paddle",
                )
            except Exception as error:
                raise DocumentProcessingError(
                    "paddle_ocr_unavailable",
                    "Không khởi tạo được PaddleOCR. Hãy kiểm tra gói PaddlePaddle "
                    "và kết nối tải model.",
                ) from error
    return _PADDLE_OCR


def _ocr_with_paddle(image: Image.Image) -> str:
    """Run Vietnamese PP-OCRv6 tiny on a bounded PIL image."""

    try:
        import numpy as np

        pipeline = _paddle_ocr_pipeline()
        # Serialize inference because this pipeline is shared across requests.
        with _PADDLE_OCR_LOCK:
            results = pipeline.predict(np.asarray(image.convert("RGB")))
        recognized: list[str] = []
        for result in results or []:
            payload = getattr(result, "json", None)
            if callable(payload):
                payload = payload()
            if not isinstance(payload, dict):
                continue
            values = payload.get("res", payload).get("rec_texts", [])
            if isinstance(values, list):
                recognized.extend(str(value) for value in values if value)
        return "\n".join(recognized)
    except DocumentProcessingError:
        raise
    except Exception as error:
        raise DocumentProcessingError(
            "paddle_ocr_failed", "PaddleOCR không xử lý được ảnh này. Hãy thử ảnh rõ và thẳng hơn."
        ) from error


def _ocr_image(image: Image.Image) -> str:
    """Use configured OCR, preferring PaddleOCR when available in auto mode."""

    from app.config import get_settings

    engine = get_settings().ocr_engine
    if engine == "tesseract":
        return _ocr_with_tesseract(image)
    if engine == "paddle":
        return _ocr_with_paddle(image)
    try:
        return _ocr_with_paddle(image)
    except DocumentProcessingError as error:
        logger.warning("PaddleOCR unavailable; falling back to Tesseract: %s", error.code)
        return _ocr_with_tesseract(image)


def _prepare_ocr_image(image: Image.Image) -> Image.Image:
    """Normalize orientation, color, and dimensions before OCR inference."""

    width, height = image.size
    if width <= 0 or height <= 0 or width * height > MAX_OCR_IMAGE_PIXELS:
        raise DocumentProcessingError(
            "image_pixel_limit", "Ảnh vượt giới hạn xử lý OCR an toàn (40 megapixel)."
        )
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((MAX_OCR_IMAGE_EDGE, MAX_OCR_IMAGE_EDGE), Image.Resampling.LANCZOS)
    return image


def _render_pdf_page_for_ocr(data: bytes, page_index: int) -> Image.Image:
    """Render a single scanned PDF page without writing it to disk."""

    pdf = None
    page = None
    bitmap = None
    try:
        import pypdfium2

        pdf = pypdfium2.PdfDocument(data)
        page = pdf[page_index]
        width, height = page.get_size()
        if width <= 0 or height <= 0:
            raise ValueError("PDF page has invalid dimensions")
        scale = min(2.0, MAX_OCR_IMAGE_EDGE / max(width, height))
        bitmap = page.render(scale=scale)
        return bitmap.to_pil().copy().convert("RGB")
    except Exception as error:
        raise DocumentProcessingError(
            "pdf_ocr_render_failed", "Không thể chuyển trang PDF scan thành ảnh để OCR."
        ) from error
    finally:
        if bitmap is not None:
            bitmap.close()
        if page is not None:
            page.close()
        if pdf is not None:
            pdf.close()


def _pdf_page_has_images(page: Any) -> bool:
    """Check whether a PDF page contains raster images that may include text."""

    try:
        return bool(page.images)
    except Exception:
        # Prefer OCR when image inspection fails; otherwise mixed scan text could be lost.
        logger.debug("Could not inspect PDF page images; attempting OCR conservatively")
        return True


def _normalized_ocr_line(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"[^\W_]+", value))


def _merge_ocr_text(extracted_text: str, ocr_text: str) -> str:
    """Append OCR-only lines while suppressing lines already present in PDF text."""

    source_lines = [line.strip() for line in extracted_text.splitlines() if line.strip()]
    normalized_source = [_normalized_ocr_line(line) for line in source_lines]
    normalized_source = [line for line in normalized_source if line]
    source_text = f" {' '.join(normalized_source)} "
    additions: list[str] = []
    for line in ocr_text.splitlines():
        line = line.strip()
        normalized = _normalized_ocr_line(line)
        if not normalized or f" {normalized} " in source_text:
            continue
        if len(normalized) >= 12 and any(
            difflib.SequenceMatcher(None, normalized, source).ratio() >= 0.92
            for source in normalized_source
            if len(source) >= 12
        ):
            continue
        additions.append(line)
    if not additions:
        return extracted_text
    return "\n".join(part for part in (extracted_text.strip(), "\n".join(additions)) if part)


def _extract_pdf(
    data: bytes, *, run_ocr: bool = True
) -> tuple[list[dict[str, Any]], int, bool, bool]:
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
        pages = []
        ocr_pages = 0
        truncated_by_ocr_limit = False
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            has_extractable_text = bool(_normalize_text(text))
            needs_ocr = not has_extractable_text or _pdf_page_has_images(page)
            if needs_ocr and run_ocr:
                if ocr_pages < MAX_OCR_PDF_PAGES:
                    ocr_pages += 1
                    try:
                        image = _render_pdf_page_for_ocr(data, page_number - 1)
                        recognized_text = _ocr_image(image)
                        text = (
                            _merge_ocr_text(text, recognized_text)
                            if has_extractable_text
                            else recognized_text
                        )
                    except DocumentProcessingError:
                        if not has_extractable_text:
                            raise
                        truncated_by_ocr_limit = True
                        logger.exception(
                            "OCR failed for a PDF page with selectable text; keeping extracted text"
                        )
                else:
                    truncated_by_ocr_limit = True
            pages.append({"page": page_number, "text": text})
    except DocumentProcessingError:
        raise
    except Exception as error:
        raise DocumentProcessingError(
            "pdf_parse_failed", "Không đọc được cấu trúc PDF này."
        ) from error
    pages, truncated = _limit_pages(pages, page_count=page_count)
    truncated = truncated or truncated_by_ocr_limit
    if run_ocr and not any(page["text"] for page in pages):
        raise DocumentProcessingError(
            "pdf_no_text", "OCR không nhận dạng được chữ trong PDF. Hãy thử bản rõ nét hơn."
        )
    return pages, page_count, truncated, ocr_pages > 0


def _extract_image(
    data: bytes, *, run_ocr: bool = True
) -> tuple[list[dict[str, Any]], int, bool, bool]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as source:
                image = _prepare_ocr_image(source)
                text = _ocr_image(image) if run_ocr else ""
    except DocumentProcessingError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise DocumentProcessingError(
            "image_parse_failed",
            "Không đọc được ảnh. Hãy tải PNG, JPG, WEBP, TIFF, BMP, HEIC hoặc HEIF "
            "hợp lệ.",
        ) from error
    except Image.DecompressionBombWarning as error:
        raise DocumentProcessingError(
            "image_pixel_limit", "Ảnh vượt giới hạn xử lý OCR an toàn."
        ) from error
    pages, truncated = _limit_pages([{"page": 1, "text": text}], page_count=1)
    if run_ocr and not pages[0]["text"]:
        raise DocumentProcessingError(
            "image_no_text", "Không tìm thấy chữ trong ảnh. Hãy thử ảnh rõ hơn hoặc thẳng hơn."
        )
    return pages, 1, truncated, True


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
        b"RIFF",  # Covers WebP; image uploads are processed through the image decoder.
        b"BM",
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
    *,
    run_ocr: bool = True,
) -> dict[str, Any]:
    """Validate extension and bytes, then extract bounded text with page metadata."""

    safe_filename = sanitize_filename(filename)
    extension = Path(safe_filename).suffix.lower()
    if not data:
        raise DocumentProcessingError("document_empty", "Tệp tải lên rỗng.")
    _validate_declared_media_type(extension, declared_media_type)
    ocr_used = False
    if extension == ".pdf":
        pages, page_count, truncated, ocr_used = _extract_pdf(data, run_ocr=run_ocr)
    elif extension in {
        ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".heic", ".heif"
    }:
        pages, page_count, truncated, ocr_used = _extract_image(data, run_ocr=run_ocr)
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
        "ocr_used": ocr_used,
    }


class DocumentRepository:
    """Persist document metadata/text in SQLite or PostgreSQL and originals separately."""

    def __init__(
        self, database_path: str, upload_dir: str, *, gcs_bucket: str | None = None
    ) -> None:
        self.database_url = (
            database_path
            if database_path.startswith(("postgresql://", "postgres://"))
            else None
        )
        database = None if self.database_url else Path(database_path).expanduser()
        if database is not None and not database.is_absolute():
            database = Path(__file__).resolve().parent.parent / database
        uploads = Path(upload_dir).expanduser()
        if not uploads.is_absolute():
            uploads = Path(__file__).resolve().parent.parent / uploads
        self.database_path = database.resolve() if database is not None else None
        self.upload_dir = uploads.resolve()
        self.object_store = GCSObjectStore(gcs_bucket) if gcs_bucket else None

    def _store_blob(self, storage_name: str, contents: bytes) -> None:
        if self.object_store:
            self.object_store.upload(f"documents/{storage_name}", contents)
            return
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        final_path = self.upload_dir / storage_name
        temporary_path = self.upload_dir / f".{Path(storage_name).stem}.upload"
        with temporary_path.open("xb") as file:
            file.write(contents)
        temporary_path.replace(final_path)

    def _delete_blob(self, storage_name: str) -> None:
        if self.object_store:
            self.object_store.delete(f"documents/{storage_name}")
        else:
            (self.upload_dir / storage_name).unlink(missing_ok=True)

    def _connect(self) -> Any:
        if self.database_url:
            return _DocumentPostgresConnection(self.database_url)
        assert self.database_path is not None
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[Any]:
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
                    ocr_used INTEGER NOT NULL DEFAULT 0 CHECK (ocr_used IN (0, 1)),
                    owner_id TEXT,
                    is_demo_corpus INTEGER NOT NULL DEFAULT 0 CHECK (is_demo_corpus IN (0, 1)),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            if self.database_url:
                for column, definition in (
                    ("rag_status", "TEXT NOT NULL DEFAULT 'pending'"),
                    ("rag_error", "TEXT"),
                    ("rag_indexed_at", "TEXT"),
                    ("owner_id", "TEXT"),
                    ("is_demo_corpus", "INTEGER NOT NULL DEFAULT 0"),
                    ("ocr_used", "INTEGER NOT NULL DEFAULT 0"),
                ):
                    connection.execute(
                        f"ALTER TABLE documents ADD COLUMN IF NOT EXISTS {column} {definition}"
                    )
            else:
                columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(documents)").fetchall()
                }
                if "rag_status" not in columns:
                    connection.execute(
                        "ALTER TABLE documents ADD COLUMN rag_status TEXT NOT NULL "
                        "DEFAULT 'pending'"
                    )
                if "rag_error" not in columns:
                    connection.execute("ALTER TABLE documents ADD COLUMN rag_error TEXT")
                if "rag_indexed_at" not in columns:
                    connection.execute("ALTER TABLE documents ADD COLUMN rag_indexed_at TEXT")
                if "owner_id" not in columns:
                    connection.execute("ALTER TABLE documents ADD COLUMN owner_id TEXT")
                if "is_demo_corpus" not in columns:
                    connection.execute(
                        "ALTER TABLE documents ADD COLUMN is_demo_corpus INTEGER NOT NULL DEFAULT 0"
                    )
                if "ocr_used" not in columns:
                    connection.execute(
                        "ALTER TABLE documents ADD COLUMN ocr_used INTEGER NOT NULL DEFAULT 0"
                    )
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
            "ocr_used": bool(row["ocr_used"]) if "ocr_used" in row.keys() else False,
            # Internal marker used by RAG to keep bundled corpus files out of user file lists.
            "is_demo_corpus": bool(row["is_demo_corpus"])
            if "is_demo_corpus" in row.keys() else False,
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
        document_id = uuid.uuid4().hex
        storage_name = f"{document_id}{extracted['extension']}"
        timestamp = utc_now()
        try:
            self._store_blob(storage_name, data)
            with self._connection() as connection:
                connection.execute(
                    """INSERT INTO documents
                    (id, filename, storage_name, extension, media_type, size_bytes, status,
                     page_count, pages_json, truncated, ocr_used, owner_id, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'ready', ?, ?, ?, ?, ?, ?, ?)""",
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
                        int(extracted.get("ocr_used", False)),
                        owner_id,
                        timestamp,
                        timestamp,
                    ),
                )
        except Exception:
            try:
                self._delete_blob(storage_name)
            except Exception:
                logger.exception("Could not remove an uncommitted document object")
            raise
        document = self.get_document(document_id, include_pages=False)
        assert document is not None
        return document

    def save_document_if_filename_missing(
        self, extracted: dict[str, Any], data: bytes, *, is_demo_corpus: bool = False
    ) -> dict[str, Any]:
        """Atomically create one shared seed document, even during concurrent startup."""

        self.initialize()
        document_id = uuid.uuid4().hex
        storage_name = f"{document_id}{extracted['extension']}"
        timestamp = utc_now()
        created = False
        try:
            with self._connection() as connection:
                # Serialize the check-and-insert across app workers sharing the database.
                if self.database_url:
                    connection.execute(
                        "SELECT pg_advisory_xact_lock(hashtext(?)::bigint)",
                        ("demo-document-seed",),
                    )
                else:
                    connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT * FROM documents WHERE filename = ? AND is_demo_corpus = 1 "
                    "ORDER BY created_at, id LIMIT 1",
                    (extracted["filename"],),
                ).fetchone()
                if row is None and is_demo_corpus:
                    # Upgrade the old bundled handbook in place only when the stored
                    # content matches the bundled source; never hide an unrelated upload
                    # just because it has the same filename.
                    serialized_pages = json.dumps(
                        extracted["pages"], ensure_ascii=False, separators=(",", ":")
                    )
                    legacy = connection.execute(
                        "SELECT * FROM documents WHERE filename = ? AND is_demo_corpus = 0 "
                        "AND size_bytes = ? AND pages_json = ? ORDER BY created_at, id LIMIT 1",
                        (extracted["filename"], extracted["size_bytes"], serialized_pages),
                    ).fetchone()
                    if legacy is not None:
                        connection.execute(
                            "UPDATE documents SET is_demo_corpus = 1, updated_at = ? WHERE id = ?",
                            (timestamp, legacy["id"]),
                        )
                        row = connection.execute(
                            "SELECT * FROM documents WHERE id = ?", (legacy["id"],)
                        ).fetchone()
                if row is not None:
                    return self._public_row(row, include_pages=False)
                self._store_blob(storage_name, data)
                connection.execute(
                    """INSERT INTO documents
                    (id, filename, storage_name, extension, media_type, size_bytes, status,
                     page_count, pages_json, truncated, is_demo_corpus, created_at, updated_at)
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
                        int(is_demo_corpus),
                        timestamp,
                        timestamp,
                    ),
                )
                created = True
        except Exception:
            try:
                self._delete_blob(storage_name)
            except Exception:
                logger.exception("Could not remove an uncommitted seed document object")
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
        """List user-visible shared files and documents owned by this visitor/account."""

        self.initialize()
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM documents WHERE is_demo_corpus = 0 "
                "AND (owner_id IS NULL OR owner_id = ?) "
                "ORDER BY created_at DESC, id DESC",
                (owner_id,),
            ).fetchall()
        documents = []
        for row in rows:
            document = self._public_row(row, include_pages=False)
            document.pop("is_demo_corpus", None)
            document["can_delete"] = row["owner_id"] == owner_id
            documents.append(document)
        return documents

    def list_document_ids_for_owner(self, owner_id: str) -> set[str]:
        self.initialize()
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id FROM documents WHERE is_demo_corpus = 1 "
                "OR (is_demo_corpus = 0 AND (owner_id IS NULL OR owner_id = ?))",
                (owner_id,),
            ).fetchall()
        return {row["id"] for row in rows}

    def get_document_for_owner(
        self, document_id: str, owner_id: str, *, include_pages: bool = True
    ) -> dict[str, Any] | None:
        self.initialize()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ? AND (is_demo_corpus = 1 "
                "OR (is_demo_corpus = 0 AND (owner_id IS NULL OR owner_id = ?)))",
                (document_id, owner_id),
            ).fetchone()
        document = self._public_row(row, include_pages=include_pages) if row else None
        if document:
            document.pop("is_demo_corpus", None)
        return document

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
        """Return a local path for development-mode file storage."""

        if self.object_store:
            return None
        self.initialize()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT storage_name FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        if row is None or not _STORAGE_NAME.fullmatch(row["storage_name"]):
            return None
        return self.upload_dir / row["storage_name"]

    def get_storage_bytes(self, document_id: str) -> bytes | None:
        self.initialize()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT storage_name FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        if row is None or not _STORAGE_NAME.fullmatch(row["storage_name"]):
            return None
        if self.object_store:
            return self.object_store.download(f"documents/{row['storage_name']}")
        path = self.upload_dir / row["storage_name"]
        return path.read_bytes() if path.is_file() else None

    def update_document_extraction(
        self, document_id: str, extracted: dict[str, Any]
    ) -> bool:
        """Replace placeholder OCR text with the completed background extraction."""

        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE documents SET page_count = ?, pages_json = ?, truncated = ?, "
                "ocr_used = ?, updated_at = ? WHERE id = ?",
                (
                    extracted["page_count"],
                    json.dumps(extracted["pages"], ensure_ascii=False, separators=(",", ":")),
                    int(extracted["truncated"]),
                    int(extracted.get("ocr_used", False)),
                    utc_now(),
                    document_id,
                ),
            )
        return cursor.rowcount > 0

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
            self._delete_blob(storage_name)
        return True


def document_database_location(settings: Any) -> str:
    """Use the configured shared PostgreSQL database when the app has one."""

    if settings.database_url:
        return settings.database_url.get_secret_value()
    return settings.database_path


class ReadDocumentArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_id: str | None = Field(
        default=None,
        min_length=32,
        max_length=32,
        description="Internal document ID, only if it was explicitly provided.",
    )
    document_number: int | None = Field(
        default=None,
        ge=1,
        description="Displayed uploaded-document number, such as 1 or 2.",
    )
    filename: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="Exact uploaded filename when the user names a file.",
    )
    max_chars: int = Field(
        default=READ_DOCUMENT_DEFAULT_CHARS,
        ge=100,
        le=READ_DOCUMENT_MAX_CHARS,
        description="Maximum extracted text returned to the model",
    )

    @model_validator(mode="after")
    def require_one_document_reference(self) -> ReadDocumentArguments:
        references = [self.document_id, self.document_number, self.filename]
        if sum(value is not None for value in references) != 1:
            raise ValueError("Provide exactly one of document_id, document_number, or filename.")
        return self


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
    document_id: str | None = None,
    document_number: int | None = None,
    filename: str | None = None,
    max_chars: int = READ_DOCUMENT_DEFAULT_CHARS,
) -> str:
    """Read an uploaded file by its displayed number, exact filename, or explicit ID.

    Prefer document_number when the user refers to a numbered file. Use filename for an
    explicitly named file. The internal ID is not normally shown in the chat interface.
    """

    from app.config import get_settings

    settings = get_settings()
    repository = DocumentRepository(
        document_database_location(settings),
        settings.upload_dir,
        gcs_bucket=settings.gcs_bucket,
    )
    try:
        if document_id is not None:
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
            selected_id = document_id
        else:
            documents = filter_accessible_documents(
                await asyncio.to_thread(repository.list_documents)
            )
            documents = [item for item in documents if not item.get("is_demo_corpus")]
            if document_number is not None:
                selected = (
                    documents[document_number - 1]
                    if document_number <= len(documents)
                    else None
                )
            else:
                matches = [
                    item for item in documents
                    if str(item.get("filename", "")).casefold() == str(filename).casefold()
                ]
                selected = matches[0] if len(matches) == 1 else None
            if selected is None:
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
            selected_id = str(selected["id"])

        if not document_is_accessible(selected_id):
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
            repository.get_document, selected_id, include_pages=True
        )
        result = build_document_read_result(document, max_chars=max_chars)
    except Exception:
        logger.exception("Could not read an uploaded document")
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
    repository = DocumentRepository(
        document_database_location(settings),
        settings.upload_dir,
        gcs_bucket=settings.gcs_bucket,
    )
    documents = filter_accessible_documents(
        await asyncio.to_thread(repository.list_documents)
    )
    documents = [item for item in documents if not item.get("is_demo_corpus")]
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
