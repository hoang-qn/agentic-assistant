"""Document upload, extraction, storage, API, and agent coverage for F07."""

import io
import json
import zipfile
from typing import Any

import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr, ValidationError
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app import agent, documents
from app.config import Settings
from app.documents import (
    DocumentProcessingError,
    DocumentRepository,
    ReadDocumentArguments,
    extract_document,
    sanitize_filename,
)
from app.main import create_app
from app.rag import RagError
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
            {
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 40 200 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


def make_docx() -> bytes:
    document = DocxDocument()
    document.add_paragraph("Nội dung DOCX quan trọng")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Mục"
    table.cell(0, 1).text = "Giá trị"
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("../../secret.pdf", "secret.pdf"),
        (r"C:\Users\Hoang\notes.MD", "notes.MD"),
        (" report.txt ", "report.txt"),
    ],
)
def test_filename_is_sanitized_without_rejecting_supported_extensions(name, expected) -> None:
    assert sanitize_filename(name) == expected


@pytest.mark.parametrize("name", [None, "", "   ", "file.exe", ".pdf"])
def test_filename_rejects_missing_and_unsupported_extensions(name) -> None:
    with pytest.raises(DocumentProcessingError):
        sanitize_filename(name)


def test_text_and_markdown_extraction_preserves_unicode_and_normalizes_lines() -> None:
    text = extract_document("note.txt", b"\xef\xbb\xbfXin ch\xc3\xa0o\r\n\r\nAgentic\tAssistant")
    markdown = extract_document("guide.md", "# Tiêu đề\n\nNội dung hữu ích".encode())

    assert text["pages"] == [{"page": None, "text": "Xin chào\nAgentic Assistant"}]
    assert markdown["pages"] == [{"page": None, "text": "# Tiêu đề\nNội dung hữu ích"}]
    assert text["page_count"] is None


def test_pdf_extraction_returns_page_count_and_individual_page_text() -> None:
    extracted = extract_document(
        "report.pdf", make_pdf("First page answer: 42", "Second page conclusion")
    )

    assert extracted["page_count"] == 2
    assert extracted["pages"] == [
        {"page": 1, "text": "First page answer: 42"},
        {"page": 2, "text": "Second page conclusion"},
    ]
    assert extracted["truncated"] is False


def test_docx_extraction_reads_paragraphs_and_tables() -> None:
    extracted = extract_document(
        "report.docx",
        make_docx(),
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    assert extracted["pages"] == [{"page": None, "text": "Nội dung DOCX quan trọng\nMục | Giá trị"}]
    assert extracted["page_count"] is None


@pytest.mark.parametrize(
    ("filename", "data", "media_type", "code"),
    [
        ("wrong.pdf", b"plain text", "application/pdf", "mime_type_mismatch"),
        ("wrong.txt", b"%PDF-1.7", "text/plain", "mime_type_mismatch"),
        ("wrong.docx", b"not a zip", "application/zip", "mime_type_mismatch"),
        ("note.txt", b"", "text/plain", "document_empty"),
        ("note.txt", b"\xff", "text/plain", "text_encoding_unsupported"),
        ("note.txt", b"binary\x00text", "text/plain", "mime_type_mismatch"),
        ("note.txt", b"text", "application/pdf", "mime_type_mismatch"),
    ],
)
def test_extraction_rejects_invalid_content_and_mime(filename, data, media_type, code) -> None:
    with pytest.raises(DocumentProcessingError) as raised:
        extract_document(filename, data, media_type)
    assert raised.value.code == code


def test_pdf_without_extractable_text_reports_ocr_requirement(monkeypatch) -> None:
    monkeypatch.setattr(
        documents,
        "_render_pdf_page_for_ocr",
        lambda *_args: documents.Image.new("RGB", (32, 32), "white"),
    )
    monkeypatch.setattr(documents, "_ocr_image", lambda _image: "")
    with pytest.raises(DocumentProcessingError) as raised:
        extract_document("scan.pdf", make_pdf("   "))
    assert raised.value.code == "pdf_no_text"
    assert "OCR" in str(raised.value)


def test_extraction_caps_text_and_marks_result_truncated(monkeypatch) -> None:
    monkeypatch.setattr(documents, "MAX_EXTRACTED_CHARS", 25)

    extracted = extract_document("long.txt", ("alpha " * 20).encode())

    assert len(extracted["pages"][0]["text"]) == 25
    assert extracted["truncated"] is True


def test_extraction_at_exact_limit_is_not_marked_truncated(monkeypatch) -> None:
    monkeypatch.setattr(documents, "MAX_EXTRACTED_CHARS", 25)

    extracted = extract_document("exact.txt", b"x" * 25)

    assert extracted["pages"][0]["text"] == "x" * 25
    assert extracted["truncated"] is False


def test_pdf_reports_truncation_when_later_pages_are_not_fully_saved(monkeypatch) -> None:
    monkeypatch.setattr(documents, "MAX_EXTRACTED_CHARS", 20)

    extracted = extract_document("large.pdf", make_pdf("x" * 15, "y" * 15))

    assert extracted["page_count"] == 2
    assert extracted["truncated"] is True
    assert len(extracted["pages"][1]["text"]) == 5


def test_docx_rejects_archive_path_traversal() -> None:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", "<document/>")
        archive.writestr("../outside.txt", "not extracted")

    with pytest.raises(DocumentProcessingError) as raised:
        extract_document("unsafe.docx", output.getvalue())
    assert raised.value.code == "docx_invalid_archive"


def test_read_document_arguments_reject_unbounded_or_extra_values() -> None:
    for arguments in (
        {"document_id": "short"},
        {"document_id": "a" * 32, "max_chars": 16_001},
        {"document_id": "a" * 32, "extra": "value"},
    ):
        with pytest.raises(ValidationError):
            ReadDocumentArguments(**arguments)


def test_document_repository_persists_metadata_hides_storage_name_and_deletes_original(
    tmp_path,
) -> None:
    repository = DocumentRepository(str(tmp_path / "app.db"), str(tmp_path / "uploads"))
    original = b"Document body"
    extracted = extract_document("private.txt", original)

    saved = repository.save_document(extracted, original)
    duplicate = repository.save_document(extracted, original)
    stored_path = repository.get_storage_path(saved["id"])
    restarted = DocumentRepository(str(tmp_path / "app.db"), str(tmp_path / "uploads"))

    assert saved["id"] != duplicate["id"]
    assert "storage_name" not in saved
    assert stored_path is not None and stored_path.read_bytes() == original
    assert restarted.get_document(saved["id"])["pages"] == extracted["pages"]
    assert len(restarted.list_documents()) == 2
    assert restarted.delete_document(saved["id"]) is True
    assert not stored_path.exists()
    assert restarted.get_document(saved["id"]) is None
    assert restarted.delete_document("missing") is False


def test_document_read_result_includes_page_labels_and_bounds_content() -> None:
    document = {
        "id": "a" * 32,
        "filename": "paper.pdf",
        "status": "ready",
        "page_count": 2,
        "truncated": False,
        "pages": [{"page": 1, "text": "Answer one"}, {"page": 2, "text": "Answer two"}],
    }
    result = documents.build_document_read_result(document, max_chars=100)

    assert result["ok"] is True
    assert result["filename"] == "paper.pdf"
    assert result["content"] == "[Trang 1]\nAnswer one\n\n[Trang 2]\nAnswer two"
    assert documents.build_document_read_result(None, max_chars=100)["ok"] is False


def test_document_api_upload_list_preview_delete_and_rejects_bad_files(tmp_path) -> None:
    class ImmediateIndex:
        def __init__(self) -> None:
            self.indexed: list[str] = []
            self.deleted: list[str] = []
            self.fail_delete = False

        def index_document(self, document: dict[str, Any]) -> list[object]:
            self.indexed.append(document["id"])
            return [object()]

        def delete_document(self, document_id: str) -> None:
            if self.fail_delete:
                raise RagError("index temporarily unavailable")
            self.deleted.append(document_id)

    settings = Settings(
        database_path=str(tmp_path / "app.db"),
        upload_dir=str(tmp_path / "uploads"),
        max_upload_bytes=1_024,
    )
    index = ImmediateIndex()
    client = TestClient(create_app(settings, rag_index=index))

    uploaded = client.post(
        "/api/files", files={"file": ("report.txt", b"Answer is 42", "text/plain")}
    )
    assert uploaded.status_code == 201
    document = uploaded.json()
    assert document["status"] == "ready"
    assert "storage_name" not in document

    listing = client.get("/api/files")
    assert listing.status_code == 200
    assert listing.json()[0]["id"] == document["id"]
    assert listing.json()[0]["rag_status"] == "indexed"
    assert document["id"] in index.indexed

    preview = client.get(f"/api/files/{document['id']}")
    assert preview.status_code == 200
    assert preview.json()["extracted_text"] == "Answer is 42"
    retry = client.post(f"/api/files/{document['id']}/index")
    assert retry.status_code == 202
    assert client.get(f"/api/files/{document['id']}").json()["rag_status"] == "indexed"
    assert client.post(f"/api/files/{'f' * 32}/index").status_code == 404

    pdf_upload = client.post(
        "/api/files",
        files={"file": ("two-pages.pdf", make_pdf("Page one", "Page two"), "application/pdf")},
    )
    assert pdf_upload.status_code == 201
    pdf_document = pdf_upload.json()
    assert pdf_document["page_count"] == 2
    pdf_preview = client.get(f"/api/files/{pdf_document['id']}").json()
    assert "[Trang 1]" in pdf_preview["extracted_text"]
    assert "[Trang 2]" in pdf_preview["extracted_text"]

    page = client.get("/")
    assert page.status_code == 200
    assert 'id="document-file-input"' in page.text
    assert 'id="document-dialog"' in page.text

    index.fail_delete = True
    assert client.delete(f"/api/files/{document['id']}").status_code == 503
    assert client.get(f"/api/files/{document['id']}").status_code == 200
    index.fail_delete = False
    assert client.delete(f"/api/files/{document['id']}").status_code == 204
    assert client.delete(f"/api/files/{pdf_document['id']}").status_code == 204
    assert {document["id"], pdf_document["id"]}.issubset(set(index.deleted))
    assert client.get(f"/api/files/{document['id']}").status_code == 404
    assert client.delete(f"/api/files/{document['id']}").status_code == 404

    assert (
        client.post(
            "/api/files", files={"file": ("bad.exe", b"x", "application/octet-stream")}
        ).status_code
        == 422
    )
    assert (
        client.post("/api/files", files={"file": ("empty.txt", b"", "text/plain")}).status_code
        == 422
    )
    assert (
        client.post(
            "/api/files", files={"file": ("large.txt", b"x" * 1_025, "text/plain")}
        ).status_code
        == 413
    )


class DocumentToolModel(BaseChatModel):
    """Ask the document tool for a file, then respond using only its returned text."""

    _responses: list[AIMessage] = PrivateAttr()
    _seen_messages: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    def __init__(self, document_id: str) -> None:
        super().__init__()
        self._responses = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_uploaded_document",
                        "args": {"document_id": document_id},
                        "id": "read-document-one",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Trong report.pdf, đáp án là 42. [Trang 1]"),
        ]

    @property
    def _llm_type(self) -> str:
        return "f07-document-test-model"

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
            raise AssertionError("The document agent made too many model calls.")
        return ChatResult(generations=[ChatGeneration(message=self._responses.pop(0))])


@pytest.mark.asyncio
async def test_agent_reads_uploaded_document_and_uses_page_context(monkeypatch, tmp_path) -> None:
    repository = DocumentRepository(str(tmp_path / "app.db"), str(tmp_path / "uploads"))
    content = make_pdf("Answer to the question: 42", "Second page reference")
    stored = repository.save_document(extract_document("report.pdf", content), content)
    model = DocumentToolModel(stored["id"])
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: model)

    async def select_read_tool(
        _model, _message, tools, _history, *, allow_memory_write, max_tool_selections=5
    ):
        del allow_memory_write, max_tool_selections
        return [item for item in tools if item.name == "read_uploaded_document"], True

    monkeypatch.setattr(agent, "_select_tools_with_model", select_read_tool)

    events = [
        event
        async for event in agent.stream_conversation_response(
            "What answer is in report.pdf?",
            Settings(
                openai_api_key="test-key",
                database_path=str(tmp_path / "app.db"),
                upload_dir=str(tmp_path / "uploads"),
            ),
            "cloud",
            thread_id="f07-document-thread",
            database_path=str(tmp_path / "app.db"),
            history=[],
            user_message_id="f07-user",
            assistant_message_id="f07-assistant",
        )
    ]

    tool_messages = [
        message
        for message in model._seen_messages[1]
        if isinstance(message, ToolMessage) and message.name == "read_uploaded_document"
    ]
    result = json.loads(tool_messages[0].content)
    answer = "".join(event.data["text"] for event in events if event.event == "token")
    assert result["filename"] == "report.pdf"
    assert "Answer to the question: 42" in result["content"]
    assert "report.pdf" in answer and "42" in answer and "Trang 1" in answer
    assert "read_uploaded_document" in {tool.name for tool in get_agent_tools()}
