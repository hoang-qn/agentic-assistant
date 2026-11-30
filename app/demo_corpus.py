"""Install the project's small, fictional handbook into a public demo knowledge base."""

from pathlib import Path

from app.documents import DocumentRepository, extract_document

SAMPLE_HANDBOOK_FILENAME = "sample_employee_handbook.md"
SAMPLE_HANDBOOK_PATH = Path(__file__).resolve().parent.parent / "demo_data" / (
    SAMPLE_HANDBOOK_FILENAME
)


def ensure_sample_handbook(document_store: DocumentRepository) -> dict[str, str] | None:
    """Create the read-only sample document once for this demo database."""

    if not SAMPLE_HANDBOOK_PATH.is_file():
        return None
    existing = document_store.list_documents()
    sample = next(
        (item for item in existing if item.get("filename") == SAMPLE_HANDBOOK_FILENAME),
        None,
    )
    if sample is not None:
        return sample
    contents = SAMPLE_HANDBOOK_PATH.read_bytes()
    extracted = extract_document(
        SAMPLE_HANDBOOK_FILENAME, contents, "text/markdown"
    )
    return document_store.save_document_if_filename_missing(extracted, contents)
