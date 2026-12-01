"""Install original, fictional documents into a hidden, read-only demo corpus."""

from pathlib import Path

from app.documents import DocumentRepository, extract_document

DEMO_DATA_DIR = Path(__file__).resolve().parent.parent / "demo_data"
SAMPLE_HANDBOOK_FILENAME = "sample_employee_handbook.md"
SAMPLE_HANDBOOK_PATH = DEMO_DATA_DIR / SAMPLE_HANDBOOK_FILENAME


def ensure_sample_handbook(document_store: DocumentRepository) -> dict[str, str] | None:
    """Keep the original handbook seed for compatibility with existing local databases."""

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
    return document_store.save_document_if_filename_missing(
        extracted, contents, is_demo_corpus=True
    )


def ensure_demo_corpus(document_store: DocumentRepository) -> list[dict[str, str]]:
    """Seed all bundled Markdown examples once; they remain RAG-searchable but hidden."""

    seeded = []
    for path in sorted(DEMO_DATA_DIR.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        contents = path.read_bytes()
        extracted = extract_document(path.name, contents, "text/markdown")
        seeded.append(
            document_store.save_document_if_filename_missing(
                extracted, contents, is_demo_corpus=True
            )
        )
    return seeded
