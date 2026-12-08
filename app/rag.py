"""Local retrieval-augmented generation primitives for uploaded documents."""

from __future__ import annotations

import hashlib
import math
import re
import threading
import unicodedata
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import psycopg


@dataclass(frozen=True)
class DocumentChunk:
    """A bounded piece of one source page with stable provenance metadata."""

    id: str
    document_id: str
    filename: str
    page: int | None
    chunk_index: int
    text: str

    @property
    def page_label(self) -> str:
        return f"Trang {self.page}" if self.page is not None else "Tài liệu"


@dataclass(frozen=True)
class RetrievedChunk:
    """A ranked document chunk with relevance and exact source-page metadata."""

    id: str
    document_id: str
    filename: str
    page: int | None
    chunk_index: int
    text: str
    score: float
    retrieval_method: str = "dense"
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    @property
    def page_label(self) -> str:
        return f"Trang {self.page}" if self.page is not None else "Tài liệu"

    @property
    def source_url(self) -> str:
        page_fragment = f"#page={self.page}" if self.page is not None else ""
        return f"/api/files/{self.document_id}{page_fragment}"


def select_relevant_chunks(
    chunks: list[RetrievedChunk],
    *,
    min_dense_score: float,
    rerank_score_margin: float,
) -> list[RetrievedChunk]:
    """Keep chunks supported by semantic relevance and, when present, reranking."""

    if not 0 <= min_dense_score <= 1 or rerank_score_margin < 0:
        raise ValueError("Invalid retrieval confidence settings.")
    dense_matches = [
        chunk
        for chunk in chunks
        if chunk.dense_score is not None and chunk.dense_score >= min_dense_score
    ]
    reranked = [chunk.rerank_score for chunk in dense_matches if chunk.rerank_score is not None]
    if not reranked:
        return dense_matches
    minimum_rerank_score = max(reranked) - rerank_score_margin
    return [
        chunk
        for chunk in dense_matches
        if chunk.rerank_score is not None and chunk.rerank_score >= minimum_rerank_score
    ]


def _clean_page_text(value: str) -> str:
    value = unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n")
    value = "\n".join(re.sub(r"[\t\f\v ]+", " ", line).strip() for line in value.splitlines())
    return re.sub(r"\n{3,}", "\n\n", value).strip()


def _chunk_spans(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        limit = min(start + chunk_size, len(text))
        end = limit
        if limit < len(text):
            preferred_start = start + max(1, int((limit - start) * 0.6))
            candidates = list(re.finditer(r"\n\s*\n|[\n.!?;:]\s+|\s+", text[preferred_start:limit]))
            if candidates:
                end = preferred_start + candidates[-1].end()
        if end <= start:
            end = limit
        spans.append((start, end))
        if end >= len(text):
            break
        next_start = max(start + 1, end - overlap)
        while next_start < end and not text[next_start].isspace():
            next_start += 1
        while next_start < len(text) and text[next_start].isspace():
            next_start += 1
        start = next_start if next_start > start else end
    return spans


_MARKDOWN_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
_NUMBERED_HEADING = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*[.)]?|[IVXLCDM]+[.)]|[A-Z][.)])\s+\S.{0,119}$"
)


def _looks_like_heading(line: str) -> str | None:
    """Recognize explicit headings and common headings preserved by PDF/OCR."""

    markdown = _MARKDOWN_HEADING.match(line)
    if markdown:
        return markdown.group(1).strip()
    candidate = line.strip()
    if not candidate or len(candidate) > 120:
        return None
    if _NUMBERED_HEADING.match(candidate):
        return candidate
    letters = [character for character in candidate if character.isalpha()]
    if len(letters) >= 3 and candidate.upper() == candidate:
        return candidate
    words = candidate.split()
    if (
        1 < len(words) <= 12
        and len(candidate) <= 100
        and candidate.istitle()
        and candidate[-1:] not in ".!?;"
    ):
        return candidate
    if candidate.endswith(":") and len(candidate) <= 70 and len(letters) >= 3:
        return candidate
    return None


def _page_sections(
    text: str, *, paragraph_per_line: bool = False
) -> list[tuple[str | None, list[str]]]:
    """Split page text into headings and paragraphs, merging wrapped source lines."""

    sections: list[tuple[str | None, list[str]]] = []
    heading: str | None = None
    paragraphs: list[str] = []
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        paragraph = " ".join(line.strip() for line in paragraph_lines).strip()
        if paragraph:
            paragraphs.append(paragraph)
        paragraph_lines.clear()

    def flush_section() -> None:
        flush_paragraph()
        if heading is not None or paragraphs:
            sections.append((heading, paragraphs.copy()))
        paragraphs.clear()

    for line in text.splitlines():
        detected_heading = _looks_like_heading(line)
        if detected_heading is not None:
            flush_section()
            heading = detected_heading
        elif line.strip():
            if paragraph_per_line:
                flush_paragraph()
            paragraph_lines.append(line.strip())
        else:
            flush_paragraph()
    flush_section()
    return sections


def _chunk_page_text(
    text: str, chunk_size: int, overlap: int, *, paragraph_per_line: bool = False
) -> list[str]:
    """Pack whole paragraphs under their heading, splitting only oversized text."""

    chunks: list[str] = []
    for heading, paragraphs in _page_sections(text, paragraph_per_line=paragraph_per_line):
        heading_prefix = heading or ""
        separator = "\n\n" if heading_prefix else ""
        content_limit = chunk_size - len(heading_prefix) - len(separator)
        if content_limit < 1:
            # Pathological long headings are still bounded and searchable.
            for start, end in _chunk_spans(heading_prefix, chunk_size, overlap):
                value = heading_prefix[start:end].strip()
                if value:
                    chunks.append(value)
            heading_prefix = ""
            separator = ""
            content_limit = chunk_size

        current_paragraphs: list[str] = []

        def render(
            paragraph_items: list[str],
            prefix: str = heading_prefix,
            section_separator: str = separator,
        ) -> str:
            body = "\n\n".join(paragraph_items)
            return f"{prefix}{section_separator}{body}" if prefix else body

        def flush_chunk(paragraph_items: list[str] = current_paragraphs) -> None:
            if paragraph_items:
                value = render(paragraph_items).strip()
                if value:
                    chunks.append(value)
                paragraph_items.clear()

        for paragraph in paragraphs:
            if len(paragraph) > content_limit:
                flush_chunk()
                paragraph_overlap = min(overlap, content_limit - 1)
                for start, end in _chunk_spans(paragraph, content_limit, paragraph_overlap):
                    value = paragraph[start:end].strip()
                    if value:
                        chunks.append(render([value]).strip())
                continue
            candidate = render([*current_paragraphs, paragraph])
            if len(candidate) <= chunk_size:
                current_paragraphs.append(paragraph)
            else:
                flush_chunk()
                current_paragraphs.append(paragraph)
        flush_chunk()
    return chunks


def chunk_document_pages(
    document: dict[str, Any], *, chunk_size: int = 900, overlap: int = 120
) -> list[DocumentChunk]:
    """Clean and split extracted text without crossing source-page boundaries."""

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    document_id = document.get("id")
    filename = document.get("filename")
    pages = document.get("pages")
    if not isinstance(document_id, str) or not document_id:
        raise ValueError("document must have an ID")
    if not isinstance(filename, str) or not filename:
        raise ValueError("document must have a filename")
    if not isinstance(pages, list):
        raise ValueError("document must contain extracted pages")

    chunks: list[DocumentChunk] = []
    for page_entry in pages:
        if not isinstance(page_entry, dict):
            continue
        page = page_entry.get("page")
        if page is not None and (not isinstance(page, int) or isinstance(page, bool) or page < 1):
            page = None
        text = _clean_page_text(str(page_entry.get("text", "")))
        if not text:
            continue
        paragraph_per_line = Path(filename).suffix.lower() == ".docx"
        for chunk_index, chunk_text in enumerate(
            _chunk_page_text(
                text,
                chunk_size,
                overlap,
                paragraph_per_line=paragraph_per_line,
            ),
            start=1,
        ):
            if not chunk_text:
                continue
            digest = hashlib.sha256(
                f"{document_id}\0{page}\0{chunk_index}\0{chunk_text}".encode()
            ).hexdigest()[:24]
            chunks.append(
                DocumentChunk(
                    id=digest,
                    document_id=document_id,
                    filename=filename,
                    page=page,
                    chunk_index=chunk_index,
                    text=chunk_text,
                )
            )
    return chunks


class RagError(RuntimeError):
    """A safe error raised for retrieval indexing or search failures."""


class FastEmbedDenseEmbedder:
    """Lazily load a local ONNX multilingual text embedding model."""

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model: Any = None
        self._lock = threading.RLock()

    def _get_model(self) -> Any:
        with self._lock:
            if self._model is None:
                try:
                    from fastembed import TextEmbedding

                    self._model = TextEmbedding(
                        model_name=self.model_name,
                        cache_dir=self.cache_dir,
                        providers=["CPUExecutionProvider"],
                    )
                except Exception as error:
                    raise RagError(
                        "Could not load the local embedding model. Check the model name, cache, "
                        "and network access needed for its first download."
                    ) from error
            return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            with self._lock:
                vectors = list(self._get_model().passage_embed(texts))
            return [_vector_to_list(vector) for vector in vectors]
        except RagError:
            raise
        except Exception as error:
            raise RagError("Could not embed document text with the local model.") from error

    def embed_query(self, text: str) -> list[float]:
        try:
            with self._lock:
                vectors = list(self._get_model().query_embed([text]))
            if len(vectors) != 1:
                raise RagError("The embedding model returned an invalid query vector.")
            return _vector_to_list(vectors[0])
        except RagError:
            raise
        except Exception as error:
            raise RagError("Could not embed the query with the local model.") from error


class FastEmbedMultilingualReranker:
    """Locally rerank a small candidate set with a multilingual cross encoder."""

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model: Any = None
        self._lock = threading.RLock()

    def _get_model(self) -> Any:
        with self._lock:
            if self._model is None:
                try:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder

                    self._model = TextCrossEncoder(
                        model_name=self.model_name,
                        cache_dir=self.cache_dir,
                        providers=["CPUExecutionProvider"],
                    )
                except Exception as error:
                    raise RagError(
                        "Could not load the local multilingual reranker. Check the model name, "
                        "cache, and network access needed for its first download."
                    ) from error
            return self._model

    def rerank_scores(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        try:
            with self._lock:
                model = self._get_model()
                scores = [float(score) for score in model.rerank(
                    query, documents, batch_size=8
                )]
            if len(scores) != len(documents):
                raise RagError("The local reranker returned an invalid number of scores.")
            if any(not math.isfinite(score) for score in scores):
                raise RagError("The local reranker returned a non-finite score.")
            return scores
        except RagError:
            raise
        except Exception as error:
            raise RagError("Could not rerank document chunks with the local model.") from error


def _vector_to_list(vector: Any) -> list[float]:
    values = vector.tolist() if hasattr(vector, "tolist") else list(vector)
    if not values or any(not isinstance(value, (int, float)) for value in values):
        raise RagError("The embedding model returned an invalid vector.")
    result = [float(value) for value in values]
    if any(not (float("-inf") < value < float("inf")) for value in result):
        raise RagError("The embedding model returned a non-finite vector.")
    return result


class ChromaChunkStore:
    """Persist chunk vectors and source metadata in one model-versioned collection."""

    def __init__(self, persist_dir: str, embedding_model: str) -> None:
        configured_path = Path(persist_dir).expanduser()
        if not configured_path.is_absolute():
            configured_path = Path(__file__).resolve().parent.parent / configured_path
        self.persist_dir = configured_path.resolve()
        model_digest = hashlib.sha256(embedding_model.encode("utf-8")).hexdigest()[:12]
        self.collection_name = f"rag_chunks_{model_digest}"
        self.embedding_model = embedding_model
        self._collection: Any = None
        self._lock = threading.RLock()

    def _get_collection(self) -> Any:
        with self._lock:
            if self._collection is None:
                try:
                    import chromadb
                    from chromadb.config import Settings as ChromaSettings

                    client = chromadb.PersistentClient(
                        path=str(self.persist_dir),
                        settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
                    )
                    self._collection = client.get_or_create_collection(
                        name=self.collection_name,
                        metadata={"hnsw:space": "cosine", "embedding_model": self.embedding_model},
                        embedding_function=None,
                    )
                except Exception as error:
                    raise RagError("Could not open the local Chroma vector store.") from error
            return self._collection

    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise RagError("Chunk and embedding counts do not match.")
        with self._lock:
            collection = self._get_collection()
            try:
                for offset in range(0, len(chunks), 256):
                    batch = chunks[offset : offset + 256]
                    vectors = embeddings[offset : offset + 256]
                    collection.upsert(
                        ids=[chunk.id for chunk in batch],
                        embeddings=vectors,
                        documents=[chunk.text for chunk in batch],
                        metadatas=[_chunk_metadata(chunk) for chunk in batch],
                    )
            except Exception as error:
                raise RagError("Could not write document chunks to Chroma.") from error

    def delete_stale_chunks(self, document_id: str, keep_ids: set[str]) -> None:
        with self._lock:
            collection = self._get_collection()
            try:
                existing = collection.get(where={"document_id": document_id}, include=["metadatas"])
                stale_ids = [chunk_id for chunk_id in existing["ids"] if chunk_id not in keep_ids]
                if stale_ids:
                    collection.delete(ids=stale_ids)
            except Exception as error:
                raise RagError("Could not reconcile stale document chunks in Chroma.") from error

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            try:
                self._get_collection().delete(where={"document_id": document_id})
            except Exception as error:
                raise RagError("Could not remove document chunks from Chroma.") from error

    def get_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        with self._lock:
            try:
                result = self._get_collection().get(
                    where={"document_id": document_id},
                    include=["documents", "metadatas"],
                )
            except Exception as error:
                raise RagError("Could not read document chunks from Chroma.") from error
        return [
            {
                "id": chunk_id,
                "text": text,
                "metadata": metadata,
            }
            for chunk_id, text, metadata in zip(
                result["ids"], result["documents"], result["metadatas"], strict=True
            )
        ]

    def get_chunks(self, document_ids: list[str] | None = None) -> list[dict[str, Any]]:
        if document_ids == []:
            return []
        with self._lock:
            try:
                options: dict[str, Any] = {"include": ["documents", "metadatas"]}
                if document_ids is not None:
                    options["where"] = {"document_id": {"$in": sorted(set(document_ids))}}
                result = self._get_collection().get(**options)
            except Exception as error:
                raise RagError("Could not read Chroma chunks for lexical search.") from error
        return [
            {"id": chunk_id, "text": text, "metadata": metadata}
            for chunk_id, text, metadata in zip(
                result["ids"], result["documents"], result["metadatas"], strict=True
            )
        ]

    def get_embeddings(self, chunk_ids: list[str]) -> dict[str, list[float]]:
        if not chunk_ids:
            return {}
        with self._lock:
            try:
                result = self._get_collection().get(ids=chunk_ids, include=["embeddings"])
            except Exception as error:
                raise RagError("Could not read stored vectors for hybrid retrieval.") from error
        return {
            chunk_id: _vector_to_list(vector)
            for chunk_id, vector in zip(result["ids"], result["embeddings"], strict=True)
        }

    def query_dense(
        self,
        query_vector: list[float],
        *,
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        options: dict[str, Any] = {
            "query_embeddings": [query_vector],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if document_ids is not None:
            options["where"] = {"document_id": {"$in": sorted(set(document_ids))}}
        result = self._get_collection().query(**options)
        ids = result.get("ids", [[]])[0]
        texts = result.get("documents", [[]])[0]
        metadata = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [
            {"id": item_id, "text": text, "metadata": meta, "distance": distance}
            for item_id, text, meta, distance in zip(ids, texts, metadata, distances, strict=True)
        ]

    def count(self) -> int:
        with self._lock:
            try:
                return int(self._get_collection().count())
            except Exception as error:
                raise RagError("Could not count Chroma chunks.") from error


class PgVectorChunkStore:
    """Persist dense vectors and chunk metadata in Cloud SQL PostgreSQL."""

    def __init__(
        self,
        database_url: str,
        embedding_model: str,
        dimensions: int,
        signature: str,
    ) -> None:
        model_digest = hashlib.sha256(embedding_model.encode("utf-8")).hexdigest()[:12]
        self.database_url = database_url
        self.dimensions = dimensions
        self.table_name = f"rag_chunks_{model_digest}_{dimensions}"
        self.index_name = f"idx_{self.table_name}_hnsw"
        self.signature = signature
        self._initialized = False
        self._lock = threading.RLock()

    @staticmethod
    def _vector_literal(vector: list[float]) -> str:
        return "[" + ",".join(format(value, ".9g") for value in vector) + "]"

    def initialize(self) -> None:
        with self._lock:
            if self._initialized:
                return
            try:
                with psycopg.connect(self.database_url, connect_timeout=10) as connection:
                    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
                    connection.execute(f"""
                        CREATE TABLE IF NOT EXISTS {self.table_name} (
                            id TEXT PRIMARY KEY,
                            document_id TEXT NOT NULL,
                            filename TEXT NOT NULL,
                            page INTEGER,
                            chunk_index INTEGER NOT NULL,
                            text TEXT NOT NULL,
                            embedding vector({self.dimensions}) NOT NULL
                        )
                    """)
                    connection.execute(
                        f"CREATE INDEX IF NOT EXISTS {self.index_name} ON {self.table_name} "
                        "USING hnsw (embedding vector_cosine_ops)"
                    )
                    connection.execute(
                        f"CREATE INDEX IF NOT EXISTS idx_{self.table_name}_document "
                        f"ON {self.table_name}(document_id)"
                    )
                    connection.execute("""
                        CREATE TABLE IF NOT EXISTS rag_index_registry (
                            index_name TEXT PRIMARY KEY,
                            signature TEXT NOT NULL
                        )
                    """)
                    row = connection.execute(
                        "SELECT signature FROM rag_index_registry WHERE index_name = %s",
                        (self.table_name,),
                    ).fetchone()
                    if row is None or row[0] != self.signature:
                        connection.execute(f"DELETE FROM {self.table_name}")
                        connection.execute(
                            "UPDATE documents SET rag_status = 'pending', rag_error = NULL, "
                            "rag_indexed_at = NULL, updated_at = %s",
                            (datetime.now(UTC).isoformat(timespec="seconds"),),
                        )
                        connection.execute(
                            "INSERT INTO rag_index_registry(index_name, signature) "
                            "VALUES (%s, %s) ON CONFLICT(index_name) DO UPDATE "
                            "SET signature = excluded.signature",
                            (self.table_name, self.signature),
                        )
                self._initialized = True
            except Exception as error:
                raise RagError("Could not initialize the Cloud SQL vector index.") from error

    def upsert(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise RagError("Chunk and embedding counts do not match.")
        self.initialize()
        query = f"""
            INSERT INTO {self.table_name}
                (id, document_id, filename, page, chunk_index, text, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
            ON CONFLICT (id) DO UPDATE SET
                document_id = excluded.document_id,
                filename = excluded.filename,
                page = excluded.page,
                chunk_index = excluded.chunk_index,
                text = excluded.text,
                embedding = excluded.embedding
        """
        try:
            with psycopg.connect(self.database_url, connect_timeout=10) as connection:
                for chunk, embedding in zip(chunks, embeddings, strict=True):
                    if len(embedding) != self.dimensions:
                        raise RagError("Embedding dimension does not match the pgvector index.")
                    connection.execute(query, (
                        chunk.id, chunk.document_id, chunk.filename, chunk.page,
                        chunk.chunk_index, chunk.text, self._vector_literal(embedding),
                    ))
        except RagError:
            raise
        except Exception as error:
            raise RagError("Could not write chunks to Cloud SQL pgvector.") from error

    def delete_stale_chunks(self, document_id: str, keep_ids: set[str]) -> None:
        self.initialize()
        try:
            with psycopg.connect(self.database_url, connect_timeout=10) as connection:
                if keep_ids:
                    connection.execute(
                        f"DELETE FROM {self.table_name} WHERE document_id = %s "
                        "AND NOT (id = ANY(%s))",
                        (document_id, sorted(keep_ids)),
                    )
                else:
                    connection.execute(
                        f"DELETE FROM {self.table_name} WHERE document_id = %s", (document_id,)
                    )
        except Exception as error:
            raise RagError("Could not reconcile stale Cloud SQL chunks.") from error

    def delete_document(self, document_id: str) -> None:
        self.initialize()
        try:
            with psycopg.connect(self.database_url, connect_timeout=10) as connection:
                connection.execute(
                    f"DELETE FROM {self.table_name} WHERE document_id = %s", (document_id,)
                )
        except Exception as error:
            raise RagError("Could not remove Cloud SQL document chunks.") from error

    def get_document_chunks(self, document_id: str) -> list[dict[str, Any]]:
        return self.get_chunks([document_id])

    def get_chunks(self, document_ids: list[str] | None = None) -> list[dict[str, Any]]:
        self.initialize()
        if document_ids == []:
            return []
        query = f"SELECT id, document_id, filename, page, chunk_index, text FROM {self.table_name}"
        params: tuple[Any, ...] = ()
        if document_ids is not None:
            query += " WHERE document_id = ANY(%s)"
            params = (sorted(set(document_ids)),)
        query += " ORDER BY document_id, page NULLS FIRST, chunk_index, id"
        try:
            with psycopg.connect(self.database_url, connect_timeout=10) as connection:
                rows = connection.execute(query, params).fetchall()
        except Exception as error:
            raise RagError("Could not read Cloud SQL chunks for lexical search.") from error
        return [
            {
                "id": row[0],
                "text": row[5],
                "metadata": {
                    "document_id": row[1],
                    "filename": row[2],
                    "page": row[3] or 0,
                    "chunk_index": row[4],
                },
            }
            for row in rows
        ]

    def get_embeddings(self, chunk_ids: list[str]) -> dict[str, list[float]]:
        self.initialize()
        if not chunk_ids:
            return {}
        try:
            with psycopg.connect(self.database_url, connect_timeout=10) as connection:
                rows = connection.execute(
                    f"SELECT id, embedding::text FROM {self.table_name} WHERE id = ANY(%s)",
                    (chunk_ids,),
                ).fetchall()
        except Exception as error:
            raise RagError("Could not read Cloud SQL vectors for hybrid retrieval.") from error
        vectors = {}
        for chunk_id, encoded in rows:
            values = encoded.strip("[]").split(",")
            vectors[chunk_id] = _vector_to_list([float(value) for value in values])
        return vectors

    def query_dense(
        self,
        query_vector: list[float],
        *,
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        self.initialize()
        if len(query_vector) != self.dimensions:
            raise RagError("Query embedding dimension does not match the pgvector index.")
        literal = self._vector_literal(query_vector)
        query = (
            f"SELECT id, document_id, filename, page, chunk_index, text, "
            f"embedding <=> %s::vector AS distance FROM {self.table_name}"
        )
        params: list[Any] = [literal]
        if document_ids is not None:
            if not document_ids:
                return []
            query += " WHERE document_id = ANY(%s)"
            params.append(sorted(set(document_ids)))
        query += " ORDER BY embedding <=> %s::vector LIMIT %s"
        params.extend([literal, top_k])
        try:
            with psycopg.connect(self.database_url, connect_timeout=10) as connection:
                rows = connection.execute(query, params).fetchall()
        except Exception as error:
            raise RagError("Could not search Cloud SQL pgvector.") from error
        return [
            {
                "id": row[0],
                "text": row[5],
                "metadata": {
                    "document_id": row[1],
                    "filename": row[2],
                    "page": row[3] or 0,
                    "chunk_index": row[4],
                },
                "distance": float(row[6]),
            }
            for row in rows
        ]

    def count(self) -> int:
        self.initialize()
        try:
            with psycopg.connect(self.database_url, connect_timeout=10) as connection:
                return int(connection.execute(
                    f"SELECT count(*) FROM {self.table_name}"
                ).fetchone()[0])
        except Exception as error:
            raise RagError("Could not count Cloud SQL chunks.") from error


def _chunk_metadata(chunk: DocumentChunk) -> dict[str, Any]:
    return {
        "document_id": chunk.document_id,
        "filename": chunk.filename,
        "page": chunk.page if chunk.page is not None else 0,
        "page_label": chunk.page_label,
        "chunk_index": chunk.chunk_index,
    }


def _retrieved_chunk_from_row(row: dict[str, Any]) -> RetrievedChunk:
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        raise RagError("A stored chunk is missing its provenance metadata.")
    page_number = int(metadata.get("page", 0))
    return RetrievedChunk(
        id=str(row["id"]),
        document_id=str(metadata["document_id"]),
        filename=str(metadata["filename"]),
        page=page_number if page_number > 0 else None,
        chunk_index=int(metadata["chunk_index"]),
        text=str(row["text"]),
        score=0.0,
        retrieval_method="sparse",
    )


def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold())


def _bm25_rank(query: str, rows: list[dict[str, Any]]) -> list[tuple[str, float]]:
    """Rank a bounded local corpus with BM25 over Unicode word tokens."""

    query_terms = set(_tokens(query))
    if not query_terms or not rows:
        return []
    tokenized: list[tuple[str, list[str]]] = [
        (str(row["id"]), _tokens(str(row.get("text", ""))))
        for row in rows
        if isinstance(row.get("text"), str)
    ]
    if not tokenized:
        return []
    document_frequencies: dict[str, int] = {}
    for _chunk_id, terms in tokenized:
        for term in set(terms):
            document_frequencies[term] = document_frequencies.get(term, 0) + 1
    average_length = sum(len(terms) for _chunk_id, terms in tokenized) / len(tokenized)
    average_length = max(average_length, 1.0)
    k1 = 1.5
    b = 0.75
    ranked: list[tuple[str, float]] = []
    for chunk_id, terms in tokenized:
        counts: dict[str, int] = {}
        for term in terms:
            if term in query_terms:
                counts[term] = counts.get(term, 0) + 1
        score = 0.0
        for term, frequency in counts.items():
            document_frequency = document_frequencies[term]
            inverse_frequency = math.log(
                1 + (len(tokenized) - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            denominator = frequency + k1 * (1 - b + b * len(terms) / average_length)
            score += inverse_frequency * (frequency * (k1 + 1) / denominator)
        if score > 0:
            ranked.append((chunk_id, score))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked


class RagIndex:
    """Chunk documents and use either local Chroma or shared Cloud SQL pgvector."""

    def __init__(
        self,
        persist_dir: str,
        *,
        embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        chunk_size: int = 900,
        chunk_overlap: int = 120,
        embedder: Any | None = None,
        reranker: Any | None = None,
        reranker_model: str = "BAAI/bge-reranker-v2-m3-int8",
        model_cache_dir: str | None = None,
        vector_backend: str = "chroma",
        database_url: str | None = None,
        embedding_dimensions: int = 384,
    ) -> None:
        if chunk_size < 1 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("Invalid RAG chunk size or overlap.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model
        self.vector_backend = vector_backend
        self.embedding_dimensions = embedding_dimensions
        cache_dir = model_cache_dir or str(Path(persist_dir).expanduser().resolve() / "models")
        self.embedder = (
            embedder
            if embedder is not None
            else FastEmbedDenseEmbedder(
                embedding_model,
                cache_dir=cache_dir,
            )
        )
        self.reranker = (
            reranker
            if reranker is not None
            else FastEmbedMultilingualReranker(
                reranker_model,
                cache_dir=cache_dir,
            )
        )
        if vector_backend == "pgvector":
            if not database_url:
                raise ValueError("The pgvector backend requires DATABASE_URL.")
            signature = (
                f"{embedding_model}:{embedding_dimensions}:{chunk_size}:{chunk_overlap}"
            )
            self.store = PgVectorChunkStore(
                database_url, embedding_model, embedding_dimensions, signature
            )
        elif vector_backend == "chroma":
            self.store = ChromaChunkStore(persist_dir, embedding_model)
        else:
            raise ValueError("Unknown RAG vector backend.")
        self._lock = threading.RLock()

    def initialize(self) -> None:
        initialize = getattr(self.store, "initialize", None)
        if initialize:
            initialize()

    def index_document(self, document: dict[str, Any]) -> list[DocumentChunk]:
        chunks = chunk_document_pages(
            document, chunk_size=self.chunk_size, overlap=self.chunk_overlap
        )
        with self._lock:
            try:
                embeddings = self.embedder.embed_documents([chunk.text for chunk in chunks])
                self.store.upsert(chunks, embeddings)
                self.store.delete_stale_chunks(str(document["id"]), {chunk.id for chunk in chunks})
            except RagError:
                raise
            except Exception as error:
                raise RagError("Could not index this document.") from error
        return chunks

    def delete_document(self, document_id: str) -> None:
        self.store.delete_document(document_id)

    def search_dense(
        self,
        query: str,
        *,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve nearest chunks, restricted to explicitly allowed document IDs."""

        query = query.strip()
        if not query or len(query) > 2_000:
            raise ValueError("query must contain 1 to 2000 characters")
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")
        allowed_ids = sorted(set(document_ids)) if document_ids is not None else None
        if allowed_ids == []:
            return []
        if self.store.count() == 0:
            return []
        try:
            with self._lock:
                query_vector = self.embedder.embed_query(query)
                result = self.store.query_dense(
                    query_vector, top_k=top_k, document_ids=allowed_ids
                )
        except ValueError:
            raise
        except RagError:
            raise
        except Exception as error:
            raise RagError("Could not search the local document index.") from error

        retrieved: list[RetrievedChunk] = []
        for row in result:
            chunk_id = row.get("id")
            text = row.get("text")
            metadata = row.get("metadata")
            distance = row.get("distance")
            if not isinstance(metadata, dict) or not isinstance(text, str):
                continue
            try:
                page_number = int(metadata.get("page", 0))
                score = max(0.0, min(1.0, 1.0 - float(distance)))
                retrieved.append(
                    RetrievedChunk(
                        id=str(chunk_id),
                        document_id=str(metadata["document_id"]),
                        filename=str(metadata["filename"]),
                        page=page_number if page_number > 0 else None,
                        chunk_index=int(metadata["chunk_index"]),
                        text=text,
                        score=score,
                        dense_score=score,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return retrieved

    def search_hybrid(
        self,
        query: str,
        *,
        top_k: int = 5,
        dense_candidates: int = 20,
        sparse_candidates: int = 20,
        document_ids: list[str] | None = None,
        rrf_constant: int = 60,
    ) -> list[RetrievedChunk]:
        """Fuse semantic and BM25 rankings with Reciprocal Rank Fusion."""

        if not 1 <= dense_candidates <= 100 or not 1 <= sparse_candidates <= 100:
            raise ValueError("Candidate counts must be between 1 and 100")
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")
        if not 1 <= rrf_constant <= 200:
            raise ValueError("rrf_constant must be between 1 and 200")
        dense = self.search_dense(query, top_k=dense_candidates, document_ids=document_ids)
        all_chunks = self.store.get_chunks(document_ids)
        sparse_ranked = _bm25_rank(query, all_chunks)[:sparse_candidates]
        by_id = {chunk.id: chunk for chunk in dense}
        sparse_scores = {chunk_id: score for chunk_id, score in sparse_ranked}
        for chunk_id, _score in sparse_ranked:
            if chunk_id not in by_id:
                row = next(item for item in all_chunks if item["id"] == chunk_id)
                by_id[chunk_id] = _retrieved_chunk_from_row(row)

        missing_dense_ids = [
            chunk_id for chunk_id, chunk in by_id.items() if chunk.dense_score is None
        ]
        if missing_dense_ids:
            query_vector = self.embedder.embed_query(query)
            query_norm = math.sqrt(sum(value * value for value in query_vector))
            stored_vectors = self.store.get_embeddings(missing_dense_ids)
            for chunk_id in missing_dense_ids:
                vector = stored_vectors.get(chunk_id)
                if vector is None or len(vector) != len(query_vector):
                    raise RagError("A hybrid candidate has an invalid stored embedding.")
                vector_norm = math.sqrt(sum(value * value for value in vector))
                denominator = query_norm * vector_norm
                similarity = (
                    sum(left * right for left, right in zip(query_vector, vector, strict=True))
                    / denominator
                    if denominator
                    else 0.0
                )
                score = max(0.0, min(1.0, similarity))
                by_id[chunk_id] = replace(by_id[chunk_id], score=score, dense_score=score)

        rrf_scores: dict[str, float] = {}
        for rank, chunk in enumerate(dense, start=1):
            rrf_scores[chunk.id] = rrf_scores.get(chunk.id, 0.0) + 1 / (rrf_constant + rank)
        for rank, (chunk_id, _score) in enumerate(sparse_ranked, start=1):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1 / (rrf_constant + rank)

        sparse_rank_score_max = sparse_ranked[0][1] if sparse_ranked else 0.0
        fused: list[RetrievedChunk] = []
        for chunk_id, rrf_score in rrf_scores.items():
            chunk = by_id[chunk_id]
            sparse_score = sparse_scores.get(chunk_id)
            normalized_sparse = (
                sparse_score / sparse_rank_score_max
                if sparse_score is not None and sparse_rank_score_max > 0
                else None
            )
            fused.append(
                replace(
                    chunk,
                    retrieval_method="hybrid",
                    dense_score=chunk.dense_score,
                    sparse_score=normalized_sparse,
                    rrf_score=rrf_score,
                )
            )
        fused.sort(
            key=lambda item: (
                -(item.rrf_score or 0.0),
                -(item.dense_score or 0.0),
                item.id,
            )
        )
        return fused[:top_k]

    def search_reranked(
        self,
        query: str,
        *,
        top_k: int = 5,
        dense_candidates: int = 20,
        sparse_candidates: int = 20,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Apply multilingual cross-encoder scoring to hybrid retrieval candidates."""

        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")
        candidates = self.search_hybrid(
            query,
            top_k=max(dense_candidates, sparse_candidates),
            dense_candidates=dense_candidates,
            sparse_candidates=sparse_candidates,
            document_ids=document_ids,
        )
        if not candidates:
            return []
        try:
            scores = self.reranker.rerank_scores(query, [chunk.text for chunk in candidates])
        except RagError:
            raise
        except Exception as error:
            raise RagError("Could not rerank retrieved document chunks.") from error
        if len(scores) != len(candidates):
            raise RagError(
                "The reranker returned a score count that does not match the candidates."
            )
        reranked = [
            replace(
                chunk,
                retrieval_method="hybrid_reranked",
                rerank_score=float(score),
            )
            for chunk, score in zip(candidates, scores, strict=True)
        ]
        reranked.sort(
            key=lambda item: (
                -(item.rerank_score if item.rerank_score is not None else float("-inf")),
                -(item.rrf_score or 0.0),
                item.id,
            )
        )
        return reranked[:top_k]


@lru_cache(maxsize=8)
def _cached_rag_index(
    persist_dir: str,
    embedding_model: str,
    reranker_model: str,
    chunk_size: int,
    chunk_overlap: int,
    vector_backend: str,
    database_url: str | None,
    embedding_dimensions: int,
) -> RagIndex:
    return RagIndex(
        persist_dir,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        model_cache_dir=str(Path(persist_dir).expanduser().resolve() / "models"),
        vector_backend=vector_backend,
        database_url=database_url,
        embedding_dimensions=embedding_dimensions,
    )


def get_rag_index(settings: Any) -> RagIndex:
    """Share one index instance for matching application settings."""

    database_url = settings.database_url.get_secret_value() if settings.database_url else None
    vector_backend = settings.rag_vector_backend
    if vector_backend == "auto":
        vector_backend = "pgvector" if database_url else "chroma"

    return _cached_rag_index(
        settings.rag_store_dir,
        settings.rag_embedding_model,
        settings.rag_reranker_model,
        settings.rag_chunk_size,
        settings.rag_chunk_overlap,
        vector_backend,
        database_url,
        settings.rag_embedding_dimensions,
    )
