# Agentic Assistant

Agentic Assistant is a conversational AI app that can choose and use tools, retrieve evidence
from documents, and explain where its answers came from. It combines a FastAPI service, a
LangGraph/LangChain agent, and a responsive browser chat interface.

[**Open the live demo**](https://agentic-assistant-demo-355632411131.asia-southeast1.run.app/)
· [Hướng dẫn dành cho người dùng](docs/HUONG_DAN_NGUOI_DUNG.md)

## What it can do

- **Chat with context:** maintain conversations, compact older context when needed, and optionally
  save user-approved preferences as memory.
- **Choose tools for a request:** use model-assisted routing with request-specific tool schemas,
  per-turn call budgets, validation, timeouts, and structured execution status.
- **Search the web:** retrieve current pages through Tavily, fetch readable public pages, and show
  concise citations with links and publication dates.
- **Ask questions about documents:** upload PDF, DOCX, text, Markdown, and common image formats;
  extract text, OCR scans, index content, and answer with document/page references.
- **Use hybrid RAG:** combine multilingual dense-vector retrieval, BM25 keyword search, reciprocal
  rank fusion, and a cross-encoder reranker. A built-in, read-only HR policy corpus demonstrates
  retrieval without requiring an upload.
- **Handle everyday tasks:** calculate expressions and simple interest, work with dates and time
  zones, check weather, and convert currencies.
- **Support safe, optional integrations:** connect MCP servers, GitHub, Gmail, Calendar, Telegram,
  or browser automation. Actions that can change external state require approval.
- **Offer guest and signed-in experiences:** Firebase Authentication supports email/password and
  Google sign-in; the public demo separates visitor data and applies usage limits.
- **Provide administration and evaluation:** manage demo usage through a protected admin view and
  evaluate routing, retrieval, citations, OCR, and recorded end-to-end observations.

## How a request is handled

```mermaid
flowchart LR
    U[User message] --> API[FastAPI API]
    API --> A[Agent and tool router]
    A -->|answer directly| M[Selected chat model]
    A -->|retrieve evidence| R[Hybrid RAG]
    A -->|current information| W[Web search and fetch]
    A -->|task| T[Calculator, date, weather, currency, or integration]
    R --> M
    W --> M
    T --> M
    M --> S[Stream answer, status, and citations]
    S --> U
```

Document ingestion extracts text and OCR where needed, splits it by document structure and length,
then stores chunks and metadata for retrieval. For a question, hybrid retrieval finds candidate
passages, rank fusion combines lexical and semantic results, and reranking selects evidence for
the model. Web and document content is treated as untrusted input; external actions use an approval
step.

## Technology

| Area | Technologies |
| --- | --- |
| User interface and API | HTML, CSS, JavaScript, FastAPI, Server-Sent Events |
| Agent orchestration | LangChain, LangGraph, model-assisted tool routing |
| Models | Gemini and OpenAI-compatible cloud providers |
| Retrieval | Cloud SQL pgvector in cloud, Chroma locally, FastEmbed, BM25, RRF, multilingual reranking |
| Documents | PyMuPDF, python-docx, PaddleOCR, Tesseract, Pillow, HEIC support |
| Identity and persistence | Firebase Authentication, Cloud SQL for PostgreSQL for cloud data, Google Cloud Storage for uploaded files; SQLite for local development |
| Deployment and automation | Docker, Google Cloud Run, Cloud Tasks, GitHub Actions |

Optional integrations are controlled by server configuration. The public demo intentionally enables
only a subset and applies quotas; see the [user guide](docs/HUONG_DAN_NGUOI_DUNG.md) for what visitors
can use and how their uploaded files are handled.

## Evaluation

The repository includes fixed benchmark fixtures and scripts for offline retrieval checks, live
router checks, and scoring human-labeled observations. Recorded benchmark results include:

- **RAG:** 100 bilingual questions over six fixture documents; reranked Recall@5 of **99.4%**,
  compared with **95.0%** for dense retrieval, and evidence phrase coverage of **99.1%**.
- **Tool routing:** 72 bilingual routing cases; action accuracy of **97.2%** and exact route match
  of **91.7%**.

These are fixture-specific measurements. The retrieval benchmark measures evidence retrieval, and
the routing benchmark does not execute tools or score final-answer correctness. See
[benchmark methodology](benchmarks/README.md) and the checked-in reports for details.

## Project documentation

- [Local setup, run, configuration, tests, and evaluations](docs/LOCAL_DEVELOPMENT.md)
- [Cloud Run deployment](deploy/CLOUD_RUN.md)
- [End-user guide](docs/HUONG_DAN_NGUOI_DUNG.md)
- [Benchmark fixtures and metric definitions](benchmarks/README.md)
