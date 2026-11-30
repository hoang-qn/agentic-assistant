# Agentic Assistant

Chat assistant with a FastAPI backend, LangChain streaming, and a single-page HTML interface.

## Requirements

- Python 3.11 or newer
- [`uv`](https://docs.astral.sh/uv/)
- An OpenAI or Gemini API key for cloud chat (optional)
- A running vLLM OpenAI-compatible server for Local mode

## Setup

```bash
uv sync --extra dev
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env` to use Cloud · OpenAI. To use Gemini, set `GEMINI_API_KEY`
and select Cloud · Gemini in the chat provider selector. `GEMINI_MODEL` defaults to
`gemini-3.8-flash`. Gemini uses Google's OpenAI-compatible endpoint, so no additional SDK
installation is needed. Keep the API key in `.env`; do not put it in the frontend.
Set `TAVILY_API_KEY` to enable web search. Without it, chat and local vLLM still work, while
web searches return a clear configuration message.

For Local mode on an Apple Silicon Mac with macOS 15 or newer, install vLLM-Metal first:

```bash
brew tap vllm-project/vllm-metal https://github.com/vllm-project/vllm-metal
brew install vllm-project/vllm-metal/vllm-metal
```

If Homebrew requires newer Command Line Tools, either update them in System Settings → General → Software Update, or use the official stable installer with prebuilt wheels:

```bash
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh | bash -s -- --stable
source ~/.venv-vllm-metal/bin/activate
```

Activate `~/.venv-vllm-metal` in each new Terminal before running `vllm`.

Then start a vLLM server with a chat model and matching API key:

```bash
vllm serve mlx-community/Qwen3-8B-4bit \
  --host 127.0.0.1 \
  --port 8001 \
  --api-key local-vllm \
  --gpu-memory-utilization 0.5 \
  --max-model-len 3072 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

The example `.env` points to `http://127.0.0.1:8001/v1`, uses `local-vllm` as the key, and selects `mlx-community/Qwen3-8B-4bit`. Set `VLLM_BASE_URL`, `VLLM_API_KEY`, and `VLLM_MODEL` to match your server. The chat screen lets you choose Cloud · OpenAI, Cloud · Gemini, or Local · vLLM for each request; Local sends requests only to the configured vLLM endpoint and does not fall back to a cloud provider.

The app can run on this Mac and connect to a vLLM server on another machine by changing `VLLM_BASE_URL`. Native macOS CPU support in vLLM is experimental; Apple Silicon GPU acceleration is available through the community-maintained vLLM-Metal plugin. See the [vLLM installation guide](https://docs.vllm.ai/en/stable/getting_started/installation/) for platform details.

OpenAI and vLLM use the model IDs configured through environment variables. When Cloud · Gemini is selected, choose Gemini 3.8 Flash, Gemini 3.6 Flash, or Gemini 3.1 Flash Lite directly in the chat composer; the initial selection follows `GEMINI_MODEL` and is remembered in that browser.

## Run

```bash
uv run uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. The health endpoint is <http://127.0.0.1:8000/health>.

## Public demo for a small group

For the Cloud Run + Neon deployment, follow [deploy/CLOUD_RUN.md](deploy/CLOUD_RUN.md).
It persists demo conversations and shared rate counters in Neon. Document uploads and
other write actions remain disabled there. The image includes one fictional employee
handbook, which is indexed on startup so visitors can try document Q&A without uploading files.

The app has an opt-in `DEMO_MODE=true` for a CV or portfolio link. It requires separate
`DATABASE_PATH`, `UPLOAD_DIR`, and `RAG_STORE_DIR` values so private local data cannot be
served by accident. Copy `deploy/demo.env.example` to a server-only environment file and set
your Gemini API key there. The demo accepts Gemini requests only. Visitor conversations are
isolated with a random, HTTP-only cookie and removed after seven days. Each visitor has ten
chat requests and ten new conversations per UTC day by default; the whole demo has a 200-request
and 200-conversation daily cap. These caps bound API use but visitors can exhaust the shared cap.

The public demo disables document uploads and changes, long-term memory, MCP, browser, Gmail,
calendar, task and notification actions. It leaves chat, calculator, date/time, Tavily web
search and read-only access to the bundled fictional handbook available. Its extracted text and
vector index live on the instance's temporary disk and are recreated at startup. Rate limits and
visitor cookies are suitable for a small public preview, not a multi-user production account system.

For an always-on VM, create a dedicated non-root `agentic` user, copy the project to
`/opt/agentic-assistant`, install dependencies in `.venv`, and create a writable
`data/demo` directory. Install `deploy/agentic-demo.service.example` as a systemd service and
replace the hostname in `deploy/Caddyfile.example` before enabling Caddy. Put your real secrets
in `/etc/agentic-assistant/demo.env`, readable only by the service user. The app listens on
`127.0.0.1:8000`; expose only HTTPS ports 80/443 through the VM firewall. Configure DNS to
point the hostname at the VM. Test the ARM build of Chroma/FastEmbed on the chosen VM before
linking the site from a CV. Back up `data/demo` if retaining demo chat matters.

The chat endpoint accepts a JSON body containing `message` and streams Server-Sent Events:

```bash
curl -N http://127.0.0.1:8000/api/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"Xin chào"}'
```

The browser creates and sends a `conversation_id` automatically. API clients can create a conversation with `POST /api/conversations`, then include the returned ID in each `/api/chat/stream` body to keep context across turns. Calls without an ID start a new conversation.

Choose the local vLLM server with `provider: "local"`:

```bash
curl -N http://127.0.0.1:8000/api/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"Xin chào","provider":"local"}'
```

The browser sends messages to the backend; cloud and vLLM credentials are never included in frontend code. Conversation metadata, visible messages, and LangGraph checkpoints are stored in `data/app.db`. The sidebar reopens the most recent conversation when the page loads, and each conversation has its own persistent thread ID.

The chat uses LangChain `create_agent` for the model/tool loop. Tools are explicitly registered in `app/tools.py` and selected by request intent so local vLLM is not given every integration schema on each turn. Tool names and status stream to the chat UI. Configure `MAX_TOOL_CALLS`, `TOOL_TIMEOUT_SECONDS`, and `TOOL_MAX_RETRIES` in `.env` to set per-turn execution limits. Automatic retries default to zero to avoid repeating a tool that may have side effects.

`web_search` uses the Tavily Search API. It supports general or news searches, up to five results,
publication date filters, and included or excluded domains. Results are ordered by relevance score,
with newer publication dates first when relevance scores tie. An answer can cite at most five unique
sources; source links, snippets, and publication dates are saved with assistant messages and remain
visible when a conversation is reopened.
Questions about changing facts run web search or a dedicated live-data tool before the model
answers. If the source returns no usable data, the assistant should say it cannot verify the fact.

`web_fetch` reads public HTML and plain-text pages. It validates DNS results and pins each
connection to a checked public IP, revalidates redirects, extracts readable text, and bounds
downloads and model input. Fetched page titles, final URLs, retrieval timestamps, and excerpts
are added to the same citation list as search results.

The sidebar uploads PDF, DOCX, TXT, and Markdown files by file picker or drag-and-drop. Files are
limited to 10 MB by default (`MAX_UPLOAD_BYTES`), stored under `UPLOAD_DIR` with random internal
names, and listed in the local SQLite database. You can preview or delete an uploaded file. PDF
text is extracted page by page; DOCX/TXT/MD text is extracted as a document. Scanned PDFs without a
text layer need OCR and are reported as unsupported. Ask about an uploaded document in chat; the
agent can read its extracted text and refer to PDF page numbers. Uploads are indexed in the
persistent local Chroma store using FastEmbed multilingual embeddings; hybrid BM25/vector search
and a local ColBERT reranker select evidence. The persistent Chroma client stores vectors on disk
for this local installation; switch to server-backed Chroma before production or shared hosting.
The selected multilingual embedding and reranking models are listed in the
[FastEmbed supported-model documentation](https://qdrant.github.io/fastembed/examples/Supported_Models/);
Chroma's [persistent client reference](https://docs.trychroma.com/reference/python) describes its
local storage mode. Retrieved citations open the source document preview at the referenced page.
Model files download on first use and stay under `RAG_STORE_DIR/models`.
Configure `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, candidate counts, `RAG_TOP_K`,
`RAG_MIN_RELEVANCE_SCORE`, `RAG_RERANK_ENABLED`, and `RAG_RERANK_SCORE_MARGIN` in `.env`.
Run `uv run python -m scripts.evaluate_rag` to compare dense, hybrid, reranked, and confidence-
filtered retrieval on the fixed bilingual evaluation set. Upload and management endpoints are
`POST /api/files`, `GET /api/files`, `GET /api/files/{id}`, `POST /api/files/{id}/index`, and
`DELETE /api/files/{id}`.

The calculator supports `+`, `-`, `*`, `/`, `^` or `**`, parentheses, `sqrt(...)`, and postfix percentages (`10%` means `0.1`, so `200 * 10%` is `20`). The `simple_interest` tool returns the interest and total for a principal, annual percentage rate, and duration. Expressions are parsed with a restricted grammar; they are never evaluated as Python code.

The `datetime_tool` supports current local time, timezone conversion, date differences, relative calendar dates, and weekdays. Set `DEFAULT_TIMEZONE` to an IANA name such as `Asia/Ho_Chi_Minh`; conversion rejects local times that are ambiguous or skipped by daylight saving changes unless the input specifies a UTC offset.

The model uses up to 24 recent messages and 6,000 characters by default; local vLLM uses a smaller internal cap for its 3,072-token window. New messages are limited to 3,000 characters by default. When recent context reaches 80% of the configured message or character budget, the app summarizes older turns and sends only the unsummarized recent turns plus that summary to the model. Full messages remain available in the history UI and SQLite. Configure `CONTEXT_COMPACT_THRESHOLD` (default `0.8`), `MAX_CONTEXT_MESSAGES`, `MAX_CONTEXT_CHARS`, and `MAX_INPUT_CHARS` in `.env` to change these defaults. This threshold uses the app's context budget; provider token counts can differ.

Conversation endpoints are available at `GET /api/conversations`, `POST /api/conversations`, `GET /api/conversations/{id}/messages`, `PATCH /api/conversations/{id}`, and `DELETE /api/conversations/{id}`. Deleting a conversation also removes its messages and LangGraph checkpoints.

Long-term memory is opt-in: ask the assistant to remember or forget a preference/fact, or manage
entries in the sidebar. Memories are stored in the same local SQLite database, keyed so a repeated
fact updates its existing entry. The app retrieves relevant facts and saved preferences in new
conversations. It rejects content that looks like credentials, payment details, or sensitive
identifiers. The current app has one local user profile and no login or multi-user separation. When
Cloud is selected, relevant memory is included in the prompt sent to OpenAI; Local sends it only to
the configured vLLM server. Memory endpoints are `GET /api/memories`, `POST /api/memories`,
`PATCH /api/memories/{id}`, and `DELETE /api/memories/{id}`.

## Agent harness and diagnostics

Each agent turn has a maximum tool-call budget. Every tool call is schema validated, has a
timeout, and may be retried only up to `TOOL_MAX_RETRIES`. Write operations produce an approval
proposal and are never reported as completed before approval. HTTP requests return an
`X-Request-ID`; structured JSON logs use the same ID for request and downstream tool events.
Logs include route, status, tool name, outcome, duration and retry count. They do not include
prompts, tool arguments, provider credentials or returned document text.

`uv run pytest -q` runs the offline regression suite; `uv run ruff check app tests scripts`
runs static checks. The GitHub Actions workflow runs both for each push and pull request.
`scripts/evaluate_rag.py` compares dense, hybrid and reranked retrieval on a fixed bilingual
fixture. Its metrics describe retrieval support on that fixture and are not a general model
quality guarantee.

## Skills and advanced integrations

The app loads `skills/*/SKILL.md` from `SKILLS_DIR` on each turn. Each file declares a name,
description, trigger phrases and a tool allowlist. `GET /api/skills` lists the available skills;
`/skill web_research` and `/skill document_qa` select one explicitly. Research runs up to three
focused web searches, deduplicates and reads the strongest sources, then asks the model to
synthesize with citations and explicit gaps. Use `/collaborate <question>` to run independent
web research and uploaded-document retrieval in parallel before the main model compares them.
The same route is selected for requests combining recent research with uploaded documents.

MCP support is optional. Install with `uv sync --extra dev --extra mcp`, copy
`config/mcp_servers.example.json` to `config/mcp_servers.json`, and edit its local stdio command
or remote HTTPS URL. The file is an explicit server and tool allowlist. List connection status
and discovered schemas at `GET /api/mcp/servers`. Put read-only tools in `read_only_tools`;
other allowed MCP calls create an approval request. Configured MCP tools are offered to the
model router, which selects them based on the user's request. A short schema cache avoids
rediscovering definitions on every turn; actual calls still open a fresh connection. If the SDK
or a server is unavailable, chat continues without that server's tools. The Docker image includes
only the example config, never the local config or its credentials. For production, provide
private MCP configuration through a protected runtime mount and credentials through a secret
manager.
Local entries can pass an `env` string map; remote entries can pass a `headers` string map for
authentication. The live config file is ignored by Git, so keep any credentials there private.

Weather uses Open-Meteo; currency conversion uses Frankfurter reference rates; public GitHub
repository, issue and release lookup needs no token. `GITHUB_TOKEN` adds authenticated access.
`GITHUB_TASK_REPO=owner/repo` chooses where task issues are listed or created. Gmail and Google
Calendar require `GOOGLE_ACCESS_TOKEN` or all three OAuth refresh fields:
`GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, and `GOOGLE_REFRESH_TOKEN`. The refresh flow is
automatic, but you must obtain those credentials from your own Google OAuth client with Gmail
and Calendar scopes. Telegram requires `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`. Keep all
credentials in `.env`, which is ignored by Git. These integrations use bounded requests and
return configuration errors when their credentials are missing.

Sending email, creating a Gmail draft or calendar event, creating/updating a GitHub issue,
sending Telegram text, clicking in the browser and mutating MCP calls first create a proposal.
The sidebar shows the exact payload with **Phê duyệt** and **Từ chối** buttons. Approval is an
explicit API action (`POST /api/actions/{id}/approve` with `X-Agentic-Approval: yes`). Each
proposal can be claimed only once. If the provider times out after a send, its status becomes
`uncertain`; the app will not retry it automatically, because the external action might have
succeeded. View action status at `GET /api/actions`.

Browser automation is optional: `uv sync --extra dev --extra browser` followed by
`uv run playwright install chromium`. Set `BROWSER_ALLOWED_DOMAINS` to a comma-separated list
such as `example.com`. Without this allowlist, `browser_open` refuses navigation. Each
conversation gets its own isolated Playwright browser context. The agent can open pages,
observe text and controls, and fill fields; every click requires sidebar approval. The browser
blocks requests to domains outside the configured list.

To keep both optional integrations installed when starting through `uv`, run:

```bash
uv run --extra mcp --extra browser uvicorn app.main:app --reload
```

## Development

```bash
uv run pytest
uv run ruff check .
```
