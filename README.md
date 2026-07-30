# Document Q&A Assistant (RAG Demo)

[![tests](https://github.com/Jamoladdin23/doc-chat-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/Jamoladdin23/doc-chat-rag/actions/workflows/tests.yml)

A retrieval-augmented generation (RAG) assistant for asking natural-language
questions about your own PDF/TXT/MD documents. Every answer is grounded
strictly in the uploaded documents and cited with source filename + page
number — the assistant explicitly refuses to answer from general knowledge
when the documents don't contain enough information.

Built as a portfolio/demo project with a real client/server split: a FastAPI
backend exposing a documented, authenticated REST API, and a Streamlit
frontend that talks to it over HTTP (not by importing backend code).

## Screenshots

| Chat with citations | Interactive API docs |
|---|---|
| ![Chat with citations](screenshots/01_chat_with_citations.png) | ![API docs](screenshots/04_api_docs.png) |

## What it does

- Upload PDF, TXT, or MD files (up to ~300 pages total, 20MB per file)
- Ask questions in a chat interface; answers cite the exact source file and
  page(s) they came from, with expandable source excerpts
- Multi-turn conversations — follow-up questions resolve using recent chat
  history
- Adding a new document is incremental: existing embeddings are never
  re-processed
- If the documents don't contain the answer, it says so instead of guessing
- A versioned REST API (`/api/v1/...`) so a client's own system can integrate
  directly instead of using the UI

## Architecture

```
┌─────────────────┐        HTTP (requests)        ┌──────────────────────┐
│  Streamlit UI    │ ─────────────────────────────▶ │   FastAPI backend    │
│  (frontend/app.py)│ ◀───────────────────────────── │   (backend/main.py)  │
└─────────────────┘                                 └──────────┬────────────┘
                                                                 │
                              ┌──────────────────────────────────┼───────────────────────────┐
                              │                                  │                           │
                    ┌─────────▼─────────┐             ┌──────────▼──────────┐      ┌──────────▼─────────┐
                    │ ingestion.py       │             │ vectorstore.py       │      │ rag.py              │
                    │ PDF/TXT/MD parsing │────chunks──▶│ ChromaDB (persistent)│◀────▶│ retrieval + prompt   │
                    │ validation, chunking│             │ BAAI/bge-small-en-v1.5│      │ construction + OpenAI│
                    └────────────────────┘             └──────────────────────┘      └──────────┬──────────┘
                                                                                                    │
                                                                                          ┌──────────▼──────────┐
                                                                                          │ OpenAI gpt-4o-mini   │
                                                                                          └──────────────────────┘
```

- **`backend/ingestion.py`** — validates and sanitizes uploads, extracts
  text page-by-page (PyMuPDF for PDF), chunks text with overlap, keeps
  `{source_filename, page_number, chunk_index}` metadata per chunk, and
  computes a content hash used to detect duplicate re-uploads.
- **`backend/vectorstore.py`** — embeds chunks with `BAAI/bge-small-en-v1.5`
  and stores them in a persistent local ChromaDB collection (`./chroma_db`).
  Chunk IDs are derived from `doc_hash:chunk_index`, so adding a new
  document never touches existing embeddings (incremental indexing).
- **`backend/rag.py`** — embeds the question, retrieves the top-k most
  similar chunks above a similarity threshold, folds recent chat history
  into the retrieval query for follow-ups, and builds a prompt that clearly
  delimits document content from instructions (mitigating prompt injection
  from malicious text inside an uploaded file) before calling
  `gpt-4o-mini`. Returns a fixed "not enough information" message — without
  ever calling the LLM — when no relevant chunks are found.
- **`backend/main.py`** — FastAPI app exposing `/api/v1/health`,
  `/api/v1/ingest`, `/api/v1/ask`, `/api/v1/documents` (list + delete).
  All endpoints except `/health` require an `X-API-Key` header. `/ask` is
  rate-limited (10 req/min/IP by default). Unhandled errors are logged
  server-side with full tracebacks and returned to clients as a generic,
  sanitized 500 response.
- **`frontend/app.py`** — Streamlit chat UI that calls the backend over
  HTTP only, so it demonstrates the same integration surface a client's
  own system would use.

## Running with Docker

The easiest way to run everything, no local Python setup required:

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY and API_SHARED_SECRET

docker compose up --build
```

Backend: `http://localhost:8000/docs` · Frontend: `http://localhost:8501`

## Setup (without Docker)

Requires Python 3.10 (newer versions may not have compatible wheels for
some dependencies, e.g. `chroma-hnswlib`).

```bash
python3.10 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set:
#   OPENAI_API_KEY=<your real OpenAI key>
#   API_SHARED_SECRET=<a long random string>
```

`.env` is never committed (see `.gitignore`) — only `.env.example` is
tracked, with placeholder values.

## Running it

Start the backend and frontend in two terminals (both need the venv active):

```bash
# Terminal 1 — backend
uvicorn backend.main:app --reload --port 8000

# Terminal 2 — frontend
streamlit run frontend/app.py
```

Open the Streamlit URL it prints (default `http://localhost:8501`). The UI
reads `BACKEND_URL` and `API_SHARED_SECRET` from `.env` to talk to the API.

Interactive API docs (Swagger UI) are available at
`http://localhost:8000/docs` once the backend is running.

## Adding documents

**Via the UI:** use the file uploader in the sidebar, then click "Ingest
document."

**Via the API directly** (useful for client-system integration):

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "X-API-Key: $API_SHARED_SECRET" \
  -F "file=@/path/to/document.pdf"
```

Re-uploading an identical file (same content) is a no-op — detected via a
content hash, so it won't duplicate chunks or re-embed anything. Adding a
genuinely new file only embeds that file's chunks; it never rebuilds or
re-touches the existing index.

Sample documents (3 public arXiv papers) are included in `data/sample_docs/`
for demoing without needing your own files.

## Running the tests

```bash
pytest tests/ -v
```

35 tests across ingestion, vector store, retrieval/generation, and the API
layer. Tests use an isolated temporary ChromaDB directory and never touch
your real `./chroma_db` or OpenAI account (LLM calls are mocked).

## Known limitations

Being upfront about scope, since this is a focused demo, not a production
system:

- **No OCR** — scanned/image-only PDFs with no embedded text layer will
  extract no text and fail ingestion.
- **English-only embeddings** — `BAAI/bge-small-en-v1.5` is optimized for
  English; retrieval quality will degrade on other languages.
- **Single shared API key** — there's no per-user auth, roles, or key
  rotation; one secret gates all API access, which is fine for a demo/
  single-tenant integration but not for multi-tenant production use.
- **In-memory chat sessions** — multi-turn conversation history lives in
  the FastAPI process's memory (not persisted, not shared across worker
  processes); restarting the backend clears all active sessions.
- **In-memory rate limiting** — the `/ask` rate limiter is per-process; it
  won't coordinate correctly across multiple backend instances behind a
  load balancer without a shared backend (e.g. Redis).
- **No user accounts, billing, or multi-tenancy** — intentionally out of
  scope for this demo.
- **Chunking is character-based, not semantic** — chunks are split by a
  fixed character window with overlap, not by sentence/paragraph
  boundaries, which can occasionally split a sentence mid-thought.
- **No PDF layout/table awareness** — text is extracted in reading order
  via PyMuPDF; complex multi-column layouts or tables may extract in a
  visually unexpected order.
