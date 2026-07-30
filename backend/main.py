import logging
import uuid
from collections import defaultdict

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from backend.config import settings
from backend.ingestion import ValidationError, parse_and_chunk
from backend.rag import ChatTurn, answer_question
from backend.vectorstore import delete_document as vs_delete_document
from backend.vectorstore import document_already_ingested, list_documents, upsert_document

logger = logging.getLogger("rag_demo")
logging.basicConfig(level=logging.INFO)

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="RAG Document Q&A API",
    version="1.0.0",
    description=(
        "REST API for a retrieval-augmented document Q&A assistant. "
        "Upload PDF/TXT/MD documents and ask grounded, cited questions about them. "
        "All endpoints except /health require an `X-API-Key` header."
    ),
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# In-memory per-session chat history for multi-turn conversations.
# Demo-scale only: not persisted, not shared across processes.
_SESSIONS: dict[str, list[ChatTurn]] = defaultdict(list)
_MAX_HISTORY_TURNS = 12


def require_api_key(x_api_key: str = Header(default="")) -> None:
    if not settings.api_shared_secret or x_api_key != settings.api_shared_secret:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error."},
    )


class IngestResponse(BaseModel):
    source_filename: str
    chunks_added: int
    already_existed: bool


class AskRequest(BaseModel):
    question: str
    session_id: str | None = None
    top_k: int | None = None


class CitationOut(BaseModel):
    source_filename: str
    page_number: int


class SourceSnippet(BaseModel):
    source_filename: str
    page_number: int
    snippet: str


class AskResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[CitationOut]
    sources: list[SourceSnippet]


class DocumentOut(BaseModel):
    doc_hash: str
    source_filename: str
    chunk_count: int
    page_count: int


@app.get("/api/v1/health", tags=["system"])
def health() -> dict:
    """Liveness/readiness check. No authentication required."""
    return {"status": "ok"}


@app.post(
    "/api/v1/ingest",
    response_model=IngestResponse,
    dependencies=[Depends(require_api_key)],
    tags=["documents"],
)
async def ingest(file: UploadFile = File(...)) -> IngestResponse:
    """Upload and index a PDF, TXT, or MD file (max size set by MAX_FILE_MB).

    Re-uploading an identical file is a no-op (detected via content hash) —
    ingestion is incremental and never re-embeds existing documents.
    """
    content = await file.read()
    try:
        parsed = parse_and_chunk(file.filename or "upload", content)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if document_already_ingested(parsed.doc_hash):
        return IngestResponse(
            source_filename=parsed.source_filename, chunks_added=0, already_existed=True
        )

    added = upsert_document(parsed)
    return IngestResponse(
        source_filename=parsed.source_filename, chunks_added=added, already_existed=False
    )


@app.post(
    "/api/v1/ask",
    response_model=AskResponse,
    dependencies=[Depends(require_api_key)],
    tags=["qa"],
)
@limiter.limit(f"{settings.rate_limit_per_min}/minute")
async def ask(request: Request, body: AskRequest) -> AskResponse:
    """Ask a question grounded in the ingested documents.

    Pass the `session_id` returned from a previous call to continue a
    multi-turn conversation; omit it to start a new session.
    """
    session_id = body.session_id or str(uuid.uuid4())
    history = _SESSIONS[session_id]

    result = answer_question(body.question, history=history, top_k=body.top_k)

    history.append(ChatTurn(role="user", content=body.question))
    history.append(ChatTurn(role="assistant", content=result.answer))
    del history[: max(0, len(history) - _MAX_HISTORY_TURNS)]

    return AskResponse(
        session_id=session_id,
        answer=result.answer,
        citations=[CitationOut(source_filename=c.source_filename, page_number=c.page_number) for c in result.citations],
        sources=[
            SourceSnippet(
                source_filename=c.source_filename,
                page_number=c.page_number,
                snippet=c.text[:400],
            )
            for c in result.retrieved_chunks
        ],
    )


@app.get(
    "/api/v1/documents",
    response_model=list[DocumentOut],
    dependencies=[Depends(require_api_key)],
    tags=["documents"],
)
def get_documents() -> list[DocumentOut]:
    """List all documents currently indexed."""
    return [DocumentOut(**d) for d in list_documents()]


@app.delete(
    "/api/v1/documents/{doc_hash}",
    dependencies=[Depends(require_api_key)],
    tags=["documents"],
)
def delete_document_endpoint(doc_hash: str) -> dict:
    """Remove a document and all its chunks from the index."""
    removed = vs_delete_document(doc_hash)
    if removed == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted_chunks": removed}
