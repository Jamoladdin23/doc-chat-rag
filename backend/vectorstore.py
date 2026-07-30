from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import chromadb
from chromadb.utils import embedding_functions

from backend.config import settings
from backend.ingestion import ParsedDocument


@dataclass
class RetrievedChunk:
    text: str
    source_filename: str
    page_number: int
    distance: float


@lru_cache(maxsize=1)
def _get_embedding_function():
    # Cached so the sentence-transformers model is loaded once per process.
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=settings.embedding_model
    )


@lru_cache(maxsize=1)
def _get_client():
    return chromadb.PersistentClient(
        path=str(settings.chroma_path),
        settings=chromadb.Settings(anonymized_telemetry=False),
    )


def _get_collection():
    client = _get_client()
    return client.get_or_create_collection(
        name=settings.collection_name,
        embedding_function=_get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


def document_already_ingested(doc_hash: str) -> bool:
    collection = _get_collection()
    existing = collection.get(where={"doc_hash": doc_hash}, limit=1)
    return len(existing.get("ids", [])) > 0


def upsert_document(doc: ParsedDocument) -> int:
    """Embed and upsert a single document's chunks.

    Uses stable IDs derived from doc_hash + chunk_index, so re-ingesting the
    same file is idempotent and never touches other documents' embeddings —
    this is what makes ingestion incremental rather than a full rebuild.
    """
    collection = _get_collection()

    ids = [f"{doc.doc_hash}:{c.chunk_index}" for c in doc.chunks]
    documents = [c.text for c in doc.chunks]
    metadatas = [
        {
            "source_filename": doc.source_filename,
            "page_number": c.page_number,
            "chunk_index": c.chunk_index,
            "doc_hash": doc.doc_hash,
        }
        for c in doc.chunks
    ]

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return len(ids)


def query(
    question: str, top_k: int | None = None, threshold: float | None = None
) -> list[RetrievedChunk]:
    """Semantic top-k retrieval, filtering out matches weaker than threshold.

    Chroma's cosine space returns *distance* (0 = identical, 2 = opposite);
    we convert to a similarity score (1 - distance/2) and drop anything below
    `threshold` so weak matches don't pollute the LLM context.
    """
    collection = _get_collection()
    k = top_k or settings.top_k
    min_similarity = threshold if threshold is not None else settings.similarity_threshold

    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[question],
        n_results=min(k, collection.count()),
    )

    chunks: list[RetrievedChunk] = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for text, meta, distance in zip(docs, metas, dists):
        similarity = 1 - (distance / 2)
        if similarity < min_similarity:
            continue
        chunks.append(
            RetrievedChunk(
                text=text,
                source_filename=meta["source_filename"],
                page_number=meta["page_number"],
                distance=distance,
            )
        )
    return chunks


def list_documents() -> list[dict]:
    """Return one summary entry per distinct ingested document."""
    collection = _get_collection()
    if collection.count() == 0:
        return []

    all_rows = collection.get(include=["metadatas"])
    by_hash: dict[str, dict] = {}
    for meta in all_rows.get("metadatas", []):
        h = meta["doc_hash"]
        entry = by_hash.setdefault(
            h,
            {
                "doc_hash": h,
                "source_filename": meta["source_filename"],
                "chunk_count": 0,
                "page_count": 0,
            },
        )
        entry["chunk_count"] += 1
        entry["page_count"] = max(entry["page_count"], meta["page_number"])
    return list(by_hash.values())


def delete_document(doc_hash: str) -> int:
    collection = _get_collection()
    existing = collection.get(where={"doc_hash": doc_hash})
    ids = existing.get("ids", [])
    if ids:
        collection.delete(ids=ids)
    return len(ids)
