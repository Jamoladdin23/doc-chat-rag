from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

import fitz  # PyMuPDF

from backend.config import settings

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}


class ValidationError(ValueError):
    """Raised when an uploaded file fails validation."""


@dataclass
class Chunk:
    text: str
    page_number: int
    chunk_index: int


@dataclass
class ParsedDocument:
    source_filename: str
    doc_hash: str
    chunks: list[Chunk]


def sanitize_filename(filename: str) -> str:
    """Strip path components and unsafe characters from a client-supplied filename."""
    name = unicodedata.normalize("NFKD", filename)
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name).strip("._")
    if not name:
        raise ValidationError("Filename is empty after sanitization.")
    return name[:200]


def validate_extension(filename: str) -> str:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    return ext


def validate_size(content: bytes) -> None:
    if len(content) > settings.max_file_bytes:
        raise ValidationError(
            f"File exceeds max allowed size of {settings.max_file_mb}MB."
        )
    if len(content) == 0:
        raise ValidationError("Uploaded file is empty.")


def compute_hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _extract_pdf_pages(content: bytes) -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    with fitz.open(stream=content, filetype="pdf") as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append((i, text))
    return pages


def _extract_text_pages(content: bytes) -> list[tuple[int, str]]:
    text = content.decode("utf-8", errors="replace")
    return [(1, text)] if text.strip() else []


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Character-based sliding-window chunking with overlap."""
    text = text.strip()
    if not text:
        return []
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than chunk_overlap")

    chunks = []
    start = 0
    n = len(text)
    step = chunk_size - overlap
    while start < n:
        end = min(start + chunk_size, n)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == n:
            break
        start += step
    return chunks


def parse_and_chunk(
    filename: str,
    content: bytes,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> ParsedDocument:
    """Validate, extract page text, and chunk a document with overlap.

    Chunks preserve their originating page number as metadata. TXT/MD files
    have no real pages, so they are treated as a single page (page 1).
    """
    sanitized = sanitize_filename(filename)
    ext = validate_extension(sanitized)
    validate_size(content)

    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    if ext == ".pdf":
        pages = _extract_pdf_pages(content)
    else:
        pages = _extract_text_pages(content)

    if not pages:
        raise ValidationError("No extractable text found in document.")

    chunks: list[Chunk] = []
    idx = 0
    for page_number, page_text in pages:
        for piece in chunk_text(page_text, size, overlap):
            chunks.append(Chunk(text=piece, page_number=page_number, chunk_index=idx))
            idx += 1

    if not chunks:
        raise ValidationError("Document produced no usable chunks.")

    return ParsedDocument(
        source_filename=sanitized,
        doc_hash=compute_hash(content),
        chunks=chunks,
    )
