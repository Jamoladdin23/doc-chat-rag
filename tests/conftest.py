"""Pytest fixtures shared across the test suite.

Sets CHROMA_DIR to an isolated temp directory *before* backend.config is
ever imported, so tests never touch the real ./chroma_db used for manual
demos. Each test that touches the vector store also gets its own randomly
named collection via the `fresh_collection` fixture, so tests never see
each other's data even though they share one on-disk Chroma instance.
"""

import os
import tempfile
from uuid import uuid4

os.environ["CHROMA_DIR"] = tempfile.mkdtemp(prefix="rag_test_chroma_")

import fitz
import pytest

from backend.config import settings


@pytest.fixture
def fresh_collection(monkeypatch):
    monkeypatch.setattr(settings, "collection_name", f"test_{uuid4().hex[:8]}")


@pytest.fixture
def make_pdf_bytes():
    def _make(pages: list[str]) -> bytes:
        doc = fitz.open()
        for page_text in pages:
            page = doc.new_page()
            page.insert_text((72, 72), page_text)
        data = doc.tobytes()
        doc.close()
        return data

    return _make
