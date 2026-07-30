import pytest

from backend.ingestion import (
    ValidationError,
    chunk_text,
    parse_and_chunk,
    sanitize_filename,
    validate_extension,
    validate_size,
)


def test_sanitize_filename_strips_path_traversal():
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename("..\\..\\windows\\win.ini") == "win.ini"


def test_sanitize_filename_strips_unsafe_characters():
    assert sanitize_filename("my report (final)!.txt") == "my_report__final__.txt"


@pytest.mark.parametrize("ext", [".exe", ".sh", ".docx", ""])
def test_validate_extension_rejects_disallowed(ext):
    with pytest.raises(ValidationError):
        validate_extension(f"file{ext}")


@pytest.mark.parametrize("ext", [".pdf", ".txt", ".md"])
def test_validate_extension_accepts_allowed(ext):
    assert validate_extension(f"file{ext}") == ext


def test_validate_size_rejects_oversized_file():
    with pytest.raises(ValidationError):
        validate_size(b"a" * (21 * 1024 * 1024))


def test_validate_size_rejects_empty_file():
    with pytest.raises(ValidationError):
        validate_size(b"")


def test_chunk_text_overlap_correctness():
    text = "0123456789" * 10  # 100 chars
    chunks = chunk_text(text, chunk_size=30, overlap=10)
    # each chunk after the first should start 20 chars after the previous
    assert chunks[0] == text[0:30]
    assert chunks[1] == text[20:50]
    # the overlapping tail of chunk 0 must equal the overlapping head of chunk 1
    assert chunks[0][-10:] == chunks[1][:10]


def test_chunk_text_rejects_overlap_not_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=10, overlap=10)


def test_parse_and_chunk_txt_treats_whole_file_as_page_one():
    doc = parse_and_chunk("notes.txt", b"Hello world. " * 100)
    assert doc.source_filename == "notes.txt"
    assert all(c.page_number == 1 for c in doc.chunks)
    assert [c.chunk_index for c in doc.chunks] == list(range(len(doc.chunks)))


def test_parse_and_chunk_rejects_unsupported_extension():
    with pytest.raises(ValidationError):
        parse_and_chunk("archive.zip", b"not really a zip")


def test_parse_and_chunk_hash_is_deterministic():
    content = b"Identical content for hashing."
    doc_a = parse_and_chunk("a.txt", content)
    doc_b = parse_and_chunk("b.txt", content)
    assert doc_a.doc_hash == doc_b.doc_hash


def test_parse_and_chunk_pdf_preserves_page_numbers(make_pdf_bytes):
    pdf_bytes = make_pdf_bytes(["First page content.", "Second page content."])
    doc = parse_and_chunk("report.pdf", pdf_bytes)
    page_numbers = {c.page_number for c in doc.chunks}
    assert page_numbers == {1, 2}
