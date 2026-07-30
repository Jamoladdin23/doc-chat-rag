from backend.ingestion import parse_and_chunk
from backend.vectorstore import (
    delete_document,
    document_already_ingested,
    list_documents,
    query,
    upsert_document,
)


def test_upsert_and_query_roundtrip(fresh_collection):
    doc = parse_and_chunk("policy.txt", b"Refunds are issued within 30 days of purchase. " * 20)
    upsert_document(doc)

    results = query("refund policy")
    assert len(results) > 0
    assert results[0].source_filename == "policy.txt"
    assert results[0].page_number == 1


def test_document_already_ingested(fresh_collection):
    doc = parse_and_chunk("policy.txt", b"Some policy text about shipping. " * 20)
    assert document_already_ingested(doc.doc_hash) is False
    upsert_document(doc)
    assert document_already_ingested(doc.doc_hash) is True


def test_incremental_upsert_preserves_other_documents(fresh_collection):
    doc_a = parse_and_chunk("a.txt", b"Content about apples. " * 20)
    doc_b = parse_and_chunk("b.txt", b"Content about bananas. " * 20)

    upsert_document(doc_a)
    upsert_document(doc_b)

    docs = {d["source_filename"]: d for d in list_documents()}
    assert set(docs.keys()) == {"a.txt", "b.txt"}
    assert docs["a.txt"]["chunk_count"] == len(doc_a.chunks)
    assert docs["b.txt"]["chunk_count"] == len(doc_b.chunks)


def test_similarity_threshold_filters_weak_matches(fresh_collection):
    doc = parse_and_chunk("policy.txt", b"Refunds are issued within 30 days of purchase. " * 20)
    upsert_document(doc)

    # An unrelated query with an unreasonably high threshold should be filtered out.
    results = query("what is the airspeed velocity of an unladen swallow", threshold=0.99)
    assert results == []


def test_delete_document_removes_only_target(fresh_collection):
    doc_a = parse_and_chunk("a.txt", b"Content about apples. " * 20)
    doc_b = parse_and_chunk("b.txt", b"Content about bananas. " * 20)
    upsert_document(doc_a)
    upsert_document(doc_b)

    removed = delete_document(doc_a.doc_hash)
    assert removed == len(doc_a.chunks)

    remaining = {d["source_filename"] for d in list_documents()}
    assert remaining == {"b.txt"}
