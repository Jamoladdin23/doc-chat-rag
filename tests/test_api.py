import io

import pytest
from fastapi.testclient import TestClient

from backend.config import settings
from backend.main import app


@pytest.fixture
def client(fresh_collection):
    return TestClient(app)


def auth_headers():
    return {"X-API-Key": settings.api_shared_secret}


def test_health_requires_no_auth(client):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/api/v1/documents"),
        ("post", "/api/v1/ask"),
        ("delete", "/api/v1/documents/somehash"),
    ],
)
def test_protected_endpoints_reject_missing_or_wrong_key(client, method, path):
    kwargs = {"json": {"question": "x"}} if method == "post" else {}

    resp_no_key = getattr(client, method)(path, **kwargs)
    assert resp_no_key.status_code == 401

    resp_wrong_key = getattr(client, method)(path, headers={"X-API-Key": "wrong-key"}, **kwargs)
    assert resp_wrong_key.status_code == 401


def test_ingest_rejects_disallowed_extension(client):
    resp = client.post(
        "/api/v1/ingest",
        files={"file": ("virus.exe", io.BytesIO(b"not allowed"), "application/octet-stream")},
        headers=auth_headers(),
    )
    assert resp.status_code == 400


def test_ingest_rejects_oversized_file(client):
    big_content = b"a" * (21 * 1024 * 1024)
    resp = client.post(
        "/api/v1/ingest",
        files={"file": ("big.txt", io.BytesIO(big_content), "text/plain")},
        headers=auth_headers(),
    )
    assert resp.status_code == 400


def test_ingest_and_list_documents(client):
    content = b"Our support hours are 9am to 5pm, Monday through Friday. " * 10
    resp = client.post(
        "/api/v1/ingest",
        files={"file": ("hours.txt", io.BytesIO(content), "text/plain")},
        headers=auth_headers(),
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_filename"] == "hours.txt"
    assert body["chunks_added"] > 0
    assert body["already_existed"] is False

    listed = client.get("/api/v1/documents", headers=auth_headers())
    assert listed.status_code == 200
    filenames = [d["source_filename"] for d in listed.json()]
    assert "hours.txt" in filenames


def test_reingesting_same_content_is_a_noop(client):
    content = b"Duplicate content check. " * 10
    first = client.post(
        "/api/v1/ingest",
        files={"file": ("dup.txt", io.BytesIO(content), "text/plain")},
        headers=auth_headers(),
    )
    second = client.post(
        "/api/v1/ingest",
        files={"file": ("dup.txt", io.BytesIO(content), "text/plain")},
        headers=auth_headers(),
    )
    assert first.json()["already_existed"] is False
    assert second.json()["already_existed"] is True
    assert second.json()["chunks_added"] == 0


def test_delete_document_then_404_on_second_delete(client):
    content = b"Deletable content for the test. " * 10
    ingest_resp = client.post(
        "/api/v1/ingest",
        files={"file": ("temp.txt", io.BytesIO(content), "text/plain")},
        headers=auth_headers(),
    )
    listed = client.get("/api/v1/documents", headers=auth_headers()).json()
    doc_hash = next(d["doc_hash"] for d in listed if d["source_filename"] == "temp.txt")

    first_delete = client.delete(f"/api/v1/documents/{doc_hash}", headers=auth_headers())
    assert first_delete.status_code == 200

    second_delete = client.delete(f"/api/v1/documents/{doc_hash}", headers=auth_headers())
    assert second_delete.status_code == 404
