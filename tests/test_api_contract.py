from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_chat_service, get_indexer
from app.ingestion.service import DocumentIndexer
from app.main import app
from app.schemas import ChatResponse


@pytest.fixture
def ingestion_client():
    # Exercise the route, extraction and chunk selection without external services.
    database = MagicMock()
    connection = database.begin.return_value.__aenter__.return_value
    connection.execute.return_value = MagicMock()
    indexer = DocumentIndexer(
        database, MagicMock(), MagicMock(url="http://test/collections/documents")
    )
    indexer._index_chunks = AsyncMock()
    app.dependency_overrides[get_indexer] = lambda: indexer
    try:
        with TestClient(app) as client:
            yield client
    finally:
        del app.dependency_overrides[get_indexer]


def test_openapi_exposes_two_task_operations():
    paths = app.openapi()["paths"]
    assert {path: set(operations) for path, operations in paths.items()} == {
        "/api/documents/ingest": {"post"},
        "/api/chat": {"post"},
    }
    for path, media_type, response_model in [
        ("/api/documents/ingest", "multipart/form-data", "IngestionResponse"),
        ("/api/chat", "application/json", "ChatResponse"),
    ]:
        operation = paths[path]["post"]
        assert media_type in operation["requestBody"]["content"]
        response = operation["responses"]["200"]["content"]["application/json"]
        assert response["schema"]["$ref"] == f"#/components/schemas/{response_model}"


@pytest.mark.parametrize("strategy", [None, "fixed_size", "paragraph", "unknown"])
def test_ingestion_form_contract(strategy: str | None, ingestion_client):
    response = ingestion_client.post(
        "/api/documents/ingest",
        files={"file": ("example.txt", b"example", "text/plain")},
        data={"strategy": strategy} if strategy else {},
    )
    assert response.status_code == (422 if strategy == "unknown" else 200)


@pytest.mark.parametrize(
    ("selection", "strategy", "count"),
    [
        ({}, "fixed_size", 2),
        ({"strategy": "fixed_size"}, "fixed_size", 2),
        ({"strategy": "paragraph"}, "paragraph", 3),
    ],
)
def test_ingestion_runs_selected_strategy(
    selection: dict[str, str], strategy: str, count: int, ingestion_client
):
    response = ingestion_client.post(
        "/api/documents/ingest",
        files={"file": ("guide.txt", b"abc\n\ndef\n\nghi", "text/plain")},
        data={"chunk_size": "7", "overlap": "0", **selection},
    )
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "document_id": str(UUID(body["document_id"])),
        "status": "indexed",
        "strategy": strategy,
        "chunk_count": count,
    }


@pytest.mark.parametrize(
    "settings",
    [
        {"chunk_size": "0"},
        {"overlap": "-1"},
        {"chunk_size": "4", "overlap": "4"},
        {"chunk_size": "invalid"},
    ],
)
def test_ingestion_rejects_invalid_chunk_settings(settings: dict[str, str]):
    with TestClient(app) as client:
        response = client.post(
            "/api/documents/ingest",
            files={"file": ("guide.txt", b"abc", "text/plain")},
            data=settings,
        )
    assert response.status_code == 422


def test_ingestion_returns_extraction_error():
    with TestClient(app) as client:
        response = client.post(
            "/api/documents/ingest",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
    assert response.status_code == 422
    assert "empty" in response.json()["detail"]


@pytest.mark.parametrize(
    ("session_id", "message", "expected_status"),
    [("example", "Hello", 200), (" ", "Hello", 422), ("example", " ", 422)],
)
def test_chat_request_contract(
    session_id: str, message: str, expected_status: int, monkeypatch
):
    qa = AsyncMock()
    qa.answer.return_value = ChatResponse(answer="Example answer")
    monkeypatch.setitem(app.dependency_overrides, get_chat_service, lambda: qa)
    with TestClient(app) as client:
        response = client.post(
            "/api/chat", json={"session_id": session_id, "message": message}
        )
    assert response.status_code == expected_status
