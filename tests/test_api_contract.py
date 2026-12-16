import pytest
from fastapi.testclient import TestClient
from app.main import app


def test_openapi_exposes_two_task_operations():
    paths = app.openapi()["paths"]
    assert {path: set(operations) for path, operations in paths.items()} == {
        "/api/v1/documents/ingest": {"post"},
        "/api/v1/chat": {"post"},
    }
    for path, media_type, response_model in [
        ("/api/v1/documents/ingest", "multipart/form-data", "IngestionResponse"),
        ("/api/v1/chat", "application/json", "ChatResponse"),
    ]:
        operation = paths[path]["post"]
        assert media_type in operation["requestBody"]["content"]
        response = operation["responses"]["200"]["content"]["application/json"]
        assert response["schema"]["$ref"] == f"#/components/schemas/{response_model}"


@pytest.mark.parametrize("strategy", [None, "fixed_size", "paragraph", "unknown"])
def test_ingestion_form_contract(strategy: str | None):
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/documents/ingest",
            files={"file": ("example.txt", b"example", "text/plain")},
            data={"strategy": strategy} if strategy else {},
        )
    assert response.status_code == (422 if strategy == "unknown" else 501)


@pytest.mark.parametrize(
    ("session_id", "message", "expected_status"),
    [("example", "Hello", 501), (" ", "Hello", 422), ("example", " ", 422)],
)
def test_chat_request_contract(session_id: str, message: str, expected_status: int):
    with TestClient(app) as client:
        response = client.post("/api/v1/chat", json={"session_id": session_id, "message": message})
    assert response.status_code == expected_status
