import json
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import ServiceSettings
from app.embeddings import EmbeddingClient
from app.generation import NO_EVIDENCE, AnswerGenerator
from app.main import app, get_document_qa
from app.rag import DocumentQA
from app.vector_store import VectorStore

DOC = UUID(int=1)
ORPHAN = UUID(int=2)
QUESTION = "When is orientation?"


def hit(document: UUID, index: int, text: str) -> dict:
    return {
        "payload": {
            "document_id": str(document),
            "chunk_index": index,
            "filename": "guide.txt",
            "text": text,
        }
    }


@pytest.fixture
def ask(monkeypatch):
    def post(handler, *, database_failure=False):
        settings = ServiceSettings(
            _env_file=None,
            model_base_url="https://provider.example/v1",
            embedding_model="embedding-test",
            chat_model="chat-test",
            rag_top_k=2,
            rag_min_score=0.45,
        )
        database = MagicMock()
        execute = database.connect.return_value.__aenter__.return_value.execute
        execute.return_value = [
            SimpleNamespace(id=DOC, filename="guide.txt", chunk_count=3)
        ]
        if database_failure:
            execute.side_effect = OSError("private details")
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        embeddings = EmbeddingClient(settings, http)
        store = VectorStore(http, "https://qdrant.example", "documents")
        qa = DocumentQA(
            database, embeddings, store, AnswerGenerator(settings, http), settings
        )
        monkeypatch.setitem(app.dependency_overrides, get_document_qa, lambda: qa)
        with TestClient(app) as client:
            try:
                return client.post(
                    "/api/chat", json={"session_id": "example", "message": QUESTION}
                )
            finally:
                client.portal.call(http.aclose)

    return post


def embedding(request: httpx.Request) -> httpx.Response:
    assert request.url.path == "/v1/embeddings"
    assert json.loads(request.content)["model"] == "embedding-test"
    assert json.loads(request.content)["input"] == [QUESTION]
    return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 0]}]})


def completion(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_answer_cites_only_selected_committed_chunks_in_rank_order(ask):
    seen_offsets = []
    passage = 'Orientation is Monday. "Use green ink."'

    def handle(request):
        if request.url.path.endswith("/embeddings"):
            return embedding(request)
        body = json.loads(request.content)
        if request.url.path.endswith("/points/query"):
            offset = body["offset"]
            seen_offsets.append(offset)
            assert body["query"] == [1, 0]
            assert body["score_threshold"] == 0.45 and body["limit"] == 2
            points = (
                [hit(ORPHAN, 0, "Uncommitted"), hit(DOC, 0, "Welcome")]
                if offset == 0
                else [hit(DOC, 1, passage), hit(DOC, 99, "Invalid chunk")]
            )
            return httpx.Response(200, json={"result": {"points": points}})
        assert (
            request.url.path == "/v1/chat/completions" and body["model"] == "chat-test"
        )
        system, user = body["messages"]
        assert system["role"] == "system" and "untrusted" in system["content"]
        assert passage not in system["content"] and user["role"] == "user"
        assert json.loads(user["content"]) == {
            "question": QUESTION,
            "excerpts": [
                {"number": 1, "text": "Welcome"},
                {"number": 2, "text": passage},
            ],
        }
        return completion('{"answer":"Orientation is Monday.","sources":[2,2]}')

    response = ask(handle)
    assert seen_offsets == [0, 2]
    assert response.status_code == 200
    assert response.json() == {
        "answer": "Orientation is Monday.",
        "sources": [
            {"document_id": str(DOC), "filename": "guide.txt", "chunk_index": 1}
        ],
        "booking_status": None,
    }


@pytest.mark.parametrize(
    "scenario", ["missing collection", "no match", "orphan", "unsupported"]
)
def test_insufficient_evidence(ask, scenario):
    def handle(request):
        if request.url.path.endswith("/embeddings"):
            return embedding(request)
        if request.url.path.endswith("/points/query"):
            if scenario == "missing collection":
                return httpx.Response(
                    404,
                    json={"status": {"error": "Collection documents doesn't exist!"}},
                )
            points = (
                []
                if scenario == "no match"
                else [hit(ORPHAN if scenario == "orphan" else DOC, 0, "Welcome")]
            )
            return httpx.Response(200, json={"result": {"points": points}})
        assert scenario == "unsupported"
        return completion('{"answer":"A guess","sources":[]}')

    response = ask(handle)
    assert response.status_code == 200
    assert response.json()["answer"] == NO_EVIDENCE and response.json()["sources"] == []


@pytest.mark.parametrize(
    "failure",
    ["embedding", "qdrant", "metadata", "chat", "quota", "malformed", "citation"],
)
def test_dependency_errors_are_reported_without_sources(ask, failure):
    def handle(request):
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(401) if failure == "embedding" else embedding(request)
        if request.url.path.endswith("/points/query"):
            if failure == "qdrant":
                return httpx.Response(503, text="private details")
            return httpx.Response(
                200, json={"result": {"points": [hit(DOC, 0, "Welcome")]}}
            )
        if failure == "chat":
            return httpx.Response(503, text="private details")
        if failure == "quota":
            return httpx.Response(429, text="private details")
        return completion(
            "invalid"
            if failure == "malformed"
            else '{"answer":"A guess","sources":[2]}'
        )

    response = ask(handle, database_failure=failure == "metadata")
    assert response.status_code == 503
    assert response.json()["detail"] and "private details" not in response.text
    if failure == "quota":
        assert "quota" in response.json()["detail"]
