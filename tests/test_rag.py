import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_chat_service
from app.chat.memory import ChatTurn, ConversationMemory, History, SessionConflict
from app.chat.service import ChatService
from app.core.config import ServiceSettings
from app.core.errors import DependencyUnavailable
from app.main import app
from app.rag.embeddings import EmbeddingClient
from app.rag.generation import NO_EVIDENCE, AnswerGenerator
from app.rag.vector_store import VectorStore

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
    def post(handler, *, database_failure=False, memory=None, message=QUESTION):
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

        def model_or_store(request):
            if request.url.path.endswith("/chat/completions"):
                prompt = json.loads(
                    json.loads(request.content)["messages"][1]["content"]
                )
                if "pending_booking" in prompt:
                    return completion('{"intent":"document","fields":{}}')
            return handler(request)

        http = httpx.AsyncClient(transport=httpx.MockTransport(model_or_store))
        embeddings = EmbeddingClient(settings, http)
        store = VectorStore(http, "https://qdrant.example", "documents")
        if memory is None:
            memory = AsyncMock(spec=ConversationMemory)
            memory.read.return_value = History(None, [])
        qa = ChatService(
            database,
            embeddings,
            store,
            AnswerGenerator(settings, http),
            settings,
            memory,
        )
        monkeypatch.setitem(app.dependency_overrides, get_chat_service, lambda: qa)
        with TestClient(app) as client:
            try:
                return client.post(
                    "/api/chat", json={"session_id": "example", "message": message}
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


def prior_turn() -> ChatTurn:
    return ChatTurn(
        message=QUESTION,
        standalone_question=QUESTION,
        answer="Orientation is on Monday.",
        sources=[],
    )


def test_followup_uses_session_history_before_embedding(ask):
    followup = "Where is it?"
    standalone = "Where is orientation held?"
    previous = History(b"one", [prior_turn()])
    memory = AsyncMock(spec=ConversationMemory)
    memory.read.return_value = previous
    calls = []

    def handle(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            calls.append("embed")
            assert body["input"] == [standalone]
            return httpx.Response(200, json={"data": [{"embedding": [1, 0]}]})
        if request.url.path.endswith("/points/query"):
            calls.append("retrieve")
            return httpx.Response(
                200,
                json={"result": {"points": [hit(DOC, 0, "Orientation is in Room 7.")]}},
            )
        prompt = json.loads(body["messages"][1]["content"])
        if "history" in prompt:
            calls.append("rewrite")
            assert prompt == {
                "message": followup,
                "history": [prior_turn().model_dump()],
            }
            return completion(json.dumps({"standalone_question": standalone}))
        calls.append("answer")
        assert prompt == {
            "question": standalone,
            "excerpts": [{"number": 1, "text": "Orientation is in Room 7."}],
        }
        return completion('{"answer":"Room 7.","sources":[1]}')

    response = ask(handle, memory=memory, message=followup)
    assert response.status_code == 200
    assert calls == ["rewrite", "embed", "retrieve", "answer"]
    memory.read.assert_awaited_once_with("example")
    session, history, turn = memory.append.await_args.args
    assert session == "example" and history is previous
    assert (turn.message, turn.standalone_question, turn.answer) == (
        followup,
        standalone,
        "Room 7.",
    )
    assert [
        source.model_dump(mode="json") for source in turn.sources
    ] == response.json()["sources"]


@pytest.mark.parametrize(
    ("failure", "expected"),
    [("read", 503), ("rewrite", 503), ("save", 503), ("conflict", 409)],
)
def test_chat_memory_errors(ask, failure, expected):
    memory = AsyncMock(spec=ConversationMemory)
    memory.read.return_value = History(None, [])
    if failure == "read":
        memory.read.side_effect = DependencyUnavailable("Redis unavailable.")
    elif failure == "rewrite":
        memory.read.return_value = History(b"one", [prior_turn()])
    elif failure == "conflict":
        memory.append.side_effect = SessionConflict("Retry this message.")
    else:
        memory.append.side_effect = DependencyUnavailable("Save failed.")

    def handle(request):
        if failure == "rewrite":
            assert request.url.path.endswith("/chat/completions")
            return completion('{"standalone_question":"  "}')
        if request.url.path.endswith("/embeddings"):
            return embedding(request)
        assert request.url.path.endswith("/points/query")
        return httpx.Response(200, json={"result": {"points": []}})

    assert ask(handle, memory=memory).status_code == expected
    if failure in {"read", "rewrite"}:
        memory.append.assert_not_awaited()
