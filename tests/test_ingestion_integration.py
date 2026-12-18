"""Run against TEST_DATABASE_URL, TEST_QDRANT_URL and TEST_REDIS_URL with isolated test data."""

import asyncio
import json
import os
from uuid import UUID, uuid4

import httpx
import pytest
from redis.asyncio import Redis
from sqlalchemy import func, select
from sqlalchemy.schema import CreateSchema, DropSchema

from app.api.dependencies import get_chat_service, get_indexer
from app.chat.memory import ConversationMemory
from app.chat.service import ChatService
from app.core.config import ServiceSettings
from app.db.database import create_database_engine, initialize_schema
from app.db.models import Document
from app.ingestion.service import DocumentIndexer
from app.main import app
from app.rag.embeddings import EmbeddingClient
from app.rag.generation import NO_EVIDENCE, AnswerGenerator
from app.rag.vector_store import VectorStore


def test_upload_rollback_retry_and_concurrent_replay(monkeypatch):
    db_url = os.getenv("TEST_DATABASE_URL")
    qdrant = os.getenv("TEST_QDRANT_URL")
    redis_url = os.getenv("TEST_REDIS_URL")
    if not db_url or not qdrant or not redis_url:
        pytest.skip(
            "Set TEST_DATABASE_URL, TEST_QDRANT_URL and TEST_REDIS_URL for the live integration test."
        )
    settings = ServiceSettings(
        _env_file=None,
        database_url=db_url,
        qdrant_url=qdrant,
        redis_url=redis_url,
        model_base_url="https://provider.example/v1",
        embedding_model="fixture",
        chat_model="fixture-chat",
        rag_min_score=0.9,
    )
    asyncio.run(verify_upload(settings, monkeypatch))


async def verify_upload(settings: ServiceSettings, monkeypatch) -> None:
    name = f"test_ingest_{uuid4().hex}"
    engine = create_database_engine(settings)
    isolated = engine.execution_options(schema_translate_map={None: name})
    batch_sizes = []
    first_question = "Which character matches b?"
    followup = "Where did you find it?"
    standalone = "Which source contains the matching character b?"
    queries = []

    def provider(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            prompt = json.loads(json.loads(request.content)["messages"][1]["content"])
            if "pending_booking" in prompt:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": '{"intent":"document","fields":{}}'
                                }
                            }
                        ]
                    },
                )
            if "history" in prompt:
                assert prompt["message"] == followup
                assert [turn["message"] for turn in prompt["history"]] == [
                    first_question
                ]
                assert prompt["history"][0]["answer"] == "The matching character is b."
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {"standalone_question": standalone}
                                    )
                                }
                            }
                        ]
                    },
                )
            assert prompt["excerpts"] == [{"number": 1, "text": "b"}]
            answer = json.dumps(
                {"answer": "The matching character is b.", "sources": [1]}
            )
            return httpx.Response(
                200, json={"choices": [{"message": {"content": answer}}]}
            )
        texts = json.loads(request.content)["input"]
        if texts in ([first_question], [standalone], [followup]):
            queries.append(texts[0])
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "index": 0,
                            "embedding": [-1, -1] if texts == [followup] else [0, 1],
                        }
                    ]
                },
            )
        batch_sizes.append(len(texts))
        if len(batch_sizes) == 2:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [0.0, 1.0] if text == "b" else [1.0, 0.0]}
                    for i, text in enumerate(texts)
                ]
            },
        )

    async with (
        httpx.AsyncClient(
            mounts={"https://provider.example": httpx.MockTransport(provider)}
        ) as http,
        Redis.from_url(settings.redis_url.get_secret_value()) as redis,
    ):
        store = VectorStore(http, str(settings.qdrant_url), name)
        embeddings = EmbeddingClient(settings, http)
        indexer = DocumentIndexer(isolated, embeddings, store)
        monkeypatch.setitem(app.dependency_overrides, get_indexer, lambda: indexer)
        memory = ConversationMemory(redis, max_turns=8, ttl_seconds=600)
        qa = ChatService(
            isolated,
            embeddings,
            store,
            AnswerGenerator(settings, http),
            settings,
            memory,
        )
        monkeypatch.setitem(app.dependency_overrides, get_chat_service, lambda: qa)
        try:
            async with engine.begin() as connection:
                await connection.execute(CreateSchema(name))
            await initialize_schema(isolated)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as api:

                async def upload():
                    return await api.post(
                        "/api/documents/ingest",
                        files={"file": ("guide.txt", b"a" * 64 + b"b")},
                        data={"chunk_size": "1", "overlap": "0"},
                    )

                question = {
                    "session_id": name,
                    "message": first_question,
                }
                empty = await api.post(
                    "/api/chat", json={**question, "session_id": name + "_empty"}
                )
                assert (
                    empty.status_code == 200 and empty.json()["answer"] == NO_EVIDENCE
                )
                failed = await upload()
                assert failed.status_code == 503
                async with isolated.connect() as connection:
                    assert (
                        await connection.scalar(
                            select(func.count()).select_from(Document)
                        )
                        == 0
                    )
                count = await http.post(
                    store.url + "/points/count", json={"exact": True}
                )
                assert count.raise_for_status().json()["result"]["count"] == 0

                first, duplicate = await asyncio.gather(upload(), upload())
                assert first.status_code == duplicate.status_code == 200
                assert first.json() == duplicate.json()
                body = first.json()
                assert body["chunk_count"] == 65 and body["status"] == "indexed"
                assert batch_sizes == [64, 1, 64, 1]
                answer = await api.post("/api/chat", json=question)
                assert answer.status_code == 200
                assert answer.json()["answer"] == "The matching character is b."
                assert answer.json()["sources"] == [
                    {
                        "document_id": body["document_id"],
                        "filename": "guide.txt",
                        "chunk_index": 64,
                    }
                ]
                contextual = await api.post(
                    "/api/chat", json={"session_id": name, "message": followup}
                )
                independent = await api.post(
                    "/api/chat",
                    json={"session_id": name + "_other", "message": followup},
                )
                assert contextual.status_code == independent.status_code == 200
                assert contextual.json()["sources"] == answer.json()["sources"]
                assert independent.json()["answer"] == NO_EVIDENCE
                assert queries == [first_question, first_question, standalone, followup]
                assert [t.message for t in (await memory.read(name)).turns] == [
                    first_question,
                    followup,
                ]
                assert [
                    t.message for t in (await memory.read(name + "_other")).turns
                ] == [followup]

            async with isolated.connect() as connection:
                doc = (await connection.execute(select(Document.__table__))).one()
                assert (doc.id, doc.filename, doc.strategy, doc.chunk_count) == (
                    UUID(body["document_id"]),
                    "guide.txt",
                    "fixed_size",
                    65,
                )
            rows = await http.post(
                store.url + "/points/scroll",
                json={"limit": 100, "with_payload": True, "with_vector": True},
            )
            points = sorted(
                rows.raise_for_status().json()["result"]["points"],
                key=lambda p: p["payload"]["chunk_index"],
            )
            assert len(points) == 65
            for i, point in enumerate(points):
                assert point["vector"] == ([1.0, 0.0] if i < 64 else [0.0, 1.0])
                assert point["payload"] == {
                    "chunk_index": i,
                    "filename": "guide.txt",
                    "document_id": body["document_id"],
                    "text": "a" if i < 64 else "b",
                }
        finally:
            try:
                await redis.delete(
                    *(
                        f"rag:history:{name}{suffix}"
                        for suffix in ("", "_empty", "_other")
                    )
                )
                await http.delete(store.url)
            finally:
                try:
                    async with engine.begin() as connection:
                        await connection.execute(
                            DropSchema(name, if_exists=True, cascade=True)
                        )
                finally:
                    await engine.dispose()
