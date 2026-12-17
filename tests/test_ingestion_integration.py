"""Run with TEST_DATABASE_URL and TEST_QDRANT_URL; uses a temporary schema and collection."""

import asyncio
import json
import os
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy import func, select
from sqlalchemy.schema import CreateSchema, DropSchema

from app.config import ServiceSettings
from app.database import create_database_engine, initialize_schema
from app.embeddings import EmbeddingClient
from app.ingestion import DocumentIndexer
from app.main import app, get_indexer
from app.models import Document
from app.vector_store import VectorStore


def test_upload_rollback_retry_and_concurrent_replay(monkeypatch):
    db_url = os.getenv("TEST_DATABASE_URL")
    qdrant = os.getenv("TEST_QDRANT_URL")
    if not db_url or not qdrant:
        pytest.skip(
            "Set TEST_DATABASE_URL and TEST_QDRANT_URL for the live ingestion test."
        )
    settings = ServiceSettings(
        _env_file=None,
        database_url=db_url,
        qdrant_url=qdrant,
        model_base_url="https://provider.example/v1",
        embedding_model="fixture",
    )
    asyncio.run(verify_upload(settings, monkeypatch))


async def verify_upload(settings: ServiceSettings, monkeypatch) -> None:
    name = f"test_ingest_{uuid4().hex}"
    engine = create_database_engine(settings)
    isolated = engine.execution_options(schema_translate_map={None: name})
    batch_sizes = []

    def embed(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        batch_sizes.append(len(texts))
        if len(batch_sizes) == 2:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [1.0, 0.0]} for i in range(len(texts))
                ]
            },
        )

    async with httpx.AsyncClient(
        mounts={"https://provider.example": httpx.MockTransport(embed)}
    ) as http:
        store = VectorStore(http, str(settings.qdrant_url), name)
        indexer = DocumentIndexer(isolated, EmbeddingClient(settings, http), store)
        monkeypatch.setitem(app.dependency_overrides, get_indexer, lambda: indexer)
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
                assert point["vector"] == [1.0, 0.0]
                assert point["payload"] == {
                    "chunk_index": i,
                    "filename": "guide.txt",
                    "document_id": body["document_id"],
                    "text": "a" if i < 64 else "b",
                }
        finally:
            try:
                await http.delete(store.url)
            finally:
                try:
                    async with engine.begin() as connection:
                        await connection.execute(
                            DropSchema(name, if_exists=True, cascade=True)
                        )
                finally:
                    await engine.dispose()
