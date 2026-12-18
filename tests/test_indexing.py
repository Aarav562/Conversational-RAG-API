import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.api.dependencies import get_indexer
from app.core.config import ServiceSettings
from app.ingestion.service import DocumentIndexer
from app.main import app
from app.rag.embeddings import EmbeddingClient, IngestionUnavailable
from app.rag.vector_store import VectorStore


def provider_settings() -> ServiceSettings:
    return ServiceSettings(
        _env_file=None,
        model_base_url="https://provider.example/v1",
        embedding_model="demo",
    )


@pytest.mark.parametrize("zero_index", [{"index": 0}, {}])
def test_embedding_client_matches_vectors_to_inputs(zero_index):
    def respond(request: httpx.Request):
        assert request.url.path == "/v1/embeddings"
        assert json.loads(request.content) == {
            "model": "demo",
            "input": ["one", "two"],
            "encoding_format": "float",
        }
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0, 1]},
                    {**zero_index, "embedding": [1, 0]},
                ]
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            assert await EmbeddingClient(provider_settings(), http).embed(
                ["one", "two"]
            ) == [[1, 0], [0, 1]]

    asyncio.run(run())


@pytest.mark.parametrize(
    "payload",
    [
        {"data": []},
        {"data": [{"index": 0, "embedding": []}]},
        {"data": [{"index": 0, "embedding": [1]}, {"index": 0, "embedding": [1]}]},
        {"data": [{"index": 0, "embedding": [1]}, {"index": 1, "embedding": [1, 2]}]},
    ],
)
def test_rejects_malformed_embedding_batches(payload):
    async def run():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
        async with httpx.AsyncClient(transport=transport) as http:
            with pytest.raises(IngestionUnavailable):
                await EmbeddingClient(provider_settings(), http).embed(["one", "two"])

    asyncio.run(run())


@pytest.mark.parametrize(
    "failure", ["postgres", "embedding", "qdrant", "cleanup", "commit"]
)
def test_endpoint_reports_dependency_failures(failure, monkeypatch):
    database = MagicMock()
    tx = database.begin.return_value
    execute = tx.__aenter__.return_value.execute
    execute.return_value = MagicMock()
    postgres_error = OperationalError(
        "statement", {}, OSError("private connection detail")
    )
    if failure == "postgres":
        execute.side_effect = postgres_error
    if failure == "commit":
        tx.__aexit__.side_effect = postgres_error
    embeddings = AsyncMock(spec=EmbeddingClient)
    embeddings.embed.return_value = [[1, 0]]
    store = AsyncMock(spec=VectorStore)
    store.url = "http://test/collections/documents"
    if failure == "embedding":
        embeddings.embed.side_effect = IngestionUnavailable("Embedding request failed.")
    if failure in {"qdrant", "cleanup"}:
        store.upsert.side_effect = IngestionUnavailable(
            "Qdrant could not complete the write."
        )
    if failure == "cleanup":
        store.remove_document.side_effect = IngestionUnavailable("Cleanup failed.")
    indexer = DocumentIndexer(database, embeddings, store)
    monkeypatch.setitem(app.dependency_overrides, get_indexer, lambda: indexer)
    with TestClient(app) as client:
        response = client.post(
            "/api/documents/ingest", files={"file": ("a.txt", b"hello")}
        )
    assert response.status_code == 503
    assert "private connection detail" not in response.text
    if failure == "postgres":
        embeddings.embed.assert_not_awaited()
    if failure == "embedding":
        store.upsert.assert_not_awaited()
    if failure in {"qdrant", "cleanup"}:
        store.remove_document.assert_awaited_once()
    else:
        store.remove_document.assert_not_awaited()
