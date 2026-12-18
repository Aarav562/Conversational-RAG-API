from uuid import UUID, uuid5

import httpx
from pydantic import BaseModel

from app.core.errors import DependencyUnavailable
from app.rag.embeddings import IngestionUnavailable
from app.schemas import NonEmptyText, Source


class RetrievedChunk(Source):
    text: NonEmptyText


class _Hit(BaseModel):
    payload: RetrievedChunk


class _QueryResult(BaseModel):
    points: list[_Hit]


class VectorStore:
    def __init__(self, http: httpx.AsyncClient, url: str, collection: str) -> None:
        self.http = http
        self.url = f"{url.rstrip('/')}/collections/{collection}"

    async def search(
        self, vector: list[float], limit: int, min_score: float, offset: int = 0
    ) -> list[RetrievedChunk]:
        try:
            response = await self.http.post(
                self.url + "/points/query",
                json={
                    "query": vector,
                    "limit": limit,
                    "offset": offset,
                    "score_threshold": min_score,
                    "with_payload": True,
                    "with_vector": False,
                },
            )
            if response.status_code == 404:
                # Collections are created on the first upload for each embedding model.
                error = response.json()["status"]["error"]
                if (
                    isinstance(error, str)
                    and "collection" in error.lower()
                    and (
                        "doesn't exist" in error.lower() or "not found" in error.lower()
                    )
                ):
                    return []
            response.raise_for_status()
            result = _QueryResult.model_validate(response.json()["result"])
            return [point.payload for point in result.points]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise DependencyUnavailable(
                "Could not retrieve document chunks from Qdrant."
            ) from exc

    async def ensure_collection(self, dimensions: int) -> None:
        try:
            response = await self.http.get(self.url)
            if response.status_code == 404:
                created = await self.http.put(
                    self.url,
                    json={"vectors": {"size": dimensions, "distance": "Cosine"}},
                )
                if created.status_code != 409:
                    created.raise_for_status()
                # Another uploader may have created the collection concurrently.
                response = await self.http.get(self.url)
            response.raise_for_status()
            config = response.json()["result"]["config"]["params"]["vectors"]
            if config.get("size") != dimensions or config.get("distance") != "Cosine":
                raise IngestionUnavailable(
                    "The Qdrant collection is incompatible with the configured embeddings."
                )
        except (
            httpx.HTTPError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ) as exc:
            raise IngestionUnavailable(
                "Could not prepare the Qdrant collection."
            ) from exc

    async def upsert(
        self,
        document_id: UUID,
        filename: str,
        start: int,
        chunks: list[str],
        vectors: list[list[float]],
    ) -> None:
        points = [
            {
                "id": str(uuid5(document_id, str(i))),
                "vector": vector,
                "payload": {
                    "document_id": str(document_id),
                    "filename": filename,
                    "chunk_index": i,
                    "text": chunk,
                },
            }
            for i, (chunk, vector) in enumerate(
                zip(chunks, vectors, strict=True), start=start
            )
        ]
        await self._write("PUT", "/points", {"points": points})

    async def remove_document(self, document_id: UUID) -> None:
        await self._write(
            "POST",
            "/points/delete",
            {
                "filter": {
                    "must": [
                        {"key": "document_id", "match": {"value": str(document_id)}}
                    ]
                }
            },
        )

    async def _write(self, method: str, path: str, body: dict) -> None:
        try:
            response = await self.http.request(
                method, self.url + path, params={"wait": "true"}, json=body
            )
            response.raise_for_status()
            if response.json()["result"]["status"] != "completed":
                raise IngestionUnavailable("Qdrant did not confirm the write.")
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise IngestionUnavailable("Qdrant could not complete the write.") from exc
