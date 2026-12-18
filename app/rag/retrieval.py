import asyncpg
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from app.core.config import ServiceSettings
from app.core.errors import DependencyUnavailable
from app.db.models import Document
from app.rag.embeddings import EmbeddingClient
from app.rag.vector_store import RetrievedChunk, VectorStore


class Retriever:
    def __init__(
        self,
        database: AsyncEngine,
        embeddings: EmbeddingClient,
        store: VectorStore,
        settings: ServiceSettings,
    ) -> None:
        self.database = database
        self.embeddings = embeddings
        self.store = store
        self.settings = settings

    async def retrieve(self, question: str) -> list[RetrievedChunk]:
        (vector,) = await self.embeddings.embed([question])
        limit = self.settings.rag_top_k
        chunks: list[RetrievedChunk] = []
        offset = 0
        while len(chunks) < limit:
            hits = await self.store.search(
                vector, limit, self.settings.rag_min_score, offset
            )
            if hits:
                chunks.extend(await self._committed_chunks(hits))
            if len(hits) < limit:
                break
            offset += len(hits)
        return chunks[:limit]

    async def _committed_chunks(
        self, hits: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        ids = {hit.document_id for hit in hits}
        query = select(Document.id, Document.filename, Document.chunk_count).where(
            Document.id.in_(ids)
        )
        try:
            async with self.database.connect() as connection:
                rows = await connection.execute(query)
                metadata = {row.id: row for row in rows}
        except (
            SQLAlchemyError,
            asyncpg.PostgresError,
            asyncpg.InterfaceError,
            OSError,
            ValueError,
        ) as exc:
            raise DependencyUnavailable(
                "Could not verify retrieved documents in PostgreSQL."
            ) from exc
        return [
            hit
            for hit in hits
            if (row := metadata.get(hit.document_id)) is not None
            and hit.chunk_index < row.chunk_count
            and hit.filename == row.filename
        ]
