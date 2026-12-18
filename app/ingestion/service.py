import hashlib
import json
from pathlib import PureWindowsPath
from uuid import NAMESPACE_URL, UUID, uuid5

import asyncpg
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine
from starlette.concurrency import run_in_threadpool

from app.db.models import Document
from app.ingestion.chunking import ChunkSettings, fixed_size_chunks, paragraph_chunks
from app.ingestion.extraction import extract_text
from app.rag.embeddings import EmbeddingClient, IngestionUnavailable
from app.rag.vector_store import VectorStore
from app.schemas import ChunkingStrategy, IngestionResponse

BATCH_SIZE = 64


class DocumentIndexer:
    def __init__(
        self, database: AsyncEngine, embeddings: EmbeddingClient, store: VectorStore
    ) -> None:
        self.database = database
        self.embeddings = embeddings
        self.store = store

    async def ingest(
        self,
        filename: str,
        content: bytes,
        strategy: ChunkingStrategy,
        settings: ChunkSettings,
    ) -> IngestionResponse:
        filename = PureWindowsPath(filename).name
        text = await run_in_threadpool(extract_text, filename, content)
        chunker = paragraph_chunks if strategy == "paragraph" else fixed_size_chunks
        chunks = await run_in_threadpool(chunker, text, settings)
        identity = [
            self.store.url,
            filename,
            hashlib.sha256(content).hexdigest(),
            strategy,
            settings.chunk_size,
            settings.overlap,
        ]
        document_id = uuid5(NAMESPACE_URL, json.dumps(identity))
        claim = (
            insert(Document)
            .values(
                id=document_id,
                filename=filename,
                media_type="application/pdf"
                if filename.lower().endswith(".pdf")
                else "text/plain",
                strategy=strategy,
                chunk_count=len(chunks),
            )
            .on_conflict_do_nothing(index_elements=[Document.id])
            .returning(Document.id)
        )
        try:
            # The unique key serializes identical uploads. The row becomes visible only
            # after every vector write succeeds and this transaction commits.
            async with self.database.begin() as connection:
                if (await connection.execute(claim)).scalar_one_or_none() is not None:
                    await self._index_chunks(document_id, filename, chunks)
        except (
            SQLAlchemyError,
            asyncpg.PostgresError,
            asyncpg.InterfaceError,
            OSError,
            ValueError,
        ) as exc:
            # A lost commit acknowledgement is ambiguous. Keep the deterministic points
            # so a retry works whether PostgreSQL committed or rolled back.
            raise IngestionUnavailable(
                "Could not persist document metadata. Check PostgreSQL and initialize the schema."
            ) from exc
        return IngestionResponse(
            document_id=document_id,
            strategy=strategy,
            chunk_count=len(chunks),
            status="indexed",
        )

    async def _index_chunks(
        self, document_id: UUID, filename: str, chunks: list[str]
    ) -> None:
        attempted_write = False
        dimensions = 0
        try:
            for start in range(0, len(chunks), BATCH_SIZE):
                batch = chunks[start : start + BATCH_SIZE]
                vectors = await self.embeddings.embed(batch)
                if start == 0:
                    dimensions = len(vectors[0])
                    await self.store.ensure_collection(dimensions)
                elif len(vectors[0]) != dimensions:
                    raise IngestionUnavailable(
                        "The embedding dimensions changed between batches."
                    )
                # A timed-out write may already have reached Qdrant.
                attempted_write = True
                await self.store.upsert(document_id, filename, start, batch, vectors)
        except IngestionUnavailable:
            if attempted_write:
                try:
                    await self.store.remove_document(document_id)
                except IngestionUnavailable as exc:
                    raise IngestionUnavailable(
                        "Indexing was interrupted. Retry the same upload to repair its Qdrant points."
                    ) from exc
            raise
