from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Form, HTTPException, Request, UploadFile, status
from pydantic import Field

from app.chunking import ChunkSettings
from app.config import ServiceSettings
from app.database import create_database_engine
from app.embeddings import EmbeddingClient, IngestionUnavailable
from app.extraction import DocumentExtractionError
from app.ingestion import DocumentIndexer
from app.schemas import ChatRequest, ChatResponse, ChunkingStrategy, IngestionResponse
from app.vector_store import VectorStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = ServiceSettings()
    engine = create_database_engine(settings)
    try:
        async with httpx.AsyncClient(timeout=30) as http:
            embeddings = EmbeddingClient(settings, http)
            collection = (
                f"{settings.qdrant_collection_prefix}_{embeddings.model_fingerprint}"
            )
            store = VectorStore(http, str(settings.qdrant_url), collection)
            app.state.indexer = DocumentIndexer(engine, embeddings, store)
            yield
    finally:
        await engine.dispose()


app = FastAPI(title="Conversational RAG API", version="0.1.0", lifespan=lifespan)


def get_indexer(request: Request) -> DocumentIndexer:
    return request.app.state.indexer


class IngestionForm(ChunkSettings):
    file: UploadFile = Field(description="A text-based PDF or UTF-8 TXT document.")
    strategy: ChunkingStrategy = Field(
        default="fixed_size",
        description="Paragraph chunking groups whole paragraphs and uses overlap only within oversized paragraphs.",
    )


@app.post(
    "/api/documents/ingest",
    responses={503: {"description": "An indexing dependency is unavailable."}},
)
async def ingest_document(
    form: Annotated[IngestionForm, Form(media_type="multipart/form-data")],
    indexer: Annotated[DocumentIndexer, Depends(get_indexer)],
) -> IngestionResponse:
    try:
        return await indexer.ingest(
            form.file.filename or "", await form.file.read(), form.strategy, form
        )
    except DocumentExtractionError as exc:
        raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, str(exc)) from exc
    except IngestionUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc


@app.post(
    "/api/chat",
    responses={501: {"description": "Conversational chat is pending implementation."}},
)
async def chat(request: ChatRequest) -> ChatResponse:
    raise HTTPException(
        status.HTTP_501_NOT_IMPLEMENTED,
        "Conversational chat is pending implementation.",
    )
