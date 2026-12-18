from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from redis.asyncio import Redis

from app.api.routes import router
from app.chat.memory import ConversationMemory
from app.chat.service import ChatService
from app.core.config import ServiceSettings
from app.db.database import create_database_engine
from app.ingestion.service import DocumentIndexer
from app.rag.embeddings import EmbeddingClient
from app.rag.generation import AnswerGenerator
from app.rag.vector_store import VectorStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = ServiceSettings()
    engine = create_database_engine(settings)
    try:
        async with (
            httpx.AsyncClient(timeout=30) as http,
            Redis.from_url(
                settings.redis_url.get_secret_value(),
                socket_connect_timeout=3,
                socket_timeout=3,
            ) as redis,
        ):
            embeddings = EmbeddingClient(settings, http)
            collection = (
                f"{settings.qdrant_collection_prefix}_{embeddings.model_fingerprint}"
            )
            store = VectorStore(http, str(settings.qdrant_url), collection)
            app.state.indexer = DocumentIndexer(engine, embeddings, store)
            app.state.chat_service = ChatService(
                engine,
                embeddings,
                store,
                AnswerGenerator(settings, http),
                settings,
                ConversationMemory(
                    redis,
                    settings.chat_history_turns,
                    settings.chat_history_ttl_seconds,
                ),
            )
            yield
    finally:
        await engine.dispose()


app = FastAPI(title="Conversational RAG API", version="0.1.0", lifespan=lifespan)
app.include_router(router)
