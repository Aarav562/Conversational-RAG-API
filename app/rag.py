import asyncpg
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from app.booking import prepare_review, update_draft
from app.booking_service import handle_booking_command
from app.config import ServiceSettings
from app.embeddings import EmbeddingClient
from app.errors import DependencyUnavailable
from app.generation import NO_EVIDENCE, AnswerGenerator
from app.memory import ChatTurn, ConversationMemory
from app.models import Document
from app.schemas import ChatRequest, ChatResponse
from app.vector_store import RetrievedChunk, VectorStore


class DocumentQA:
    def __init__(
        self,
        database: AsyncEngine,
        embeddings: EmbeddingClient,
        store: VectorStore,
        generator: AnswerGenerator,
        settings: ServiceSettings,
        memory: ConversationMemory,
    ) -> None:
        self.database = database
        self.embeddings = embeddings
        self.store = store
        self.generator = generator
        self.settings = settings
        self.memory = memory

    async def answer(self, request: ChatRequest) -> ChatResponse:
        history = await self.memory.read(request.session_id)
        command_reply = await handle_booking_command(
            request, history, self.memory, self.database
        )
        if command_reply is not None:
            return command_reply
        question = request.message
        draft = history.booking
        decision = await self.generator.booking_intent(
            question, draft, history.turns[-1] if history.turns else None
        )
        if decision.intent == "booking":
            draft = update_draft(draft, decision.fields, question)
            draft, response = prepare_review(draft)
        else:
            documents = [turn for turn in history.turns if turn.kind == "document"]
            if documents:
                question = await self.generator.rewrite(request.message, documents)
            response = await self._answer_question(question)
        await self.memory.append(
            request.session_id,
            history,
            ChatTurn(
                kind=decision.intent,
                message=request.message,
                standalone_question=question,
                answer=response.answer,
                sources=response.sources,
                booking_status=response.booking_status,
                booking_id=draft.id if draft and decision.intent == "booking" else None,
            ),
            booking=draft,
        )
        return response

    async def _answer_question(self, question: str) -> ChatResponse:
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
        if not chunks:
            return ChatResponse(answer=NO_EVIDENCE)
        return await self.generator.answer(question, chunks[:limit])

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
