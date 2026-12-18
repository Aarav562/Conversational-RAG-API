from sqlalchemy.ext.asyncio import AsyncEngine

from app.booking.models import prepare_review, update_draft
from app.booking.service import handle_booking_command
from app.chat.memory import ChatTurn, ConversationMemory
from app.core.config import ServiceSettings
from app.rag.embeddings import EmbeddingClient
from app.rag.generation import NO_EVIDENCE, AnswerGenerator
from app.rag.retrieval import Retriever
from app.rag.vector_store import VectorStore
from app.schemas import ChatRequest, ChatResponse


class ChatService:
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
        self.retriever = Retriever(database, embeddings, store, settings)
        self.generator = generator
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
            chunks = await self.retriever.retrieve(question)
            response = (
                await self.generator.answer(question, chunks)
                if chunks
                else ChatResponse(answer=NO_EVIDENCE)
            )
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
