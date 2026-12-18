from http import HTTPStatus
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile, status
from pydantic import Field

from app.api.dependencies import get_chat_service, get_indexer
from app.chat.memory import SessionConflict
from app.chat.service import ChatService
from app.core.errors import DependencyUnavailable
from app.ingestion.chunking import ChunkSettings
from app.ingestion.extraction import DocumentExtractionError
from app.ingestion.service import DocumentIndexer
from app.rag.embeddings import IngestionUnavailable
from app.schemas import ChatRequest, ChatResponse, ChunkingStrategy, IngestionResponse

router = APIRouter()


class IngestionForm(ChunkSettings):
    file: UploadFile = Field(description="A text-based PDF or UTF-8 TXT document.")
    strategy: ChunkingStrategy = Field(
        default="fixed_size",
        description="Paragraph chunking groups whole paragraphs and uses overlap only within oversized paragraphs.",
    )


@router.post(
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


@router.post(
    "/api/chat",
    responses={
        409: {
            "description": "Another request changed this session. Retry the message."
        },
        503: {"description": "A chat dependency is unavailable."},
    },
)
async def chat(
    request: ChatRequest, qa: Annotated[ChatService, Depends(get_chat_service)]
) -> ChatResponse:
    try:
        return await qa.answer(request)
    except SessionConflict as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except DependencyUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
