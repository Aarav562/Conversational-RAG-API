from http import HTTPStatus
from typing import Annotated

from fastapi import FastAPI, Form, HTTPException, UploadFile, status
from pydantic import Field

from app.chunking import ChunkSettings, fixed_size_chunks, paragraph_chunks
from app.extraction import DocumentExtractionError, extract_text
from app.schemas import ChatRequest, ChatResponse, ChunkingStrategy, IngestionResponse

app = FastAPI(title="Conversational RAG API", version="0.1.0")


class IngestionForm(ChunkSettings):
    file: UploadFile = Field(description="A text-based PDF or UTF-8 TXT document.")
    strategy: ChunkingStrategy = Field(
        default="fixed_size",
        description="Paragraph chunking groups whole paragraphs and uses overlap only within oversized paragraphs.",
    )


@app.post(
    "/api/documents/ingest",
    responses={501: {"description": "Document indexing is pending implementation."}},
)
def ingest_document(
    form: Annotated[IngestionForm, Form(media_type="multipart/form-data")],
) -> IngestionResponse:
    try:
        text = extract_text(form.file.filename or "", form.file.file.read())
    except DocumentExtractionError as exc:
        raise HTTPException(HTTPStatus.UNPROCESSABLE_ENTITY, str(exc)) from exc
    chunker = paragraph_chunks if form.strategy == "paragraph" else fixed_size_chunks
    chunks = chunker(text, form)
    raise HTTPException(
        status.HTTP_501_NOT_IMPLEMENTED,
        f"Prepared {len(chunks)} chunks using {form.strategy}. Document indexing is pending implementation.",
    )


@app.post(
    "/api/chat",
    responses={501: {"description": "Conversational chat is pending implementation."}},
)
async def chat(request: ChatRequest) -> ChatResponse:
    raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "Conversational chat is pending implementation.")
