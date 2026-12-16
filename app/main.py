from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status

from app.schemas import ChatRequest, ChatResponse, ChunkingStrategy, IngestionResponse


app = FastAPI(title="Conversational RAG API", version="0.1.0")


@app.post(
    "/api/v1/documents/ingest",
    responses={501: {"description": "Document ingestion is pending implementation."}},
)
async def ingest_document(
    file: Annotated[UploadFile, File(description="A PDF or TXT document.")],
    strategy: Annotated[ChunkingStrategy, Form()] = "fixed_size",
) -> IngestionResponse:
    raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "Document ingestion is pending implementation.")


@app.post(
    "/api/v1/chat",
    responses={501: {"description": "Conversational chat is pending implementation."}},
)
async def chat(request: ChatRequest) -> ChatResponse:
    raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, "Conversational chat is pending implementation.")
