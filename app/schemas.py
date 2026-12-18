from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints

ChunkingStrategy = Literal["fixed_size", "paragraph"]
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class IngestionResponse(BaseModel):
    document_id: UUID
    strategy: ChunkingStrategy
    chunk_count: int = Field(gt=0)
    status: Literal["indexed"]


class ChatRequest(BaseModel):
    session_id: NonEmptyText
    message: NonEmptyText


class Source(BaseModel):
    document_id: UUID
    filename: str
    chunk_index: int = Field(
        ge=0, description="Zero-based chunk index in the document."
    )


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    booking_status: (
        Literal["collecting", "awaiting_confirmation", "confirmed", "cancelled"] | None
    ) = None
