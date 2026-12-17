from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChunkSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_size: int = Field(default=1000, gt=0)
    overlap: int = Field(default=200, ge=0)

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        return self


def fixed_size_chunks(text: str, settings: ChunkSettings) -> list[str]:
    """Split by Unicode characters, preserving whitespace inside each nonblank window."""
    chunks: list[str] = []
    stride = settings.chunk_size - settings.overlap
    for start in range(0, len(text), stride):
        end = start + settings.chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(text):
            break
    return chunks
