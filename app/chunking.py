import re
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


def paragraph_chunks(text: str, settings: ChunkSettings) -> list[str]:
    """Pack whole paragraphs up to chunk_size. Apply overlap within oversized paragraphs."""
    chunks: list[str] = []
    group: list[str] = []
    group_size = 0
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for block in re.split(r"\n(?:[^\S\n]*\n)+", text):
        paragraph = block.strip()
        if not paragraph:
            continue
        if group and group_size + 2 + len(paragraph) > settings.chunk_size:
            chunks.append("\n\n".join(group))
            group.clear()
            group_size = 0
        if len(paragraph) > settings.chunk_size:
            chunks.extend(fixed_size_chunks(paragraph, settings))
        else:
            group_size += len(paragraph) + (2 if group else 0)
            group.append(paragraph)
    if group:
        chunks.append("\n\n".join(group))
    return chunks
