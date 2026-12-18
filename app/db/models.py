from datetime import datetime
from typing import get_args
from uuid import UUID, uuid4

from sqlalchemy import CheckConstraint, DateTime, Enum, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.schemas import ChunkingStrategy


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (CheckConstraint("chunk_count > 0", name="positive_chunk_count"),)

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    filename: Mapped[str]
    media_type: Mapped[str]
    strategy: Mapped[ChunkingStrategy] = mapped_column(
        Enum(
            *get_args(ChunkingStrategy),
            native_enum=False,
            create_constraint=True,
            name="chunking_strategy",
        )
    )
    chunk_count: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class InterviewBooking(Base):
    __tablename__ = "interview_bookings"

    # Reuse the pending booking's UUID on every confirmation attempt.
    id: Mapped[UUID] = mapped_column(primary_key=True)
    session_id: Mapped[str]
    candidate_name: Mapped[str]
    candidate_email: Mapped[str]
    scheduled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    timezone_name: Mapped[str]
    confirmed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
