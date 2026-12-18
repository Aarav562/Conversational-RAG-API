"""Set TEST_DATABASE_URL to run against PostgreSQL with permission to create a test schema."""

import asyncio
import os
from datetime import datetime
from uuid import uuid4

import pytest
from pydantic import SecretStr
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlalchemy.schema import CreateSchema, DropSchema

from app.core.config import ServiceSettings
from app.db.database import create_database_engine, initialize_schema
from app.db.models import Document, InterviewBooking


def test_postgres_persistence_and_constraints():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL to run the PostgreSQL integration test.")
    asyncio.run(verify_persistence(SecretStr(url)))


async def verify_persistence(url: SecretStr) -> None:
    engine = create_database_engine(ServiceSettings(_env_file=None, database_url=url))
    schema = f"test_rag_{uuid4().hex}"
    test_engine = engine.execution_options(schema_translate_map={None: schema})
    sessions = async_sessionmaker(test_engine, expire_on_commit=False)
    try:
        async with engine.begin() as connection:
            await connection.execute(CreateSchema(schema))
        try:
            await initialize_schema(test_engine)
            document = Document(
                filename="guide.txt",
                media_type="text/plain",
                strategy="paragraph",
                chunk_count=2,
            )
            scheduled_at = datetime.fromisoformat("2030-01-08T10:30:00+05:30")
            booking_fields = {
                "session_id": "session-a",
                "candidate_name": "Example Candidate",
                "candidate_email": "candidate@example.org",
                "scheduled_at": scheduled_at,
                "timezone_name": "Asia/Kolkata",
            }
            booking_id = uuid4()
            async with sessions.begin() as session:
                session.add(document)
                session.add(InterviewBooking(id=booking_id, **booking_fields))

            await initialize_schema(test_engine)
            async with sessions() as session:
                stored = await session.get(Document, document.id)
                assert stored is not None
                assert (stored.filename, stored.strategy, stored.chunk_count) == (
                    "guide.txt",
                    "paragraph",
                    2,
                )
                assert stored.created_at.tzinfo is not None
                booking = await session.get(InterviewBooking, booking_id)
                assert booking is not None
                assert booking.candidate_email == booking_fields["candidate_email"]
                assert booking.scheduled_at == scheduled_at
                assert booking.timezone_name == "Asia/Kolkata"
                assert booking.confirmed_at.tzinfo is not None

            with pytest.raises(IntegrityError) as duplicate:
                async with sessions.begin() as session:
                    session.add(InterviewBooking(id=booking_id, **booking_fields))
            assert duplicate.value.orig.sqlstate == "23505"
            async with sessions.begin() as session:
                session.add(InterviewBooking(id=uuid4(), **booking_fields))

            for strategy, count in [("paragraph", 0), ("unknown", 1)]:
                with pytest.raises(IntegrityError) as invalid:
                    async with sessions.begin() as session:
                        session.add(
                            Document(
                                filename="invalid.txt",
                                media_type="text/plain",
                                strategy=strategy,
                                chunk_count=count,
                            )
                        )
                assert invalid.value.orig.sqlstate == "23514"
        finally:
            async with engine.begin() as connection:
                await connection.execute(DropSchema(schema, cascade=True))
    finally:
        await engine.dispose()
