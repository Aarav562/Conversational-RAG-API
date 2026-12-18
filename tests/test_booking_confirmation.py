import asyncio
import os
from datetime import date, datetime, time, timedelta
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.schema import CreateSchema, DropSchema

from app.api.dependencies import get_chat_service
from app.booking.models import (
    BookingDraft,
    BookingFields,
    BookingIntent,
    validate_draft,
)
from app.booking.service import handle_booking_command
from app.chat.memory import ConversationMemory, SessionConflict
from app.chat.service import ChatService
from app.core.config import ServiceSettings
from app.core.errors import DependencyUnavailable
from app.db.database import create_database_engine, initialize_schema
from app.db.models import InterviewBooking
from app.main import app
from app.rag.generation import AnswerGenerator
from app.schemas import ChatRequest

NOW = datetime(2030, 1, 1)


def complete(**updates):
    fields = {
        "candidate_name": "Ana García",
        "email": "ana@example.org",
        "interview_date": "2031-11-02",
        "interview_time": "4 PM",
        "date_provided_at": NOW.date(),
    }
    return BookingDraft(**(fields | updates))


@pytest.mark.parametrize(
    ("updates", "prompt"),
    [
        ({"candidate_name": "123"}, "name"),
        ({"email": "incorrect"}, "valid email"),
        ({"interview_date": "31/02/2031"}, "full interview date"),
        ({"interview_date": "2031-02-29"}, "full interview date"),
        ({"interview_time": "4"}, "AM or PM"),
        ({"interview_time": "25:00"}, "AM or PM"),
        ({"interview_date": "2020-01-01"}, "passed"),
    ],
)
def test_invalid_details_need_clarification(updates, prompt):
    with pytest.raises(ValueError, match=prompt):
        validate_draft(complete(**updates), NOW)


def test_relative_date_uses_day_when_date_was_supplied():
    draft = complete(interview_date="tomorrow", interview_time="noon")
    result = validate_draft(draft, NOW + timedelta(hours=10))
    assert result.interview_date == date(2030, 1, 2)
    assert result.interview_time == time(12)


def test_legacy_draft_preserves_reviewed_date_and_time():
    draft = BookingDraft.model_validate(
        {
            "timezone": "UTC+05:30",
            "date_provided_at": "2030-01-01T00:00:00Z",
            "review": {
                "name": "Ana",
                "email": "ana@example.org",
                "scheduled_at": "2030-01-02T16:00:00+05:30",
                "timezone_name": "UTC+05:30",
            },
        }
    )
    assert draft.date_provided_at == date(2030, 1, 1)
    assert draft.review.interview_date == date(2030, 1, 2)
    assert draft.review.interview_time == time(16)


def test_confirmed_booking_lifecycle(monkeypatch):
    db_url, redis_url = os.getenv("TEST_DATABASE_URL"), os.getenv("TEST_REDIS_URL")
    if not db_url or not redis_url:
        pytest.skip(
            "Set TEST_DATABASE_URL and TEST_REDIS_URL for the booking lifecycle test."
        )
    asyncio.run(verify_lifecycle(db_url, redis_url, monkeypatch))


async def verify_lifecycle(db_url, redis_url, monkeypatch):
    identifier = "test_booking_" + uuid4().hex
    settings = ServiceSettings(_env_file=None, database_url=db_url)
    engine = create_database_engine(settings)
    isolated = engine.execution_options(schema_translate_map={None: identifier})
    message = "Book for Ana García, ana@example.org, 2099-01-15 at 4 PM."
    correction = "Yes, but change my time to 5 PM."
    generator = AsyncMock(spec=AnswerGenerator)

    def extract(text, draft, previous):
        if text == message:
            fields = BookingFields(
                candidate_name="Ana García",
                email="ana@example.org",
                interview_date="2099-01-15",
                interview_time="4 PM",
            )
        elif text == correction:
            fields = BookingFields(interview_time="5 PM")
        else:
            assert text == "Book an interview for me"
            fields = BookingFields()
        return BookingIntent(intent="booking", fields=fields)

    generator.booking_intent.side_effect = extract

    async with Redis.from_url(redis_url) as redis:
        memory = ConversationMemory(redis, max_turns=8, ttl_seconds=300)
        qa = ChatService(
            isolated, AsyncMock(), AsyncMock(), generator, settings, memory
        )
        monkeypatch.setitem(app.dependency_overrides, get_chat_service, lambda: qa)

        async def rows():
            async with isolated.connect() as connection:
                return (
                    await connection.execute(select(InterviewBooking.__table__))
                ).all()

        try:
            async with engine.begin() as connection:
                await connection.execute(CreateSchema(identifier))
            await initialize_schema(isolated)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as api:

                async def send(text):
                    return await api.post(
                        "/api/chat", json={"session_id": identifier, "message": text}
                    )

                assert (await send("confirm")).json()["booking_status"] is None
                assert (await send("Book an interview for me")).json()[
                    "booking_status"
                ] == "collecting"
                assert (await send("confirm")).json()["booking_status"] == "collecting"
                assert (await send(message)).json()[
                    "booking_status"
                ] == "awaiting_confirmation"
                cancelled_id = (await memory.read(identifier)).booking.id
                assert (await send("cancel")).json()["booking_status"] == "cancelled"
                assert (await memory.read(identifier)).booking is None
                assert (await send("confirm")).json()["booking_status"] == "cancelled"
                review = (await send(message)).json()
                assert "16:00" in review["answer"] and "confirm" in review["answer"]
                previous = await memory.read(identifier)
                updated = (await send(correction)).json()
                assert updated["booking_status"] == "awaiting_confirmation"
                assert "17:00" in updated["answer"]
                booking_id = (await memory.read(identifier)).booking.id
                with pytest.raises(SessionConflict):
                    await handle_booking_command(
                        ChatRequest(session_id=identifier, message="confirm"),
                        previous,
                        memory,
                        isolated,
                    )
                assert booking_id != cancelled_id and await rows() == []

                # Simulate a lost Redis write after the SQL commit.
                with monkeypatch.context() as patch:
                    patch.setattr(
                        memory,
                        "append",
                        AsyncMock(
                            side_effect=DependencyUnavailable("Redis unavailable.")
                        ),
                    )
                    assert (await send("yes")).status_code == 503
                assert (await memory.read(identifier)).booking.saving
                assert (await send("cancel")).status_code == 409
                first, duplicate = await asyncio.gather(
                    send("confirm"), send("confirm")
                )
                assert first.status_code == duplicate.status_code == 200
                confirmed = first.json()
                assert duplicate.json() == confirmed
                assert (
                    confirmed["booking_status"] == "confirmed"
                    and "17:00" in confirmed["answer"]
                )
                assert (await send("confirm")).json() == confirmed
                assert (await memory.read(identifier)).booking is None
                (booking,) = await rows()
                assert (
                    booking.id,
                    booking.session_id,
                    booking.candidate_name,
                    booking.candidate_email,
                ) == (booking_id, identifier, "Ana García", "ana@example.org")
                assert booking.interview_date == date(2099, 1, 15)
                assert booking.interview_time == time(17)
        finally:
            try:
                await redis.delete("rag:history:" + identifier)
                async with engine.begin() as connection:
                    await connection.execute(
                        DropSchema(identifier, if_exists=True, cascade=True)
                    )
            finally:
                await engine.dispose()
