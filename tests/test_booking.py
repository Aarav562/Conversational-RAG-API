import asyncio
import json
import os
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
from redis.asyncio import Redis

from app.api.dependencies import get_chat_service
from app.booking.models import BookingDraft, BookingFields, prepare_review, update_draft
from app.chat.memory import ConversationMemory, History
from app.chat.service import ChatService
from app.core.config import ServiceSettings
from app.main import app
from app.rag.embeddings import EmbeddingClient
from app.rag.generation import AnswerGenerator
from app.rag.vector_store import VectorStore


def test_only_user_supplied_values_update_the_draft():
    old = BookingDraft(candidate_name="Ana", email="ana@example.org")
    proposed = BookingFields(
        candidate_name="Ann", email="new@example.org", timezone="UTC"
    )
    new = update_draft(
        old, proposed, "Please use new@example.org for my annual review."
    )
    assert new.id == old.id
    assert new.candidate_name == "Ana" and new.timezone is None
    assert new.email == "new@example.org" and old.email == "ana@example.org"


@pytest.mark.parametrize("tz", [None, "IST", "cst"])
def test_timezone_clarification_preserves_local_time(tz):
    draft = BookingDraft(interview_date="next Friday", interview_time="4", timezone=tz)
    _, reply = prepare_review(draft)
    assert reply.booking_status == "collecting" and "UTC offset" in reply.answer
    assert (draft.interview_date, draft.interview_time) == ("next Friday", "4")


def fixture_settings():
    return ServiceSettings(
        _env_file=None,
        model_base_url="https://model.example/v1",
        chat_model="fixture",
        embedding_model="fixture",
    )


def test_invalid_model_intent_changes_no_state(monkeypatch):
    memory = AsyncMock(spec=ConversationMemory)
    memory.read.return_value = History(None, [])

    async def check():
        def model(request):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"intent":"confirmed"}'}}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(model)) as http:
            settings = fixture_settings()
            qa = ChatService(
                MagicMock(),
                AsyncMock(),
                AsyncMock(),
                AnswerGenerator(settings, http),
                settings,
                memory,
            )
            monkeypatch.setitem(app.dependency_overrides, get_chat_service, lambda: qa)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as api:
                response = await api.post(
                    "/api/chat",
                    json={"session_id": "test", "message": "Book an interview"},
                )
                assert response.status_code == 503
            memory.append.assert_not_awaited()
            qa.retriever.embeddings.embed.assert_not_awaited()

    asyncio.run(check())


def test_booking_recovers_from_wrong_json_shape():
    responses = iter(
        [
            {"intent": "booking", "candidate_name": "Ada Lane"},
            {"intent": "booking", "fields": {"candidate_name": "Ada Lane"}},
        ]
    )
    instructions = []

    def provider(request):
        body = json.loads(request.content)
        instructions.append(body["messages"][0]["content"])
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(next(responses))}}]},
        )

    async def check():
        async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
            generator = AnswerGenerator(fixture_settings(), http)
            result = await generator.booking_intent(
                "Book an interview for Ada Lane", None, None
            )
            assert result.intent == "booking"
            assert result.fields.candidate_name == "Ada Lane"
        assert len(instructions) == 2
        assert "required JSON schema" in instructions[1]

    asyncio.run(check())


def test_booking_collection_through_chat_with_redis(monkeypatch):
    url = os.getenv("TEST_REDIS_URL")
    if not url:
        pytest.skip("Set TEST_REDIS_URL to test draft persistence.")
    asyncio.run(verify_booking(url, monkeypatch))


async def verify_booking(url, monkeypatch):
    session = f"test-booking-{uuid4().hex}"
    other = session + "-other"
    start = "Book an interview. I'm Ada Lane and my email is ada@example.org."
    when = "Next Friday at 4 PM, IST."
    doc_question = "What does the handbook say about interviews?"
    correct = "Use UTC+05:30. My email is actually ada.new@example.org."
    fields = {
        start: {"candidate_name": "Ada Lane", "email": "ada@example.org"},
        when: {
            "interview_date": "Next Friday",
            "interview_time": "4 PM",
            "timezone": "IST",
        },
        correct: {"timezone": "UTC+05:30", "email": "ada.new@example.org"},
    }

    def provider(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            assert body["input"] == [doc_question]
            return httpx.Response(200, json={"data": [{"embedding": [1.0, 0.0]}]})
        if request.url.path.endswith("/points/query"):
            return httpx.Response(200, json={"result": {"points": []}})
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(body["messages"][1]["content"])
        message = payload["message"]
        if message == "fail":
            return httpx.Response(503)
        if message == when:
            assert payload["pending_booking"]["candidate_name"] == "Ada Lane"
        if message == start:
            assert payload["pending_booking"] is None
        output = (
            {"intent": "document"}
            if message == doc_question
            else {"intent": "booking", "fields": fields[message]}
        )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(output)}}]}
        )

    settings = fixture_settings()
    async with (
        Redis.from_url(url) as redis,
        httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http,
    ):
        memory = ConversationMemory(redis, max_turns=1, ttl_seconds=60)
        database = MagicMock()
        qa = ChatService(
            database,
            EmbeddingClient(settings, http),
            VectorStore(http, "http://store.example", "docs"),
            AnswerGenerator(settings, http),
            settings,
            memory,
        )
        monkeypatch.setitem(app.dependency_overrides, get_chat_service, lambda: qa)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as api:

                async def send(message, session_id=session):
                    return await api.post(
                        "/api/chat", json={"session_id": session_id, "message": message}
                    )

                first = await send(start)
                assert (
                    first.status_code == 200
                    and first.json()["booking_status"] == "collecting"
                )
                assert (
                    "date" in first.json()["answer"] and first.json()["sources"] == []
                )
                first_id = (await memory.read(session)).booking.id
                timezone = await send(when)
                assert (
                    timezone.status_code == 200
                    and "UTC offset" in timezone.json()["answer"]
                )
                paused = await send(doc_question)
                assert (
                    paused.status_code == 200
                    and paused.json()["booking_status"] is None
                )
                separate = await send(start, other)
                assert separate.status_code == 200
                reply = await send(correct)
                assert (
                    reply.status_code == 200
                    and reply.json()["booking_status"] == "awaiting_confirmation"
                )
                assert all(
                    value in reply.json()["answer"]
                    for value in (
                        "Ada Lane",
                        "ada.new@example.org",
                        "16:00",
                        "UTC+05:30",
                    )
                )
                snapshot = await memory.read(session)
                assert (
                    snapshot.booking.id == first_id
                    and snapshot.booking.email == "ada.new@example.org"
                )
                assert len(snapshot.turns) == 1 and snapshot.turns[0].kind == "booking"
                assert (await send("fail")).status_code == 503
                assert await memory.read(session) == snapshot
                second = (await memory.read(other)).booking
                assert (
                    second.id != first_id
                    and second.timezone is None
                    and second.email == "ada@example.org"
                )
                database.begin.assert_not_called()
        finally:
            await redis.delete(f"rag:history:{session}", f"rag:history:{other}")
