import asyncio
import os
from uuid import uuid4

import pytest
from redis.asyncio import Redis

from app.booking.models import BookingDraft
from app.chat.memory import ChatTurn, ConversationMemory, SessionConflict


def test_live_redis_retention_and_concurrent_writes():
    url = os.getenv("TEST_REDIS_URL")
    if not url:
        pytest.skip("Set TEST_REDIS_URL to run the Redis integration test.")
    asyncio.run(check_history(url))


async def check_history(url: str) -> None:
    session = "test-" + uuid4().hex
    key = f"rag:history:{session}"
    async with Redis.from_url(url) as redis:
        memory = ConversationMemory(redis, max_turns=2, ttl_seconds=120)
        try:
            initial = await memory.read(session)
            assert initial.turns == []
            first = ChatTurn(
                message="First", standalone_question="First", answer="One", sources=[]
            )
            await memory.append(session, initial, first)
            snapshot = await memory.read(session)
            second = first.model_copy(update={"message": "Second"})
            third = first.model_copy(update={"message": "Third"})
            draft_a, draft_b = (
                BookingDraft(candidate_name="A"),
                BookingDraft(candidate_name="B"),
            )
            results = await asyncio.gather(
                memory.append(session, snapshot, second, booking=draft_a),
                memory.append(session, snapshot, third, booking=draft_b),
                return_exceptions=True,
            )
            assert results.count(None) == 1
            assert sum(isinstance(result, SessionConflict) for result in results) == 1
            saved = await memory.read(session)
            assert saved.turns == [first, second if results[0] is None else third]
            assert saved.booking == (draft_a if results[0] is None else draft_b)
            await redis.expire(key, 10)
            last = first.model_copy(update={"message": "Last"})
            await memory.append(session, saved, last)
            assert (await memory.read(session)).turns == [saved.turns[-1], last]
            assert (await memory.read(session)).booking == saved.booking
            assert 10 < await redis.ttl(key) <= 120
        finally:
            await redis.delete(key)
