from dataclasses import dataclass
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, TypeAdapter, ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.booking.models import BookingDraft
from app.core.errors import DependencyUnavailable
from app.schemas import Source


class ChatTurn(BaseModel):
    kind: Literal["document", "booking"] = "document"
    message: str
    standalone_question: str
    answer: str
    sources: list[Source]
    booking_status: (
        Literal["collecting", "awaiting_confirmation", "confirmed", "cancelled"] | None
    ) = None
    booking_id: UUID | None = None


_TURNS = TypeAdapter(list[ChatTurn])


@dataclass(frozen=True)
class History:
    revision: bytes | None
    turns: list[ChatTurn]
    booking: BookingDraft | None = None


class SessionConflict(RuntimeError):
    """Another request advanced the session while this answer was being generated."""


# Compare the revision and save the complete turn atomically across application workers.
_SAVE = """
local revision = redis.call('HGET', KEYS[1], 'revision') or ''
if revision == ARGV[2] then return 1 end
if revision ~= ARGV[1] then return 0 end
redis.call('HSET', KEYS[1], 'revision', ARGV[2], 'turns', ARGV[3])
if ARGV[5] ~= '' then
    redis.call('HSET', KEYS[1], 'booking', ARGV[5])
else
    redis.call('HDEL', KEYS[1], 'booking')
end
redis.call('EXPIRE', KEYS[1], ARGV[4])
return 1
"""


class ConversationMemory:
    def __init__(self, redis: Redis, max_turns: int, ttl_seconds: int) -> None:
        self.redis = redis
        self.max_turns = max_turns
        self.ttl_seconds = ttl_seconds

    async def read(self, session_id: str) -> History:
        try:
            revision, raw, booking = await self.redis.hmget(
                f"rag:history:{session_id}", "revision", "turns", "booking"
            )
            if revision is None and raw is None and booking is None:
                return History(None, [])
            if revision is None or raw is None:
                raise DependencyUnavailable(
                    "The stored conversation history is incomplete."
                )
            return History(
                revision.encode() if isinstance(revision, str) else revision,
                _TURNS.validate_json(raw)[-self.max_turns :],
                BookingDraft.model_validate_json(booking)
                if booking is not None
                else None,
            )
        except ValidationError as exc:
            raise DependencyUnavailable(
                "The stored conversation history is unreadable."
            ) from exc
        except (RedisError, OSError) as exc:
            raise DependencyUnavailable(
                "Could not read conversation history from Redis."
            ) from exc

    async def append(
        self,
        session_id: str,
        history: History,
        turn: ChatTurn,
        *,
        booking: BookingDraft | None = None,
        clear_booking: bool = False,
    ) -> None:
        turns = [*history.turns, turn][-self.max_turns :]
        draft = booking if booking is not None else history.booking
        await self._save(session_id, history, turns, None if clear_booking else draft)

    async def reserve_confirmation(self, session_id: str, history: History) -> History:
        draft = history.booking
        if draft is None or draft.review is None:
            raise ValueError("A reviewed booking is required.")
        return await self._save(
            session_id,
            history,
            history.turns,
            draft.model_copy(update={"saving": True}),
        )

    async def _save(
        self,
        session_id: str,
        history: History,
        turns: list[ChatTurn],
        draft: BookingDraft | None,
    ) -> History:
        revision = uuid4().hex.encode()
        try:
            saved = await self.redis.eval(
                _SAVE,
                1,
                f"rag:history:{session_id}",
                history.revision or b"",
                revision,
                _TURNS.dump_json(turns),
                self.ttl_seconds,
                draft.model_dump_json() if draft is not None else "",
            )
        except (RedisError, OSError) as exc:
            raise DependencyUnavailable(
                "Could not save the completed turn in Redis."
            ) from exc
        if not saved:
            raise SessionConflict(
                "The session changed. Review the latest reply before continuing."
            )
        return History(revision, turns, draft)
