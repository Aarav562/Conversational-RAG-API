from dataclasses import dataclass
from uuid import uuid4

from pydantic import BaseModel, TypeAdapter, ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.errors import DependencyUnavailable
from app.schemas import Source


class ChatTurn(BaseModel):
    message: str
    standalone_question: str
    answer: str
    sources: list[Source]


_TURNS = TypeAdapter(list[ChatTurn])


@dataclass(frozen=True)
class History:
    revision: bytes | None
    turns: list[ChatTurn]


class SessionConflict(RuntimeError):
    """Another request advanced the session while this answer was being generated."""


# Compare the revision and save the complete turn atomically across application workers.
_SAVE = """
local revision = redis.call('HGET', KEYS[1], 'revision') or ''
if revision == ARGV[2] then return 1 end
if revision ~= ARGV[1] then return 0 end
redis.call('HSET', KEYS[1], 'revision', ARGV[2], 'turns', ARGV[3])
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
            revision, raw = await self.redis.hmget(
                f"rag:history:{session_id}", "revision", "turns"
            )
            if revision is None and raw is None:
                return History(None, [])
            if revision is None or raw is None:
                raise DependencyUnavailable(
                    "The stored conversation history is incomplete."
                )
            return History(revision, _TURNS.validate_json(raw)[-self.max_turns :])
        except ValidationError as exc:
            raise DependencyUnavailable(
                "The stored conversation history is unreadable."
            ) from exc
        except (RedisError, OSError) as exc:
            raise DependencyUnavailable(
                "Could not read conversation history from Redis."
            ) from exc

    async def append(self, session_id: str, history: History, turn: ChatTurn) -> None:
        turns = [*history.turns, turn][-self.max_turns :]
        try:
            saved = await self.redis.eval(
                _SAVE,
                1,
                f"rag:history:{session_id}",
                history.revision or b"",
                uuid4().hex,
                _TURNS.dump_json(turns),
                self.ttl_seconds,
            )
        except (RedisError, OSError) as exc:
            raise DependencyUnavailable(
                "Could not save the completed turn in Redis."
            ) from exc
        if not saved:
            raise SessionConflict("The session history changed. Retry this message.")
