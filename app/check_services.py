"""Run from the repository root with python -m app.check_services."""

import asyncio

import asyncpg
import httpx
from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import ServiceSettings


async def check_postgres(settings: ServiceSettings) -> None:
    if settings.database_url:
        connection = await asyncpg.connect(settings.database_url.get_secret_value())
    elif settings.postgres_password:
        connection = await asyncpg.connect(
            host="localhost",
            port=settings.postgres_port,
            user=settings.postgres_user,
            database=settings.postgres_db,
            password=settings.postgres_password.get_secret_value(),
        )
    else:
        raise ValueError("Missing PostgreSQL configuration")
    try:
        await connection.fetchval("SELECT 1")
    finally:
        await connection.close(timeout=2)


async def check_redis(settings: ServiceSettings) -> None:
    async with Redis.from_url(settings.redis_url.get_secret_value()) as client:
        await client.ping()


async def check_qdrant(settings: ServiceSettings) -> None:
    async with httpx.AsyncClient(base_url=str(settings.qdrant_url)) as client:
        response = await client.get("readyz")
        response.raise_for_status()


async def check_services(settings: ServiceSettings) -> int:
    checks = [
        (
            "PostgreSQL",
            check_postgres,
            "check DATABASE_URL or the local POSTGRES settings",
        ),
        ("Redis", check_redis, "check REDIS_URL and the Redis service"),
        ("Qdrant", check_qdrant, "check QDRANT_URL and the Qdrant service"),
    ]
    success = True
    for name, check, hint in checks:
        try:
            async with asyncio.timeout(5):
                await check(settings)
        except (
            OSError,
            ValueError,
            asyncpg.PostgresError,
            asyncpg.InterfaceError,
            RedisError,
            httpx.HTTPError,
            httpx.InvalidURL,
        ) as exc:
            # Driver error messages may contain credentials from a connection URL.
            print(f"{name}: unavailable ({type(exc).__name__}), {hint}.")
            success = False
        else:
            print(f"{name}: ready")
    return 0 if success else 1


def main() -> int:
    try:
        settings = ServiceSettings()
    except ValidationError as exc:
        fields = [str(error["loc"][0]) for error in exc.errors()]
        print(f"Invalid service configuration: {', '.join(fields)}")
        return 1
    return asyncio.run(check_services(settings))


if __name__ == "__main__":
    raise SystemExit(main())
