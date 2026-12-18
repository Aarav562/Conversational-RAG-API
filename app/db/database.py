"""Initialize the PostgreSQL tables with python -m app.db.database."""

import asyncio
from functools import partial

import asyncpg
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.core.config import ServiceSettings
from app.db.models import Base


async def connect_postgres(settings: ServiceSettings) -> asyncpg.Connection:
    if settings.database_url:
        return await asyncpg.connect(settings.database_url.get_secret_value())
    if not settings.postgres_password:
        raise ValueError("Missing PostgreSQL configuration")
    return await asyncpg.connect(
        host="localhost",
        port=settings.postgres_port,
        user=settings.postgres_user,
        database=settings.postgres_db,
        password=settings.postgres_password.get_secret_value(),
    )


def create_database_engine(settings: ServiceSettings) -> AsyncEngine:
    return create_async_engine(
        "postgresql+asyncpg://",
        async_creator=partial(connect_postgres, settings),
        hide_parameters=True,
    )


async def initialize_schema(engine: AsyncEngine) -> None:
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)


async def main() -> int:
    try:
        engine = create_database_engine(ServiceSettings())
        try:
            await initialize_schema(engine)
        finally:
            await engine.dispose()
    except (OSError, ValueError, asyncpg.PostgresError, SQLAlchemyError) as exc:
        print(
            f"Database initialization failed ({type(exc).__name__}). Check the PostgreSQL settings and permissions."
        )
        return 1
    print("Document and interview booking tables are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
