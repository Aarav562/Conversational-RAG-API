"""Initialize the PostgreSQL tables with python -m app.db.database."""

import asyncio
from functools import partial

import asyncpg
from sqlalchemy import Connection, inspect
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
        await connection.run_sync(_migrate_booking_date_and_time)


def _migrate_booking_date_and_time(connection: Connection) -> None:
    schema_map = connection.get_execution_options().get("schema_translate_map", {})
    schema = schema_map.get(None)
    columns = {
        column["name"]
        for column in inspect(connection).get_columns(
            "interview_bookings", schema=schema
        )
    }
    if "scheduled_at" not in columns:
        return

    table = "interview_bookings"
    if schema:
        table = f"{connection.dialect.identifier_preparer.quote_schema(schema)}.{table}"
    connection.exec_driver_sql(
        f"ALTER TABLE {table} ADD COLUMN interview_date DATE, "
        "ADD COLUMN interview_time TIME WITHOUT TIME ZONE"
    )
    # Preserve the originally reviewed wall-clock date and time for existing rows.
    connection.exec_driver_sql(
        f"UPDATE {table} SET (interview_date, interview_time) = "
        "(SELECT local_time::date, local_time::time FROM "
        "(SELECT CASE WHEN timezone_name ~ '^UTC[+-]' "
        "THEN timezone(substring(timezone_name FROM 4)::interval, scheduled_at) "
        "ELSE timezone(timezone_name, scheduled_at) END AS local_time) AS converted)"
    )
    connection.exec_driver_sql(
        f"ALTER TABLE {table} ALTER COLUMN interview_date SET NOT NULL, "
        "ALTER COLUMN interview_time SET NOT NULL, "
        "DROP COLUMN scheduled_at, DROP COLUMN timezone_name"
    )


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
