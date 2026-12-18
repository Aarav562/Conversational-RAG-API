import asyncio
from unittest.mock import AsyncMock

from app.core.config import ServiceSettings
from scripts import check_services


def test_failed_check_returns_nonzero_and_continues_without_exposing_credentials(
    monkeypatch, capsys
):
    settings = ServiceSettings(_env_file=None)
    postgres = AsyncMock(side_effect=OSError("example-secret-in-driver-message"))
    monkeypatch.setattr(check_services, "check_postgres", postgres)
    monkeypatch.setattr(check_services, "check_redis", AsyncMock())
    monkeypatch.setattr(check_services, "check_qdrant", AsyncMock())

    assert asyncio.run(check_services.check_services(settings)) == 1
    output = capsys.readouterr().out
    assert "PostgreSQL: unavailable" in output
    assert "Redis: ready" in output
    assert "Qdrant: ready" in output
    assert "example-secret" not in output
