from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServiceSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    postgres_user: str = "rag"
    postgres_db: str = "rag"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_password: SecretStr | None = None
    database_url: SecretStr | None = None
    redis_url: SecretStr = SecretStr("redis://localhost:6379/0")
    qdrant_url: AnyHttpUrl = AnyHttpUrl("http://localhost:6333")
