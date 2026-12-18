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
    chat_history_turns: int = Field(default=8, ge=1)
    chat_history_ttl_seconds: int = Field(default=86400, ge=1)
    qdrant_url: AnyHttpUrl = AnyHttpUrl("http://localhost:6333")
    qdrant_collection_prefix: str = Field(
        default="documents", pattern=r"^[a-zA-Z0-9_-]{1,80}$"
    )
    model_base_url: AnyHttpUrl | None = None
    model_api_key: SecretStr | None = None
    embedding_model: str = ""
    chat_model: str = ""
    rag_top_k: int = Field(default=4, ge=1, le=20)
    rag_min_score: float = Field(default=0.3, ge=-1, le=1)
