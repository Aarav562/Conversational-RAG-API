import hashlib
import json

import httpx
from pydantic import BaseModel, Field, FiniteFloat, ValidationError

from app.core.config import ServiceSettings
from app.core.errors import DependencyUnavailable


class IngestionUnavailable(DependencyUnavailable):
    """A dependency could not finish indexing. Messages are safe to return to the caller."""


class _Embedding(BaseModel):
    # Some compatible providers omit the zero-valued index from their JSON.
    index: int = Field(default=0, ge=0)
    embedding: list[FiniteFloat] = Field(min_length=1)


class _EmbeddingResponse(BaseModel):
    data: list[_Embedding]


class EmbeddingClient:
    def __init__(self, settings: ServiceSettings, http: httpx.AsyncClient) -> None:
        self.http = http
        self.base_url = str(settings.model_base_url or "").rstrip("/")
        self.model = settings.embedding_model.strip()
        self.api_key = settings.model_api_key

    @property
    def model_fingerprint(self) -> str:
        profile = json.dumps([self.base_url, self.model]).encode()
        return hashlib.sha256(profile).hexdigest()[:24]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.base_url or not self.model:
            raise IngestionUnavailable(
                "Configure MODEL_BASE_URL and EMBEDDING_MODEL for embeddings."
            )
        headers = {}
        if self.api_key and self.api_key.get_secret_value():
            headers["Authorization"] = f"Bearer {self.api_key.get_secret_value()}"
        try:
            response = await self.http.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json={"model": self.model, "input": texts, "encoding_format": "float"},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise IngestionUnavailable(
                "Embedding request failed. Check the provider, model and credentials."
            ) from exc
        try:
            data = _EmbeddingResponse.model_validate_json(response.content).data
        except ValidationError as exc:
            raise IngestionUnavailable(
                "The embedding provider returned invalid vector data."
            ) from exc
        data.sort(key=lambda item: item.index)
        indices = [item.index for item in data]
        dimensions = {len(item.embedding) for item in data}
        if indices != list(range(len(texts))) or len(dimensions) != 1:
            raise IngestionUnavailable(
                "The embedding response did not match the requested batch."
            )
        return [item.embedding for item in data]
