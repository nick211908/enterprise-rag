"""
app/providers/gemini.py — Google Gemini Embedding Provider using Gemini REST API.
"""
from __future__ import annotations

import time
from typing import Any

import httpx

from app.core.config import get_settings
from app.core.logging import get_logger
from app.providers.base import EmbeddingProvider, EmbeddingResult

logger = get_logger(__name__)


class GeminiEmbeddingProvider(EmbeddingProvider):
    """
    Embedding provider powered by Google Gemini API (e.g. text-embedding-004).
    Uses httpx.AsyncClient directly for lightweight, async communication.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        dimension: int | None = None,
        base_url: str | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model or settings.gemini_embed_model
        self._dim = dimension or settings.gemini_embed_dimension
        self._base_url = (base_url or settings.gemini_base_url).rstrip("/")
        if api_key is not None:
            self._api_key = api_key
        else:
            self._api_key = (
                settings.gemini_api_key.get_secret_value().strip()
                if settings.gemini_api_key
                else ""
            )

    @property
    def model_name(self) -> str:
        return self._model

    def dimension(self) -> int:
        return self._dim

    def _get_clean_model(self) -> str:
        if self._model.startswith("models/"):
            return self._model
        return f"models/{self._model}"

    async def embed(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(embeddings=[], model=self._model, latency_ms=0.0)

        url = f"{self._base_url}/{self._get_clean_model()}:batchEmbedContents"
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        requests_payload: list[dict[str, Any]] = [
            {
                "model": self._get_clean_model(),
                "content": {"parts": [{"text": text}]},
                "taskType": "RETRIEVAL_DOCUMENT",
            }
            for text in texts
        ]
        if self._dim != 768:
            for req in requests_payload:
                req["outputDimensionality"] = self._dim

        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                url, headers=headers, json={"requests": requests_payload}
            )
            resp.raise_for_status()
            data = resp.json()

        latency_ms = (time.monotonic() - t0) * 1000
        embeddings: list[list[float]] = [
            [float(v) for v in item["values"]] for item in data["embeddings"]
        ]
        return EmbeddingResult(
            embeddings=embeddings,
            model=self._model,
            latency_ms=latency_ms,
        )

    async def embed_query(self, query: str) -> list[float]:
        url = f"{self._base_url}/{self._get_clean_model()}:embedContent"
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self._get_clean_model(),
            "content": {"parts": [{"text": query}]},
            "taskType": "RETRIEVAL_QUERY",
        }
        if self._dim != 768:
            payload["outputDimensionality"] = self._dim

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        return [float(v) for v in data["embedding"]["values"]]

    async def health_check(self) -> bool:
        if not self._api_key:
            return False
        try:
            res = await self.embed(["health check"])
            return len(res.embeddings) > 0 and len(res.embeddings[0]) > 0
        except Exception as exc:
            logger.warning("gemini_embed_health_check_failed", error=str(exc))
            return False

