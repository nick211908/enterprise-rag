"""
app/providers/base.py — abstract interfaces for LLM and Embedding providers.

Both providers are backed by Ollama in this privacy-first setup.
The abstract interfaces keep the rest of the codebase provider-agnostic:
swapping a model requires only an env-var change, no code changes.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Shared message type
# ---------------------------------------------------------------------------

@dataclass
class Message:
    role: str          # "system" | "user" | "assistant"
    content: str


# ---------------------------------------------------------------------------
# LLM provider
# ---------------------------------------------------------------------------

@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class GenerationResult:
    answer: str
    model: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0


class LLMProvider(ABC):
    """
    Abstract LLM interface.  Concrete implementation: OllamaLLMProvider.

    All generation calls go through here so the rest of the codebase is
    completely decoupled from any specific model or inference backend.
    """

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        *,
        stream: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> GenerationResult | AsyncIterator[str]:
        """
        Generate a response.

        - stream=False → returns GenerationResult
        - stream=True  → returns AsyncIterator[str] (token chunks)
        """

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if the provider is reachable and the model is loaded."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable model identifier (e.g. 'llama3.1:8b')."""


# ---------------------------------------------------------------------------
# Embedding provider
# ---------------------------------------------------------------------------

@dataclass
class EmbeddingResult:
    embeddings: list[list[float]]
    model: str
    latency_ms: float = 0.0


class EmbeddingProvider(ABC):
    """
    Abstract embedding interface.  Concrete implementation: OllamaEmbeddingProvider.
    """

    @abstractmethod
    async def embed(self, texts: list[str]) -> EmbeddingResult:
        """Embed a batch of texts. Returns one vector per input text."""

    @abstractmethod
    def dimension(self) -> int:
        """Vector dimension produced by this provider/model."""

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]:
        """Convenience method: embed a single query string."""

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if the provider is reachable."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable model identifier (e.g. 'nomic-embed-text')."""
