"""
app/providers/factory.py — Provider factory functions.
"""
from __future__ import annotations

from functools import lru_cache

from app.core.config import EmbeddingProviderType, get_settings
from app.core.logging import get_logger
from app.providers.base import EmbeddingProvider, LLMProvider

logger = get_logger(__name__)


@lru_cache(maxsize=8)
def _cached_ollama_llm() -> LLMProvider:
    from app.providers.ollama import OllamaLLMProvider

    return OllamaLLMProvider()


@lru_cache(maxsize=8)
def _cached_openai_llm(
    base_url: str,
    api_key: str,
    model: str,
    timeout: float,
) -> LLMProvider:
    from app.providers.openai_compatible import OpenAICompatibleLLMProvider

    return OpenAICompatibleLLMProvider(
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout=timeout,
    )


@lru_cache(maxsize=8)
def _cached_openai_embed(
    base_url: str,
    api_key: str,
    model: str,
    dimension: int,
    timeout: float,
) -> EmbeddingProvider:
    from app.providers.openai_compatible import OpenAICompatibleEmbeddingProvider

    return OpenAICompatibleEmbeddingProvider(
        base_url=base_url,
        api_key=api_key,
        model=model,
        dimension=dimension,
        timeout=timeout,
    )


@lru_cache(maxsize=8)
def _cached_gemini_embed(
    base_url: str,
    api_key: str,
    model: str,
    dimension: int,
) -> EmbeddingProvider:
    from app.providers.gemini import GeminiEmbeddingProvider

    return GeminiEmbeddingProvider(
        api_key=api_key,
        model=model,
        dimension=dimension,
        base_url=base_url,
    )


@lru_cache(maxsize=8)
def _cached_sentence_transformer(model: str, dimension: int) -> EmbeddingProvider:
    from app.providers.sentence_transformer import SentenceTransformerEmbeddingProvider

    return SentenceTransformerEmbeddingProvider(model=model, dimension=dimension)


@lru_cache(maxsize=8)
def _cached_ollama_embed() -> EmbeddingProvider:
    from app.providers.ollama import OllamaEmbeddingProvider

    return OllamaEmbeddingProvider()


def get_llm_provider() -> LLMProvider:
    """Return a cached LLM provider instance keyed by active configuration."""
    settings = get_settings()
    provider = settings.llm_provider.lower().strip()

    if provider == "ollama":
        return _cached_ollama_llm()

    resolved_key = settings.resolved_llm_api_key
    api_key = resolved_key.get_secret_value().strip() if resolved_key else ""
    model = settings.llm_model or settings.nvidia_llm_model
    base_url = settings.llm_base_url or settings.nvidia_base_url
    return _cached_openai_llm(base_url, api_key, model, settings.llm_timeout)


def get_embedding_provider() -> EmbeddingProvider:
    """
    Return a cached Embedding provider instance based on EMBED_PROVIDER:
    - "openai" / "nvidia": OpenAI-compatible embeddings
      (falls back to sentence-transformer if key is missing)
    - "gemini": Google Gemini embeddings
      (falls back to sentence-transformer if key is missing)
    - "sentence-transformer": Local CPU fallback (SentenceTransformers)
    - "ollama": Local Ollama embeddings
    """
    settings = get_settings()
    provider_type = settings.embed_provider
    st_model = settings.sentence_transformer_model
    st_dim = settings.sentence_transformer_dimension

    if provider_type in (EmbeddingProviderType.OPENAI, EmbeddingProviderType.NVIDIA):
        api_key = settings.resolved_embed_api_key
        if not api_key or not api_key.get_secret_value().strip():
            logger.warning(
                "embed_provider_missing_key_fallback",
                configured=str(provider_type),
                fallback="sentence-transformer",
                reason="No API key provided for OpenAI-compatible embedding provider",
            )
            return _cached_sentence_transformer(st_model, st_dim)

        base_url = (
            settings.openai_embed_base_url
            or settings.llm_base_url
            or settings.nvidia_base_url
        )
        model = settings.openai_embed_model or settings.nvidia_embed_model
        dim = settings.openai_embed_dimension or settings.nvidia_embed_dimension
        return _cached_openai_embed(
            base_url,
            api_key.get_secret_value().strip(),
            model,
            dim,
            settings.llm_timeout,
        )

    if provider_type == EmbeddingProviderType.GEMINI:
        api_key = settings.gemini_api_key
        if not api_key or not api_key.get_secret_value().strip():
            logger.warning(
                "embed_provider_missing_key_fallback",
                configured="gemini",
                fallback="sentence-transformer",
                reason="No API key provided for Gemini embedding provider",
            )
            return _cached_sentence_transformer(st_model, st_dim)

        return _cached_gemini_embed(
            settings.gemini_base_url,
            api_key.get_secret_value().strip(),
            settings.gemini_embed_model,
            settings.gemini_embed_dimension,
        )

    if provider_type == EmbeddingProviderType.SENTENCE_TRANSFORMER:
        return _cached_sentence_transformer(st_model, st_dim)

    if provider_type == EmbeddingProviderType.OLLAMA:
        return _cached_ollama_embed()

    logger.warning(
        "embed_provider_unknown_fallback",
        configured=str(provider_type),
        fallback="sentence-transformer",
    )
    return _cached_sentence_transformer(st_model, st_dim)
