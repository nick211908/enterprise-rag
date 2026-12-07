"""
app/core/config.py — centralised settings via pydantic-settings.

All values are read from environment variables (or a .env file).
Provider interfaces are kept abstract so any Ollama model is
swappable by changing .env only — zero code changes required.
"""
from __future__ import annotations

import base64
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
_ENV_PATH = _BACKEND_DIR / ".env"


class EmbeddingProviderType(StrEnum):
    OPENAI = "openai"
    GEMINI = "gemini"
    SENTENCE_TRANSFORMER = "sentence-transformer"
    # Backward compatibility / aliases
    NVIDIA = "nvidia"
    OLLAMA = "ollama"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "backend/.env", str(_ENV_PATH)),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Application
    # ------------------------------------------------------------------
    app_name: str = "Contextual RAG"
    app_version: str = "0.1.0"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    log_level: str = "INFO"

    # ------------------------------------------------------------------
    # Neon DB  (serverless managed PostgreSQL + pgvector)
    # Format: postgresql+asyncpg://<user>:<pass>@<host>.neon.tech/<db>?sslmode=require
    # ------------------------------------------------------------------
    database_url: SecretStr = Field(
        ...,
        description="Neon DB asyncpg connection string (pooled recommended)",
    )
    db_pool_min_size: int = 2
    db_pool_max_size: int = 10

    # ------------------------------------------------------------------
    # Model Provider Selection
    # ------------------------------------------------------------------
    llm_provider: str = "openai"       # "openai" | "nvidia" | "groq" | "deepseek" | "ollama"
    embed_provider: EmbeddingProviderType = EmbeddingProviderType.OPENAI

    @field_validator("embed_provider", mode="before")
    @classmethod
    def normalize_embed_provider(cls, v: Any) -> Any:
        if isinstance(v, str):
            val = v.lower().strip()
            if val in ("sentence_transformer", "sentencetransformer", "st"):
                return EmbeddingProviderType.SENTENCE_TRANSFORMER
            if val == "nvidia":
                return EmbeddingProviderType.OPENAI
            return val
        return v

    @field_validator("llm_provider", mode="before")
    @classmethod
    def normalize_llm_provider(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.lower().strip()
        return v

    # ------------------------------------------------------------------
    # Generic OpenAI-compatible LLM (NIM, Groq, DeepSeek, OpenAI, etc.)
    # ------------------------------------------------------------------
    llm_base_url: str = "https://integrate.api.nvidia.com/v1"
    llm_api_key: SecretStr | None = None
    llm_model: str = "nvidia/nemotron-3.5-bolt-e4b"
    llm_timeout: float = 60.0

    # ------------------------------------------------------------------
    # OpenAI-compatible Embeddings
    # ------------------------------------------------------------------
    openai_embed_base_url: str | None = None
    openai_embed_api_key: SecretStr | None = None
    openai_embed_model: str = "nvidia/nemotron-3.5-embed-8b"
    openai_embed_dimension: int = 4096

    # ------------------------------------------------------------------
    # Google Gemini Embeddings
    # ------------------------------------------------------------------
    gemini_api_key: SecretStr | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_embed_model: str = "text-embedding-004"
    gemini_embed_dimension: int = 768

    # ------------------------------------------------------------------
    # Sentence Transformer (Local CPU Fallback)
    # ------------------------------------------------------------------
    sentence_transformer_model: str = "all-MiniLM-L6-v2"
    sentence_transformer_dimension: int = 384

    # ------------------------------------------------------------------
    # NVIDIA NIM  (Legacy / alias support)
    # ------------------------------------------------------------------
    nvidia_api_key: SecretStr | None = None
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_llm_model: str = "nvidia/nemotron-3.5-bolt-e4b"
    nvidia_embed_model: str = "nvidia/nemotron-3.5-embed-8b"
    nvidia_embed_dimension: int = 4096
    nvidia_timeout: float = 60.0

    @property
    def resolved_llm_api_key(self) -> SecretStr | None:
        """Resolve LLM API key with fallback to NVIDIA_API_KEY."""
        return self.llm_api_key or self.nvidia_api_key

    @property
    def resolved_embed_api_key(self) -> SecretStr | None:
        """Resolve embedding API key with fallback to LLM or NVIDIA key."""
        return self.openai_embed_api_key or self.llm_api_key or self.nvidia_api_key

    # ------------------------------------------------------------------
    # Ollama  (local inference — LLM + embeddings)
    # ------------------------------------------------------------------
    ollama_base_url: str = "http://localhost:11434"

    # LLM model used for generation & contextualization
    ollama_llm_model: str = "llama3.1:8b"

    # Embedding model — dimension MUST match the vector column in DB
    ollama_embed_model: str = "nomic-embed-text"
    ollama_embed_dimension: int = 768  # nomic=768, mxbai=1024, all-minilm=384

    # Ollama request timeout (seconds) — local inference can be slow on CPU
    ollama_timeout: float = 120.0

    # ------------------------------------------------------------------
    # Cross-encoder reranker  (local HuggingFace model, CPU/GPU)
    # ------------------------------------------------------------------
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_top_n: int = 5

    # ------------------------------------------------------------------
    # Retrieval defaults
    # ------------------------------------------------------------------
    retrieval_top_k: int = 20        # candidates before reranking
    rrf_k: int = 60                  # RRF constant
    hybrid_dense_weight: float = 1.0
    hybrid_sparse_weight: float = 0.6

    # ------------------------------------------------------------------
    # Chunking defaults
    # ------------------------------------------------------------------
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 64

    # ------------------------------------------------------------------
    # LangSmith  (observability — only external service besides Neon DB)
    # Set LANGCHAIN_TRACING_V2=true to enable.
    # ------------------------------------------------------------------
    langchain_tracing_v2: bool = False
    langchain_api_key: SecretStr | None = None
    langchain_project: str = "contextual-rag"

    # ------------------------------------------------------------------
    # API security & Offline Local Auth (JWT + RBAC)
    # ------------------------------------------------------------------
    api_key: SecretStr | None = None   # optional static machine key
    auth_secret_key: SecretStr = Field(
        default=SecretStr("local-dev-insecure-secret-change-in-prod"),
        description="HMAC secret key used to sign offline local auth JWTs",
    )
    auth_token_expire_minutes: int = 10080  # 7 days
    admin_emails: list[str] = []
    # Clerk authentication (set CLERK_PUBLISHABLE_KEY and/or CLERK_JWKS_URL + CLERK_SECRET_KEY)
    clerk_publishable_key: str | None = None
    clerk_secret_key: SecretStr | None = None
    clerk_jwks_url: str | None = None
    clerk_issuer: str | None = None

    @property
    def resolved_clerk_issuer(self) -> str | None:
        """Resolve Clerk JWT issuer URL from CLERK_ISSUER or CLERK_PUBLISHABLE_KEY."""
        if self.clerk_issuer and self.clerk_issuer.strip():
            return self.clerk_issuer.strip().rstrip("/")
        if self.clerk_publishable_key and self.clerk_publishable_key.strip():
            parts = self.clerk_publishable_key.strip().split("_", 2)
            if len(parts) == 3 and parts[2]:
                encoded = parts[2]
                padded = encoded + ("=" * ((4 - len(encoded) % 4) % 4))
                try:
                    domain = base64.b64decode(padded).decode("utf-8").rstrip("$").strip()
                    if domain and "." in domain:
                        return f"https://{domain}"
                except Exception:
                    return None
        return None

    @property
    def resolved_clerk_jwks_url(self) -> str | None:
        """Resolve Clerk JWKS URL from CLERK_JWKS_URL or resolved Clerk issuer."""
        if self.clerk_jwks_url and self.clerk_jwks_url.strip():
            return self.clerk_jwks_url.strip()
        issuer = self.resolved_clerk_issuer
        return f"{issuer}/.well-known/jwks.json" if issuer else None
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:5174",
    ]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings singleton — call this everywhere."""
    return Settings()
