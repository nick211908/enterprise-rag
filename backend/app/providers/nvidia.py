"""
app/providers/nvidia.py — NVIDIA NIM (OpenAI-compatible) LLM and Embedding providers.

Preserved for backward compatibility. Direct aliases to OpenAI-compatible providers.
"""
from __future__ import annotations

from app.providers.openai_compatible import (
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleLLMProvider,
)

NvidiaLLMProvider = OpenAICompatibleLLMProvider
NvidiaEmbeddingProvider = OpenAICompatibleEmbeddingProvider

__all__ = ["NvidiaLLMProvider", "NvidiaEmbeddingProvider"]
