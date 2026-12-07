"""
app/generation/__init__.py — Grounded generation package exports.
"""
from __future__ import annotations

from app.generation.prompts import (
    GROUNDED_SYSTEM_PROMPT,
    NO_CONTEXT_ANSWER,
    build_rag_messages,
    format_context,
)
from app.generation.service import (
    Citation,
    QueryResult,
    RAGGenerator,
    extract_cited_indices,
)

__all__ = [
    "Citation",
    "GROUNDED_SYSTEM_PROMPT",
    "NO_CONTEXT_ANSWER",
    "QueryResult",
    "RAGGenerator",
    "build_rag_messages",
    "extract_cited_indices",
    "format_context",
]
