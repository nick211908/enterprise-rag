"""
app/retrieval/base.py — Abstract base classes and data models for retrieval.
"""
from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalResult:
    """Standardized result returned by all retrievers (dense, sparse, hybrid)."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    content: str
    contextualized_text: str | None
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseRetriever(ABC):
    """Abstract interface for all retrieval implementations."""

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        top_k: int = 20,
        document_id: uuid.UUID | None = None,
        owner_id: uuid.UUID | None = None,
    ) -> list[RetrievalResult]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: User search text.
            top_k: Maximum number of results to return.
            document_id: Optional UUID to scope retrieval to a single document.

        Returns:
            List of RetrievalResult objects ordered by relevance.
        """
        pass
