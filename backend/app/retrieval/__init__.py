"""
app/retrieval/__init__.py — Retrieval package exports.
"""
from __future__ import annotations

from app.retrieval.base import BaseRetriever, RetrievalResult
from app.retrieval.dense import DenseRetriever
from app.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.sparse import SparseRetriever

__all__ = [
    "BaseRetriever",
    "CrossEncoderReranker",
    "DenseRetriever",
    "HybridRetriever",
    "RetrievalResult",
    "SparseRetriever",
    "reciprocal_rank_fusion",
]
