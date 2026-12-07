"""
app/retrieval/sparse.py — Keyword / Full-Text Search (BM25 + Postgres tsvector).
"""
from __future__ import annotations

import math
import re
import uuid
from collections import Counter

from sqlalchemy import case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only

from app.core.logging import get_logger
from app.db.models import Chunk, Document
from app.retrieval.base import BaseRetriever, RetrievalResult

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_HEADER_KEYS = ("filename", "section", "title", "source")

# Common English stopwords plus generic RAG question-framing words that hurt recall
# in AND queries and dilute OR queries when not present in source passages.
_QUERY_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "between",
        "both", "but", "by", "can", "could", "did", "do", "does", "during",
        "each", "for", "from", "had", "has", "have", "having", "he", "her",
        "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is",
        "it", "its", "may", "might", "more", "most", "no", "nor", "not", "of",
        "on", "or", "other", "our", "out", "over", "same", "shall", "she",
        "should", "so", "some", "such", "than", "that", "the", "their", "them",
        "then", "there", "these", "they", "this", "those", "through", "to",
        "under", "up", "very", "was", "we", "were", "what", "when", "where",
        "which", "while", "who", "whom", "whose", "why", "will", "with",
        "would", "you", "your",
        "affect", "affected", "compare", "connect", "describe", "difference",
        "differences", "effect", "effects", "explain", "impact", "implications",
        "key", "many", "mention", "much", "provide", "relationship", "role",
        "significant", "state", "ways",
    }
)


def _normalize_stem(token: str) -> str:
    """Lightweight suffix normalization for Okapi BM25 token matching."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 3 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    return token


def extract_query_terms(query: str, max_terms: int = 24) -> list[str]:
    """
    Extract sanitized keywords from `query`, stripping stopwords and question framing.

    Falls back to raw alphanumeric tokens if filtering removes every token.
    """
    raw_tokens = _TOKEN_RE.findall(query.lower())
    filtered: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if len(tok) < 2 or tok in _QUERY_STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        filtered.append(tok)

    if filtered:
        return filtered[:max_terms]

    fallback: list[str] = []
    seen_fb: set[str] = set()
    for tok in raw_tokens:
        if tok not in seen_fb:
            seen_fb.add(tok)
            fallback.append(tok)
    return fallback[:max_terms]


def _bm25_rescore(
    query_terms: list[str],
    candidates: list[tuple[RetrievalResult, float]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[RetrievalResult]:
    """
    Rescore candidate results using Okapi BM25 with IDF and metadata header weighting,
    blended with normalized PostgreSQL FTS rank.
    """
    if len(candidates) <= 1 or not query_terms:
        return [item for item, _ in candidates]

    norm_query_terms = list(dict.fromkeys(_normalize_stem(t) for t in query_terms))
    doc_counters: list[Counter[str]] = []
    doc_lengths: list[int] = []

    for item, _ in candidates:
        body_text = item.contextualized_text or item.content
        body_tokens = [_normalize_stem(t) for t in _TOKEN_RE.findall(body_text.lower())]
        header_parts = [
            str(item.metadata.get(k, ""))
            for k in _HEADER_KEYS
            if item.metadata and item.metadata.get(k)
        ]
        header_tokens = (
            [_normalize_stem(t) for t in _TOKEN_RE.findall(" ".join(header_parts).lower())] * 2
        )
        all_tokens = body_tokens + header_tokens
        doc_counters.append(Counter(all_tokens))
        doc_lengths.append(max(1, len(all_tokens)))

    avgdl = sum(doc_lengths) / max(1, len(doc_lengths))
    n_docs = len(candidates)
    df_counts = {
        qt: sum(1 for cnt in doc_counters if cnt.get(qt, 0) > 0) for qt in norm_query_terms
    }

    bm25_scores: list[float] = []
    for cnt, dl in zip(doc_counters, doc_lengths, strict=True):
        score = 0.0
        matched = 0
        for qt in norm_query_terms:
            tf = cnt.get(qt, 0)
            if tf <= 0:
                continue
            matched += 1
            df = df_counts[qt]
            idf = math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
            tf_norm = (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl)))
            score += idf * tf_norm
        coverage_factor = 0.5 + 0.5 * (matched / max(1, len(norm_query_terms)))
        bm25_scores.append(score * coverage_factor)

    max_bm25 = max(bm25_scores) or 1.0
    max_sql = max((s for _, s in candidates), default=1.0) or 1.0

    scored: list[RetrievalResult] = []
    for (item, sql_s), bm25_s in zip(candidates, bm25_scores, strict=True):
        combined = 0.70 * (bm25_s / max_bm25) + 0.30 * (sql_s / max_sql)
        scored.append(
            RetrievalResult(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                content=item.content,
                contextualized_text=item.contextualized_text,
                score=round(combined, 6),
                metadata=item.metadata,
            )
        )
    scored.sort(key=lambda r: r.score, reverse=True)
    return scored


class SparseRetriever(BaseRetriever):
    """
    Retrieves document chunks using weighted PostgreSQL Full-Text Search
    (OR candidate expansion + strict AND bonus over `tsvector` GIN index)
    followed by Okapi BM25 IDF rescoring.
    """

    def __init__(
        self,
        session: AsyncSession,
        language: str = "english",
        rescore_bm25: bool = True,
    ) -> None:
        self.session = session
        self.language = language
        self.rescore_bm25 = rescore_bm25

    async def retrieve(
        self,
        query: str,
        top_k: int = 20,
        document_id: uuid.UUID | None = None,
        owner_id: uuid.UUID | None = None,
    ) -> list[RetrievalResult]:
        """
        Retrieve chunks matching query keywords via GIN-indexed FTS + BM25 rescoring.
        """
        clean_query = query.strip() if query else ""
        if not clean_query or top_k <= 0:
            return []

        terms = extract_query_terms(clean_query)
        if not terms:
            return []

        or_ts_query = func.to_tsquery(self.language, " | ".join(terms))
        strict_ts_query = func.websearch_to_tsquery(self.language, clean_query)
        base_rank = func.ts_rank_cd(Chunk.ts_content, or_ts_query, 32)
        strict_bonus = case(
            (Chunk.ts_content.op("@@")(strict_ts_query), 0.5),
            else_=0.0,
        )
        rank = (base_rank + strict_bonus).label("rank")

        fetch_k = min(400, max(top_k * 4, 80)) if self.rescore_bm25 else top_k

        stmt = (
            select(Chunk, rank)
            .options(
                load_only(
                    Chunk.id,
                    Chunk.document_id,
                    Chunk.content,
                    Chunk.contextualized_text,
                    Chunk.metadata_,
                )
            )
            .where(Chunk.ts_content.op("@@")(or_ts_query))
        )

        if owner_id is not None:
            stmt = stmt.join(Document, Chunk.document_id == Document.id).where(
                or_(Document.user_id == owner_id, Document.is_global.is_(True))
            )

        if document_id is not None:
            stmt = stmt.where(Chunk.document_id == document_id)

        stmt = stmt.order_by(rank.desc()).limit(fetch_k)

        result = await self.session.execute(stmt)
        rows = result.all()

        raw_candidates: list[tuple[RetrievalResult, float]] = []
        for chunk, score in rows:
            sql_score = float(score) if score is not None else 0.0
            raw_candidates.append(
                (
                    RetrievalResult(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        content=chunk.content,
                        contextualized_text=chunk.contextualized_text,
                        score=sql_score,
                        metadata=dict(chunk.metadata_ or {}),
                    ),
                    sql_score,
                )
            )

        if self.rescore_bm25 and len(raw_candidates) > 1:
            retrieval_results = _bm25_rescore(terms, raw_candidates)[:top_k]
        else:
            retrieval_results = [item for item, _ in raw_candidates[:top_k]]

        logger.debug(
            "sparse_retrieval_complete",
            query=clean_query,
            terms_count=len(terms),
            retrieved_count=len(retrieval_results),
            top_k=top_k,
            document_id=str(document_id) if document_id else None,
        )
        return retrieval_results
