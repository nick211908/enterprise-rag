"""
app/retrieval/dense.py — Semantic dense vector retrieval via pgvector.
"""
from __future__ import annotations

import uuid

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only

from app.core.logging import get_logger
from app.db.models import Chunk, Document
from app.providers.base import EmbeddingProvider
from app.providers.factory import get_embedding_provider
from app.retrieval.base import BaseRetriever, RetrievalResult

logger = get_logger(__name__)


class DenseRetriever(BaseRetriever):
    """
    Retrieves document chunks using vector cosine similarity on pgvector embeddings.
    """

    def __init__(
        self,
        session: AsyncSession,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> None:
        """
        Initialize the retriever with an active database session and embedding provider.

        Args:
            session: SQLAlchemy AsyncSession for executing database queries.
            embedding_provider: Provider instance used to embed queries.
                               Defaults to the factory-configured provider if None.
        """
        self.session = session
        self.embedding_provider = embedding_provider or get_embedding_provider()

    async def retrieve(
        self,
        query: str,
        top_k: int = 20,
        document_id: uuid.UUID | None = None,
        owner_id: uuid.UUID | None = None,
    ) -> list[RetrievalResult]:
        """
        Retrieve chunks most semantically similar to the user query.

        Args:
            query: User's input question or search query.
            top_k: Number of most relevant candidates to return.
            document_id: Optional document UUID filter to restrict search scope.
            owner_id: Optional user UUID to isolate search to owned + global docs.

        Returns:
            List of RetrievalResult objects sorted by similarity score (highest first).
        """
        if not query or not query.strip() or top_k <= 0:
            return []

        # 1. Embed user query into a vector
        query_vec = await self.embedding_provider.embed_query(query.strip())
        if not query_vec:
            logger.warning("dense_retrieval_empty_embedding", query=query)
            return []

        # 2. Build pgvector cosine distance query (guard against mixed dimensions
        # and avoid transferring heavy embedding / tsvector columns over the wire)
        distance = Chunk.embedding.cosine_distance(query_vec).label("distance")
        stmt = (
            select(Chunk, distance)
            .options(
                load_only(
                    Chunk.id,
                    Chunk.document_id,
                    Chunk.content,
                    Chunk.contextualized_text,
                    Chunk.metadata_,
                )
            )
            .where(
                Chunk.embedding.isnot(None),
                func.vector_dims(Chunk.embedding) == len(query_vec),
            )
        )

        if owner_id is not None:
            stmt = stmt.join(Document, Chunk.document_id == Document.id).where(
                or_(Document.user_id == owner_id, Document.is_global.is_(True))
            )

        if document_id is not None:
            stmt = stmt.where(Chunk.document_id == document_id)

        stmt = stmt.order_by(distance.asc()).limit(top_k)

        # 3. Execute query
        result = await self.session.execute(stmt)
        rows = result.all()

        # 4. Map rows to RetrievalResult models
        retrieval_results: list[RetrievalResult] = []
        for chunk, dist in rows:
            # Cosine distance is in [0, 2]; cosine similarity is 1.0 - distance
            score = 1.0 - float(dist) if dist is not None else 0.0
            retrieval_results.append(
                RetrievalResult(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    content=chunk.content,
                    contextualized_text=chunk.contextualized_text,
                    score=score,
                    metadata=chunk.metadata_ or {},
                )
            )

        logger.debug(
            "dense_retrieval_complete",
            query=query,
            retrieved_count=len(retrieval_results),
            top_k=top_k,
            document_id=str(document_id) if document_id else None,
        )
        return retrieval_results
