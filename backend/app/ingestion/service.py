"""
app/ingestion/service.py — orchestrates the full ingestion pipeline.

Flow per document:
  1. Save raw file to disk
  2. Extract text (dispatched by file type, run in thread pool)
  3. Persist Document row + raw text
  4. Update IngestionJob status → done / failed

This module is intentionally stateless — it receives a db session and
operates on it. Background tasks call run_ingestion() after the HTTP
response has been sent.
"""
from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import Chunk, Document, IngestionJob
from app.ingestion.chunker import RecursiveChunkingStrategy
from app.ingestion.contextualizer import DocumentContextualizer
from app.ingestion.extractors import ExtractedDocument, extension_from_filename, extract
from app.ingestion.storage import save_file
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.factory import get_embedding_provider, get_llm_provider

logger = get_logger(__name__)
settings = get_settings()




async def run_ingestion(
    *,
    document_id: uuid.UUID,
    job_id: uuid.UUID,
    filename: str,
    data: bytes,
    session: AsyncSession,
    llm: LLMProvider | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> None:
    """
    Full ingestion pipeline for a single document.
    Called as a FastAPI BackgroundTask — runs after HTTP 202 is sent.
    """
    log = logger.bind(document_id=str(document_id), job_id=str(job_id), filename=filename)
    log.info("ingestion_started")

    # ── 1. Mark job as processing ──────────────────────────────────────────
    await _set_job_status(session, job_id, "processing")

    try:
        # ── 2. Save raw file ──────────────────────────────────────────────
        await save_file(document_id, filename, data)

        # ── 3. Extract text (CPU-bound → thread pool) ─────────────────────
        ext = extension_from_filename(filename)
        extracted: ExtractedDocument = await asyncio.to_thread(extract, data, ext)

        log.info(
            "text_extracted",
            chars=len(extracted.raw_text),
            extra_meta=list(extracted.metadata.keys()),
        )

        # ── 4. Persist raw text + metadata back to Document row ───────────
        result = await session.execute(
            select(Document).where(Document.id == document_id)
        )
        doc = result.scalar_one()
        doc.raw_text = extracted.raw_text
        doc.metadata_ = {**doc.metadata_, **extracted.metadata}
        doc.status = "extracted"
        await session.commit()

        # ── 5. Chunk text (CPU-bound → thread pool) ───────────────────────
        chunker = RecursiveChunkingStrategy(
            chunk_size=settings.chunk_size_tokens,
            chunk_overlap=settings.chunk_overlap_tokens,
        )
        raw_chunks: list[str] = await asyncio.to_thread(
            chunker.split_text, extracted.raw_text
        )

        log.info(
            "text_chunked",
            chunk_count=len(raw_chunks),
        )

        # ── 6. Contextualize chunks with LLM ──────────────────────────────
        provider = llm or get_llm_provider()
        contextualizer = DocumentContextualizer(llm=provider)
        contextualized_chunks = await contextualizer.contextualize_all(
            extracted.raw_text, raw_chunks
        )

        log.info(
            "chunks_contextualized",
            chunk_count=len(contextualized_chunks),
        )

        # ── 7. Generate embeddings for contextualized chunks ──────────────
        embed_prov = embedding_provider or get_embedding_provider()
        embed_result = await embed_prov.embed(contextualized_chunks)

        chunk_rows = [
            Chunk(
                document_id=document_id,
                content=chunk_text,
                contextualized_text=contextualized_chunks[i],
                chunk_index=i,
                token_count=chunker.count_tokens(chunk_text),
                embedding=embed_result.embeddings[i] if i < len(embed_result.embeddings) else None,
            )
            for i, chunk_text in enumerate(raw_chunks)
        ]
        session.add_all(chunk_rows)

        doc.status = "indexed"
        await session.commit()

        log.info(
            "chunks_embedded_and_indexed",
            chunk_count=len(chunk_rows),
        )

        # ── 8. Mark job done ──────────────────────────────────────────────
        await _set_job_status(session, job_id, "done")
        log.info("ingestion_complete")

    except Exception as exc:
        log.error("ingestion_failed", error=repr(exc))
        await session.rollback()
        await _set_job_status(session, job_id, "failed", error=str(exc))
        # Update document status too
        try:
            result = await session.execute(
                select(Document).where(Document.id == document_id)
            )
            doc = result.scalar_one_or_none()
            if doc:
                doc.status = "failed"
                doc.metadata_ = {**doc.metadata_, "error": str(exc)}
                await session.commit()
        except Exception:
            pass


async def _set_job_status(
    session: AsyncSession,
    job_id: uuid.UUID,
    status: str,
    error: str | None = None,
) -> None:
    result = await session.execute(
        select(IngestionJob).where(IngestionJob.id == job_id)
    )
    job = result.scalar_one()
    job.status = status
    job.updated_at = datetime.now(UTC)
    if error:
        job.error = error
    await session.commit()