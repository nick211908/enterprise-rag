"""
app/api/v1/documents.py — document management endpoints.

GET  /api/v1/documents           → list all indexed documents
GET  /api/v1/documents/{id}      → get single document details
DELETE /api/v1/documents/{id}    → remove document + all its chunks
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, get_db
from app.core.auth import AuthenticatedUser
from app.core.logging import get_logger
from app.db.models import Chunk, Document
from app.ingestion.storage import delete_files

logger = get_logger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------

class DocumentOut(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID | None = None
    is_global: bool = False
    name: str
    file_type: str
    status: str
    chunk_count: int
    created_at: datetime
    metadata: dict[str, object]

    model_config = {"from_attributes": True}


class DocumentListOut(BaseModel):
    total: int
    documents: list[DocumentOut]


# ---------------------------------------------------------------------------
# GET /documents
# ---------------------------------------------------------------------------

@router.get("", response_model=DocumentListOut, summary="List accessible documents")
async def list_documents(
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListOut:
    """Return documents owned by the user (plus global documents)."""
    visibility_filter = or_(
        Document.user_id == current_user.id,
        Document.is_global.is_(True),
    )

    chunk_count_sq = (
        select(Chunk.document_id, func.count(Chunk.id).label("cnt"))
        .group_by(Chunk.document_id)
        .subquery()
    )

    query = (
        select(Document, func.coalesce(chunk_count_sq.c.cnt, 0).label("chunk_count"))
        .outerjoin(chunk_count_sq, Document.id == chunk_count_sq.c.document_id)
        .where(visibility_filter)
        .order_by(Document.created_at.desc())
    )

    count_query = select(func.count(Document.id)).where(visibility_filter)
    if status_filter:
        query = query.where(Document.status == status_filter)
        count_query = count_query.where(Document.status == status_filter)

    total_result = await db.execute(count_query)
    total = total_result.scalar_one()

    rows = await db.execute(query.limit(limit).offset(offset))

    docs_out = [
        DocumentOut(
            id=doc.id,
            user_id=doc.user_id,
            is_global=bool(doc.is_global),
            name=doc.name,
            file_type=doc.file_type,
            status=doc.status,
            chunk_count=int(count),
            created_at=doc.created_at,
            metadata=dict(doc.metadata_),
        )
        for doc, count in rows
    ]
    return DocumentListOut(total=total, documents=docs_out)


# ---------------------------------------------------------------------------
# GET /documents/{id}
# ---------------------------------------------------------------------------

@router.get("/{document_id}", response_model=DocumentOut, summary="Get document details")
async def get_document(
    document_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> DocumentOut:
    chunk_count_sq = (
        select(Chunk.document_id, func.count(Chunk.id).label("cnt"))
        .group_by(Chunk.document_id)
        .subquery()
    )
    result = await db.execute(
        select(Document, func.coalesce(chunk_count_sq.c.cnt, 0).label("chunk_count"))
        .outerjoin(chunk_count_sq, Document.id == chunk_count_sq.c.document_id)
        .where(Document.id == document_id)
    )
    row = result.one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found")

    doc, count = row
    if not current_user.is_admin and not doc.is_global and doc.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized to access this document")

    return DocumentOut(
        id=doc.id,
        user_id=doc.user_id,
        is_global=bool(doc.is_global),
        name=doc.name,
        file_type=doc.file_type,
        status=doc.status,
        chunk_count=int(count),
        created_at=doc.created_at,
        metadata=dict(doc.metadata_),
    )


# ---------------------------------------------------------------------------
# DELETE /documents/{id}
# ---------------------------------------------------------------------------

@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete document and all its chunks",
)
async def delete_document(
    document_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> None:
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found")

    if not current_user.is_admin and doc.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized to delete this document")

    filename = doc.name
    await db.delete(doc)           # cascade deletes chunks + jobs
    await db.commit()

    await delete_files(document_id)  # remove from disk (best-effort)
    logger.info("document_deleted", document_id=str(document_id), filename=filename)
