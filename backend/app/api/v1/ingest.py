"""
app/api/v1/ingest.py — document ingestion endpoints.

POST /api/v1/ingest
    Accepts one or more files via multipart/form-data.
    Immediately creates Document + IngestionJob rows and returns 202.
    Text extraction runs in the background (FastAPI BackgroundTasks).

GET /api/v1/ingest/{job_id}
    Poll ingestion job status: pending → processing → done | failed
"""
from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, get_db
from app.core.auth import AuthenticatedUser
from app.core.logging import get_logger
from app.db.models import Document, IngestionJob
from app.ingestion.extractors import SUPPORTED_EXTENSIONS, extension_from_filename
from app.ingestion.service import run_ingestion

logger = get_logger(__name__)
router = APIRouter(prefix="/ingest", tags=["ingestion"])

MAX_FILE_SIZE_MB = 50
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------

class IngestJobOut(BaseModel):
    job_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    status: str


class IngestResponse(BaseModel):
    message: str
    jobs: list[IngestJobOut]


class JobStatusOut(BaseModel):
    job_id: uuid.UUID
    document_id: uuid.UUID
    status: str          # pending | processing | done | failed
    error: str | None


# ---------------------------------------------------------------------------
# POST /ingest — accept file(s) and kick off background ingestion
# ---------------------------------------------------------------------------

@router.post(
    "",
    response_model=IngestResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload and ingest document(s)",
)
async def ingest_documents(
    background_tasks: BackgroundTasks,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    files: Annotated[list[UploadFile], File(description="One or more documents to ingest")],
    is_global: Annotated[bool, Form()] = False,
) -> IngestResponse:
    """
    Upload one or more files for ingestion.
    Returns **202 Accepted** immediately — check job status via GET /ingest/{job_id}.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    allow_global = bool(is_global and current_user.is_admin)
    jobs_created: list[IngestJobOut] = []

    for upload in files:
        filename = upload.filename or "unnamed"
        ext = extension_from_filename(filename)

        # ── Validate file type ────────────────────────────────────────────
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail=(
                    f"'{filename}': unsupported type '.{ext}'. "
                    f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
                ),
            )

        # ── Read bytes & validate size ────────────────────────────────────
        data = await upload.read()
        if len(data) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"'{filename}' exceeds {MAX_FILE_SIZE_MB} MB limit",
            )

        # ── Create Document row ───────────────────────────────────────────
        doc_id = uuid.uuid4()
        document = Document(
            id=doc_id,
            user_id=current_user.id,
            is_global=allow_global,
            name=filename,
            file_type=ext,
            status="pending",
        )
        db.add(document)

        # ── Create IngestionJob row ───────────────────────────────────────
        job_id = uuid.uuid4()
        job = IngestionJob(
            id=job_id,
            document_id=doc_id,
            status="pending",
        )
        db.add(job)

        await db.commit()
        logger.info("job_created", job_id=str(job_id), document_id=str(doc_id), filename=filename)

        # ── Schedule background ingestion ─────────────────────────────────
        # We pass a fresh session factory reference — background tasks outlive
        # the request session, so we create a new session inside the task.
        background_tasks.add_task(
            _run_ingestion_in_own_session,
            document_id=doc_id,
            job_id=job_id,
            filename=filename,
            data=data,
        )

        jobs_created.append(
            IngestJobOut(
                job_id=job_id,
                document_id=doc_id,
                filename=filename,
                status="pending",
            )
        )

    return IngestResponse(
        message=f"{len(jobs_created)} document(s) queued for ingestion",
        jobs=jobs_created,
    )


async def _run_ingestion_in_own_session(
    document_id: uuid.UUID,
    job_id: uuid.UUID,
    filename: str,
    data: bytes,
) -> None:
    """
    Background tasks run after the request context is torn down, so we
    must open a fresh DB session rather than reusing the request session.
    """
    from app.db.engine import get_session_factory  # noqa: PLC0415

    factory = get_session_factory()
    async with factory() as session:
        await run_ingestion(
            document_id=document_id,
            job_id=job_id,
            filename=filename,
            data=data,
            session=session,
        )


# ---------------------------------------------------------------------------
# GET /ingest/{job_id} — poll job status
# ---------------------------------------------------------------------------

@router.get(
    "/{job_id}",
    response_model=JobStatusOut,
    summary="Poll ingestion job status",
)
async def get_job_status(
    job_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> JobStatusOut:
    row = (
        await db.execute(
            select(IngestionJob, Document)
            .join(Document, IngestionJob.document_id == Document.id)
            .where(IngestionJob.id == job_id)
        )
    ).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job, doc = row
    if not current_user.is_admin and not doc.is_global and doc.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized to access this job")

    return JobStatusOut(
        job_id=job.id,
        document_id=job.document_id,
        status=job.status,
        error=job.error,
    )
