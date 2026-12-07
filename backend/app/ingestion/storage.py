"""
app/ingestion/storage.py — local file storage for uploaded documents.

Saves raw file bytes to disk under UPLOAD_DIR so the original file
is always retrievable (for re-processing, audit, etc.).

Storage layout:
    uploads/
        <document_id>/
            original.<ext>

This is intentionally simple. Swap to S3/GCS by replacing the two
public functions (save_file, read_file) with boto3/gcs calls.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import aiofiles

from app.core.logging import get_logger

logger = get_logger(__name__)

# Base upload directory — relative to the project root.
# Override via UPLOAD_DIR env var in a future config expansion if needed.
UPLOAD_DIR = Path("uploads")


def _document_dir(document_id: uuid.UUID) -> Path:
    return UPLOAD_DIR / str(document_id)


async def save_file(document_id: uuid.UUID, filename: str, data: bytes) -> Path:
    """
    Persist raw file bytes to disk.
    Returns the absolute path of the saved file.
    """
    doc_dir = _document_dir(document_id)
    doc_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(filename).suffix  # e.g. ".pdf"
    dest = doc_dir / f"original{ext}"

    async with aiofiles.open(dest, "wb") as f:
        await f.write(data)

    logger.info("file_saved", document_id=str(document_id), path=str(dest), bytes=len(data))
    return dest


async def read_file(document_id: uuid.UUID, filename: str) -> bytes:
    """Read previously saved file back from disk."""
    ext = Path(filename).suffix
    path = _document_dir(document_id) / f"original{ext}"

    async with aiofiles.open(path, "rb") as f:
        return await f.read()


async def delete_files(document_id: uuid.UUID) -> None:
    """Remove all files for a document (called on document delete)."""
    import asyncio  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    doc_dir = _document_dir(document_id)
    if doc_dir.exists():
        await asyncio.to_thread(shutil.rmtree, doc_dir, True)
        logger.info("files_deleted", document_id=str(document_id))
