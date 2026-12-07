"""
app/ingestion/extractors.py — text extraction from uploaded files.

Supports: PDF, DOCX, TXT, Markdown, HTML.
Each extractor returns an ExtractedDocument with raw text + metadata.
All extraction is sync (CPU-bound) — callers wrap in asyncio.to_thread.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ExtractedDocument:
    raw_text: str
    metadata: dict[str, object] = field(default_factory=dict)
    # e.g. {"page_count": 5, "author": "...", "title": "..."}


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

def extract_pdf(data: bytes) -> ExtractedDocument:
    import pdfplumber  # noqa: PLC0415

    pages: list[str] = []
    meta: dict[str, object] = {}

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        meta["page_count"] = len(pdf.pages)
        if pdf.metadata:
            for key in ("Title", "Author", "Creator", "CreationDate"):
                if val := pdf.metadata.get(key):
                    meta[key.lower()] = val

        for page in pdf.pages:
            text = page.extract_text(x_tolerance=2, y_tolerance=2)
            if text:
                pages.append(text.strip())

            # Extract tables as pipe-formatted markdown
            for table in page.extract_tables():
                if table:
                    rows = [" | ".join((c) if c is not None else "" for c in row) for row in table]
                    pages.append("\n".join(rows))

    return ExtractedDocument(raw_text="\n\n".join(pages), metadata=meta)


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

def extract_docx(data: bytes) -> ExtractedDocument:
    from docx import Document  # noqa: PLC0415

    doc = Document(io.BytesIO(data))
    parts: list[str] = []
    meta: dict[str, object] = {}

    # Core properties (may not be present)
    try:
        props = doc.core_properties
        if props.title:
            meta["title"] = props.title
        if props.author:
            meta["author"] = props.author
    except Exception:
        pass

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            # Preserve heading hierarchy as markdown
            style = para.style.name if para.style else ""
            if style.startswith("Heading"):
                level = style.split()[-1] if style.split()[-1].isdigit() else "1"
                parts.append(f"{'#' * int(level)} {text}")
            else:
                parts.append(text)

    # Tables → markdown
    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = " | ".join(c.text.strip() for c in row.cells)
            rows.append(cells)
        if rows:
            parts.append("\n".join(rows))

    return ExtractedDocument(raw_text="\n\n".join(parts), metadata=meta)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

def extract_html(data: bytes, encoding: str = "utf-8") -> ExtractedDocument:
    import html2text as h2t  # noqa: PLC0415

    handler = h2t.HTML2Text()
    handler.ignore_links = False
    handler.ignore_images = True
    handler.body_width = 0   # no line wrapping

    raw_html = data.decode(encoding, errors="replace")
    text = handler.handle(raw_html)
    return ExtractedDocument(raw_text=text.strip())


# ---------------------------------------------------------------------------
# Plain text / Markdown
# ---------------------------------------------------------------------------

def extract_text(data: bytes, encoding: str = "utf-8") -> ExtractedDocument:
    text = data.decode(encoding, errors="replace")
    return ExtractedDocument(raw_text=text.strip())


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

_EXTRACTORS = {
    "pdf":      extract_pdf,
    "docx":     extract_docx,
    "doc":      extract_docx,
    "html":     extract_html,
    "htm":      extract_html,
    "txt":      extract_text,
    "md":       extract_text,
    "markdown": extract_text,
}

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(_EXTRACTORS)


def extract(data: bytes, file_extension: str) -> ExtractedDocument:
    """
    Dispatch to the correct extractor by file extension.
    Raises ValueError for unsupported types.
    """
    ext = file_extension.lower().lstrip(".")
    extractor = _EXTRACTORS.get(ext)
    if extractor is None:
        raise ValueError(
            f"Unsupported file type '.{ext}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return extractor(data)


def extension_from_filename(filename: str) -> str:
    return Path(filename).suffix.lstrip(".").lower()
