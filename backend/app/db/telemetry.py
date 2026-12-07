"""
app/db/telemetry.py — Non-blocking helper to persist QueryLog telemetry.
"""
from __future__ import annotations

import uuid

from app.core.logging import get_logger
from app.db.engine import get_db_session
from app.db.models import QueryLog

logger = get_logger(__name__)


async def record_query_log(
    *,
    endpoint: str,
    query_text: str,
    mode: str,
    reranked: bool,
    streamed: bool = False,
    user_id: uuid.UUID | None = None,
    document_id: uuid.UUID | None = None,
    retrieved_count: int = 0,
    cited_count: int = 0,
    no_context: bool = False,
    model: str | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    ttft_ms: float | None = None,
    latency_ms: float = 0.0,
) -> None:
    """
    Persist a QueryLog row in its own short-lived session.
    Swallows exceptions so telemetry never disrupts user-facing search/query routes.
    """
    try:
        async with get_db_session() as session:
            session.add(
                QueryLog(
                    user_id=user_id,
                    endpoint=endpoint,
                    query_text=query_text,
                    mode=mode,
                    reranked=reranked,
                    streamed=streamed,
                    document_id=document_id,
                    retrieved_count=retrieved_count,
                    cited_count=cited_count,
                    no_context=no_context,
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    ttft_ms=ttft_ms,
                    latency_ms=latency_ms,
                )
            )
    except Exception as exc:
        logger.warning("query_log_persist_failed", error=str(exc))
