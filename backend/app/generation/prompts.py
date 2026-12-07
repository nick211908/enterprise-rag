"""
app/generation/prompts.py — Prompt templates and context formatting for grounded RAG.
"""
from __future__ import annotations

from app.providers.base import Message
from app.retrieval.base import RetrievalResult

NO_CONTEXT_ANSWER = (
    "I couldn't find any relevant information in the uploaded documents "
    "to answer your question."
)

GROUNDED_SYSTEM_PROMPT = (
    "You are a precise, grounded AI assistant answering questions strictly "
    "from the provided numbered document excerpts ([1], [2], ...).\n\n"
    "Rules:\n"
    "1. Grounding & Evidence Check: Answer ONLY using facts explicitly stated in the "
    "excerpts. Do NOT guess, extrapolate, invent causal links, or use outside knowledge. "
    "If the excerpts only mention the same entity or topic without answering what was "
    "asked, do NOT piece together unrelated background as an answer.\n"
    "2. Citations: Cite every factual claim or sentence inline matching the excerpt "
    "numbers, e.g. [1] or [1][2]. Leave no factual claim uncited.\n"
    "3. Deflection vs. Partial Answers:\n"
    "   - If none of the excerpts answer what the question asks, reply ONLY with: "
    '"The provided documents do not contain enough information to answer this '
    'question." Do NOT pad refusals with tangential background.\n'
    "   - If the excerpts support at least part of the question with concrete facts, "
    "answer that part concisely with citations rather than refusing completely.\n"
    "4. Multi-hop, Comparison & Aggregation: Keep reasoning brief; combine exact facts, "
    "numbers, units, and dates across excerpts directly into a concise answer.\n"
    "5. Conflicts: If excerpts disagree, report both claims with their citations "
    "rather than silently picking one.\n"
    "6. Keep the final answer concise, direct, and well-structured."
)


def format_context(results: list[RetrievalResult], max_chars_per_chunk: int = 2500) -> str:
    """Format retrieved chunks into numbered source blocks for the LLM prompt."""
    blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        text = (item.contextualized_text or item.content).strip()[:max_chars_per_chunk]
        meta_parts: list[str] = []
        if item.metadata:
            for key in ("source", "filename", "section", "page"):
                val = item.metadata.get(key)
                if val is not None and str(val).strip():
                    meta_parts.append(f"{key}={val}")
        header = f"[{idx}]" + (f" ({', '.join(meta_parts)})" if meta_parts else "")
        blocks.append(f"{header}\n{text}")
    return "\n\n---\n\n".join(blocks)


def build_rag_messages(query: str, results: list[RetrievalResult]) -> list[Message]:
    """Build system + user messages for grounded answer generation."""
    if not results:
        return [
            Message(role="system", content=GROUNDED_SYSTEM_PROMPT),
            Message(
                role="user",
                content=(
                    f"Question: {query.strip()}\n\n"
                    "No context excerpts were retrieved. Respond exactly with:\n"
                    f"{NO_CONTEXT_ANSWER}"
                ),
            ),
        ]
    context_block = format_context(results)
    user_content = (
        f"Context excerpts:\n\n{context_block}\n\n"
        f"Question: {query.strip()}\n\n"
        "Answer strictly from the context excerpts above and cite every factual claim "
        "inline like [1]."
    )
    return [
        Message(role="system", content=GROUNDED_SYSTEM_PROMPT),
        Message(role="user", content=user_content),
    ]
