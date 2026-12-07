"""
app/evaluation/metrics.py — Retrieval and LLM-as-a-Judge generation metrics.
"""
from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import dataclass

from app.core.logging import get_logger
from app.providers.base import GenerationResult, LLMProvider, Message

logger = get_logger(__name__)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_SCORE_FALLBACK_RE = re.compile(r'"score"\s*:\s*([0-9]+(?:\.[0-9]+)?)')
_REASON_FALLBACK_RE = re.compile(r'"reason"\s*:\s*"([^"]*)')
_JUDGE_JSON_FORMAT = (
    'Respond ONLY with JSON: {"score": <float between 0.0 and 1.0>, '
    '"reason": "<1 short sentence <= 25 words>"}'
)


# ---------------------------------------------------------------------------
# Deterministic Retrieval Metrics
# ---------------------------------------------------------------------------


def hit_rate_at_k(
    retrieved_ids: list[uuid.UUID],
    expected_ids: set[uuid.UUID],
    k: int,
) -> float:
    """Return 1.0 if at least one expected ID appears in the top-k results, else 0.0."""
    if not expected_ids or k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    return 1.0 if any(cid in expected_ids for cid in top_k) else 0.0


def recall_at_k(
    retrieved_ids: list[uuid.UUID],
    expected_ids: set[uuid.UUID],
    k: int,
) -> float:
    """Fraction of expected IDs recovered within the top-k retrieved results."""
    if not expected_ids or k <= 0:
        return 0.0
    top_k_set = set(retrieved_ids[:k])
    hits = len(expected_ids & top_k_set)
    return hits / len(expected_ids)


def reciprocal_rank(
    retrieved_ids: list[uuid.UUID],
    expected_ids: set[uuid.UUID],
    k: int,
) -> float:
    """Return 1/rank of the first relevant item within top-k (1-based), else 0.0."""
    if not expected_ids or k <= 0:
        return 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in expected_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: list[uuid.UUID],
    expected_ids: set[uuid.UUID],
    k: int,
) -> float:
    """Binary Normalized Discounted Cumulative Gain (NDCG@k)."""
    if not expected_ids or k <= 0:
        return 0.0

    dcg = 0.0
    seen: set[uuid.UUID] = set()
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in expected_ids and cid not in seen:
            seen.add(cid)
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(expected_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# LLM-as-a-Judge Generation Metrics
# ---------------------------------------------------------------------------


@dataclass
class JudgeScore:
    """Normalized [0.0, 1.0] score plus brief rationale from an LLM judge."""

    score: float
    reason: str = ""


def _parse_judge_json(raw_text: str) -> JudgeScore:
    """Extract `{"score": <float>, "reason": "..."}` safely from LLM output."""
    cleaned = raw_text.strip()
    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        try:
            data = json.loads(match.group(0))
            raw_score = float(data.get("score", 0.0))
            clamped = max(0.0, min(1.0, raw_score))
            reason = str(data.get("reason", ""))
            return JudgeScore(score=clamped, reason=reason)
        except (ValueError, TypeError) as exc:
            logger.warning("eval_judge_parse_failed", error=str(exc))

    # Fallback when max_tokens truncates closing quotes/braces before JSON completes.
    score_match = _SCORE_FALLBACK_RE.search(cleaned)
    if score_match:
        clamped = max(0.0, min(1.0, float(score_match.group(1))))
        reason_match = _REASON_FALLBACK_RE.search(cleaned)
        reason = reason_match.group(1).strip() if reason_match else "Truncated judge JSON"
        return JudgeScore(score=clamped, reason=reason)

    logger.warning("eval_judge_no_json", raw=raw_text[:200])
    return JudgeScore(score=0.0, reason="Judge returned non-JSON output")


async def _run_judge(llm: LLMProvider, system_prompt: str, user_prompt: str) -> JudgeScore:
    result = await llm.generate(
        [
            Message(role="system", content=system_prompt),
            Message(role="user", content=user_prompt),
        ],
        stream=False,
        temperature=0.0,
        max_tokens=1024,
    )
    assert isinstance(result, GenerationResult)
    return _parse_judge_json(result.answer)


async def judge_faithfulness(
    llm: LLMProvider,
    query: str,
    answer: str,
    contexts: list[str],
) -> JudgeScore:
    """
    Score how strictly `answer` is grounded in `contexts` (0.0 = hallucinated, 1.0 = grounded).
    """
    if not answer.strip():
        return JudgeScore(score=0.0, reason="Empty answer")
    if not contexts:
        return JudgeScore(score=0.0, reason="No contexts provided")

    system = (
        "You are a strict RAG evaluator grading FAITHFULNESS (grounding). "
        "Check whether every factual claim in the Answer is supported by the Context.\n"
        + _JUDGE_JSON_FORMAT
    )
    joined_ctx = "\n\n---\n\n".join(contexts)
    user = f"Question: {query}\n\nContext:\n{joined_ctx}\n\nAnswer:\n{answer}"
    return await _run_judge(llm, system, user)


async def judge_answer_relevance(
    llm: LLMProvider,
    query: str,
    answer: str,
) -> JudgeScore:
    """
    Score how directly and completely `answer` addresses `query` (0.0 to 1.0).
    """
    if not answer.strip():
        return JudgeScore(score=0.0, reason="Empty answer")

    system = (
        "You are a strict RAG evaluator grading ANSWER RELEVANCE. "
        "Grade how directly and completely the Answer addresses the Question.\n"
        + _JUDGE_JSON_FORMAT
    )
    user = f"Question: {query}\n\nAnswer:\n{answer}"
    return await _run_judge(llm, system, user)


async def judge_answer_correctness(
    llm: LLMProvider,
    query: str,
    reference_answer: str,
    generated_answer: str,
) -> JudgeScore:
    """
    Score semantic agreement between `generated_answer` and `reference_answer` (0.0 to 1.0).
    """
    if not generated_answer.strip():
        return JudgeScore(score=0.0, reason="Empty generated answer")

    system = (
        "You are a strict RAG evaluator grading ANSWER CORRECTNESS against a reference answer.\n"
        + _JUDGE_JSON_FORMAT
    )
    user = (
        f"Question: {query}\n\n"
        f"Reference Answer:\n{reference_answer}\n\n"
        f"Generated Answer:\n{generated_answer}"
    )
    return await _run_judge(llm, system, user)
