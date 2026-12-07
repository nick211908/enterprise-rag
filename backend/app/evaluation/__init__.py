"""
app/evaluation/__init__.py — Retrieval and generation evaluation exports.
"""
from __future__ import annotations

from app.evaluation.metrics import (
    JudgeScore,
    hit_rate_at_k,
    judge_answer_correctness,
    judge_answer_relevance,
    judge_faithfulness,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.evaluation.runner import (
    EvalReport,
    EvalSample,
    RAGEvaluator,
    SampleEvalResult,
    load_eval_dataset,
)

__all__ = [
    "EvalReport",
    "EvalSample",
    "JudgeScore",
    "RAGEvaluator",
    "SampleEvalResult",
    "hit_rate_at_k",
    "judge_answer_correctness",
    "judge_answer_relevance",
    "judge_faithfulness",
    "load_eval_dataset",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
